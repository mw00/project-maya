// Project Maya - Maya-Core
//
// q4k_ple.h - the device bodies of the PLE kernels (docs/maya-core/GPU_DESIGN.md 4.10; package G10), the host checks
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

struct alignas(16) q4p_f4 {
    float v[4];
};

Q4_DEV q4p_f4 q4p_ld_f4(const float * p) {
#if defined(Q4_GPU_EMU)
    q4p_f4 out;
    out.v[0] = p[0];
    out.v[1] = p[1];
    out.v[2] = p[2];
    out.v[3] = p[3];
    return out;
#elif defined(Q4_GPU_CUDA)
    const float4 fv = *reinterpret_cast<const float4 *>(p);
    return {{ fv.x, fv.y, fv.z, fv.w }};
#else
    return *reinterpret_cast<const q4p_f4 *>(p);
#endif
}

Q4_DEV void q4p_st_f4(float * p, const q4p_f4 & a) {
#if defined(Q4_GPU_EMU)
    p[0] = a.v[0];
    p[1] = a.v[1];
    p[2] = a.v[2];
    p[3] = a.v[3];
#elif defined(Q4_GPU_CUDA)
    *reinterpret_cast<float4 *>(p) = make_float4(a.v[0], a.v[1], a.v[2], a.v[3]);
#else
    *reinterpret_cast<q4p_f4 *>(p) = a;
#endif
}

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

    // gated = value * gate, accumulating ss = dot(gated, gated) in registers in the exact canonical segment order
    const int lr     = q4_seg_len(n);
    float     ss_acc = 0.0f;
    for (int seg = lanes; seg * lr < n; seg += 16) {
        const int e1 = seg * lr + lr < n ? seg * lr + lr : n;
        for (int e = seg * lr; e < e1; ++e) {
            const float gv = vl[e] * gate;
            gd[e]          = gv;
            ss_acc         = q4x_fma(gv, gv, ss_acc);
        }
    }

    // the grouped RMS norm of 4.4 over the stream: the canonical dot of the gated row with itself, then x * scale * w
    const float   ss    = q4_sum16(it, ss_acc);
    const float   mean  = ss / (float) a.n_embd;
    const float   scale = 1.0f / q4_sqrtf(mean + a.eps);
    const float * w     = a.norm_w + (int64_t) s * a.n_embd;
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

// Vectorised PLE gate for hc == 4 and n_embd a multiple of 512 in [512, 4096] with 16-byte aligned pointers.
// Grid: T_cap work-groups of NT = 64 threads (4 groups of 16 lanes = the 4 streams of one token).
// Uses coalesced 128-bit loads/stores, loads value[t] once into shared memory for all 4 streams, keeps gated in
// registers (zero global re-reads of a.gated), and preserves the exact canonical 16-lane arithmetic order (0 ULP).
constexpr int    q4k_ple_gate_vec_nt  = 64;
constexpr size_t q4k_ple_gate_vec_lds = 4224u * sizeof(float);  // max(2 * 4 * 16 * 33, (4096 / 32) * 33) floats

template <int NT>
Q4_DEV void q4k_ple_gate_vec(const q4_item & it, unsigned char * lds, const q4a_ple & a) {
    static_assert(NT == 64, "q4k_ple_gate_vec: NT must be 64 (4 streams x 16 lanes)");
    const int32_t t = it.bx();
    if (t >= a.seq.step->T) {
        return;
    }
    const int32_t tid   = it.tid();
    const int32_t lanes = q4_lane16(it);
    const int32_t s     = q4_group16(it);
    const int32_t n     = a.n_embd;
    const int32_t row   = t * 4 + s;

    const float * kn = a.keyn + (int64_t) row * n;
    const float * qy = a.query + (int64_t) row * n;
    const float * vl = a.value + (int64_t) t * n;
    const float * w  = a.norm_w + (int64_t) s * n;
    float *       gd = a.gated + (int64_t) row * n;
    float *       nm = a.normalized + (int64_t) row * n;

    float * smem   = q4_lds_take<float>(lds, 4224);
    float * s_kn_g = smem + s * 528;
    float * s_qy_g = smem + 2112 + s * 528;

    // Phase 1: d = dot(keyn, query) in exact canonical 16-lane order (LR = 32), coalesced float4 loads via LDS
    float d_acc = 0.0f;
    for (int32_t b = 0; b < n; b += 512) {
        Q4_UNROLL
        for (int32_t m = 0; m < 8; ++m) {
            const int32_t idx = lanes * 4 + m * 64;
            const q4p_f4  vk  = q4p_ld_f4(kn + b + idx);
            const q4p_f4  vq  = q4p_ld_f4(qy + b + idx);
            const int32_t dst = (idx >> 5) * 33 + (idx & 31);
            s_kn_g[dst + 0]   = vk.v[0];
            s_kn_g[dst + 1]   = vk.v[1];
            s_kn_g[dst + 2]   = vk.v[2];
            s_kn_g[dst + 3]   = vk.v[3];
            s_qy_g[dst + 0]   = vq.v[0];
            s_qy_g[dst + 1]   = vq.v[1];
            s_qy_g[dst + 2]   = vq.v[2];
            s_qy_g[dst + 3]   = vq.v[3];
        }
        q4_sync(it);
        const int32_t base = lanes * 33;
        Q4_UNROLL
        for (int32_t j = 0; j < 32; ++j) {
            d_acc = q4x_fma(s_kn_g[base + j], s_qy_g[base + j], d_acc);
        }
        q4_sync(it);
    }
    const float d    = q4_sum16(it, d_acc);
    const float sc   = d * (1.0f / q4_sqrtf((float) n));
    const float mag  = q4_sqrtf(q4_max(q4_fabsf(sc), 1e-6f));
    const float sgn  = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float gate = q4x_sigmoid(sgn * mag);
    if (lanes == 0) {
        a.gate[row] = gate;
    }

    // Load value[t][0..n) once across all 64 threads into padded LDS (zero bank conflicts on read and write)
    float * s_val = smem;
    for (int32_t b = 0; b < n; b += 256) {
        const int32_t idx = b + tid * 4;
        const q4p_f4  vv  = q4p_ld_f4(vl + idx);
        const int32_t dst = (idx >> 5) * 33 + (idx & 31);
        s_val[dst + 0]    = vv.v[0];
        s_val[dst + 1]    = vv.v[1];
        s_val[dst + 2]    = vv.v[2];
        s_val[dst + 3]    = vv.v[3];
    }
    q4_sync(it);

    // Phase 2: ss = dot(gated, gated) in exact canonical 16-lane order without touching global memory
    float         ss_acc = 0.0f;
    const int32_t n_seg  = n >> 5;
    for (int32_t seg = lanes; seg < n_seg; seg += 16) {
        const int32_t base = seg * 33;
        Q4_UNROLL
        for (int32_t j = 0; j < 32; ++j) {
            const float gv = s_val[base + j] * gate;
            ss_acc         = q4x_fma(gv, gv, ss_acc);
        }
    }
    const float ss    = q4_sum16(it, ss_acc);
    const float mean  = ss / (float) n;
    const float scale = 1.0f / q4_sqrtf(mean + a.eps);

    // Phase 3: write gated and normalized with coalesced float4 stores, keeping gated in registers (zero re-reads)
    for (int32_t b = 0; b < n; b += 64) {
        const int32_t idx = b + lanes * 4;
        const int32_t src = (idx >> 5) * 33 + (idx & 31);
        const float   g0  = s_val[src + 0] * gate;
        const float   g1  = s_val[src + 1] * gate;
        const float   g2  = s_val[src + 2] * gate;
        const float   g3  = s_val[src + 3] * gate;
        q4p_st_f4(gd + idx, {{ g0, g1, g2, g3 }});
        const q4p_f4 vw = q4p_ld_f4(w + idx);
        q4p_st_f4(nm + idx, {{ (g0 * scale) * vw.v[0], (g1 * scale) * vw.v[1], (g2 * scale) * vw.v[2],
                               (g3 * scale) * vw.v[3] }});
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
        if (a.st.snap_prev != nullptr && t == T - 2) {
            float * hp = reinterpret_cast<float *>(q4a_state_snap_prev(a.st)) + (int64_t) c * a.hist;
            for (int32_t j = 0; j < a.hist; ++j) {
                const int32_t p = t + 1 + j;
                hp[j]           = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
            }
        }
    }
    // history = the last hist values of padded; ascending j reads only entries it has not written yet (T >= 1)
    for (int32_t j = 0; j < a.hist; ++j) {
        const int32_t p = T + j;
        h[j]            = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
    }
}

// 2D-parallel vectorised PLE convolution for prompt steps (T_cap > 8, st.win == nullptr, hc_dim % 4 == 0, 16-byte
// aligned pointers). Grid: (ceil((hc_dim / 4) / NT), min(ceil(T_cap / BT), 65535), 1). Each thread processes 4
// contiguous channels across BT tokens with exact per-channel tap order (0 ULP). Followed by q4k_ple_conv_hist.
constexpr int q4k_ple_conv2d_nt = 64;
constexpr int q4k_ple_conv2d_bt = 8;

template <int NT>
Q4_DEV void q4k_ple_conv_2d(const q4_item & it, unsigned char * lds, const q4a_ple & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ple_conv_2d: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int32_t T  = a.seq.step->T;
    const int32_t d  = a.hc * a.n_embd;
    const int32_t c0 = (it.bx() * NT + it.tid()) * 4;
    if (c0 >= d || T <= 0) {
        return;
    }
    const int32_t kern  = a.kern;
    const int32_t ng    = a.ngram;
    const int32_t hist  = a.hist;
    const int32_t k_pre = kern < 8 ? kern : 8;

    float         w0[8] = {}, w1[8] = {}, w2[8] = {}, w3[8] = {};
    const float * cw0   = a.conv_w + (int64_t) (c0 + 0) * kern;
    const float * cw1   = a.conv_w + (int64_t) (c0 + 1) * kern;
    const float * cw2   = a.conv_w + (int64_t) (c0 + 2) * kern;
    const float * cw3   = a.conv_w + (int64_t) (c0 + 3) * kern;
    for (int32_t k = 0; k < k_pre; ++k) {
        w0[k] = cw0[k];
        w1[k] = cw1[k];
        w2[k] = cw2[k];
        w3[k] = cw3[k];
    }

    const float * hbase = reinterpret_cast<const float *>(q4a_state_at(a.st, a.seq.step->slot));
    const float * h0    = hbase + (int64_t) (c0 + 0) * hist;
    const float * h1    = hbase + (int64_t) (c0 + 1) * hist;
    const float * h2    = hbase + (int64_t) (c0 + 2) * hist;
    const float * h3    = hbase + (int64_t) (c0 + 3) * hist;

    for (int32_t t0 = it.by() * q4k_ple_conv2d_bt; t0 < T; t0 += it.nby() * q4k_ple_conv2d_bt) {
        const int32_t t1 = t0 + q4k_ple_conv2d_bt < T ? t0 + q4k_ple_conv2d_bt : T;
        if (t0 >= hist) {
            for (int32_t t = t0; t < t1; ++t) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int32_t k = 0; k < kern; ++k) {
                    const int32_t row = t + k * ng - hist;
                    const q4p_f4  vn  = q4p_ld_f4(a.normalized + (int64_t) row * d + c0);
                    const float   wk0 = k < 8 ? w0[k] : cw0[k];
                    const float   wk1 = k < 8 ? w1[k] : cw1[k];
                    const float   wk2 = k < 8 ? w2[k] : cw2[k];
                    const float   wk3 = k < 8 ? w3[k] : cw3[k];
                    s0                = s0 + wk0 * vn.v[0];
                    s1                = s1 + wk1 * vn.v[1];
                    s2                = s2 + wk2 * vn.v[2];
                    s3                = s3 + wk3 * vn.v[3];
                }
                const float   cv0 = q4x_silu(s0);
                const float   cv1 = q4x_silu(s1);
                const float   cv2 = q4x_silu(s2);
                const float   cv3 = q4x_silu(s3);
                const int64_t o   = (int64_t) t * d + c0;
                q4p_st_f4(a.conv + o, {{ cv0, cv1, cv2, cv3 }});
                const q4p_f4 gd = q4p_ld_f4(a.gated + o);
                const q4p_f4 rs = q4p_ld_f4(a.res + o);
                q4p_st_f4(a.res + o, {{ rs.v[0] + (gd.v[0] + cv0), rs.v[1] + (gd.v[1] + cv1),
                                        rs.v[2] + (gd.v[2] + cv2), rs.v[3] + (gd.v[3] + cv3) }});
            }
        } else {
            for (int32_t t = t0; t < t1; ++t) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int32_t k = 0; k < kern; ++k) {
                    const int32_t p = t + k * ng;
                    float         v0, v1, v2, v3;
                    if (p < hist) {
                        v0 = h0[p];
                        v1 = h1[p];
                        v2 = h2[p];
                        v3 = h3[p];
                    } else {
                        const q4p_f4 vn = q4p_ld_f4(a.normalized + (int64_t) (p - hist) * d + c0);
                        v0              = vn.v[0];
                        v1              = vn.v[1];
                        v2              = vn.v[2];
                        v3              = vn.v[3];
                    }
                    const float wk0 = k < 8 ? w0[k] : cw0[k];
                    const float wk1 = k < 8 ? w1[k] : cw1[k];
                    const float wk2 = k < 8 ? w2[k] : cw2[k];
                    const float wk3 = k < 8 ? w3[k] : cw3[k];
                    s0              = s0 + wk0 * v0;
                    s1              = s1 + wk1 * v1;
                    s2              = s2 + wk2 * v2;
                    s3              = s3 + wk3 * v3;
                }
                const float   cv0 = q4x_silu(s0);
                const float   cv1 = q4x_silu(s1);
                const float   cv2 = q4x_silu(s2);
                const float   cv3 = q4x_silu(s3);
                const int64_t o   = (int64_t) t * d + c0;
                q4p_st_f4(a.conv + o, {{ cv0, cv1, cv2, cv3 }});
                const q4p_f4 gd = q4p_ld_f4(a.gated + o);
                const q4p_f4 rs = q4p_ld_f4(a.res + o);
                q4p_st_f4(a.res + o, {{ rs.v[0] + (gd.v[0] + cv0), rs.v[1] + (gd.v[1] + cv1),
                                        rs.v[2] + (gd.v[2] + cv2), rs.v[3] + (gd.v[3] + cv3) }});
            }
        }
    }
}

// History update companion of q4k_ple_conv_2d: runs after all 2D conv work-groups finish reading the prior history.
template <int NT>
Q4_DEV void q4k_ple_conv_hist(const q4_item & it, unsigned char * lds, const q4a_ple & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ple_conv_hist: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int32_t T = a.seq.step->T;
    const int32_t d = a.hc * a.n_embd;
    const int32_t c = it.bx() * NT + it.tid();
    if (c >= d || T <= 0) {
        return;
    }
    float * h = reinterpret_cast<float *>(q4a_state_at(a.st, a.seq.step->slot)) + (int64_t) c * a.hist;
    if (a.st.snap_prev != nullptr && T >= 2) {
        float * hp = reinterpret_cast<float *>(q4a_state_snap_prev(a.st)) + (int64_t) c * a.hist;
        for (int32_t j = 0; j < a.hist; ++j) {
            const int32_t p = (T - 1) + j;
            hp[j]           = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
        }
    }
    for (int32_t j = 0; j < a.hist; ++j) {
        const int32_t p = T + j;
        h[j]            = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
    }
}

inline bool q4a_ple_gate_vec_ok(const q4a_ple & a) {
    return a.hc == 4 && a.n_embd >= 512 && a.n_embd <= 4096 && (a.n_embd % 512) == 0 &&
           ((((uintptr_t) a.keyn | (uintptr_t) a.query | (uintptr_t) a.value | (uintptr_t) a.norm_w |
              (uintptr_t) a.gated | (uintptr_t) a.normalized) &
             15u) == 0u);
}

inline bool q4a_ple_conv_2d_ok(const q4a_ple & a) {
    const int32_t d = a.hc * a.n_embd;
    return a.seq.T_cap > 8 && a.st.win == nullptr && (d & 3) == 0 &&
           ((((uintptr_t) a.normalized | (uintptr_t) a.gated | (uintptr_t) a.conv | (uintptr_t) a.res) & 15u) == 0u);
}

inline unsigned q4a_ple_conv_2d_gy(const q4a_ple & a) {
    const int32_t gy = (a.seq.T_cap + q4k_ple_conv2d_bt - 1) / q4k_ple_conv2d_bt;
    return (unsigned) (gy < 65535 ? gy : 65535);
}

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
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
#endif  // !__METAL_VERSION__
