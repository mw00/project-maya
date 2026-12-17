// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// q4k_vision.h - the vision tower's row kernels on the device (the GPU runner of q4_vision_gpu.h; entry points and
// launchers in gpu/q4g_vision.cu). The arguments are gpu/q4a_vision.h's. Every body follows the CPU tower
// (q4_vision.cpp, plan 3.1b) operation by operation; its double sums become the canonical float sums of q4_gpu.h, its
// exp q4x_expf and its tanh in double the sigmoid form of the same formula, so the rows agree with the CPU tower's to
// float noise, not bit for bit (tests/qwen4moe/test_vision.cpp measures it).
//
//   q4k_vln<NT>(it, lds, q4a_vln)            one work-group per row (grid-stride over the rows): mean = sum / n,
//                                            var = sum((x - mean)^2) / n (q4_block_sum16), scale = 1 / sqrt(var + eps),
//                                            then ((x - mean) * scale) * w + b, each a rounding of its own. y may be x.
//                                            lds: Q4_RED_FLOATS(NT) floats
//   q4k_vadd<NT>(it, lds, q4a_vadd)          a thread per value (grid-stride): v = a, + c, + b[col], + d, then GELU
//   q4k_vrope<NT>(it, lds, q4a_vrope)        a thread per (patch, head, pair): the bias on q, k and v, then
//                                            (x0 c - x1 s, x0 s + x1 c) on q and k, no FMA (vision_rope_apply)
//   q4k_vsoftmax<NT>(it, lds, q4a_vsoftmax)  one work-group per row: p = s * scale, max (q4_block_max),
//                                            e = q4x_expf(p - max), sum (q4_block_sum16), p = e * (1 / sum).
//                                            lds: Q4_RED_FLOATS(NT) floats
//   q4k_vpack<NT>(it, lds, q4a_vpack)        a thread per (patch, value): kh[t][i] = k_h[t][i], vt[i][t] = v_h[t][i]
//   q4k_vround<NT>(it, lds, q4a_vround)      a thread per value: x = bf16(x), round to nearest even (q4_f32_to_bf16)
//
// No launcher is declared here: the header compiles on its own under every backend (SYCL included).

#pragma once

#include "q4_gpu.h"
#include "q4a_vision.h"

// GELU of one value (q4a_vadd::gelu): ggml's F16 table, or the tanh formula written as x * sigmoid(2 z) (exactly
// 0.5 x (1 + tanh z)), with the CPU tower's 1 + a x^2 as one fused multiply-add
Q4_DEV float q4k_vgelu(float x, int32_t mode, const uint16_t * table) {
    if (mode == q4_vgelu_table) {
        if (x <= -10.0f) {
            return 0.0f;
        }
        return x < 10.0f ? q4_f16_to_f32(table[q4_f32_to_f16(x)]) : x;
    }
    if (mode == q4_vgelu_formula) {
        const float inner = (0.79788456080286535587989211986876f * x) * q4x_fma(0.044715f * x, x, 1.0f);
        return x / (1.0f + q4x_expf(-2.0f * inner));
    }
    return x;
}

template <int NT>
Q4_DEV void q4k_vln(const q4_item & it, unsigned char * lds, const q4a_vln & a) {
    float *   red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const int n   = a.n;
    for (int64_t t = it.bx(); t < a.T; t += it.nbx()) {
        const float * x = a.x + t * n;
        float *       y = a.y + t * n;
        float         s = 0.0f;
        for (int i = it.tid(); i < n; i += NT) {
            s = s + x[i];
        }
        const float mean = q4_block_sum16<NT>(it, s, red) / (float) n;
        float       q    = 0.0f;
        for (int i = it.tid(); i < n; i += NT) {
            const float d = x[i] - mean;
            q             = q + d * d;
        }
        const float var   = q4_block_sum16<NT>(it, q, red) / (float) n;
        const float scale = 1.0f / q4_sqrtf(var + a.eps);
        for (int i = it.tid(); i < n; i += NT) {
            float v = (x[i] - mean) * scale;
            if (a.w != nullptr) {
                v = v * a.w[i];
            }
            if (a.b != nullptr) {
                v = v + a.b[i];
            }
            y[i] = v;  // the same thread read x[i] above: y may be x
        }
    }
}

template <int NT>
Q4_DEV void q4k_vadd(const q4_item & it, unsigned char * lds, const q4a_vadd & a) {
    (void) lds;
    const int64_t total = a.T * a.n;
    for (int64_t i = (int64_t) it.bx() * NT + it.tid(); i < total; i += (int64_t) it.nbx() * NT) {
        float v = a.a[i];
        if (a.c != nullptr) {
            v = v + a.c[i];
        }
        if (a.b != nullptr) {
            v = v + a.b[i % a.n];
        }
        if (a.d != nullptr) {
            v = v + a.d[i];
        }
        a.y[i] = q4k_vgelu(v, a.gelu, a.table);
    }
}

template <int NT>
Q4_DEV void q4k_vrope(const q4_item & it, unsigned char * lds, const q4a_vrope & a) {
    (void) lds;
    const int     D     = a.d_head;
    const int     half  = D / 2;
    const int64_t E     = (int64_t) a.n_head * D;
    const int64_t total = a.N * a.n_head * half;
    for (int64_t idx = (int64_t) it.bx() * NT + it.tid(); idx < total; idx += (int64_t) it.nbx() * NT) {
        const int     ic  = (int) (idx % half);
        const int     h   = (int) ((idx / half) % a.n_head);
        const int64_t t   = idx / ((int64_t) half * a.n_head);
        const float   cs  = a.rope[t * D + 2 * ic];
        const float   sn  = a.rope[t * D + 2 * ic + 1];
        float *       row = a.qkv + t * 3 * E;
        for (int part = 0; part < 3; ++part) {
            const int64_t col = part * E + (int64_t) h * D + ic;
            float         x0  = row[col];
            float         x1  = row[col + half];
            if (a.bias != nullptr) {
                x0 = x0 + a.bias[col];
                x1 = x1 + a.bias[col + half];
            }
            if (part == 2) {
                row[col]        = x0;
                row[col + half] = x1;
            } else {
                row[col]        = x0 * cs - x1 * sn;
                row[col + half] = x0 * sn + x1 * cs;
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_vsoftmax(const q4_item & it, unsigned char * lds, const q4a_vsoftmax & a) {
    float * red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    for (int64_t r = it.bx(); r < a.rows; r += it.nbx()) {
        float * p  = a.s + r * a.ld;
        float   mx = q4_neg_inf();
        for (int j = it.tid(); j < a.n; j += NT) {
            const float v = p[j] * a.scale;
            p[j]          = v;
            mx            = q4_max(mx, v);
        }
        mx      = q4_block_max<NT>(it, mx, red);
        float s = 0.0f;
        for (int j = it.tid(); j < a.n; j += NT) {
            const float e = q4x_expf(p[j] - mx);
            p[j]          = e;
            s             = s + e;
        }
        const float inv = 1.0f / q4_block_sum16<NT>(it, s, red);
        for (int j = it.tid(); j < a.n; j += NT) {
            p[j] = p[j] * inv;
        }
    }
}

template <int NT>
Q4_DEV void q4k_vpack(const q4_item & it, unsigned char * lds, const q4a_vpack & a) {
    (void) lds;
    const int     D     = a.d_head;
    const int64_t total = a.N * D;
    for (int64_t idx = (int64_t) it.bx() * NT + it.tid(); idx < total; idx += (int64_t) it.nbx() * NT) {
        const int64_t t   = idx / D;
        const int     i   = (int) (idx % D);
        const float * row = a.qkv + t * 3 * a.E + (int64_t) a.h * D;
        a.kh[idx]         = row[a.E + i];
        a.vt[i * a.N + t] = row[2 * (int64_t) a.E + i];
    }
}

template <int NT>
Q4_DEV void q4k_vround(const q4_item & it, unsigned char * lds, const q4a_vround & a) {
    (void) lds;
    for (int64_t i = (int64_t) it.bx() * NT + it.tid(); i < a.total; i += (int64_t) it.nbx() * NT) {
        a.x[i] = q4_bf16_to_f32(q4_f32_to_bf16(a.x[i]));
    }
}
