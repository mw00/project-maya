// Project Maya - qwen4moe
//
// q4c_gdn.h - the CPU twins of the gated DeltaNet kernels (src/qwen4moe/gpu/q4k_gdn.h, docs/qwen4moe/GPU_DESIGN.md
// 4.9 and 5.3): the canonical arithmetic of q4k_gdn_conv, q4k_gdn_prep, q4k_gdn_scan and q4k_gdn_out, written from
// q4_canon.h (q4c_dot16) and q4_exact.h (q4x_*), so a kernel equals its twin bit for bit (class B). Plain loops; host
// code. Layouts as in gpu/q4a_gdn.h.

#pragma once

#include "q4_canon.h"
#include "q4_exact.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

struct q4c_gdn_dims {
    int Hk = 0, Hv = 0, S = 0, dc = 0;
    float eps = 1e-6f;
    int kd() const { return Hk * S; }
    int vd() const { return Hv * S; }
    int cd() const { return 2 * Hk * S + Hv * S; }
};

// x[t][c] = silu(sum_i win[t + i] * w[c][i]) over [state | qkv], the state [cd][dc - 1] updated; raw before silu
inline void q4c_gdn_conv(const q4c_gdn_dims & d, int T, const float * qkv, int ld_qkv, const float * w, float * state,
                         float * x, float * raw) {
    const int cd = d.cd(), k1 = d.dc - 1;
    std::vector<float> win((size_t) (k1 + T));
    for (int c = 0; c < cd; ++c) {
        float * st = state + (size_t) c * k1;
        for (int j = 0; j < k1; ++j) {
            win[(size_t) j] = st[j];
        }
        for (int t = 0; t < T; ++t) {
            win[(size_t) (k1 + t)] = qkv[(size_t) t * ld_qkv + c];
        }
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int i = 0; i < d.dc; ++i) {
                sum = sum + win[(size_t) (t + i)] * w[(size_t) c * d.dc + i];
            }
            if (raw) {
                raw[(size_t) t * cd + c] = sum;
            }
            x[(size_t) t * cd + c] = q4x_silu(sum);
        }
        for (int j = 0; j < k1; ++j) {
            st[j] = win[(size_t) (T + j)];
        }
    }
}

// the RMSNorm of 4.4 on one row of n: y = (x * scale) * post, scale = 1 / sqrt(dot16(x, x) / n + eps)
inline float q4c_gdn_rms_scale(const float * x, int n, float eps) {
    const float ss   = q4c_dot16(x, x, n);
    const float mean = ss / (float) n;
    return 1.0f / std::sqrt(mean + eps);
}

// q and k L2-normed in place in x [T][cd]; beta = sigmoid(b), g = softplus(al + dt) * a
inline void q4c_gdn_prep(const q4c_gdn_dims & d, int T, float * x, const float * b, int ld_b, const float * al,
                         int ld_al, const float * dt, const float * a, float * beta, float * g) {
    const int   S    = d.S;
    const float post = 1.0f / std::sqrt((float) S);
    const float eps  = d.eps / (float) S;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < d.Hv; ++h) {
            beta[(size_t) t * d.Hv + h] = q4x_sigmoid(b[(size_t) t * ld_b + h]);
            const float sp              = q4x_softplus(al[(size_t) t * ld_al + h] + dt[h]);
            g[(size_t) t * d.Hv + h]    = sp * a[h];
        }
        for (int r = 0; r < 2 * d.Hk; ++r) {
            float *     row   = x + (size_t) t * d.cd() + (size_t) r * S;
            const float scale = q4c_gdn_rms_scale(row, S, eps);
            for (int i = 0; i < S; ++i) {
                row[i] = (row[i] * scale) * post;
            }
        }
    }
}

// the delta rule token by token over [Hv][S][S] (row j value dim, column i key dim): o [T][vd]; value heads h0 .. h1
// - 1 only when h1 >= 0 (the tests split the heads over threads)
inline void q4c_gdn_scan(const q4c_gdn_dims & d, int T, const float * x, const float * beta, const float * g,
                         float * state, float * o, int h0 = 0, int h1 = -1) {
    const int   S = d.S, kd = d.kd(), cd = d.cd(), vd = d.vd();
    const float scale = 1.0f / std::sqrt((float) S);
    for (int h = h0; h < (h1 < 0 ? d.Hv : h1); ++h) {
        const int kh = h % d.Hk;
        for (int j = 0; j < S; ++j) {
            float * m = state + ((size_t) h * S + j) * S;
            for (int t = 0; t < T; ++t) {
                const float * xt = x + (size_t) t * cd;
                const float * k  = xt + kd + kh * S;
                const float * q  = xt + kh * S;
                const float   eg = q4x_expf(g[(size_t) t * d.Hv + h]);
                for (int i = 0; i < S; ++i) {
                    m[i] = m[i] * eg;
                }
                const float dd    = q4c_dot16(m, k, S);
                const float delta = (xt[2 * kd + h * S + j] - dd) * beta[(size_t) t * d.Hv + h];
                for (int i = 0; i < S; ++i) {
                    m[i] = m[i] + k[i] * delta;
                }
                o[(size_t) t * vd + h * S + j] = q4c_dot16(m, q, S) * scale;
            }
        }
    }
}

// the gated RMSNorm per value head: y = ((o * scale) * w) * sigmoid(z)
inline void q4c_gdn_out(const q4c_gdn_dims & d, int T, const float * o, const float * z, int ld_z, const float * w,
                        float * y, int ld_y) {
    const int S = d.S;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < d.Hv; ++h) {
            const float * x     = o + (size_t) t * d.vd() + (size_t) h * S;
            const float   scale = q4c_gdn_rms_scale(x, S, d.eps);
            for (int i = 0; i < S; ++i) {
                const float nw                         = (x[i] * scale) * w[i];
                y[(size_t) t * ld_y + h * S + i] = nw * q4x_sigmoid(z[(size_t) t * ld_z + h * S + i]);
            }
        }
    }
}
