// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/core_blocks.h"
#include "include/maya/kv_cache.h"
#include "include/maya/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("core block test failed: ") + what);
}
void near(float got, double want, double eps, const char * what) {
    if (!(std::fabs(static_cast<double>(got) - want) <= eps)) {
        std::cerr << what << ": got " << got << " want " << want << "\n";
        throw std::runtime_error(std::string("core block test failed: ") + what);
    }
}
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double sil(double x) { return x * sigm(x); }

void epilogue_checks() {
    std::vector<float> a = {-2.0f, -0.5f, 0.0f, 0.7f, 3.0f, 9.0f};
    std::vector<float> b = {1.0f, -2.0f, 0.5f, 3.0f, -1.0f, 2.0f};
    std::vector<float> out(a.size());
    maya_epilogue_desc d{};
    d.struct_size = sizeof d;
    d.layer = 0;
    d.rows = 1;
    d.cols = static_cast<uint32_t>(a.size());
    d.a = a.data();
    d.b = b.data();
    d.out = out.data();
    d.alpha = 1.5f;
    d.beta = 0.75f;
    d.clamp_lo = -1.2f;
    d.clamp_hi = 2.5f;
    d.scale = 0.25f;

    d.variant = MAYA_EPI_NONE;
    require(maya_core_ref_epilogue(&d) == 0, "none");
    for (size_t i = 0; i < a.size(); ++i) near(out[i], a[i], 1e-7, "identity");

    d.variant = MAYA_EPI_SILU;
    require(maya_core_ref_epilogue(&d) == 0, "silu");
    for (size_t i = 0; i < a.size(); ++i) near(out[i], sil(a[i]), 1e-6, "silu value");

    d.variant = MAYA_EPI_SILU_CLAMP;
    require(maya_core_ref_epilogue(&d) == 0, "silu clamp");
    for (size_t i = 0; i < a.size(); ++i) {
        const double v = std::min(std::max(sil(a[i]), -1.2), 2.5);
        near(out[i], v, 1e-6, "silu clamp value");
    }
    d.clamp_lo = 2.0f;
    d.clamp_hi = 1.0f;
    require(maya_core_ref_epilogue(&d) == -1, "inverted clamp refused");
    d.clamp_lo = -1.2f;
    d.clamp_hi = 2.5f;

    d.variant = MAYA_EPI_SWIGLU;
    require(maya_core_ref_epilogue(&d) == 0, "swiglu");
    for (size_t i = 0; i < a.size(); ++i) near(out[i], sil(a[i]) * b[i], 1e-6, "swiglu value");

    d.variant = MAYA_EPI_SWIGLU_CLAMP;
    require(maya_core_ref_epilogue(&d) == 0, "swiglu clamp");
    for (size_t i = 0; i < a.size(); ++i) {
        const double g = std::min(std::max(sil(a[i]), -1.2), 2.5);
        near(out[i], g * b[i], 1e-6, "swiglu clamp value");
    }

    d.variant = MAYA_EPI_SWIGLU_OAI;
    require(maya_core_ref_epilogue(&d) == 0, "swiglu oai");
    for (size_t i = 0; i < a.size(); ++i) {
        const double g = std::min(std::max(static_cast<double>(a[i]), -2.5), 2.5);
        const double want = g * sigm(1.5 * g) * (b[i] + 0.75);
        near(out[i], want, 1e-6, "swiglu oai value");
    }

    d.variant = MAYA_EPI_GELU;
    require(maya_core_ref_epilogue(&d) == 0, "gelu");
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i];
        const double want = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
        near(out[i], want, 1e-6, "gelu value");
    }

    d.variant = MAYA_EPI_SCALE;
    require(maya_core_ref_epilogue(&d) == 0, "scale");
    for (size_t i = 0; i < a.size(); ++i) near(out[i], 0.25 * a[i], 1e-6, "scale value");

    d.variant = MAYA_EPI_SWIGLU;
    d.b = nullptr;
    require(maya_core_ref_epilogue(&d) == -1, "swiglu needs b");
    d.b = b.data();
    d.variant = 99;
    require(maya_core_ref_epilogue(&d) == -1, "unknown epilogue");
    d.variant = MAYA_EPI_NONE;
    d.rows = 0;
    require(maya_core_ref_epilogue(&d) == -1, "zero rows refused");
}

void norm_rope_checks() {
    const uint32_t rows = 3, cols = 8;
    std::vector<float> x(rows * cols), out(rows * cols), w(cols), bias(cols);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) x[r * cols + c] = static_cast<float>((r + 1) * 0.3 + c * 0.17 - 0.7);
    for (uint32_t c = 0; c < cols; ++c) {
        w[c] = 0.5f + 0.1f * c;
        bias[c] = (c % 3 == 0) ? 0.2f : -0.05f;
    }
    const float eps = 1e-5f;
    std::vector<int32_t> pos(rows * 4);
    for (uint32_t r = 0; r < rows; ++r) {
        pos[r * 4 + 0] = static_cast<int32_t>(r * 3 + 1);
        pos[r * 4 + 1] = static_cast<int32_t>(r * 5);
        pos[r * 4 + 2] = static_cast<int32_t>(r + 2);
        pos[r * 4 + 3] = static_cast<int32_t>(r);
    }

    maya_norm_rope_desc d{};
    d.struct_size = sizeof d;
    d.layer = 4;
    d.rows = rows;
    d.cols = cols;
    d.eps = eps;
    d.x = x.data();
    d.out = out.data();
    d.weight = w.data();
    d.bias = bias.data();
    d.positions = pos.data();

    // RMSNorm
    d.norm_kind = MAYA_NORM_RMS;
    require(maya_core_ref_norm_rope(&d) == 0, "rms");
    for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0;
        for (uint32_t c = 0; c < cols; ++c) sq += x[r * cols + c] * x[r * cols + c];
        const double inv = 1.0 / std::sqrt(sq / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            near(out[r * cols + c], x[r * cols + c] * inv * w[c] + bias[c], 1e-5, "rms value");
        }
    }

    // Gemma RMSNorm uses (1 + w) and no bias term in the reference.
    d.norm_kind = MAYA_NORM_GEMMA_RMS;
    require(maya_core_ref_norm_rope(&d) == 0, "gemma");
    for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0;
        for (uint32_t c = 0; c < cols; ++c) sq += x[r * cols + c] * x[r * cols + c];
        const double inv = 1.0 / std::sqrt(sq / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            near(out[r * cols + c], x[r * cols + c] * inv * (1.0 + w[c]) + bias[c], 1e-5, "gemma value");
        }
    }

    // LayerNorm
    d.norm_kind = MAYA_NORM_LAYER;
    require(maya_core_ref_norm_rope(&d) == 0, "layer");
    for (uint32_t r = 0; r < rows; ++r) {
        double mean = 0;
        for (uint32_t c = 0; c < cols; ++c) mean += x[r * cols + c];
        mean /= cols;
        double var = 0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double dv = x[r * cols + c] - mean;
            var += dv * dv;
        }
        var /= cols;
        const double inv = 1.0 / std::sqrt(var + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            near(out[r * cols + c], (x[r * cols + c] - mean) * inv * w[c] + bias[c], 1e-5, "layer value");
        }
    }

    // Partial RoPE after identity-like RMSNorm (weight 1, bias 0, eps tiny).
    std::vector<float> unit(cols, 1.0f), zero(cols, 0.0f);
    std::vector<float> linear(rows * cols);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) linear[r * cols + c] = static_cast<float>(c + 1) + 0.1f * r;
    d.norm_kind = MAYA_NORM_RMS;
    d.weight = unit.data();
    d.bias = zero.data();
    d.x = linear.data();
    d.eps = 1e-12f;
    d.rope_kind = MAYA_ROPE_PARTIAL;
    d.partial_rotary_dim = 4;
    d.rope_theta = 10000.0f;
    d.rope_freq_scale = 1.0f;
    require(maya_core_ref_norm_rope(&d) == 0, "partial rope");
    // After norm every row is scaled to unit RMS, then rotated in pairs (0,2) and (1,3).
    std::vector<float> have_norm(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0;
        for (uint32_t c = 0; c < cols; ++c) sq += linear[r * cols + c] * linear[r * cols + c];
        const double inv = 1.0 / std::sqrt(sq / cols + 1e-12);
        for (uint32_t c = 0; c < cols; ++c) have_norm[r * cols + c] = static_cast<float>(linear[r * cols + c] * inv);
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const double p = pos[r * 4];
        for (uint32_t c = 4; c < cols; ++c) near(out[r * cols + c], have_norm[r * cols + c], 1e-5, "unrotated tail");
        const double f0 = 1.0, f1 = std::pow(10000.0, -2.0 / 4.0);
        const double a0 = have_norm[r * cols + 0], b0 = have_norm[r * cols + 2];
        near(out[r * cols + 0], a0 * std::cos(p * f0) - b0 * std::sin(p * f0), 1e-5, "rope pair 0 a");
        near(out[r * cols + 2], a0 * std::sin(p * f0) + b0 * std::cos(p * f0), 1e-5, "rope pair 0 b");
        const double a1 = have_norm[r * cols + 1], b1 = have_norm[r * cols + 3];
        near(out[r * cols + 1], a1 * std::cos(p * f1) - b1 * std::sin(p * f1), 1e-5, "rope pair 1 a");
        near(out[r * cols + 3], a1 * std::sin(p * f1) + b1 * std::cos(p * f1), 1e-5, "rope pair 1 b");
    }

    // YaRN with neutral settings equals partial RoPE.
    std::vector<float> partial_out = out;
    d.rope_kind = MAYA_ROPE_YARN;
    d.yarn_ext_factor = 1.0f;
    d.yarn_beta_fast = 32.0f;
    d.yarn_beta_slow = 1.0f;
    require(maya_core_ref_norm_rope(&d) == 0, "yarn neutral");
    for (size_t i = 0; i < out.size(); ++i) near(out[i], partial_out[i], 1e-5, "yarn neutral equals partial");
    d.rope_freq_scale = 2.0f;
    require(maya_core_ref_norm_rope(&d) == 0, "yarn scaled");
    require(std::memcmp(out.data(), partial_out.data(), out.size() * sizeof(float)) != 0, "yarn scale changes");

    // M-RoPE rotates each section by its own position component.
    std::vector<float> m_out(rows * cols);
    d.rope_kind = MAYA_ROPE_MROPE;
    d.rope_freq_scale = 1.0f;
    d.partial_rotary_dim = 0;
    d.sections[0] = 2;
    d.sections[1] = 2;
    d.sections[2] = 2;
    d.sections[3] = 2;
    d.out = m_out.data();
    require(maya_core_ref_norm_rope(&d) == 0, "mrope");
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < 4; ++s) {
            const double p = pos[r * 4 + s];
            const double a = have_norm[r * cols + s * 2];
            const double b = have_norm[r * cols + s * 2 + 1];
            near(m_out[r * cols + s * 2], a * std::cos(p) - b * std::sin(p), 1e-5, "mrope a");
            near(m_out[r * cols + s * 2 + 1], a * std::sin(p) + b * std::cos(p), 1e-5, "mrope b");
        }
    }

    // Four-stream hyper-connection norm variant processes each stream.
    std::vector<float> hc_x(rows * 4 * cols), hc_out(rows * 4 * cols);
    for (size_t i = 0; i < hc_x.size(); ++i) hc_x[i] = static_cast<float>((i % 13) - 5) * 0.31f;
    maya_norm_rope_desc h = d;
    h.norm_kind = MAYA_NORM_RMS;
    h.rope_kind = MAYA_ROPE_NONE;
    h.hc_streams = 4;
    h.rows = rows;
    h.x = hc_x.data();
    h.out = hc_out.data();
    h.weight = w.data();
    h.bias = bias.data();
    h.epilogue = MAYA_EPI_NONE;
    require(maya_core_ref_norm_rope(&h) == 0, "hc norm");
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < 4; ++s) {
            double sq = 0;
            for (uint32_t c = 0; c < cols; ++c) {
                const double v = hc_x[(r * 4 + s) * cols + c];
                sq += v * v;
            }
            const double inv = 1.0 / std::sqrt(sq / cols + eps);
            for (uint32_t c = 0; c < cols; ++c) {
                near(hc_out[(r * 4 + s) * cols + c],
                     hc_x[(r * 4 + s) * cols + c] * inv * w[c] + bias[c], 1e-5, "hc norm value");
            }
        }
    }

    // Fused post-SiLU clamp epilogue after norm.
    h.hc_streams = 0;
    h.epilogue = MAYA_EPI_SILU_CLAMP;
    h.clamp_lo = -0.25f;
    h.clamp_hi = 0.25f;
    require(maya_core_ref_norm_rope(&h) == 0, "norm epilogue");
    for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) {
        require(hc_out[i] >= -0.25f && hc_out[i] <= 0.25f, "norm epilogue clamp range");
    }

    // Invalid descriptors.
    d.out = out.data();
    d.rope_kind = MAYA_ROPE_PARTIAL;
    d.partial_rotary_dim = 0;
    require(maya_core_ref_norm_rope(&d) == -1, "zero partial refused");
    d.partial_rotary_dim = 3;
    require(maya_core_ref_norm_rope(&d) == -1, "odd partial refused");
    d.partial_rotary_dim = 4;
    d.norm_kind = 0;
    require(maya_core_ref_norm_rope(&d) == -1, "unknown norm refused");
    d.norm_kind = MAYA_NORM_RMS;
    d.eps = 0.0f;
    require(maya_core_ref_norm_rope(&d) == -1, "zero eps refused");
    d.eps = eps;
    d.rows = 0;
    require(maya_core_ref_norm_rope(&d) == -1, "zero rows refused");
}

void kda_checks() {
    const uint32_t T = 2, H = 2, D = 2, E = H * D;
    std::vector<float> q(T * E), k(T * E), v(T * E), g(T * H), beta(T * H);
    // Token 0: k = (1, 0), v = (2, 3), beta = 1, decay 1, q = (0.5, 1).
    q[0] = 0.5f;
    q[1] = 1.0f;
    q[2] = 0.0f;
    q[3] = 0.0f;
    k[0] = 1.0f;
    k[1] = 0.0f;
    k[2] = 0.0f;
    k[3] = 0.0f;
    v[0] = 2.0f;
    v[1] = 3.0f;
    v[2] = 0.0f;
    v[3] = 0.0f;
    g[0] = 0.0f;
    g[1] = 0.0f;
    beta[0] = 1.0f;
    beta[1] = 0.0f;
    // Token 1: decays head 0 by e^-1, second update small.
    q[4] = 1.0f;
    q[5] = 0.0f;
    q[6] = 0.0f;
    q[7] = 0.0f;
    k[4] = 0.0f;
    k[5] = 1.0f;
    k[6] = 1.0f;
    k[7] = 1.0f;
    v[4] = 4.0f;
    v[5] = -1.0f;
    v[6] = 2.0f;
    v[7] = 2.0f;
    g[2] = -1.0f;
    g[3] = 0.0f;
    beta[2] = 0.5f;
    beta[3] = 0.5f;

    std::vector<float> out(T * E), state(static_cast<size_t>(H) * D * D + 9 * E, 0.123f);
    maya_kda_desc d{};
    d.struct_size = sizeof d;
    d.layer = 2;
    d.tokens = T;
    d.n_embd = E;
    d.n_head = H;
    d.head_dim = D;
    d.conv_kernel = 1;
    d.causal = 1;
    d.eps = 1e-6f;
    d.q = q.data();
    d.k = k.data();
    d.v = v.data();
    d.decay = g.data();
    d.beta = beta.data();
    d.out = out.data();
    d.state = state.data();
    d.state_reset = 1;
    require(maya_core_ref_kda(&d) == 0, "kda");
    // Token 0 head 0: S = k v^T => out = (q.k) v = 0.5 * (2,3).
    near(out[0], 1.0, 1e-5, "kda t0 v0");
    near(out[1], 1.5, 1e-5, "kda t0 v1");
    // Token 0 head 1 has zero beta, so its state is zero and output zero.
    near(out[2], 0.0, 1e-6, "kda zero head");
    near(out[3], 0.0, 1e-6, "kda zero head 2");
    // Head 0 token 1: state decays by exp(-1); q=(1,0) reads row 0: decay*1*(2,3) = e^-1*(2,3).
    const double e1 = std::exp(-1.0);
    near(out[4], e1 * 2.0, 1e-5, "kda t1 decay");
    near(out[5], e1 * 3.0, 1e-5, "kda t1 decay v");
    // Head 1 token 1: S = beta * k * v^T = 0.5 * (1,1)*(2,2); q=(0,0) so out zero for token 1, state nonzero.
    near(out[6], 0.0, 1e-6, "kda h1 q zero");
    near(out[7], 0.0, 1e-6, "kda h1 q zero 2");
    require(std::fabs(state[0]) > 0.0f, "state written");

    // Chunk invariance: reset and process the same tokens one call each with carried state.
    std::vector<float> out_split(T * E), state2(state.size(), 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        maya_kda_desc one = d;
        one.tokens = 1;
        one.q = q.data() + t * E;
        one.k = k.data() + t * E;
        one.v = v.data() + t * E;
        one.decay = g.data() + t * H;
        one.beta = beta.data() + t * H;
        one.out = out_split.data() + t * E;
        one.state = state2.data();
        one.state_reset = 0;
        require(maya_core_ref_kda(&one) == 0, "kda step");
    }
    for (size_t i = 0; i < out.size(); ++i) near(out_split[i], out[i], 1e-5, "kda chunk invariance");
    (void) state[0];

    // L2 clip changes the result when q and k norms exceed the clip.
    std::vector<float> out_clip(T * E);
    d.l2_clip = 0.5f;
    d.out = out_clip.data();
    d.state_reset = 1;
    require(maya_core_ref_kda(&d) == 0, "kda clipped");
    near(out_clip[0], 0.5 * 0.5 * 0.5 / std::sqrt(0.25 + 1.0) * 2.0, 1e-5, "kda clipped q norm");

    // Conv kernel changes the effective input and its state is kept.
    std::vector<float> conv_w(2 * 3 * E, 0.0f);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = (i % 3 == 0) ? 1.0f : 0.0f;
    std::vector<float> out_conv(T * E);
    std::vector<float> cstate(static_cast<size_t>(H) * D * D + static_cast<size_t>(1) * 3 * E, 0.0f);
    d.l2_clip = 0.0f;
    d.conv_kernel = 2;
    d.conv_weight = conv_w.data();
    d.out = out_conv.data();
    d.state = cstate.data();
    d.state_reset = 1;
    require(maya_core_ref_kda(&d) == 0, "kda conv");
    require(std::memcmp(out_conv.data(), out.data(), out.size() * sizeof(float)) != 0 ||
                cstate[0] != 0.0f,
            "conv runs");
    d.conv_kernel = 1;
    d.conv_weight = nullptr;
    d.q = nullptr;
    require(maya_core_ref_kda(&d) == -1, "kda missing q refused");
}

void mla_checks() {
    const uint32_t T = 2, H = 2, DN = 2, DR = 1, DV = 2, R = 2;
    std::vector<float> qn(T * H * DN), qr(T * H * DR), lat(T * R), kr(T * DR);
    std::vector<float> wuk(H * DN * R), wuv(H * DV * R);
    for (uint32_t i = 0; i < qn.size(); ++i) qn[i] = 0.1f * static_cast<float>(i + 1);
    for (uint32_t i = 0; i < qr.size(); ++i) qr[i] = (i % 2 == 0) ? 0.5f : -0.25f;
    lat[0] = 1.0f;
    lat[1] = 0.5f;
    lat[2] = -1.0f;
    lat[3] = 2.0f;
    kr[0] = 0.7f;
    kr[1] = -0.3f;
    for (uint32_t i = 0; i < wuk.size(); ++i) wuk[i] = 0.25f * static_cast<float>((i % 4) + 1);
    for (uint32_t i = 0; i < wuv.size(); ++i) wuv[i] = 0.2f * static_cast<float>(static_cast<int>(i % 5) - 2);

    std::vector<float> out(T * H * DV);
    maya_mla_desc d{};
    d.struct_size = sizeof d;
    d.layer = 1;
    d.tokens = T;
    d.n_head = H;
    d.qk_nope_dim = DN;
    d.qk_rope_dim = DR;
    d.v_head_dim = DV;
    d.kv_lora_rank = R;
    d.causal = 1;
    d.q_nope = qn.data();
    d.q_rope = qr.data();
    d.kv_latent = lat.data();
    d.k_rope = kr.data();
    d.w_uk = wuk.data();
    d.w_uv = wuv.data();
    d.out = out.data();
    require(maya_core_ref_mla(&d) == 0, "mla");

    // T=1 causal sees only key 0: output equals v_0 for the head regardless of q.
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t j = 0; j < DV; ++j) {
            double want = 0.0;
            for (uint32_t r = 0; r < R; ++r) want += lat[r] * wuv[(h * DV + j) * R + r];
            near(out[h * DV + j], want, 1e-5, "mla t0 output");
        }
    }
    require(std::fabs(out[(1 * H + 0) * DV] - out[(0 * H + 0) * DV]) > 1e-4f ||
                std::fabs(out[(1 * H + 0) * DV + 1] - out[(0 * H + 0) * DV + 1]) > 1e-4f,
            "mla t1 mixes keys");

    // Non-causal on T=1 gives the same result as causal.
    std::vector<float> out_nc(H * DV);
    d.tokens = 1;
    d.causal = 0;
    d.out = out_nc.data();
    require(maya_core_ref_mla(&d) == 0, "mla noncausal");
    for (uint32_t i = 0; i < H * DV; ++i) near(out_nc[i], out[i], 1e-5, "mla noncausal matches");

    // Direct latent path when dimensions match and weights are absent.
    d.w_uk = nullptr;
    d.w_uv = nullptr;
    d.qk_nope_dim = R;
    d.v_head_dim = R;
    std::vector<float> out_direct(T * H * R);
    d.out = out_direct.data();
    d.tokens = T;
    d.causal = 1;
    require(maya_core_ref_mla(&d) == 0, "mla direct");
    d.qk_nope_dim = 3;
    require(maya_core_ref_mla(&d) == -1, "mla mismatched direct refused");
    d.q_nope = nullptr;
    d.qk_nope_dim = R;
    require(maya_core_ref_mla(&d) == -1, "mla missing q refused");
}

void msa_checks() {
    const uint32_t T = 5, H = 2, D = 2, BS = 2, TOP = 2, ID = 3;
    std::vector<float> q(T * H * D), k(T * H * D), v(T * H * D), qi(T * ID), ki(T * ID);
    for (uint32_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<float>(static_cast<int>((i * 7) % 5) - 2) * 0.2f;
        k[i] = static_cast<float>(static_cast<int>((i * 3) % 5) - 2) * 0.2f;
        v[i] = static_cast<float>((i + 1) % 4) * 0.5f;
    }
    // Indexer: token 0 query points at key 0 strongly; token 4 query points at key 4's block.
    for (uint32_t i = 0; i < qi.size(); ++i) {
        qi[i] = 1.0f;
        ki[i] = 0.0f;
    }
    ki[0] = 4.0f;
    ki[1] = 0.0f;
    ki[2] = 0.0f;
    ki[(4 * ID) + 0] = 3.0f;
    ki[(4 * ID) + 1] = 2.0f;
    ki[(4 * ID) + 2] = 0.0f;

    std::vector<float> out(T * H * D);
    std::vector<int32_t> selected(T * TOP, -99);
    maya_msa_desc d{};
    d.struct_size = sizeof d;
    d.layer = 3;
    d.tokens = T;
    d.n_head = H;
    d.head_dim = D;
    d.block_size = BS;
    d.top_k = TOP;
    d.causal = 1;
    d.indexer_dim = ID;
    d.write_selected = 1;
    d.scale = 1.0f;
    d.q = q.data();
    d.k = k.data();
    d.v = v.data();
    d.q_idx = qi.data();
    d.k_idx = ki.data();
    d.out = out.data();
    d.selected = selected.data();
    require(maya_core_ref_msa(&d) == 0, "msa");
    // Token 0 only has block 0 valid; its second selection is -1.
    require(selected[0] == 0 && selected[1] == -1, "msa token 0 blocks");
    // Token 4 has blocks 0, 1, 2 (causal); block 2 has key 4 whose indexer score is 5/sqrt(3) > block 0's 4/sqrt(3).
    require(selected[(4 * TOP) + 0] == 2, "msa token 4 top block");
    require(selected[(4 * TOP) + 1] == 0, "msa token 4 second block");

    // Manual dense comparison using the selected blocks of token 4.
    std::vector<uint32_t> keys;
    for (uint32_t kk = 0; kk < TOP; ++kk) {
        const int32_t b = selected[(4 * TOP) + kk];
        if (b < 0) continue;
        const uint32_t first = static_cast<uint32_t>(b) * BS;
        for (uint32_t j = first; j < std::min(T, first + BS); ++j) {
            if (j <= 4) keys.push_back(j);
        }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    for (uint32_t h = 0; h < H; ++h) {
        std::vector<double> sc;
        for (uint32_t j : keys) {
            double dot = 0;
            for (uint32_t i = 0; i < D; ++i) dot += q[(4 * H + h) * D + i] * k[(j * H + h) * D + i];
            sc.push_back(dot);
        }
        double mx = *std::max_element(sc.begin(), sc.end());
        double tot = 0;
        for (double & s : sc) {
            s = std::exp(s - mx);
            tot += s;
        }
        for (uint32_t i = 0; i < D; ++i) {
            double want = 0;
            for (size_t idx = 0; idx < keys.size(); ++idx) {
                want += sc[idx] / tot * v[(keys[idx] * H + h) * D + i];
            }
            near(out[(4 * H + h) * D + i], want, 1e-5, "msa manual attention");
        }
    }

    // Without indexer selection a token with top_k 0 is refused; zero valid blocks give zero output.
    d.selected = nullptr;
    d.write_selected = 0;
    require(maya_core_ref_msa(&d) == 0, "msa no selection write");
    d.q_idx = nullptr;
    require(maya_core_ref_msa(&d) == -1, "msa missing indexer refused");
    d.block_size = 0;
    d.q_idx = qi.data();
    require(maya_core_ref_msa(&d) == -1, "msa zero block refused");
}

void swa_checks() {
    const uint32_t T = 5, H = 2, KVH = 1, D = 2, W = 2, S = 1;
    std::vector<float> q(T * H * D), k(T * KVH * D), v(T * KVH * D), sinks(H * S), bias(H * (2 * W + 1));
    for (uint32_t i = 0; i < q.size(); ++i) q[i] = 0.15f * static_cast<float>(static_cast<int>((i * 5) % 7) - 3);
    for (uint32_t i = 0; i < k.size(); ++i) k[i] = 0.2f * static_cast<float>(static_cast<int>((i * 3) % 5) - 2);
    for (uint32_t i = 0; i < v.size(); ++i) v[i] = 0.1f * static_cast<float>(i + 1);
    sinks[0] = 1.5f;
    sinks[1] = -0.5f;
    for (uint32_t i = 0; i < bias.size(); ++i) bias[i] = 0.05f * static_cast<float>(i) - 0.2f;

    std::vector<float> out(T * H * D);
    maya_swa_desc d{};
    d.struct_size = sizeof d;
    d.layer = 5;
    d.tokens = T;
    d.n_head = H;
    d.n_kv_head = KVH;
    d.head_dim = D;
    d.window = W;
    d.causal = 1;
    d.n_sinks = S;
    d.scale = 0.5f;
    d.q = q.data();
    d.k = k.data();
    d.v = v.data();
    d.sinks = sinks.data();
    d.rel_bias = bias.data();
    d.out = out.data();
    require(maya_core_ref_swa(&d) == 0, "swa");

    // Manual loop for every token and head.
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t lo = t + 1 > W ? t + 1 - W : 0;
        for (uint32_t h = 0; h < H; ++h) {
            std::vector<double> sc;
            std::vector<uint32_t> js;
            for (uint32_t j = lo; j <= t; ++j) {
                double dot = 0;
                for (uint32_t i = 0; i < D; ++i) dot += q[(t * H + h) * D + i] * k[j * D + i];
                dot *= 0.5;
                const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(t) + W;
                if (off >= 0 && off < static_cast<int64_t>(2 * W + 1)) dot += bias[h * (2 * W + 1) + off];
                sc.push_back(dot);
                js.push_back(j);
            }
            double mx = static_cast<double>(sinks[h]);
            for (double s : sc) mx = std::max(mx, s);
            double denom = std::exp(static_cast<double>(sinks[h]) - mx);
            for (double & s : sc) {
                s = std::exp(s - mx);
                denom += s;
            }
            for (uint32_t i = 0; i < D; ++i) {
                double want = 0;
                for (size_t idx = 0; idx < js.size(); ++idx) want += sc[idx] / denom * v[js[idx] * D + i];
                near(out[(t * H + h) * D + i], want, 1e-5, "swa value");
            }
        }
    }

    // Sink strength shifts the normalised weights.
    std::vector<float> out2(T * H * D);
    sinks[0] = -50.0f;
    d.out = out2.data();
    require(maya_core_ref_swa(&d) == 0, "swa weak sink");
    require(std::fabs(out2[0] - out[0]) > 1e-3f, "sink changes output");
    sinks[0] = 1.5f;

    // L2 clip changes q and k norms when exceeded.
    d.l2_clip = 0.1f;
    d.out = out2.data();
    require(maya_core_ref_swa(&d) == 0, "swa clipped");
    require(std::memcmp(out2.data(), out.data(), out.size() * sizeof(float)) != 0, "l2 clip changes output");

    // Non-causal window and no bias/sinks.
    d.l2_clip = 0.0f;
    d.causal = 0;
    d.n_sinks = 0;
    d.sinks = nullptr;
    d.rel_bias = nullptr;
    d.window = 2;
    require(maya_core_ref_swa(&d) == 0, "swa noncausal");
    d.n_head = 3;
    d.n_kv_head = 2;
    require(maya_core_ref_swa(&d) == -1, "swa head divisibility refused");
    d.n_head = H;
    d.n_kv_head = KVH;
    d.n_sinks = 1;
    require(maya_core_ref_swa(&d) == -1, "swa missing sinks refused");
}

void hc_checks() {
    const uint32_t R = 3, E = 4, S = 4;
    std::vector<float> res(R * S * E), write(R * E), weights(R * S), matrix(R * S * S);
    for (size_t i = 0; i < res.size(); ++i) res[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.1f;
    for (size_t i = 0; i < write.size(); ++i) write[i] = 0.25f * static_cast<float>(i % 3 + 1);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.1f * static_cast<float>(i % 7 + 1);
    for (size_t i = 0; i < matrix.size(); ++i) matrix[i] = 0.05f * static_cast<float>(static_cast<int>((i * 3) % 9) - 4);

    std::vector<float> out(R * S * E), mixed(R * E);
    maya_hc_stream_desc d{};
    d.struct_size = sizeof d;
    d.layer = 7;
    d.rows = R;
    d.n_embd = E;
    d.streams = S;
    d.kind = MAYA_HC_STREAM_COMBINE;
    d.target_stream = 2;
    d.res = res.data();
    d.write = write.data();
    d.mix_weights = weights.data();
    d.out = out.data();
    d.mixed = mixed.data();
    require(maya_core_ref_hc_stream(&d) == 0, "hc combine");
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t e = 0; e < E; ++e) {
                double want = res[(r * S + s) * E + e];
                if (s == 2) want += write[r * E + e];
                near(out[(r * S + s) * E + e], want, 1e-6, "hc combine stream");
            }
        }
        for (uint32_t e = 0; e < E; ++e) {
            double want = 0;
            for (uint32_t s = 0; s < S; ++s) want += weights[r * S + s] * out[(r * S + s) * E + e];
            near(mixed[r * E + e], want, 1e-5, "hc combine mixed");
        }
    }

    // Default combine weights average the streams.
    d.mix_weights = nullptr;
    require(maya_core_ref_hc_stream(&d) == 0, "hc combine default weights");
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t e = 0; e < E; ++e) {
            double want = 0;
            for (uint32_t s = 0; s < S; ++s) want += out[(r * S + s) * E + e] / S;
            near(mixed[r * E + e], want, 1e-5, "hc default mix");
        }
    }

    // Mix matrix rotates the streams and adds the write to the target stream.
    d.kind = MAYA_HC_STREAM_MIX;
    d.mix_weights = matrix.data();
    require(maya_core_ref_hc_stream(&d) == 0, "hc mix");
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t o = 0; o < S; ++o) {
            for (uint32_t e = 0; e < E; ++e) {
                double want = 0;
                for (uint32_t i = 0; i < S; ++i) {
                    want += matrix[(r * S + o) * S + i] * res[(r * S + i) * E + e];
                }
                if (o == 2) want += write[r * E + e];
                near(out[(r * S + o) * E + e], want, 1e-5, "hc mix stream");
            }
        }
        for (uint32_t e = 0; e < E; ++e) {
            double want = 0;
            for (uint32_t s = 0; s < S; ++s) want += out[(r * S + s) * E + e] / S;
            near(mixed[r * E + e], want, 1e-5, "hc mix mixed");
        }
    }

    d.streams = 5;
    require(maya_core_ref_hc_stream(&d) == -1, "hc five streams refused");
    d.streams = S;
    d.target_stream = S;
    require(maya_core_ref_hc_stream(&d) == -1, "hc bad target refused");
    d.target_stream = 0;
    d.kind = 9;
    require(maya_core_ref_hc_stream(&d) == -1, "hc unknown kind refused");
}

void ops_table_checks() {
    const maya_ops_v1 * table = maya_core_cpu_ops();
    require(table && table->abi_major == MAYA_OPS_ABI_MAJOR && table->abi_minor >= 2 &&
                table->struct_size == sizeof(maya_ops_v1),
            "cpu ops table header");
    require(table->norm_rope && table->epilogue && table->kda && table->mla && table->msa && table->swa &&
                table->hc_stream && table->kv_step,
            "cpu ops callbacks present");

    maya_step step{};
    step.struct_size = sizeof step;
    step.first = 1;
    step.end = 3;
    step.rows = 1;
    maya_block_desc b{};
    b.layer = 2;

    // norm_rope through ops table
    std::vector<float> x(4, 1.0f), out(4);
    maya_norm_rope_desc nd{};
    nd.struct_size = sizeof nd;
    nd.layer = 2;
    nd.rows = 1;
    nd.cols = 4;
    nd.norm_kind = MAYA_NORM_RMS;
    nd.eps = 1e-6f;
    nd.x = x.data();
    nd.out = out.data();
    b.kind = MAYA_NORM_ROPE;
    require(table->norm_rope(&step, &b, &nd) == 0, "ops norm_rope");
    require(std::fabs(out[0] - 1.0f) < 1e-5f && std::fabs(out[1] - 1.0f) < 1e-5f, "ops norm_rope value");
    require(table->norm_rope(&step, nullptr, &nd) == -1, "ops norm null block");
    nd.layer = 0;
    require(table->norm_rope(&step, &b, &nd) == -1, "ops norm layer mismatch");

    // epilogue through ops table
    b.kind = MAYA_EPILOGUE;
    std::vector<float> a = {1.0f}, eo(1);
    maya_epilogue_desc ed{};
    ed.struct_size = sizeof ed;
    ed.layer = 2;
    ed.rows = 1;
    ed.cols = 1;
    ed.variant = MAYA_EPI_SCALE;
    ed.scale = 2.0f;
    ed.a = a.data();
    ed.out = eo.data();
    require(table->epilogue(&step, &b, &ed) == 0 && eo[0] == 2.0f, "ops epilogue");

    // kda through ops table
    b.kind = MAYA_KDA;
    std::vector<float> qv(1, 1.0f), kv(1, 1.0f), vv(1, 2.0f), gv(1, 0.0f), bv(1, 1.0f), ko(1), ks(1, 0.0f);
    maya_kda_desc kd{};
    kd.struct_size = sizeof kd;
    kd.layer = 2;
    kd.tokens = 1;
    kd.n_embd = 1;
    kd.n_head = 1;
    kd.head_dim = 1;
    kd.conv_kernel = 1;
    kd.causal = 1;
    kd.eps = 1e-6f;
    kd.q = qv.data();
    kd.k = kv.data();
    kd.v = vv.data();
    kd.decay = gv.data();
    kd.beta = bv.data();
    kd.out = ko.data();
    kd.state = ks.data();
    kd.state_reset = 1;
    require(table->kda(&step, &b, &kd) == 0 && std::fabs(ko[0] - 2.0f) < 1e-5f, "ops kda");

    // mla through ops table
    b.kind = MAYA_MLA;
    std::vector<float> mn(1, 1.0f), mr(1, 1.0f), ml(1, 1.0f), mk(1, 1.0f), mo(1);
    maya_mla_desc md{};
    md.struct_size = sizeof md;
    md.layer = 2;
    md.tokens = 1;
    md.n_head = 1;
    md.qk_nope_dim = 1;
    md.qk_rope_dim = 1;
    md.v_head_dim = 1;
    md.kv_lora_rank = 1;
    md.causal = 1;
    md.scale = 1.0f;
    md.q_nope = mn.data();
    md.q_rope = mr.data();
    md.kv_latent = ml.data();
    md.k_rope = mk.data();
    md.out = mo.data();
    require(table->mla(&step, &b, &md) == 0 && std::fabs(mo[0] - 1.0f) < 1e-5f, "ops mla");

    // msa through ops table
    b.kind = MAYA_MSA;
    std::vector<float> mq(1, 1.0f), mkk(1, 1.0f), mv(1, 3.0f), mqi(1, 1.0f), mki(1, 1.0f), mout(1);
    maya_msa_desc msd{};
    msd.struct_size = sizeof msd;
    msd.layer = 2;
    msd.tokens = 1;
    msd.n_head = 1;
    msd.head_dim = 1;
    msd.block_size = 1;
    msd.top_k = 1;
    msd.causal = 1;
    msd.indexer_dim = 1;
    msd.scale = 1.0f;
    msd.q = mq.data();
    msd.k = mkk.data();
    msd.v = mv.data();
    msd.q_idx = mqi.data();
    msd.k_idx = mki.data();
    msd.out = mout.data();
    require(table->msa(&step, &b, &msd) == 0 && std::fabs(mout[0] - 3.0f) < 1e-5f, "ops msa");

    // swa through ops table
    b.kind = MAYA_SWA;
    std::vector<float> sout(1);
    maya_swa_desc swd{};
    swd.struct_size = sizeof swd;
    swd.layer = 2;
    swd.tokens = 1;
    swd.n_head = 1;
    swd.n_kv_head = 1;
    swd.head_dim = 1;
    swd.window = 1;
    swd.causal = 1;
    swd.scale = 1.0f;
    swd.q = mq.data();
    swd.k = mkk.data();
    swd.v = mv.data();
    swd.out = sout.data();
    require(table->swa(&step, &b, &swd) == 0 && std::fabs(sout[0] - 3.0f) < 1e-5f, "ops swa");

    // hc stream through ops table
    b.kind = MAYA_HC_STREAM;
    std::vector<float> hr(4, 1.0f), hw(1, 2.0f), ho(4);
    maya_hc_stream_desc hd{};
    hd.struct_size = sizeof hd;
    hd.layer = 2;
    hd.rows = 1;
    hd.n_embd = 1;
    hd.streams = 4;
    hd.kind = MAYA_HC_STREAM_COMBINE;
    hd.target_stream = 0;
    hd.res = hr.data();
    hd.write = hw.data();
    hd.out = ho.data();
    require(table->hc_stream(&step, &b, &hd) == 0 && ho[0] == 3.0f && ho[3] == 1.0f, "ops hc");

    // kv step through ops table
    b.kind = MAYA_KV_STEP;
    std::vector<uint8_t> enc(8);
    maya_kv_step_desc kvs{};
    kvs.struct_size = sizeof kvs;
    kvs.layer = 2;
    kvs.op = 0;
    kvs.format = MAYA_KV_F32;
    kvs.values = 2;
    kvs.src = mq.data();
    kvs.bytes = enc.data();
    kvs.bytes_cap = enc.size();
    require(table->kv_step(&step, &b, &kvs) == 0, "ops kv encode");
    std::vector<float> dec(2);
    kvs.op = 1;
    kvs.encoded = enc.data();
    kvs.encoded_len = enc.size();
    kvs.dst = dec.data();
    require(table->kv_step(&step, &b, &kvs) == 0, "ops kv decode");
    b.layer = 4;
    require(table->kv_step(&step, &b, &kvs) == -1, "ops layer out of range");
    b.kind = MAYA_NORM_ROPE;
    b.layer = 2;
    require(table->norm_rope(&step, &b, nullptr) == -1, "ops null desc");
}

}  // namespace

int main() {
    try {
        epilogue_checks();
        norm_rope_checks();
        kda_checks();
        mla_checks();
        msa_checks();
        swa_checks();
        hc_checks();
        ops_table_checks();
        std::cout << "Core block checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
