// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/core_blocks.h"
#include "include/maya/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

bool size_ok(uint32_t value, size_t required) {
    return value == 0 || static_cast<size_t>(value) >= required;
}

double stable_sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double silu(double x) { return x * stable_sigmoid(x); }

double clamp_value(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

double gelu_tanh(double x) {
    const double c = 0.7978845608028654;  // sqrt(2 / pi)
    const double inner = c * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(inner));
}

bool finite_float(float v) { return std::isfinite(v); }

int apply_epilogue_kind(uint32_t variant, const float * a, const float * b, float * out, size_t n, float alpha,
                        float beta, float clamp_lo, float clamp_hi, float scale) {
    switch (variant) {
    case MAYA_EPI_NONE:
        std::memcpy(out, a, n * sizeof(float));
        return 0;
    case MAYA_EPI_SILU:
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(silu(a[i]));
        return 0;
    case MAYA_EPI_SILU_CLAMP:
        if (!(clamp_lo <= clamp_hi)) return -1;
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<float>(clamp_value(silu(a[i]), clamp_lo, clamp_hi));
        }
        return 0;
    case MAYA_EPI_SWIGLU:
        if (!b) return -1;
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(silu(a[i]) * static_cast<double>(b[i]));
        return 0;
    case MAYA_EPI_SWIGLU_CLAMP:
        if (!b || !(clamp_lo <= clamp_hi)) return -1;
        for (size_t i = 0; i < n; ++i) {
            const double g = clamp_value(silu(a[i]), clamp_lo, clamp_hi);
            out[i] = static_cast<float>(g * static_cast<double>(b[i]));
        }
        return 0;
    case MAYA_EPI_SWIGLU_OAI:
        if (!b || !finite_float(alpha) || !finite_float(beta) || clamp_hi < 0.0f) return -1;
        for (size_t i = 0; i < n; ++i) {
            const double gate = clamp_value(a[i], -static_cast<double>(clamp_hi), clamp_hi);
            const double value = gate * stable_sigmoid(static_cast<double>(alpha) * gate) *
                                 (static_cast<double>(b[i]) + beta);
            out[i] = static_cast<float>(value);
        }
        return 0;
    case MAYA_EPI_GELU:
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(gelu_tanh(a[i]));
        return 0;
    case MAYA_EPI_SCALE:
        if (!finite_float(scale)) return -1;
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(static_cast<double>(a[i]) * scale);
        return 0;
    default:
        return -1;
    }
}

int apply_norm_row(maya_norm_kind kind, const float * x, float * y, uint32_t cols, const float * weight,
                   const float * bias, float eps) {
    double sum = 0.0;
    if (kind == MAYA_NORM_LAYER) {
        for (uint32_t i = 0; i < cols; ++i) sum += x[i];
        const double mean = sum / cols;
        double var = 0.0;
        for (uint32_t i = 0; i < cols; ++i) {
            const double d = static_cast<double>(x[i]) - mean;
            var += d * d;
        }
        var /= cols;
        const double inv = 1.0 / std::sqrt(var + eps);
        for (uint32_t i = 0; i < cols; ++i) {
            double v = (static_cast<double>(x[i]) - mean) * inv;
            if (weight) v *= weight[i];
            if (bias) v += bias[i];
            y[i] = static_cast<float>(v);
        }
        return 0;
    }
    double squares = 0.0;
    for (uint32_t i = 0; i < cols; ++i) squares += static_cast<double>(x[i]) * x[i];
    const double inv = 1.0 / std::sqrt(squares / cols + eps);
    const bool gemma = kind == MAYA_NORM_GEMMA_RMS;
    for (uint32_t i = 0; i < cols; ++i) {
        double v = static_cast<double>(x[i]) * inv;
        if (weight) v *= gemma ? (1.0 + static_cast<double>(weight[i])) : static_cast<double>(weight[i]);
        if (bias) v += bias[i];
        y[i] = static_cast<float>(v);
    }
    return 0;
}

int rotate_pair(float * a, float * b, double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double va = *a;
    const double vb = *b;
    *a = static_cast<float>(va * c - vb * s);
    *b = static_cast<float>(va * s + vb * c);
    return 0;
}

int apply_rope_row(uint32_t rope_kind, float * row, uint32_t cols, uint32_t partial_dim, const uint32_t sections[4],
                   float theta, float freq_scale, float yarn_ext, float yarn_beta_fast, float yarn_beta_slow,
                   const int32_t * position4, double yarn_attn) {
    (void) yarn_attn;
    if (rope_kind == MAYA_ROPE_NONE) return 0;
    if (!(theta > 0.0f) || !finite_float(theta) || !(freq_scale > 0.0f) || !finite_float(freq_scale)) return -1;
    auto freq_for = [&](uint32_t i, uint32_t dim) -> double {
        const double base = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / dim);
        if (rope_kind != MAYA_ROPE_YARN) return base * freq_scale;
        const double scaled = base / freq_scale;
        const double period = 2.0 * 3.14159265358979323846 / base;
        double ramp = 0.0;
        if (yarn_beta_slow != yarn_beta_fast) {
            ramp = clamp_value((period - yarn_beta_fast) / (yarn_beta_slow - yarn_beta_fast), 0.0, 1.0);
        }
        const double ext = clamp_value(yarn_ext, 0.0, 1.0);
        return scaled * (1.0 - ramp * ext) + base * (ramp * ext);
    };
    if (rope_kind == MAYA_ROPE_MROPE) {
        uint32_t offset = 0;
        for (uint32_t section = 0; section < 4; ++section) {
            const uint32_t dim = sections[section];
            if (dim == 0) continue;
            if ((dim & 1u) != 0 || offset + dim > cols) return -1;
            const uint32_t half = dim / 2;
            for (uint32_t i = 0; i < half; ++i) {
                const double theta_i = static_cast<double>(position4[section]) * freq_for(i, dim);
                rotate_pair(&row[offset + i], &row[offset + half + i], theta_i);
            }
            offset += dim;
        }
        return 0;
    }
    const uint32_t rotated = rope_kind == MAYA_ROPE_FULL ? cols : partial_dim;
    if (rotated == 0 || (rotated & 1u) != 0 || rotated > cols) return -1;
    const uint32_t half = rotated / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const double theta_i = static_cast<double>(position4[0]) * freq_for(i, rotated);
        rotate_pair(&row[i], &row[half + i], theta_i);
    }
    return 0;
}

void clip_l2(float * v, uint32_t dim, double clip) {
    if (!(clip > 0.0)) return;
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) sum += static_cast<double>(v[i]) * v[i];
    const double norm = std::sqrt(sum);
    if (norm > clip && norm > 0.0) {
        const double s = clip / norm;
        for (uint32_t i = 0; i < dim; ++i) v[i] = static_cast<float>(static_cast<double>(v[i]) * s);
    }
}

void softmax_inplace(std::vector<double> & scores) {
    double mx = -std::numeric_limits<double>::infinity();
    for (double s : scores) mx = std::max(mx, s);
    double total = 0.0;
    for (double & s : scores) {
        s = std::exp(s - mx);
        total += s;
    }
    if (total > 0.0) {
        for (double & s : scores) s /= total;
    }
}

int block_matches(const maya_step * s, const maya_block_desc * b, uint32_t expected_kind) {
    if (!s || !b) return -1;
    if (s->struct_size < sizeof(*s)) return -1;
    if (b->layer < s->first || b->layer >= s->end) return -1;
    if (b->kind != expected_kind) return -1;
    return 0;
}

}  // namespace

int maya_core_ref_norm_rope(const maya_norm_rope_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->norm_kind < MAYA_NORM_RMS || d->norm_kind > MAYA_NORM_LAYER) return -1;
    if (d->rope_kind > MAYA_ROPE_MROPE || d->epilogue > MAYA_EPI_SCALE) return -1;
    if (d->rows == 0 || d->cols == 0 || !d->x || !d->out) return -1;
    if (!(d->eps > 0.0f) || !finite_float(d->eps)) return -1;
    if (d->hc_streams != 0 && d->hc_streams != 1 && d->hc_streams != 4) return -1;
    if (d->rope_kind != MAYA_ROPE_NONE && !d->positions) return -1;
    if (d->rope_kind == MAYA_ROPE_PARTIAL || d->rope_kind == MAYA_ROPE_YARN) {
        if (d->partial_rotary_dim == 0 || d->partial_rotary_dim > d->cols) return -1;
    }
    if (d->rope_kind == MAYA_ROPE_MROPE) {
        const uint64_t total_sec = static_cast<uint64_t>(d->sections[0]) + d->sections[1] + d->sections[2] + d->sections[3];
        if (total_sec == 0 || total_sec > d->cols) return -1;
    }
    const uint32_t streams = d->hc_streams == 4 ? 4u : 1u;
    std::vector<float> tmp(d->cols);
    for (uint32_t r = 0; r < d->rows; ++r) {
        const int32_t * pos = d->positions ? d->positions + static_cast<size_t>(r) * 4 : nullptr;
        for (uint32_t s = 0; s < streams; ++s) {
            const size_t offset = (static_cast<size_t>(r) * streams + s) * d->cols;
            const float * x = d->x + offset;
            float * out = d->out + offset;
            if (apply_norm_row(static_cast<maya_norm_kind>(d->norm_kind), x, tmp.data(), d->cols, d->weight, d->bias,
                               d->eps) != 0) return -1;
            if (d->rope_kind != MAYA_ROPE_NONE) {
                if (apply_rope_row(d->rope_kind, tmp.data(), d->cols, d->partial_rotary_dim, d->sections, d->rope_theta,
                                   d->rope_freq_scale, d->yarn_ext_factor, d->yarn_beta_fast, d->yarn_beta_slow, pos,
                                   d->yarn_attn_factor) != 0) return -1;
            }
            if (d->epilogue != MAYA_EPI_NONE) {
                if (apply_epilogue_kind(d->epilogue, tmp.data(), nullptr, out, d->cols, 0.0f, 0.0f, d->clamp_lo,
                                        d->clamp_hi, d->scale) != 0) return -1;
            } else {
                std::memcpy(out, tmp.data(), d->cols * sizeof(float));
            }
        }
    }
    return 0;
}

int maya_core_ref_epilogue(const maya_epilogue_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->variant > MAYA_EPI_SCALE || d->rows == 0 || d->cols == 0 || !d->a || !d->out) return -1;
    const size_t n = static_cast<size_t>(d->rows) * d->cols;
    return apply_epilogue_kind(d->variant, d->a, d->b, d->out, n, d->alpha, d->beta, d->clamp_lo, d->clamp_hi,
                               d->scale);
}

int maya_core_ref_kda(const maya_kda_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->tokens == 0 || d->n_embd == 0 || d->n_head == 0 || d->head_dim == 0) return -1;
    if (static_cast<uint64_t>(d->n_embd) != static_cast<uint64_t>(d->n_head) * d->head_dim) return -1;
    if (!d->q || !d->k || !d->v || !d->decay || !d->beta || !d->out || !d->state) return -1;
    if (d->conv_kernel == 0) return -1;
    if (d->conv_kernel > 1 && !d->conv_weight) return -1;
    if (!(d->eps > 0.0f) || !finite_float(d->eps) || d->l2_clip < 0.0f || !finite_float(d->l2_clip)) return -1;
    const uint32_t E = d->n_embd, H = d->n_head, D = d->head_dim, T = d->tokens, K = d->conv_kernel;
    const size_t state_matrix = static_cast<size_t>(H) * D * D;
    const size_t hist_stride = static_cast<size_t>(3) * E;
    const size_t history = static_cast<size_t>(K - 1) * hist_stride;
    if (d->state_reset) std::memset(d->state, 0, (state_matrix + history) * sizeof(float));
    std::vector<float> qc(E), kc(E), vc(E);
    std::vector<double> kv(D), delta(D);
    auto conv_token = [&](const float * qin, const float * kin, const float * vin, float * qout, float * kout,
                          float * vout) {
        if (K == 1) {
            std::memcpy(qout, qin, E * sizeof(float));
            std::memcpy(kout, kin, E * sizeof(float));
            std::memcpy(vout, vin, E * sizeof(float));
            return;
        }
        for (uint32_t c = 0; c < E; ++c) {
            double aq = static_cast<double>(d->conv_weight[c]) * qin[c];
            double ak = static_cast<double>(d->conv_weight[E + c]) * kin[c];
            double av = static_cast<double>(d->conv_weight[2 * E + c]) * vin[c];
            for (uint32_t tap = 1; tap < K; ++tap) {
                const float * hp = d->state + state_matrix + static_cast<size_t>(tap - 1) * hist_stride;
                const float * hw = d->conv_weight + static_cast<size_t>(tap) * hist_stride;
                aq += static_cast<double>(hw[c]) * hp[c];
                ak += static_cast<double>(hw[E + c]) * hp[E + c];
                av += static_cast<double>(hw[2 * E + c]) * hp[2 * E + c];
            }
            qout[c] = static_cast<float>(aq);
            kout[c] = static_cast<float>(ak);
            vout[c] = static_cast<float>(av);
        }
    };
    std::vector<float> combined_input(hist_stride);
    for (uint32_t t = 0; t < T; ++t) {
        const float * qrow = d->q + static_cast<size_t>(t) * E;
        const float * krow = d->k + static_cast<size_t>(t) * E;
        const float * vrow = d->v + static_cast<size_t>(t) * E;
        if (K > 1) {
            conv_token(qrow, krow, vrow, qc.data(), kc.data(), vc.data());
            std::memcpy(combined_input.data(), qrow, E * sizeof(float));
            std::memcpy(combined_input.data() + E, krow, E * sizeof(float));
            std::memcpy(combined_input.data() + 2 * E, vrow, E * sizeof(float));
        } else {
            conv_token(qrow, krow, vrow, qc.data(), kc.data(), vc.data());
        }
        for (uint32_t h = 0; h < H; ++h) {
            float * qh = qc.data() + static_cast<size_t>(h) * D;
            float * kh = kc.data() + static_cast<size_t>(h) * D;
            float * vh = vc.data() + static_cast<size_t>(h) * D;
            clip_l2(qh, D, d->l2_clip);
            clip_l2(kh, D, d->l2_clip);
            const float g = d->decay[static_cast<size_t>(t) * H + h];
            const float b = d->beta[static_cast<size_t>(t) * H + h];
            if (!std::isfinite(g) || !std::isfinite(b)) return -1;
            const double decay = std::exp(static_cast<double>(g));
            const double bet = clamp_value(b, 0.0, 1.0);
            float * S = d->state + static_cast<size_t>(h) * D * D;
            for (uint32_t j = 0; j < D; ++j) {
                double acc = 0.0;
                for (uint32_t i = 0; i < D; ++i) acc += static_cast<double>(kh[i]) * S[i * D + j];
                kv[j] = acc;
                delta[j] = bet * (static_cast<double>(vh[j]) - decay * kv[j]);
            }
            for (uint32_t i = 0; i < D; ++i) {
                for (uint32_t j = 0; j < D; ++j) {
                    const double updated = decay * static_cast<double>(S[i * D + j]) +
                                           static_cast<double>(kh[i]) * delta[j];
                    S[i * D + j] = static_cast<float>(updated);
                }
            }
            float * out = d->out + static_cast<size_t>(t) * E + static_cast<size_t>(h) * D;
            for (uint32_t j = 0; j < D; ++j) {
                double acc = 0.0;
                for (uint32_t i = 0; i < D; ++i) acc += static_cast<double>(qh[i]) * S[i * D + j];
                out[j] = static_cast<float>(acc);
            }
        }
        if (K > 1) {
            for (uint32_t tap = K - 2; tap >= 1; --tap) {
                std::memcpy(d->state + state_matrix + static_cast<size_t>(tap) * hist_stride,
                            d->state + state_matrix + static_cast<size_t>(tap - 1) * hist_stride,
                            hist_stride * sizeof(float));
            }
            if (K > 1) std::memcpy(d->state + state_matrix, combined_input.data(), hist_stride * sizeof(float));
        }
        (void) hist_stride;
    }
    return 0;
}

int maya_core_ref_mla(const maya_mla_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->tokens == 0 || d->n_head == 0 || d->qk_nope_dim == 0 || d->qk_rope_dim == 0 || d->v_head_dim == 0 ||
        d->kv_lora_rank == 0)
        return -1;
    if (!d->q_nope || !d->q_rope || !d->kv_latent || !d->k_rope || !d->out) return -1;
    if (!d->w_uk && d->qk_nope_dim != d->kv_lora_rank) return -1;
    if (!d->w_uv && d->v_head_dim != d->kv_lora_rank) return -1;
    if (!finite_float(d->l2_clip_value) || d->l2_clip_value < 0.0f) return -1;
    const uint32_t T = d->tokens, H = d->n_head, DN = d->qk_nope_dim, DR = d->qk_rope_dim, DV = d->v_head_dim,
                   R = d->kv_lora_rank;
    const double scale = d->scale > 0.0f ? d->scale : 1.0 / std::sqrt(static_cast<double>(DN + DR));
    if (!std::isfinite(scale)) return -1;
    std::vector<float> q(static_cast<size_t>(H) * (DN + DR));
    std::vector<std::vector<float>> k_nope(static_cast<size_t>(T) * H, std::vector<float>(DN));
    std::vector<std::vector<float>> values(static_cast<size_t>(T) * H, std::vector<float>(DV));
    for (uint32_t t = 0; t < T; ++t) {
        const float * lat = d->kv_latent + static_cast<size_t>(t) * R;
        for (uint32_t h = 0; h < H; ++h) {
            float * kn = k_nope[static_cast<size_t>(t) * H + h].data();
            if (d->w_uk) {
                const float * w = d->w_uk + static_cast<size_t>(h) * DN * R;
                for (uint32_t i = 0; i < DN; ++i) {
                    double acc = 0.0;
                    for (uint32_t r = 0; r < R; ++r) acc += static_cast<double>(w[i * R + r]) * lat[r];
                    kn[i] = static_cast<float>(acc);
                }
            } else {
                std::memcpy(kn, lat, DN * sizeof(float));
            }
            float * vv = values[static_cast<size_t>(t) * H + h].data();
            if (d->w_uv) {
                const float * w = d->w_uv + static_cast<size_t>(h) * DV * R;
                for (uint32_t i = 0; i < DV; ++i) {
                    double acc = 0.0;
                    for (uint32_t r = 0; r < R; ++r) acc += static_cast<double>(w[i * R + r]) * lat[r];
                    vv[i] = static_cast<float>(acc);
                }
            } else {
                std::memcpy(vv, lat, DV * sizeof(float));
            }
        }
    }
    std::vector<double> scores;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            float * qh = q.data();
            std::memcpy(qh, d->q_nope + (static_cast<size_t>(t) * H + h) * DN, DN * sizeof(float));
            std::memcpy(qh + DN, d->q_rope + (static_cast<size_t>(t) * H + h) * DR, DR * sizeof(float));
            if (d->l2_clip) clip_l2(qh, DN + DR, d->l2_clip_value);
            scores.clear();
            const uint32_t limit = d->causal ? t + 1 : T;
            for (uint32_t j = 0; j < limit; ++j) {
                const float * kn = k_nope[static_cast<size_t>(j) * H + h].data();
                const float * kr = d->k_rope + static_cast<size_t>(j) * DR;
                double acc = 0.0;
                for (uint32_t i = 0; i < DN; ++i) acc += static_cast<double>(qh[i]) * kn[i];
                for (uint32_t i = 0; i < DR; ++i) acc += static_cast<double>(qh[DN + i]) * kr[i];
                scores.push_back(acc * scale);
            }
            softmax_inplace(scores);
            float * out = d->out + (static_cast<size_t>(t) * H + h) * DV;
            std::fill(out, out + DV, 0.0f);
            for (uint32_t j = 0; j < limit; ++j) {
                const float * vv = values[static_cast<size_t>(j) * H + h].data();
                const double p = scores[j];
                for (uint32_t i = 0; i < DV; ++i) out[i] = static_cast<float>(out[i] + p * vv[i]);
            }
        }
    }
    return 0;
}

int maya_core_ref_msa(const maya_msa_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->tokens == 0 || d->n_head == 0 || d->head_dim == 0 || d->block_size == 0 || d->top_k == 0 ||
        d->indexer_dim == 0)
        return -1;
    if (!d->q || !d->k || !d->v || !d->q_idx || !d->k_idx || !d->out) return -1;
    if (d->write_selected && !d->selected) return -1;
    const double scale = d->scale > 0.0f ? d->scale : 1.0 / std::sqrt(static_cast<double>(d->head_dim));
    if (!std::isfinite(scale)) return -1;
    const uint32_t T = d->tokens, H = d->n_head, D = d->head_dim, BS = d->block_size, K = d->top_k;
    const uint32_t n_blocks = (T + BS - 1) / BS;
    const double idx_scale = 1.0 / std::sqrt(static_cast<double>(d->indexer_dim));
    std::vector<double> block_scores;
    std::vector<uint32_t> block_ids;
    std::vector<double> scores;
    std::vector<uint32_t> keys;
    for (uint32_t t = 0; t < T; ++t) {
        block_scores.clear();
        block_ids.clear();
        const float * qi = d->q_idx + static_cast<size_t>(t) * d->indexer_dim;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t first = b * BS;
            const uint32_t last = std::min(T, first + BS);
            const uint32_t valid_end = d->causal ? std::min(last, t + 1) : last;
            if (valid_end <= first) continue;
            double best = -std::numeric_limits<double>::infinity();
            for (uint32_t j = first; j < valid_end; ++j) {
                const float * kj = d->k_idx + static_cast<size_t>(j) * d->indexer_dim;
                double dot = 0.0;
                for (uint32_t i = 0; i < d->indexer_dim; ++i) dot += static_cast<double>(qi[i]) * kj[i];
                best = std::max(best, dot * idx_scale);
            }
            block_scores.push_back(best);
            block_ids.push_back(b);
        }
        std::vector<size_t> order(block_ids.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (block_scores[a] != block_scores[b]) return block_scores[a] > block_scores[b];
            return block_ids[a] < block_ids[b];
        });
        keys.clear();
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t chosen = UINT32_MAX;
            if (k < order.size()) chosen = block_ids[order[k]];
            if (d->write_selected) d->selected[static_cast<size_t>(t) * K + k] = static_cast<int32_t>(chosen);
            if (chosen == UINT32_MAX) continue;
            const uint32_t first = chosen * BS;
            const uint32_t last = std::min(T, first + BS);
            const uint32_t valid_end = d->causal ? std::min(last, t + 1) : last;
            for (uint32_t j = first; j < valid_end; ++j) keys.push_back(j);
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (uint32_t h = 0; h < H; ++h) {
            float * out = d->out + (static_cast<size_t>(t) * H + h) * D;
            if (keys.empty()) {
                std::fill(out, out + D, 0.0f);
                continue;
            }
            const float * q = d->q + (static_cast<size_t>(t) * H + h) * D;
            scores.clear();
            for (uint32_t j : keys) {
                const float * k = d->k + (static_cast<size_t>(j) * H + h) * D;
                double dot = 0.0;
                for (uint32_t i = 0; i < D; ++i) dot += static_cast<double>(q[i]) * k[i];
                scores.push_back(dot * scale);
            }
            softmax_inplace(scores);
            std::fill(out, out + D, 0.0f);
            for (size_t idx = 0; idx < keys.size(); ++idx) {
                const float * v = d->v + (static_cast<size_t>(keys[idx]) * H + h) * D;
                const double p = scores[idx];
                for (uint32_t i = 0; i < D; ++i) out[i] = static_cast<float>(out[i] + p * v[i]);
            }
        }
    }
    return 0;
}

int maya_core_ref_swa(const maya_swa_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->tokens == 0 || d->n_head == 0 || d->n_kv_head == 0 || d->head_dim == 0 || d->window == 0) return -1;
    if (d->n_head % d->n_kv_head != 0) return -1;
    if (!d->q || !d->k || !d->v || !d->out) return -1;
    if (d->n_sinks > 0 && !d->sinks) return -1;
    if (!(d->l2_clip >= 0.0f) || !finite_float(d->l2_clip)) return -1;
    const double scale = d->scale > 0.0f ? d->scale : 1.0 / std::sqrt(static_cast<double>(d->head_dim));
    if (!std::isfinite(scale)) return -1;
    const uint32_t T = d->tokens, H = d->n_head, KVH = d->n_kv_head, D = d->head_dim, W = d->window;
    const uint32_t group = H / KVH;
    std::vector<float> q(H * D);
    std::vector<float> kbuf(KVH * D);
    std::vector<double> probs;
    std::vector<uint32_t> js;
    const size_t bias_row = static_cast<size_t>(2) * W + 1;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t lo = d->causal ? (t + 1 > W ? t + 1 - W : 0)
                                      : (t + 1 > W ? t + 1 - W : 0);
        const uint32_t hi = d->causal ? t : std::min<uint32_t>(T - 1, t + W - 1);
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t kvh = h / group;
            const float * qraw = d->q + (static_cast<size_t>(t) * H + h) * D;
            std::memcpy(q.data(), qraw, D * sizeof(float));
            clip_l2(q.data(), D, d->l2_clip);
            js.clear();
            for (uint32_t j = lo; j <= hi; ++j) js.push_back(j);
            probs.clear();
            for (uint32_t j : js) {
                const float * kraw = d->k + (static_cast<size_t>(j) * KVH + kvh) * D;
                std::memcpy(kbuf.data(), kraw, D * sizeof(float));
                clip_l2(kbuf.data(), D, d->l2_clip);
                double dot = 0.0;
                for (uint32_t i = 0; i < D; ++i) dot += static_cast<double>(q[i]) * kbuf[i];
                dot *= scale;
                if (d->rel_bias) {
                    const int64_t off = static_cast<int64_t>(j) - static_cast<int64_t>(t) + W;
                    if (off >= 0 && off < static_cast<int64_t>(bias_row)) {
                        dot += d->rel_bias[static_cast<size_t>(h) * bias_row + off];
                    }
                }
                probs.push_back(dot);
            }
            double sink_total = 0.0;
            double max_score = std::numeric_limits<double>::lowest();
            for (double s : probs) max_score = std::max(max_score, s);
            if (d->n_sinks > 0) {
                for (uint32_t s = 0; s < d->n_sinks; ++s) {
                    max_score = std::max(max_score, static_cast<double>(d->sinks[h * d->n_sinks + s]));
                }
            }
            double denom = 0.0;
            if (!(probs.empty() && d->n_sinks == 0)) {
                for (double & s : probs) {
                    s = std::exp(s - max_score);
                    denom += s;
                }
                for (uint32_t s = 0; s < d->n_sinks; ++s) {
                    sink_total = std::exp(static_cast<double>(d->sinks[h * d->n_sinks + s]) - max_score);
                    denom += sink_total;
                }
            }
            float * out = d->out + (static_cast<size_t>(t) * H + h) * D;
            std::fill(out, out + D, 0.0f);
            if (denom > 0.0) {
                for (size_t idx = 0; idx < js.size(); ++idx) {
                    const double p = probs[idx] / denom;
                    const float * v = d->v + (static_cast<size_t>(js[idx]) * KVH + kvh) * D;
                    for (uint32_t i = 0; i < D; ++i) out[i] = static_cast<float>(out[i] + p * v[i]);
                }
            }
        }
    }
    return 0;
}

int maya_core_ref_hc_stream(const maya_hc_stream_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->rows == 0 || d->n_embd == 0 || d->streams == 0 || d->streams > 4) return -1;
    if (d->kind != MAYA_HC_STREAM_COMBINE && d->kind != MAYA_HC_STREAM_MIX) return -1;
    if (!d->res || !d->out) return -1;
    if (d->target_stream >= d->streams) return -1;
    const uint32_t R = d->rows, E = d->n_embd, S = d->streams;
    if (d->kind == MAYA_HC_STREAM_COMBINE) {
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t s = 0; s < S; ++s) {
                const size_t off = (static_cast<size_t>(r) * S + s) * E;
                std::memcpy(d->out + off, d->res + off, E * sizeof(float));
            }
            if (d->write) {
                const size_t target = (static_cast<size_t>(r) * S + d->target_stream) * E;
                const float * w = d->write + static_cast<size_t>(r) * E;
                for (uint32_t e = 0; e < E; ++e) d->out[target + e] += w[e];
            }
            if (d->mixed) {
                float * mixed = d->mixed + static_cast<size_t>(r) * E;
                for (uint32_t e = 0; e < E; ++e) mixed[e] = 0.0f;
                for (uint32_t s = 0; s < S; ++s) {
                    double ws = d->mix_weights ? d->mix_weights[static_cast<size_t>(r) * S + s]
                                               : 1.0 / static_cast<double>(S);
                    const float * src = d->out + (static_cast<size_t>(r) * S + s) * E;
                    for (uint32_t e = 0; e < E; ++e) {
                        mixed[e] = static_cast<float>(mixed[e] + ws * static_cast<double>(src[e]));
                    }
                }
            }
        }
        return 0;
    }
    std::vector<float> mix_row(static_cast<size_t>(S) * E);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t o = 0; o < S; ++o) {
            float * dst = mix_row.data() + static_cast<size_t>(o) * E;
            std::fill(dst, dst + E, 0.0f);
            for (uint32_t i = 0; i < S; ++i) {
                const double w = d->mix_weights
                                     ? d->mix_weights[(static_cast<size_t>(r) * S + o) * S + i]
                                     : (o == i ? 1.0 : 0.0);
                const float * src = d->res + (static_cast<size_t>(r) * S + i) * E;
                for (uint32_t e = 0; e < E; ++e) {
                    dst[e] = static_cast<float>(dst[e] + w * static_cast<double>(src[e]));
                }
            }
        }
        std::memcpy(d->out + static_cast<size_t>(r) * S * E, mix_row.data(), static_cast<size_t>(S) * E * sizeof(float));
        if (d->write) {
            const size_t target = (static_cast<size_t>(r) * S + d->target_stream) * E;
            const float * w = d->write + static_cast<size_t>(r) * E;
            for (uint32_t e = 0; e < E; ++e) d->out[target + e] += w[e];
        }
        if (d->mixed) {
            float * mixed = d->mixed + static_cast<size_t>(r) * E;
            for (uint32_t e = 0; e < E; ++e) mixed[e] = 0.0f;
            for (uint32_t s = 0; s < S; ++s) {
                const float * src = d->out + (static_cast<size_t>(r) * S + s) * E;
                for (uint32_t e = 0; e < E; ++e) {
                    mixed[e] = static_cast<float>(mixed[e] + static_cast<double>(src[e]) / S);
                }
            }
        }
    }
    return 0;
}

int maya_core_ref_kv_step(const maya_kv_step_desc * d) {
    if (!d || !size_ok(d->struct_size, sizeof(*d))) return -1;
    if (d->values == 0) return -1;
    const maya_kv_format fmt = static_cast<maya_kv_format>(d->format);
    if (d->op == 0) {
        if (!d->src || !d->bytes) return -1;
        const size_t need = maya_kv_row_bytes(fmt, d->values);
        if (need == 0 || d->bytes_cap < need) return -1;
        return maya_kv_encode_ref(fmt, d->values, d->src, d->bytes, d->seed);
    }
    if (d->op == 1) {
        if (!d->dst || !d->encoded) return -1;
        const size_t need = maya_kv_row_bytes(fmt, d->values);
        if (need == 0 || d->encoded_len < need) return -1;
        return maya_kv_decode_ref(fmt, d->values, d->encoded, d->dst, d->seed);
    }
    if (d->op == 2) {
        if (!d->src || !d->dst) return -1;
        return maya_kv_hadamard_ref(d->values, d->src, d->seed, d->inverse ? 1 : 0, d->dst);
    }
    return -1;
}

namespace {

int op_norm_rope(maya_step * s, const maya_block_desc * b, const maya_norm_rope_desc * d) {
    if (block_matches(s, b, MAYA_NORM_ROPE) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_norm_rope(d);
}
int op_epilogue(maya_step * s, const maya_block_desc * b, const maya_epilogue_desc * d) {
    if (block_matches(s, b, MAYA_EPILOGUE) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_epilogue(d);
}
int op_kda(maya_step * s, const maya_block_desc * b, const maya_kda_desc * d) {
    if (block_matches(s, b, MAYA_KDA) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_kda(d);
}
int op_mla(maya_step * s, const maya_block_desc * b, const maya_mla_desc * d) {
    if (block_matches(s, b, MAYA_MLA) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_mla(d);
}
int op_msa(maya_step * s, const maya_block_desc * b, const maya_msa_desc * d) {
    if (block_matches(s, b, MAYA_MSA) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_msa(d);
}
int op_swa(maya_step * s, const maya_block_desc * b, const maya_swa_desc * d) {
    if (block_matches(s, b, MAYA_SWA) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_swa(d);
}
int op_hc_stream(maya_step * s, const maya_block_desc * b, const maya_hc_stream_desc * d) {
    if (block_matches(s, b, MAYA_HC_STREAM) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_hc_stream(d);
}
int op_kv_step(maya_step * s, const maya_block_desc * b, const maya_kv_step_desc * d) {
    if (block_matches(s, b, MAYA_KV_STEP) || !d || d->layer != b->layer) return -1;
    return maya_core_ref_kv_step(d);
}

}  // namespace

const maya_ops_v1 * maya_core_cpu_ops(void) {
    static const maya_ops_v1 table{[]() {
        maya_ops_v1 t{};
        t.abi_major = MAYA_OPS_ABI_MAJOR;
        t.abi_minor = MAYA_OPS_ABI_MINOR;
        t.struct_size = sizeof t;
        t.norm_rope = op_norm_rope;
        t.epilogue = op_epilogue;
        t.kda = op_kda;
        t.mla = op_mla;
        t.msa = op_msa;
        t.swa = op_swa;
        t.hc_stream = op_hc_stream;
        t.kv_step = op_kv_step;
        return t;
    }()};
    return &table;
}
