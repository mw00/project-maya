// Project Maya - nemochonk
//
// The FP32 CPU reference of NemoChonk (docs/nemochonk/SPEC.md) behind maya-qwen4moe's backend interface
// (q4_backend.h): the correctness baseline the GPU backend is held to. Every weight row is decoded to FP32 once per
// call and multiplied with every input of the call; sums are FP32. Not fast: a check, and a fallback.
//
// A sequence holds, per attention layer, the K and V rows and the indexer key of every input (the part a cut can
// shorten), and per recurrent layer the convolution window and the delta state (the part it cannot): a restore point
// is a copy of the latter.

#include "nc_backend.h"
#include "nc_model.h"

#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>

namespace nc {
namespace {

using q4::error;
using vecf = std::vector<float>;

std::string strf(const char * f, ...) {
    char    buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// ReLU^2 with the specification's soft clamp: relu(c * tanh(u / c))^2
float act(float u, float c) {
    const float t = c > 0.0f ? c * std::tanh(u / c) : u;
    const float r = t > 0.0f ? t : 0.0f;
    return r * r;
}

void rms_norm(const float * x, float * y, int64_t n, float eps, const float * w = nullptr) {
    double s = 0;
    for (int64_t i = 0; i < n; ++i) {
        s += (double) x[i] * x[i];
    }
    const float k = 1.0f / std::sqrt((float) (s / n) + eps);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i] * k * (w ? w[i] : 1.0f);
    }
}

void layer_norm(const float * x, float * y, int64_t n, float eps, const float * w, const float * b) {
    double m = 0;
    for (int64_t i = 0; i < n; ++i) {
        m += x[i];
    }
    m /= n;
    double v = 0;
    for (int64_t i = 0; i < n; ++i) {
        v += (x[i] - m) * (x[i] - m);
    }
    const float k = 1.0f / std::sqrt((float) (v / n) + eps);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = (float) (x[i] - m) * k * w[i] + b[i];
    }
}

// x / sqrt(sum x^2 + eps) (build_gdn_l2_norm)
void l2_norm(float * x, int64_t n, float eps) {
    double s = 0;
    for (int64_t i = 0; i < n; ++i) {
        s += (double) x[i] * x[i];
    }
    const float k = 1.0f / std::sqrt((float) s + eps);
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= k;
    }
}

float dot(const float * a, const float * b, int64_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; ++j) {
            acc[j] += a[i + j] * b[i + j];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// a 1-D tensor (or a whole small one) as floats
vecf load_vec(const gguf_tensor * t) {
    vecf v((size_t) t->nelements());
    const int64_t n0 = t->ne[0];
    const uint64_t rb = q4::row_bytes(t->type, n0);
    for (int64_t r = 0; r < t->nrows(); ++r) {
        q4::dequantize_row(t->type, t->data + r * rb, v.data() + r * n0, n0);
    }
    return v;
}

struct attn_cache {
    vecf k, v, ik;  // [n][head_dim], [n][head_dim], [n][idx_dim]
};
struct recr_state {
    vecf conv;  // [conv - 1][channels]: the last rows of the projections
    vecf s;     // [heads][state (key)][state (value, padded)]
};
struct seq {
    int64_t                 n = 0;
    std::vector<attn_cache> attn;  // per layer (empty on recurrent layers)
    std::vector<recr_state> recr;  // per layer (empty on attention layers)
};
struct rpoint {
    int64_t                 pos = 0;
    std::vector<recr_state> recr;
};

class cpu_backend final : public q4::backend {
  public:
    cpu_backend(const model & m, const cpu_options & o) : m_(m), hp_(m.hp()), tp_(o.n_threads) {
        if (o.n_ctx <= 0 || o.n_seq_max <= 0) {
            throw error("nemochonk cpu backend: the context and the sequence count must be at least 1");
        }
        info_.name          = "cpu";
        info_.n_vocab       = hp_.n_vocab;
        info_.n_embd        = hp_.n_embd;
        info_.n_ctx         = o.n_ctx;
        info_.n_seq_max     = o.n_seq_max;
        info_.n_threads     = tp_.size();
        info_.kv_type       = "f32";
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            info_.experts_total += hp_.is_moe(il) ? hp_.n_expert : 0;
        }
        info_.experts_ram = info_.experts_total;
        info_.description = strf("CPU, the FP32 reference of NemoChonk, %d threads", tp_.size());
        // the small vectors, once
        const auto & L = m.layers();
        small_.resize(L.size());
        for (size_t il = 0; il < L.size(); ++il) {
            const layer & l = L[il];
            auto & s = small_[il];
            s.attn_norm = load_vec(l.attn_norm);
            s.hc_attn_read = load_vec(l.hc_attn_read);
            s.hc_attn_write = load_vec(l.hc_attn_write);
            s.hc_attn_mix = load_vec(l.hc_attn_mix);
            if (hp_.is_recr(il)) {
                s.conv1d = load_vec(l.ssm_conv1d);
                s.ssm_a = load_vec(l.ssm_a);
                s.dt_b = load_vec(l.ssm_dt_b);
                s.ssm_norm = load_vec(l.ssm_norm);
            } else {
                s.iqn = load_vec(l.idx_q_norm);
                s.iqb = load_vec(l.idx_q_norm_b);
                s.ikn = load_vec(l.idx_k_norm);
                s.ikb = load_vec(l.idx_k_norm_b);
            }
            if (l.ffn_norm) {
                s.ffn_norm = load_vec(l.ffn_norm);
                s.hc_ffn_read = load_vec(l.hc_ffn_read);
                s.hc_ffn_write = load_vec(l.hc_ffn_write);
                s.hc_ffn_mix = load_vec(l.hc_ffn_mix);
            }
            if (l.hc_moe_read) {
                s.hc_moe_read = load_vec(l.hc_moe_read);
                s.pre_exp_norm = load_vec(l.ffn_pre_exp_norm);
                s.probs_b = load_vec(l.exp_probs_b);
                s.routed_norm = load_vec(l.routed_norm);
            }
        }
        out_norm_ = load_vec(m.output_norm());
        head_read_ = load_vec(m.hc_head_read());
        // one input adds K, V and the indexer key per attention layer; a sequence's fixed part is the recurrent state
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (hp_.is_recr(il)) {
                fixed_ += 4 * (hp_.conv_state_floats() + hp_.ssm_state_floats());
            } else {
                per_input_ += 4 * (2ull * hp_.head_dim + hp_.idx_dim);
            }
        }
    }

    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory memory() const override {
        q4::backend_memory r;
        r.weights = m_.expert_bytes() + m_.dense_bytes();
        r.state_per_seq = fixed_;
        r.kv_per_input = per_input_;
        for (const auto & kv : seqs_) {
            r.sequences += fixed_ + per_input_ * kv.second.n;
        }
        r.restore_points = fixed_ * rps_.size();
        return r;
    }
    q4::backend_counters counters() const override { return counters_; }

    int32_t seq_new() override {
        if ((int32_t) seqs_.size() >= info_.n_seq_max) {
            throw error(strf("no room for another sequence (%d exist)", info_.n_seq_max));
        }
        int32_t id = 0;
        while (seqs_.count(id)) {
            ++id;
        }
        init(seqs_[id]);
        return id;
    }
    void seq_free(int32_t s) override { seqs_.erase(get_id(s)); }
    void seq_clear(int32_t s) override { init(at(s)); }
    void seq_copy(int32_t src, int32_t dst) override {
        if (src != dst) {
            seq tmp = at(src);
            at(dst) = std::move(tmp);
        }
    }
    int64_t seq_len(int32_t s) const override { return seqs_.at(get_id(s)).n; }

    q4::append_result append(int32_t sid, const q4::seq_input & in, const q4::append_options & opt) override {
        seq & s = at(sid);
        if (in.n <= 0 || !in.tokens) {
            throw error("append: the nemochonk backend takes tokens only");
        }
        if (s.n + in.n > info_.n_ctx) {
            throw error(strf("append: %lld inputs do not fit the context of %lld", (long long) (s.n + in.n),
                             (long long) info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= hp_.n_vocab) {
                throw error(strf("append: token id %d is outside the vocabulary", in.tokens[i]));
            }
        }
        q4::append_result res;
        const int64_t chunk = opt.chunk > 0 ? std::min<int64_t>(opt.chunk, 256) : 256;
        std::vector<int64_t> stops(opt.snap_at.begin(), opt.snap_at.end());
        const int64_t n0 = s.n;
        vecf rows;  // the logits rows asked for, in order
        int64_t done = 0;
        size_t  snap = 0;
        while (done < in.n) {
            int64_t step = std::min(chunk, in.n - done);
            if (snap < stops.size()) {
                step = std::min(step, stops[snap] - (n0 + done));
            }
            const bool want_all  = opt.logits == q4::logits_mode::all;
            const bool want_last = opt.logits == q4::logits_mode::last && done + step == in.n;
            vecf lg;
            forward(s, in.tokens + done, step, want_all ? 2 : want_last ? 1 : 0, lg);
            rows.insert(rows.end(), lg.begin(), lg.end());
            done += step;
            counters_.inputs += step;
            while (snap < stops.size() && stops[snap] == n0 + done) {
                res.snaps.push_back(rp_take(sid));
                ++snap;
            }
            if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                break;
            }
        }
        res.n_done = done;
        if (done == in.n && opt.logits_out) {
            *opt.logits_out = std::move(rows);
            if (opt.argmax_out) {
                const int64_t nv = hp_.n_vocab, nr = (int64_t) opt.logits_out->size() / nv;
                opt.argmax_out->resize((size_t) nr);
                for (int64_t r = 0; r < nr; ++r) {
                    const float * p = opt.logits_out->data() + r * nv;
                    (*opt.argmax_out)[(size_t) r] = (int32_t) (std::max_element(p, p + nv) - p);
                }
            }
        }
        if (opt.top_out) {
            opt.top_out->clear();
        }
        return res;
    }

    q4::restore_point rp_take(int32_t sid) override {
        const seq & s = at(sid);
        int32_t id = 0;
        while (rps_.count(id)) {
            ++id;
        }
        rpoint & p = rps_[id];
        p.pos = s.n;
        p.recr = s.recr;
        q4::restore_point r;
        r.id = id;
        r.pos = s.n;
        r.bytes = fixed_;
        return r;
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t sid, int32_t rp) override {
        seq & s = at(sid);
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error(strf("restore: no restore point %d", rp));
        }
        if (s.n < it->second.pos) {
            throw error("restore: the sequence is shorter than the restore point");
        }
        s.n = it->second.pos;
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (!hp_.is_recr(il)) {
                s.attn[il].k.resize((size_t) s.n * hp_.head_dim);
                s.attn[il].v.resize((size_t) s.n * hp_.head_dim);
                s.attn[il].ik.resize((size_t) s.n * hp_.idx_dim);
            }
        }
        s.recr = it->second.recr;
    }

  private:
    struct smalls {
        vecf attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
        vecf conv1d, ssm_a, dt_b, ssm_norm;
        vecf iqn, iqb, ikn, ikb;
        vecf ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        vecf hc_moe_read, pre_exp_norm, probs_b, routed_norm;
    };

    int32_t get_id(int32_t s) const {
        if (!seqs_.count(s)) {
            throw error(strf("no sequence %d", s));
        }
        return s;
    }
    seq & at(int32_t s) { return seqs_.at(get_id(s)); }
    const seq & at(int32_t s) const { return seqs_.at(get_id(s)); }

    void init(seq & s) const {
        s.n = 0;
        s.attn.assign(hp_.n_layer, {});
        s.recr.assign(hp_.n_layer, {});
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (hp_.is_recr(il)) {
                s.recr[il].conv.assign(hp_.conv_state_floats(), 0.0f);
                s.recr[il].s.assign(hp_.ssm_state_floats(), 0.0f);
            }
        }
    }

    // y[t][r] = W[r] . x[t] for rows [r0, r0 + n) of a 2-D weight (or slice `sl` of a 3-D one); x rows of K floats
    void matmul(const gguf_tensor * w, const float * x, int64_t T, float * y, int64_t ldy, int64_t sl = 0,
                int64_t r0 = 0, int64_t n = -1) {
        const int64_t K = w->ne[0], R = n < 0 ? w->ne[1] : n;
        const uint64_t rb = q4::row_bytes(w->type, K);
        const uint8_t * base = w->data + (uint64_t) sl * w->ne[1] * rb;
        tp_.parallel_for(R, [&](int64_t a, int64_t b) {
            vecf row((size_t) K);
            for (int64_t r = a; r < b; ++r) {
                q4::dequantize_row(w->type, base + (uint64_t) (r0 + r) * rb, row.data(), K);
                for (int64_t t = 0; t < T; ++t) {
                    y[t * ldy + r] = dot(row.data(), x + t * K, K);
                }
            }
        }, 16);
    }

    // the streams of T inputs: [T][hc][E]
    void hc_read(const vecf & S, int64_t T, const vecf & w, const vecf & norm, vecf & out) const {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        out.assign((size_t) (T * E), 0.0f);
        vecf sum((size_t) E);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t e = 0; e < E; ++e) {
                float a = 0.0f;
                for (int64_t s = 0; s < H; ++s) {
                    a += w[s] * S[(t * H + s) * E + e];
                }
                sum[e] = a;
            }
            rms_norm(sum.data(), out.data() + t * E, E, hp_.rms_eps, norm.data());
        }
    }
    void hc_write(vecf & S, int64_t T, const vecf & mix, const vecf & w, const vecf & u) const {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        vecf old((size_t) (H * E));
        for (int64_t t = 0; t < T; ++t) {
            std::copy(S.begin() + t * H * E, S.begin() + (t + 1) * H * E, old.begin());
            for (int64_t i = 0; i < H; ++i) {
                for (int64_t e = 0; e < E; ++e) {
                    float a = 0.0f;
                    for (int64_t k = 0; k < H; ++k) {
                        a += mix[k + H * i] * old[k * E + e];
                    }
                    S[(t * H + i) * E + e] = a + w[i] * u[t * E + e];
                }
            }
        }
    }

    // one recurrent layer over T inputs of one sequence: x [T][E] -> y [T][E]
    void gdp(uint32_t il, recr_state & st, const vecf & x, int64_t T, vecf & y) {
        const layer & l = m_.layers()[il];
        const smalls & sm = small_[il];
        const int64_t E = hp_.n_embd, h = hp_.ssm_heads, d = hp_.ssm_state, v = hp_.ssm_v(), r = hp_.ssm_r;
        const int64_t C = hp_.ssm_channels(), K = hp_.ssm_conv;
        const int64_t nq = h * d, nk = h * d * r, nv = h * v * r;
        vecf qkv((size_t) (T * C));
        matmul(l.wq, x.data(), T, qkv.data(), C);
        matmul(l.wk, x.data(), T, qkv.data() + nq, C);
        matmul(l.wv, x.data(), T, qkv.data() + nq + nk, C);
        vecf beta((size_t) (T * h * r)), alpha((size_t) (T * h)), gate((size_t) (T * h * v));
        matmul(l.ssm_beta, x.data(), T, beta.data(), h * r);
        matmul(l.ssm_alpha, x.data(), T, alpha.data(), h);
        matmul(l.wg, x.data(), T, gate.data(), h * v);
        // the causal convolution, the window's last K - 1 rows carried in the state, then silu
        vecf ext((size_t) ((T + K - 1) * C));
        std::copy(st.conv.begin(), st.conv.end(), ext.begin());
        std::copy(qkv.begin(), qkv.end(), ext.begin() + (K - 1) * C);
        vecf mixed((size_t) (T * C));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < C; ++c) {
                float a = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    a += ext[(t + k) * C + c] * sm.conv1d[c * K + k];
                }
                mixed[t * C + c] = silu(a);
            }
        }
        std::copy(ext.end() - (K - 1) * C, ext.end(), st.conv.begin());
        // the recurrence, per head
        const float scale = 1.0f / std::sqrt((float) d);
        vecf out((size_t) (T * h * v));
        tp_.parallel_for(h, [&](int64_t a, int64_t b) {
            vecf q((size_t) d), kk((size_t) d), vv((size_t) d), delta((size_t) d);
            for (int64_t hd = a; hd < b; ++hd) {
                float * S = st.s.data() + hd * d * d;  // S[i][j]: i the key index, j the (padded) value index
                for (int64_t t = 0; t < T; ++t) {
                    const float * mt = mixed.data() + t * C;
                    std::copy(mt + hd * d, mt + (hd + 1) * d, q.begin());
                    l2_norm(q.data(), d, 1e-6f);
                    float g = softplus(alpha[t * h + hd] + sm.dt_b[hd]) * sm.ssm_a[hd];
                    if (hp_.ssm_decay_min < 0.0f) {
                        g = std::min(0.0f, std::max(hp_.ssm_decay_min, g));
                    }
                    for (int64_t j = 0; j < r; ++j) {
                        const float * kp = mt + nq + (j * h + hd) * d;
                        const float * vp = mt + nq + nk + (j * h + hd) * v;
                        std::copy(kp, kp + d, kk.begin());
                        l2_norm(kk.data(), d, 1e-6f);
                        std::fill(vv.begin(), vv.end(), 0.0f);
                        std::copy(vp, vp + v, vv.begin());
                        const float bt = sigmoid(beta[t * h * r + j * h + hd]);
                        if (j == 0) {
                            const float e = std::exp(g);
                            for (int64_t i = 0; i < d * d; ++i) {
                                S[i] *= e;
                            }
                        }
                        for (int64_t c = 0; c < d; ++c) {
                            float a2 = 0.0f;
                            for (int64_t i = 0; i < d; ++i) {
                                a2 += S[i * d + c] * kk[i];
                            }
                            delta[c] = (vv[c] - a2) * bt;
                        }
                        for (int64_t i = 0; i < d; ++i) {
                            for (int64_t c = 0; c < d; ++c) {
                                S[i * d + c] += kk[i] * delta[c];
                            }
                        }
                    }
                    for (int64_t c = 0; c < v; ++c) {
                        float a2 = 0.0f;
                        for (int64_t i = 0; i < d; ++i) {
                            a2 += S[i * d + c] * q[i];
                        }
                        out[(t * h + hd) * v + c] = a2 * scale;
                    }
                }
            }
        });
        (void) nv;
        // gate, per-head RMSNorm, the norm weight, the output projection
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t hd = 0; hd < h; ++hd) {
                float * o = out.data() + (t * h + hd) * v;
                for (int64_t c = 0; c < v; ++c) {
                    o[c] *= silu(gate[(t * h + hd) * v + c]);
                }
                rms_norm(o, o, v, hp_.rms_eps, sm.ssm_norm.data() + hd * v);
            }
        }
        y.assign((size_t) (T * E), 0.0f);
        matmul(l.wo, out.data(), T, y.data(), E);
    }

    // one attention layer over T inputs at positions n0 .. n0 + T - 1
    void mqa(uint32_t il, attn_cache & c, int64_t n0, const vecf & x, int64_t T, vecf & y) {
        const layer & l = m_.layers()[il];
        const smalls & sm = small_[il];
        const int64_t E = hp_.n_embd, H = hp_.n_head, D = hp_.head_dim, ID = hp_.idx_dim, IH = hp_.idx_n_head;
        vecf q((size_t) (T * H * D)), k((size_t) (T * D)), v((size_t) (T * D)), ik((size_t) (T * ID));
        matmul(l.wq, x.data(), T, q.data(), H * D);
        matmul(l.wk, x.data(), T, k.data(), D);
        matmul(l.wv, x.data(), T, v.data(), D);
        matmul(l.idx_k, x.data(), T, ik.data(), ID);
        for (int64_t t = 0; t < T; ++t) {
            layer_norm(ik.data() + t * ID, ik.data() + t * ID, ID, hp_.ln_eps, sm.ikn.data(), sm.ikb.data());
        }
        c.k.insert(c.k.end(), k.begin(), k.end());
        c.v.insert(c.v.end(), v.begin(), v.end());
        c.ik.insert(c.ik.end(), ik.begin(), ik.end());
        const int64_t n_kv = n0 + T;
        const bool sparse = n_kv > (int64_t) hp_.idx_top_k;
        vecf iq, iw;
        if (sparse) {  // the indexer's queries and head weights
            vecf xn((size_t) (T * E));
            for (int64_t t = 0; t < T; ++t) {
                layer_norm(x.data() + t * E, xn.data() + t * E, E, hp_.ln_eps, sm.iqn.data(), sm.iqb.data());
            }
            iq.resize((size_t) (T * IH * ID));
            iw.resize((size_t) (T * IH));
            matmul(l.idx_q_b, xn.data(), T, iq.data(), IH * ID);
            matmul(l.idx_proj, x.data(), T, iw.data(), IH);
            const float s = 1.0f / std::sqrt((float) (ID * IH));
            for (float & w : iw) {
                w *= s;
            }
        }
        vecf out((size_t) (T * H * D), 0.0f);
        const float scale = 1.0f / std::sqrt((float) D);
        tp_.parallel_for(T, [&](int64_t a, int64_t b) {
            vecf sc((size_t) n_kv), keep;
            std::vector<int32_t> ord;
            for (int64_t t = a; t < b; ++t) {
                const int64_t nt = n0 + t + 1;  // the keys this input sees (causal)
                std::vector<uint8_t> use((size_t) nt, 1);
                if (sparse && nt > (int64_t) hp_.idx_top_k) {
                    for (int64_t j = 0; j < nt; ++j) {
                        float s2 = 0.0f;
                        for (int64_t hh = 0; hh < IH; ++hh) {
                            const float qk = dot(iq.data() + (t * IH + hh) * ID, c.ik.data() + j * ID, ID);
                            s2 += std::max(qk, 0.0f) * iw[t * IH + hh];
                        }
                        sc[j] = s2;
                    }
                    ord.resize((size_t) nt);
                    std::iota(ord.begin(), ord.end(), 0);
                    std::partial_sort(ord.begin(), ord.begin() + hp_.idx_top_k, ord.end(),
                                      [&](int32_t p, int32_t q2) { return sc[p] > sc[q2]; });
                    std::fill(use.begin(), use.end(), 0);
                    for (uint32_t i = 0; i < hp_.idx_top_k; ++i) {
                        use[ord[i]] = 1;
                    }
                }
                for (int64_t hh = 0; hh < H; ++hh) {
                    const float * qp = q.data() + (t * H + hh) * D;
                    float mx = -INFINITY;
                    for (int64_t j = 0; j < nt; ++j) {
                        sc[j] = use[j] ? dot(qp, c.k.data() + j * D, D) * scale : -INFINITY;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0;
                    for (int64_t j = 0; j < nt; ++j) {
                        sc[j] = use[j] ? std::exp(sc[j] - mx) : 0.0f;
                        sum += sc[j];
                    }
                    float * o = out.data() + (t * H + hh) * D;
                    for (int64_t j = 0; j < nt; ++j) {
                        if (sc[j] != 0.0f) {
                            const float p = (float) (sc[j] / sum);
                            const float * vp = c.v.data() + j * D;
                            for (int64_t i = 0; i < D; ++i) {
                                o[i] += p * vp[i];
                            }
                        }
                    }
                }
            }
        });
        y.assign((size_t) (T * E), 0.0f);
        matmul(l.wo, out.data(), T, y.data(), E);
    }

    void dense_ffn(uint32_t il, const vecf & x, int64_t T, vecf & y) {
        const layer & l = m_.layers()[il];
        const int64_t E = hp_.n_embd, F = hp_.n_ff[il];
        vecf u((size_t) (T * F));
        matmul(l.ffn_up, x.data(), T, u.data(), F);
        for (float & a : u) {
            a = act(a, hp_.relu_clamp);
        }
        y.assign((size_t) (T * E), 0.0f);
        matmul(l.ffn_down, u.data(), T, y.data(), E);
    }

    // routed experts on `sc` (the pre-mixer read), the shared expert on `x`
    void moe(uint32_t il, const vecf & x, const vecf & sc, int64_t T, vecf & y) {
        const layer & l = m_.layers()[il];
        const smalls & sm = small_[il];
        const int64_t E = hp_.n_embd, NE = hp_.n_expert, NU = hp_.n_expert_used, D = hp_.n_latent;
        const int64_t F = hp_.n_ff_exp[il];
        vecf logits((size_t) (T * NE)), lat((size_t) (T * D));
        matmul(l.gate_inp, sc.data(), T, logits.data(), NE);
        matmul(l.latent_down, sc.data(), T, lat.data(), D);
        vecf routed((size_t) (T * D), 0.0f);
        // the routing of every input, then each picked expert once over the inputs that picked it
        std::vector<std::vector<std::pair<int32_t, float>>> by_e((size_t) NE);  // expert -> (input, weight)
        for (int64_t t = 0; t < T; ++t) {
            vecf p((size_t) NE), sel((size_t) NE);
            for (int64_t e = 0; e < NE; ++e) {
                p[e] = sigmoid(logits[t * NE + e]);
                sel[e] = (hp_.bias_on_logits ? logits[t * NE + e] : p[e]) + sm.probs_b[e];
            }
            std::vector<int32_t> ord((size_t) NE);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + NU, ord.end(),
                              [&](int32_t a, int32_t b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
            float wsum = 0.0f;
            for (int64_t i = 0; i < NU; ++i) {
                wsum += p[ord[i]];
            }
            wsum = std::max(wsum, 6.103515625e-5f);
            for (int64_t i = 0; i < NU; ++i) {
                const int32_t e = ord[i];
                float w = p[e];
                if (hp_.expert_norm) {
                    w /= wsum;
                }
                by_e[(size_t) e].push_back({(int32_t) t, w * hp_.expert_scale});
            }
        }
        if (moe_hook_) {
            moe_hook_(il, by_e);
        }
        for (int64_t e = 0; e < NE; ++e) {
            const auto & us = by_e[(size_t) e];
            if (us.empty()) {
                continue;
            }
            const int64_t n = (int64_t) us.size();
            vecf in((size_t) (n * D)), u((size_t) (n * F)), o((size_t) (n * D));
            for (int64_t i = 0; i < n; ++i) {
                std::copy(lat.begin() + us[i].first * D, lat.begin() + (us[i].first + 1) * D, in.begin() + i * D);
            }
            matmul(l.up_exps, in.data(), n, u.data(), F, e);
            for (float & a : u) {
                a = act(a, hp_.relu_clamp);
            }
            matmul(l.down_exps, u.data(), n, o.data(), D, e);
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < D; ++j) {
                    routed[us[i].first * D + j] += us[i].second * o[i * D + j];
                }
            }
        }
        for (int64_t t = 0; t < T; ++t) {
            rms_norm(routed.data() + t * D, routed.data() + t * D, D, hp_.rms_eps, sm.routed_norm.data());
        }
        vecf su((size_t) (T * F));
        matmul(l.up_shexp, x.data(), T, su.data(), F);
        for (float & a : su) {
            a = act(a, hp_.relu_clamp);
        }
        y.assign((size_t) (T * E), 0.0f);
        matmul(l.down_shexp, su.data(), T, y.data(), E);
        vecf up((size_t) (T * E));
        matmul(l.latent_up, routed.data(), T, up.data(), E);
        for (int64_t i = 0; i < T * E; ++i) {
            y[i] += up[i];
        }
    }

    // T tokens through the trunk; logits: 0 none, 1 the last row, 2 every row (appended to lg)
    void forward(seq & s, const int32_t * tok, int64_t T, int logits, vecf & lg) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        const gguf_tensor * emb = m_.tok_embd();
        const uint64_t erb = q4::row_bytes(emb->type, E);
        vecf S((size_t) (T * H * E)), row((size_t) E);
        for (int64_t t = 0; t < T; ++t) {
            q4::dequantize_row(emb->type, emb->data + (uint64_t) tok[t] * erb, row.data(), E);
            for (int64_t i = 0; i < H; ++i) {
                std::copy(row.begin(), row.end(), S.begin() + (t * H + i) * E);
            }
        }
        vecf cur, shortcut, y;
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const smalls & sm = small_[il];
            hc_read(S, T, sm.hc_attn_read, sm.attn_norm, cur);
            if (hp_.is_moe(il)) {
                hc_read(S, T, sm.hc_moe_read, sm.pre_exp_norm, shortcut);
            }
            if (hp_.is_recr(il)) {
                gdp(il, s.recr[il], cur, T, y);
            } else {
                mqa(il, s.attn[il], s.n, cur, T, y);
            }
            hc_write(S, T, sm.hc_attn_mix, sm.hc_attn_write, y);
            if (hp_.has_ffn(il)) {
                hc_read(S, T, sm.hc_ffn_read, sm.ffn_norm, cur);
                if (hp_.is_moe(il)) {
                    moe(il, cur, shortcut, T, y);
                } else {
                    dense_ffn(il, cur, T, y);
                }
                hc_write(S, T, sm.hc_ffn_mix, sm.hc_ffn_write, y);
            }
        }
        s.n += T;
        if (!logits) {
            return;
        }
        const int64_t t0 = logits == 1 ? T - 1 : 0, nr = T - t0;
        vecf h;
        vecf Sr(S.begin() + t0 * H * E, S.end());
        hc_read(Sr, nr, head_read_, out_norm_, h);
        const size_t base = lg.size();
        lg.resize(base + (size_t) (nr * hp_.n_vocab));
        matmul(m_.output(), h.data(), nr, lg.data() + base, hp_.n_vocab);
    }

    const model &            m_;
    const hparams &          hp_;
    q4::thread_pool          tp_;
    q4::backend_info         info_;
    q4::backend_counters     counters_;
    std::vector<smalls>      small_;
    vecf                     out_norm_, head_read_;
    std::map<int32_t, seq>    seqs_;
    std::map<int32_t, rpoint> rps_;
    uint64_t                 fixed_ = 0, per_input_ = 0;
    std::function<void(uint32_t, const std::vector<std::vector<std::pair<int32_t, float>>> &)> moe_hook_;
};

}  // namespace

std::unique_ptr<q4::backend> make_cpu_backend(const model & m, const cpu_options & o) {
    return std::unique_ptr<q4::backend>(new cpu_backend(m, o));
}

}  // namespace nc
