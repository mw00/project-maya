// Project Maya - nemochonk
//
// FP32 CPU reference forward pass of the NemoChonk model over GGUF block formats (Q8_0, MXFP4, F16, F32, ...).
#include "nc_ref.h"

#include "nc_ablate_capture.h"
#include "nc_exl3.h"
#include "nc_quant.h"
#include "nc_steer.h"
#include "nc_threads.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace nc {

namespace {
using vecf = std::vector<float>;

inline float sigmoidf_(float x) {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}
inline float siluf_(float x) { return x * sigmoidf_(x); }
inline float softplusf_(float x) { return x > 20.0f ? x : std::log1p(std::exp(std::min(x, 20.0f))); }
inline float clamped_relu2f_(float x, float scale) {
    const float t = scale * std::tanh(x / scale);
    const float r = std::max(t, 0.0f);
    return r * r;
}

inline float dot_f32(const float * a, const float * b, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    float s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; ++i) { s += a[i] * b[i]; }
    return s;
}

void rms_norm_row(const float * x, const float * w, int64_t n, float eps, float * y) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) { sum += (double) x[i] * (double) x[i]; }
    const float scale = 1.0f / std::sqrt((float) (sum / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) { y[i] = (x[i] * scale) * w[i]; }
}

void layer_norm_row(const float * x, const float * w, const float * b, int64_t n, float eps, float * y) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) { sum += (double) x[i]; }
    const float mu = (float) (sum / (double) n);
    double var = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double) x[i] - (double) mu;
        var += d * d;
    }
    const float scale = 1.0f / std::sqrt((float) (var / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) { y[i] = ((x[i] - mu) * scale) * w[i] + b[i]; }
}

void l2_norm_row(const float * x, int64_t n, float eps, float * y) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) { sum += (double) x[i] * (double) x[i]; }
    const float inv = 1.0f / std::sqrt((float) (sum + (double) eps));
    for (int64_t i = 0; i < n; ++i) { y[i] = x[i] * inv; }
}

// ---- state bytes -------------------------------------------------------------------------------------------------

struct writer {
    std::vector<uint8_t> & out;
    void bytes(const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        out.insert(out.end(), b, b + n);
    }
    void u32(uint32_t v) { bytes(&v, 4); }
    void u64(uint64_t v) { bytes(&v, 8); }
    void f32v(const vecf & v) {
        u64((uint64_t) v.size());
        if (!v.empty()) { bytes(v.data(), v.size() * sizeof(float)); }
    }
};

struct reader {
    const uint8_t * p = nullptr;
    size_t          n = 0;
    size_t          off = 0;
    void need(uint64_t k) const {
        if (k > (uint64_t) (n - off)) { throw error("sequence state: truncated data"); }
    }
    void bytes(void * dst, size_t k) {
        need(k);
        if (k) { std::memcpy(dst, p + off, k); }
        off += k;
    }
    uint32_t u32() {
        uint32_t v;
        bytes(&v, 4);
        return v;
    }
    uint64_t u64() {
        uint64_t v;
        bytes(&v, 8);
        return v;
    }
    void f32v(vecf & v, uint64_t expect) {
        const uint64_t k = u64();
        if (k != expect) { throw error("sequence state: a buffer has an unexpected size"); }
        if (k > (uint64_t) (n - off) / sizeof(float)) { throw error("sequence state: truncated data"); }
        v.resize((size_t) k);
        if (k) { bytes(v.data(), (size_t) k * sizeof(float)); }
    }
};

void round_kv_vec(uint32_t kv_type, float * x, int64_t n) {
    if (kv_type == T_F32 || n <= 0) { return; }
    const uint32_t eff = (kv_type == T_Q8_0 && (n & 31) != 0) ? T_F16 : kv_type;
    std::vector<uint8_t> tmp((size_t) row_bytes(eff, n));
    quantize_row(eff, x, tmp.data(), n);
    dequantize_row(eff, tmp.data(), x, n);
}

constexpr uint32_t k_state_magic = 0x5352434Eu;  // "NCRS"
constexpr uint32_t k_state_version = 2;
constexpr uint32_t k_fixed_magic = 0x4652434Eu;  // "NCRF"
constexpr uint32_t k_fixed_version = 2;

}  // namespace

struct ref_engine::impl {
    const model &  m;
    const hparams & hp;
    const model &  mdl;
    ref_options    opt;
    thread_pool    tp;

    int64_t E = 0, S = 0, H = 0, D = 0, Vd = 0, gdp_vd = 0, Id = 0, Ih = 0, G = 0, K = 0, Vh = 0;
    int64_t L = 0, Fx = 0;
    float   rms_eps = 0.0f, ln_eps = 0.0f, attn_scale = 0.0f, idx_scale = 0.0f;
    uint32_t n_gdp = 0, n_sparse = 0;
    uint32_t kv_type = T_F32;
    bool    kv_auto = false;
    int64_t kv_switch = 524288;
    bool    mtp_ok = false;

    struct layer_ref {
        const layer_tensors * t = nullptr;
        mixer_kind mixer = mixer_kind::gdp;
        ffn_kind   ffn   = ffn_kind::none;
        bool       is_mtp = false;
        int        gdp_index = -1;
        int        sparse_index = -1;

        wmat wq, wk, wv, wo, wgate;
        wmat ssm_alpha, ssm_beta;
        wmat idx_q_b, idx_k, idx_proj;
        wmat ffn_up, ffn_down;
        wmat ffn_gate_inp, ffn_latent_down, ffn_latent_up;
        wmat ffn_up_exps, ffn_down_exps, ffn_up_shexp, ffn_down_shexp;
        wmat nextn_eh_proj;

        vecf attn_norm, hc_attn_read, hc_attn_write, hc_attn_ret;
        vecf ssm_conv_w, ssm_a, ssm_dt, ssm_norm;
        vecf idx_q_norm_w, idx_q_norm_b, idx_k_norm_w, idx_k_norm_b;
        vecf ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_ret;
        vecf hc_moe_read, ffn_pre_exp_norm, router_bias, ffn_routed_norm;
        vecf nextn_enorm, nextn_hnorm, nextn_norm;
    };
    std::vector<layer_ref> layers;
    vecf output_norm, hc_head_read;

    struct gdp_state {
        vecf conv_hist;  // [3][channels], oldest to newest
        vecf s;          // [G][Vh][K]
    };
    struct kv_state {
        int64_t n = 0;
        vecf k, v, idx_k;  // rows of D, D, Id
    };
    struct seq_state {
        int64_t len = 0;
        uint32_t kv_mode = T_F32;
        std::vector<gdp_state> gdp;
        std::vector<kv_state>  kv;
        kv_state               mtp_kv;
        vecf                   last_h;
        vecf                   draft_h;
    };
    std::vector<std::unique_ptr<seq_state>> seqs;
    steer_table ablate_tbl;

    struct timer {
        double * elapsed;
        using clock = std::chrono::steady_clock;
        clock::time_point start;
        explicit timer(double * ms) : elapsed(ms), start(ms ? clock::now() : clock::time_point{}) {}
        ~timer() {
            if (elapsed) { *elapsed += std::chrono::duration<double, std::milli>(clock::now() - start).count(); }
        }
    };
    struct phase_times {
        int64_t tokens = 0;
        double total = 0, gdp = 0, mqa = 0, ffn = 0, projection = 0, routed = 0;
    };
    phase_times profile[2];
    phase_times * phase = nullptr;
    const bool profiling = opt.exl3 && std::getenv("MAYA_NC_EXL3_PROFILE") != nullptr;

    ~impl() {
        if (!profiling) { return; }
        for (int i = 0; i < 2; ++i) {
            const auto & t = profile[i];
            // GDP/MQA/FFN include their GPU projection time; the last two
            // counters name the nested GPU paths, not additional wall time.
            std::fprintf(stderr, "EXL3 %s %lld tokens: total %.1f ms, GDP %.1f, MQA %.1f, FFN %.1f, GPU projections %.1f, grouped routed %.1f\n",
                         i ? "multi-token" : "one-token", (long long) t.tokens,
                         t.total, t.gdp, t.mqa, t.ffn, t.projection, t.routed);
        }
    }

    impl(const model & mm, const ref_options & o) : m(mm), hp(mm.hp), mdl(mm), opt(o), tp(o.n_threads) {
        E = hp.n_embd;
        S = hp.hc_mult;
        H = hp.n_head;
        D = hp.head_dim;
        Vd = hp.value_dim;
        Id = hp.idx_head_dim;
        Ih = hp.idx_n_head;
        G = hp.ssm_group_count;
        K = hp.ssm_state_size;
        Vh = hp.gdp_v_head();
        gdp_vd = hp.gdp_v();
        L = hp.moe_latent;
        Fx = hp.n_ff_exp_value;
        rms_eps = hp.rms_eps;
        ln_eps = hp.ln_eps;
        attn_scale = 1.0f / std::sqrt((float) D);
        idx_scale = 1.0f / (std::sqrt((float) Id) * std::sqrt((float) Ih));
        kv_auto = o.kv_auto;
        kv_switch = o.kv_switch > 0 ? o.kv_switch : 524288;
        if (const char * ev = std::getenv("MAYA_NC_KV_AUTO_THRESHOLD"); ev && *ev) {
            char * end = nullptr;
            const long long v = std::strtoll(ev, &end, 10);
            if (end == ev + std::strlen(ev) && v > 0) { kv_switch = (int64_t) v; }
        }
        kv_type = kv_auto ? T_F16 : o.kv_type;
        if (kv_type != T_F32 && kv_type != T_F16 && kv_type != T_Q8_0) {
            throw error("CPU backend: unsupported KV type (use auto, f32, f16 or q8)");
        }
        if (L <= 0 || Vh <= 0 || gdp_vd <= 0 || Vh * G != gdp_vd) { throw error("invalid NemoChonk geometry"); }
        mtp_ok = o.mtp && m.has_mtp();
        if (o.mtp && !m.has_mtp()) {
            throw error("ref_engine: MTP was requested, but " + m.mtp_note());
        }

        auto small = [](const gguf_tensor * t) -> vecf {
            if (!t) { return {}; }
            return tensor_f32(*t);
        };
        auto ret_diag = [S = this->S](const vecf & mix) -> vecf {
            vecf r((size_t) S, 1.0f);
            if ((int64_t) mix.size() == S * S) {
                for (int64_t s = 0; s < S; ++s) { r[(size_t) s] = mix[(size_t) (s * S + s)]; }
            }
            return r;
        };

        output_norm = small(m.output_norm);
        hc_head_read = small(m.hc_head_read);

        const uint32_t total_layers = mtp_ok ? hp.n_layer + 1 : hp.n_layer;
        layers.resize(total_layers);
        for (uint32_t il = 0; il < total_layers; ++il) {
            layer_ref & l = layers[il];
            const layer_tensors & t = m.layers[il];
            l.t = &t;
            l.mixer = t.mixer;
            l.ffn = t.ffn;
            l.is_mtp = t.is_mtp;
            l.attn_norm = small(t.attn_norm);
            if (!t.is_mtp) {
                l.hc_attn_read = small(t.hc_attn_read);
                l.hc_attn_write = small(t.hc_attn_write);
                l.hc_attn_ret = ret_diag(small(t.hc_attn_mix));
            } else {
                l.nextn_enorm = small(t.nextn_enorm);
                l.nextn_hnorm = small(t.nextn_hnorm);
                l.nextn_eh_proj = wmat_of(t.nextn_eh_proj);
                l.nextn_norm = small(t.nextn_norm);
            }

            l.wq = wmat_of(t.wq);
            l.wk = wmat_of(t.wk);
            l.wv = wmat_of(t.wv);
            l.wo = wmat_of(t.wo);
            if (t.mixer == mixer_kind::gdp) {
                l.gdp_index = (int) n_gdp++;
                l.wgate = wmat_of(t.wgate);
                l.ssm_alpha = wmat_of(t.ssm_alpha);
                l.ssm_beta = wmat_of(t.ssm_beta);
                l.ssm_conv_w = small(t.ssm_conv1d);
                l.ssm_a = small(t.ssm_a);
                l.ssm_dt = small(t.ssm_dt);
                l.ssm_norm = small(t.ssm_norm);
            } else {
                if (!t.is_mtp) { l.sparse_index = (int) n_sparse++; }
                l.idx_q_b = wmat_of(t.idx_q_b);
                l.idx_k = wmat_of(t.idx_k);
                l.idx_proj = wmat_of(t.idx_proj);
                l.idx_q_norm_w = small(t.idx_q_norm_w);
                l.idx_q_norm_b = small(t.idx_q_norm_b);
                l.idx_k_norm_w = small(t.idx_k_norm_w);
                l.idx_k_norm_b = small(t.idx_k_norm_b);
            }
            if (t.ffn != ffn_kind::none) {
                l.ffn_norm = small(t.ffn_norm);
                if (!t.is_mtp) {
                    l.hc_ffn_read = small(t.hc_ffn_read);
                    l.hc_ffn_write = small(t.hc_ffn_write);
                    l.hc_ffn_ret = ret_diag(small(t.hc_ffn_mix));
                }
                if (t.ffn == ffn_kind::dense) {
                    l.ffn_up = wmat_of(t.ffn_up);
                    l.ffn_down = wmat_of(t.ffn_down);
                } else {
                    if (!t.is_mtp) { l.hc_moe_read = small(t.hc_moe_read); }
                    l.ffn_pre_exp_norm = small(t.ffn_pre_exp_norm);
                    l.router_bias = small(t.ffn_exp_probs_b);
                    l.ffn_routed_norm = small(t.ffn_routed_norm);
                    l.ffn_gate_inp = wmat_of(t.ffn_gate_inp);
                    l.ffn_latent_down = wmat_of(t.ffn_latent_down);
                    l.ffn_latent_up = wmat_of(t.ffn_latent_up);
                    l.ffn_up_exps = wmat_of(t.ffn_up_exps);
                    l.ffn_down_exps = wmat_of(t.ffn_down_exps);
                    l.ffn_up_shexp = wmat_of(t.ffn_up_shexp);
                    l.ffn_down_shexp = wmat_of(t.ffn_down_shexp);
                }
            }
        }
    }

    seq_state & get(int32_t seq) {
        if (seq < 0 || (size_t) seq >= seqs.size() || !seqs[(size_t) seq]) {
            throw error("no such sequence " + std::to_string(seq));
        }
        return *seqs[(size_t) seq];
    }
    const seq_state & get(int32_t seq) const {
        if (seq < 0 || (size_t) seq >= seqs.size() || !seqs[(size_t) seq]) {
            throw error("no such sequence " + std::to_string(seq));
        }
        return *seqs[(size_t) seq];
    }

    uint32_t idx_kv_mode() const { return kv_auto ? T_F16 : kv_type; }

    void convert_seq_f16_to_q8(seq_state & st) const {
        if (st.kv_mode == T_Q8_0) { return; }
        for (auto & ks : st.kv) {
            for (int64_t r = 0; r < ks.n; ++r) {
                round_kv_vec(T_Q8_0, ks.k.data() + (size_t) (r * D), D);
                round_kv_vec(T_Q8_0, ks.v.data() + (size_t) (r * Vd), Vd);
            }
        }
        if (mtp_ok) {
            for (int64_t r = 0; r < st.mtp_kv.n; ++r) {
                round_kv_vec(T_Q8_0, st.mtp_kv.k.data() + (size_t) (r * D), D);
                round_kv_vec(T_Q8_0, st.mtp_kv.v.data() + (size_t) (r * Vd), Vd);
            }
        }
        st.kv_mode = T_Q8_0;
    }

    void init_state(seq_state & st) const {
        st.len = 0;
        st.kv_mode = kv_auto ? T_F16 : kv_type;
        st.gdp.assign(n_gdp, gdp_state{});
        st.kv.assign(n_sparse, kv_state{});
        st.mtp_kv = kv_state{};
        st.last_h.assign(mtp_ok ? (size_t) E : 0, 0.0f);
        st.draft_h.assign(mtp_ok ? (size_t) E : 0, 0.0f);
        for (uint32_t i = 0; i < n_gdp; ++i) {
            st.gdp[i].conv_hist.assign((size_t) (3 * (int64_t) hp.gdp_channels()), 0.0f);
            st.gdp[i].s.assign((size_t) (G * Vh * K), 0.0f);
        }
    }

    void truncate_kv(kv_state & kv, int64_t n_keep) const {
        if (n_keep < 0) { n_keep = 0; }
        if (kv.n <= n_keep) { return; }
        kv.n = n_keep;
        kv.k.resize((size_t) (n_keep * D));
        kv.v.resize((size_t) (n_keep * Vd));
        kv.idx_k.resize((size_t) (n_keep * Id));
    }

    // ---- arithmetic helpers --------------------------------------------------------------------------------------

    void decode_row(const wmat & w, int64_t row, float * dst) const {
        if (w.type == T_EXL3) {
            int64_t source = row;
            if (w.perm) {
                const auto * p = std::find(w.perm, w.perm + w.n_out, row);
                if (p == w.perm + w.n_out) { throw error("invalid EXL3 row permutation"); }
                source = p - w.perm;
            }
            exl3_decode_row(*w.ex, source, dst);
        } else if (w.type == T_F32) {
            std::memcpy(dst, w.row(row), (size_t) w.n_in * sizeof(float));
        } else {
            dequantize_row(w.type, w.row(row), dst, w.n_in);
        }
    }

    // y[t * ys + o] = row o of w . x[t * xs], T rows
    void matmul(const wmat & w, const float * x, int64_t xs, int64_t T, float * y, int64_t ys) {
        if (T <= 0 || w.n_out <= 0) { return; }
        const int64_t n_in = w.n_in, n_out = w.n_out;
        if (w.type == T_EXL3) {
            if (opt.exl3) {
                const timer timed(phase ? &phase->projection : nullptr);
                opt.exl3->matmul(*w.ex, w.perm, x, xs, T, y, ys);
            }
            else { exl3_matmul(*w.ex, w.perm, x, xs, T, y, ys, tp); }
            return;
        }
        tp.parallel_for(n_out, [&](int64_t b, int64_t e) {
            vecf buf;
            if (w.type != T_F32) { buf.resize((size_t) n_in); }
            for (int64_t o = b; o < e; ++o) {
                const float * row;
                if (w.type == T_F32) {
                    row = (const float *) w.row(o);
                } else {
                    dequantize_row(w.type, w.row(o), buf.data(), n_in);
                    row = buf.data();
                }
                for (int64_t t = 0; t < T; ++t) {
                    y[t * ys + o] = dot_f32(row, x + t * xs, n_in);
                }
            }
        });
    }

    void rms_norm_rows(const float * x, const vecf & w, int64_t T, float * y) const {
        // parallel over tokens
        const int64_t n = E;
        const_cast<impl *>(this)->tp.parallel_for(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) {
                rms_norm_row(x + t * n, w.data(), n, rms_eps, y + t * n);
            }
        }, 1);
    }

    // ---- layer pieces --------------------------------------------------------------------------------------------

    void wide_read(const float * streams, int64_t T, const vecf & factors, const vecf & norm, float * out) {
        // streams: [T][S][E]; out: [T][E] = RMSNorm(sum_s factor[s] * stream[s])
        const int64_t n = E;
        std::vector<float> mixed((size_t) (T * n));
        tp.parallel_for(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) {
                const float * st = streams + t * S * n;
                float * m = mixed.data() + t * n;
                for (int64_t i = 0; i < n; ++i) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < S; ++s) { acc += factors[(size_t) s] * st[s * n + i]; }
                    m[i] = acc;
                }
            }
        }, 1);
        rms_norm_rows(mixed.data(), norm, T, out);
    }

    void wide_write(float * streams, int64_t T, const vecf & ret, const vecf & wfac, const float * update) const {
        const int64_t n = E;
        for (int64_t t = 0; t < T; ++t) {
            float * st = streams + t * S * n;
            const float * u = update + t * n;
            for (int64_t s = 0; s < S; ++s) {
                const float r = ret[(size_t) s], w = wfac[(size_t) s];
                float * row = st + s * n;
                for (int64_t i = 0; i < n; ++i) { row[i] = row[i] * r + u[i] * w; }
            }
        }
    }

    struct projection {
        const wmat & weight;
        float * dst;
        int64_t stride;
    };
    template <size_t N>
    void project_same_input(const std::array<projection, N> & outputs, const float * x, int64_t xs, int64_t T) {
        if (opt.exl3 && T <= 8) {
            std::array<exl3_projection, N> jobs{};
            bool supported = true;
            for (size_t j = 0; j < N; ++j) {
                const auto & o = outputs[j];
                supported &= o.weight.ex != nullptr;
                jobs[j] = {o.weight.ex, o.weight.perm, o.dst, o.stride};
            }
            if (supported) {
                const timer timed(phase ? &phase->projection : nullptr);
                if (opt.exl3->project(jobs.data(), (int) N, x, xs, (int) T)) { return; }
            }
        }
        for (const auto & o : outputs) { matmul(o.weight, x, xs, T, o.dst, o.stride); }
    }

    void gdp_forward(layer_ref & l, seq_state & st, int32_t seq, const float * x, int64_t T, float * out) {
        (void) seq;
        gdp_state & gs = st.gdp[(size_t) l.gdp_index];
        const int64_t ch = hp.gdp_channels();  // 16896
        const int64_t R = 3;
        const int64_t d = G * K;  // 3072
        const int64_t dv = gdp_vd;    // 1536
        const int64_t v = Vh;     // 64
        const int64_t h = G;      // 24

        std::vector<float> qkv((size_t) (T * ch));
        std::vector<float> gate((size_t) (T * dv));
        project_same_input<4>({{{l.wq, qkv.data(), ch}, {l.wk, qkv.data() + d, ch},
                                 {l.wv, qkv.data() + d + R * d, ch}, {l.wgate, gate.data(), dv}}}, x, E, T);
        std::vector<float> decay_log((size_t) (T * h));
        matmul(l.ssm_alpha, x, E, T, decay_log.data(), h);
        std::vector<float> beta_log((size_t) (T * h * R));
        matmul(l.ssm_beta, x, E, T, beta_log.data(), h * R);

        std::vector<float> o_all((size_t) (T * dv), 0.0f);
        auto head_step = [&](int64_t t, int64_t hh, const float * conv, float * qn, float * kn) {
            float * o_t = o_all.data() + t * dv;
            // q: head-major [hh][K], normalized and scaled
            l2_norm_row(conv + hh * K, K, 1e-6f, qn);
            for (int64_t i = 0; i < K; ++i) { qn[(size_t) i] *= 1.0f / std::sqrt((float) K); }
            const float g = l.ssm_a[(size_t) hh] *
                            softplusf_(decay_log[(size_t) (t * h + hh)] + l.ssm_dt[(size_t) hh]);
            const float decay = std::exp(std::max(g, -80.0f));  // exp(g) where g is negative
            float * sm = gs.s.data() + (size_t) (hh * v * K);
            for (int64_t q = 0; q < v * K; ++q) { sm[q] *= decay; }
            for (int64_t step = 0; step < R; ++step) {
                const float * kraw = conv + d + step * d + hh * K;
                l2_norm_row(kraw, K, 1e-6f, kn);
                const float * vraw = conv + d + R * d + step * dv + hh * v;
                const float beta = sigmoidf_(beta_log[(size_t) (t * h * R + step * h + hh)]);
                for (int64_t rr = 0; rr < v; ++rr) {
                    float * srow = sm + rr * K;
                    const float u = dot_f32(srow, kn, K);
                    const float delta = beta * (vraw[rr] - u);
                    for (int64_t i = 0; i < K; ++i) { srow[i] += delta * kn[(size_t) i]; }
                }
            }
            for (int64_t rr = 0; rr < v; ++rr) {
                o_t[hh * v + rr] = dot_f32(sm + rr * K, qn, K);
            }
        };
        static const bool parallel_prompt = [] {
            const char * v = std::getenv("MAYA_NC_EXL3_PARALLEL_GDP");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (opt.exl3 && parallel_prompt && T >= 32) {
            // Prompt convolutions are independent once the unmodified QKV rows
            // and the previous three rows are available. Each recurrent head
            // then scans time in order, writing only its own slice of state.
            std::vector<float> convolved((size_t) (T * ch));
            tp.parallel_for(T, [&](int64_t begin, int64_t end) {
                for (int64_t t = begin; t < end; ++t) {
                    const float * history[3];
                    for (int j = 0; j < 3; ++j) {
                        const int64_t row = t - 3 + j;
                        history[j] = row < 0 ? gs.conv_hist.data() + (row + 3) * ch : qkv.data() + row * ch;
                    }
                    const float * cur = qkv.data() + t * ch;
                    float * dst = convolved.data() + t * ch;
                    for (int64_t c = 0; c < ch; ++c) {
                        const float * w = l.ssm_conv_w.data() + c * 4;
                        dst[c] = siluf_(w[0] * history[0][c] + w[1] * history[1][c] +
                                        w[2] * history[2][c] + w[3] * cur[c]);
                    }
                }
            }, 1);
            tp.parallel_for(h, [&](int64_t begin, int64_t end) {
                std::vector<float> qn((size_t) K), kn((size_t) K);
                for (int64_t hh = begin; hh < end; ++hh) {
                    for (int64_t t = 0; t < T; ++t) {
                        head_step(t, hh, convolved.data() + t * ch, qn.data(), kn.data());
                    }
                }
            }, 0);
            std::memcpy(gs.conv_hist.data(), qkv.data() + (T - 3) * ch, (size_t) (3 * ch) * sizeof(float));
        } else {
            std::vector<float> conv((size_t) ch), qn((size_t) K), kn((size_t) K), hist_shift((size_t) ch);
            for (int64_t t = 0; t < T; ++t) {
                const float * cur = qkv.data() + t * ch;
                // depthwise causal convolution (kernel 4) + SiLU
                // hist layout: [oldest][channels], [middle][channels], [newest][channels]
                float * h0 = gs.conv_hist.data();
                float * h1 = h0 + ch;
                float * h2 = h1 + ch;
                for (int64_t c = 0; c < ch; ++c) {
                    const float * w = l.ssm_conv_w.data() + c * 4;
                    const float y = w[0] * h0[c] + w[1] * h1[c] + w[2] * h2[c] + w[3] * cur[c];
                    conv[(size_t) c] = siluf_(y);
                }
                // shift history: h0 <- h1, h1 <- h2, h2 <- cur
                std::memcpy(hist_shift.data(), h1, (size_t) ch * sizeof(float));
                std::memcpy(h0, hist_shift.data(), (size_t) ch * sizeof(float));
                std::memcpy(hist_shift.data(), h2, (size_t) ch * sizeof(float));
                std::memcpy(h1, hist_shift.data(), (size_t) ch * sizeof(float));
                std::memcpy(h2, cur, (size_t) ch * sizeof(float));

                for (int64_t hh = 0; hh < h; ++hh) { head_step(t, hh, conv.data(), qn.data(), kn.data()); }
            }
        }
        // gated RMSNorm group_size=64(=Vh), norm_before_gate=false, then wo projection
        std::vector<float> onorm((size_t) (T * dv));
        tp.parallel_for(T * h, [&](int64_t b, int64_t e) {
            for (int64_t q = b; q < e; ++q) {
                const int64_t t = q / h;
                const int64_t hh = q % h;
                const int64_t base_f = hh * v;
                float xg[64];
                double sq = 0.0;
                for (int64_t i = 0; i < v; ++i) {
                    const float vv = o_all[(size_t) (t * dv + base_f + i)] *
                                     siluf_(gate[(size_t) (t * dv + base_f + i)]);
                    xg[i] = vv;
                    sq += (double) vv * (double) vv;
                }
                const float scale = 1.0f / std::sqrt((float) (sq / (double) v) + rms_eps);
                for (int64_t i = 0; i < v; ++i) {
                    onorm[(size_t) (t * dv + base_f + i)] = (xg[i] * scale) * l.ssm_norm[(size_t) (base_f + i)];
                }
            }
        }, 1);
        matmul(l.wo, onorm.data(), dv, T, out, E);
    }

    void sparse_forward_on_kv(layer_ref & l, kv_state & ks, uint32_t seq_kv_mode, int64_t old_len, const float * x,
                              int64_t T, float * out) {
        const int64_t qdim = H * D;
        const int64_t adim = H * Vd;
        std::vector<float> q((size_t) (T * qdim));
        std::vector<float> k((size_t) (T * D));
        std::vector<float> v((size_t) (T * Vd));
        project_same_input<3>({{{l.wq, q.data(), qdim}, {l.wk, k.data(), D},
                                 {l.wv, v.data(), Vd}}}, x, E, T);

        // indexer
        std::vector<float> qin((size_t) (T * E));
        tp.parallel_for(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) {
                layer_norm_row(x + t * E, l.idx_q_norm_w.data(), l.idx_q_norm_b.data(), E, ln_eps,
                               qin.data() + t * E);
            }
        }, 1);
        std::vector<float> idx_q((size_t) (T * Ih * Id));
        matmul(l.idx_q_b, qin.data(), E, T, idx_q.data(), Ih * Id);
        std::vector<float> idx_k_raw((size_t) (T * Id));
        matmul(l.idx_k, x, E, T, idx_k_raw.data(), Id);
        std::vector<float> idx_w_raw((size_t) (T * Ih));
        matmul(l.idx_proj, x, E, T, idx_w_raw.data(), Ih);
        std::vector<float> idx_k_norm((size_t) (T * Id));
        tp.parallel_for(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) {
                layer_norm_row(idx_k_raw.data() + t * Id, l.idx_k_norm_w.data(), l.idx_k_norm_b.data(), Id, ln_eps,
                               idx_k_norm.data() + t * Id);
            }
        }, 1);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t hh = 0; hh < Ih; ++hh) {
                idx_w_raw[(size_t) (t * Ih + hh)] *= idx_scale;
            }
        }
        // append rounded K/V/indexer keys to cache
        const int64_t rows = T;
        const size_t  old_k = ks.k.size(), old_v = ks.v.size(), old_i = ks.idx_k.size();
        ks.k.resize(old_k + (size_t) (rows * D));
        ks.v.resize(old_v + (size_t) (rows * Vd));
        ks.idx_k.resize(old_i + (size_t) (rows * Id));
        for (int64_t t = 0; t < T; ++t) {
            float * kd = ks.k.data() + old_k + t * D;
            float * vd = ks.v.data() + old_v + t * Vd;
            float * id = ks.idx_k.data() + old_i + t * Id;
            std::memcpy(kd, k.data() + t * D, (size_t) D * sizeof(float));
            std::memcpy(vd, v.data() + t * Vd, (size_t) Vd * sizeof(float));
            std::memcpy(id, idx_k_norm.data() + t * Id, (size_t) Id * sizeof(float));
            round_kv_vec(seq_kv_mode, kd, D);
            round_kv_vec(seq_kv_mode, vd, Vd);
            round_kv_vec(idx_kv_mode(), id, Id);
        }
        ks.n += T;

        std::vector<float> attn_out((size_t) (T * adim), 0.0f);
        const int64_t topk = hp.idx_top_k;
        std::vector<int32_t> selected;
        std::vector<std::pair<float, int32_t>> scored;
        std::vector<float> probs;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t pos = old_len + t;  // global position of this query
            const int64_t n_vis = pos + 1;
            const int64_t n_sel = std::min<int64_t>(topk, n_vis);
            const int32_t * sel_ptr = nullptr;
            if (n_vis <= topk) {
                // all causal keys are selected; iterate directly
                selected.clear();
            } else {
                scored.resize((size_t) n_vis);
                const float * iq = idx_q.data() + t * Ih * Id;
                const float * iw = idx_w_raw.data() + t * Ih;
                for (int64_t n = 0; n < n_vis; ++n) {
                    const float * ik = ks.idx_k.data() + (size_t) n * Id;
                    float sc = 0.0f;
                    for (int64_t hh = 0; hh < Ih; ++hh) {
                        const float dot = dot_f32(iq + hh * Id, ik, Id);
                        sc += iw[hh] * (dot > 0.0f ? dot : 0.0f);
                    }
                    scored[(size_t) n] = {sc, (int32_t) n};
                }
                auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                    if (a.first != b.first) { return a.first > b.first; }
                    return a.second < b.second;
                };
                std::partial_sort(scored.begin(), scored.begin() + (ptrdiff_t) n_sel, scored.end(), cmp);
                selected.resize((size_t) n_sel);
                for (int64_t i = 0; i < n_sel; ++i) { selected[(size_t) i] = scored[(size_t) i].second; }
                sel_ptr = selected.data();
            }
            probs.resize((size_t) n_sel);
            for (int64_t hh = 0; hh < H; ++hh) {
                const float * qh = q.data() + t * qdim + hh * D;
                // scores over selected keys
                float mx = -std::numeric_limits<float>::infinity();
                for (int64_t j = 0; j < n_sel; ++j) {
                    const int64_t key = sel_ptr ? sel_ptr[j] : j;
                    const float * kh = ks.k.data() + (size_t) key * D;
                    const float s = attn_scale * dot_f32(qh, kh, D);
                    probs[(size_t) j] = s;
                    if (s > mx) { mx = s; }
                }
                double sum = 0.0;
                for (int64_t j = 0; j < n_sel; ++j) {
                    const float e = std::exp(probs[(size_t) j] - mx);
                    probs[(size_t) j] = e;
                    sum += (double) e;
                }
                const float inv = (float) (1.0 / sum);
                for (int64_t j = 0; j < n_sel; ++j) { probs[(size_t) j] *= inv; }
                float * oh = attn_out.data() + t * adim + hh * Vd;
                for (int64_t j = 0; j < n_sel; ++j) {
                    const int64_t key = sel_ptr ? sel_ptr[j] : j;
                    const float p = probs[(size_t) j];
                    const float * vk = ks.v.data() + (size_t) key * Vd;
                    for (int64_t i = 0; i < Vd; ++i) { oh[i] += p * vk[i]; }
                }
            }
        }
        matmul(l.wo, attn_out.data(), adim, T, out, E);
    }

    void sparse_forward(layer_ref & l, seq_state & st, int64_t old_len, const float * x, int64_t T, float * out) {
        sparse_forward_on_kv(l, st.kv[(size_t) l.sparse_index], st.kv_mode, old_len, x, T, out);
    }

    void moe_forward(layer_ref & l, const float * ffn_in, const float * shortcut_norm, int64_t T, float * out) {
        const int64_t n_exp = hp.n_expert;
        const int64_t k = hp.n_expert_used;
        // router logits
        std::vector<float> logits((size_t) (T * n_exp));
        matmul(l.ffn_gate_inp, shortcut_norm, E, T, logits.data(), n_exp);
        std::vector<int32_t> ids((size_t) (T * k));
        std::vector<float> wts((size_t) (T * k));
        std::vector<int32_t> ord((size_t) n_exp);
        std::vector<float> scores((size_t) n_exp), keys((size_t) n_exp);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t e = 0; e < n_exp; ++e) {
                scores[(size_t) e] = sigmoidf_(logits[(size_t) (t * n_exp + e)]);
                const float base = hp.router_bias_space == "logit"
                                       ? logits[(size_t) (t * n_exp + e)]
                                       : scores[(size_t) e];
                float key = base + (e < (int64_t) l.router_bias.size() ? l.router_bias[(size_t) e] : 0.0f);
                if (std::isnan(key)) { key = std::numeric_limits<float>::infinity(); }
                keys[(size_t) e] = key;
                ord[(size_t) e] = (int32_t) e;
            }
            std::partial_sort(ord.begin(), ord.begin() + (ptrdiff_t) k, ord.end(),
                              [&](int32_t a, int32_t b) {
                                  if (keys[(size_t) a] != keys[(size_t) b]) {
                                      return keys[(size_t) a] > keys[(size_t) b];
                                  }
                                  return a < b;
                              });
            double sum = 0.0;
            for (int64_t j = 0; j < k; ++j) {
                ids[(size_t) (t * k + j)] = ord[(size_t) j];
                const float w = scores[(size_t) ord[(size_t) j]];
                wts[(size_t) (t * k + j)] = w;
                sum += (double) w;
            }
            const float norm = sum > 0.0 ? (float) (1.0 / sum) * hp.expert_weights_scale : 0.0f;
            for (int64_t j = 0; j < k; ++j) { wts[(size_t) (t * k + j)] *= norm; }
        }
        std::vector<float> latent((size_t) (T * L));
        matmul(l.ffn_latent_down, shortcut_norm, E, T, latent.data(), L);
        std::vector<float> routed((size_t) (T * L), 0.0f);
        bool routed_on_device = false;
        if (opt.exl3 && l.t->ffn_up_exps->ex && l.t->ffn_down_exps->ex &&
            !l.t->ffn_up_exps->perm && !l.t->ffn_down_exps->perm) {
            const timer timed(phase ? &phase->routed : nullptr);
            routed_on_device = opt.exl3->routed(l.t->ffn_up_exps->ex, l.t->ffn_down_exps->ex, (int) n_exp,
                                               latent.data(), (int) T, (int) k, ids.data(), wts.data(), routed.data());
        }
        if (!routed_on_device) {
            // group slots by expert
            std::vector<std::vector<std::pair<int64_t, float>>> buckets((size_t) n_exp);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t j = 0; j < k; ++j) {
                    const int32_t e = ids[(size_t) (t * k + j)];
                    buckets[(size_t) e].emplace_back(t, wts[(size_t) (t * k + j)]);
                }
            }
            std::vector<float> xb, yb, zb;
            for (int64_t e = 0; e < n_exp; ++e) {
                auto & slots = buckets[(size_t) e];
                if (slots.empty()) { continue; }
                const int64_t nb = (int64_t) slots.size();
                xb.resize((size_t) (nb * L));
                for (int64_t i = 0; i < nb; ++i) {
                    const int64_t t = slots[(size_t) i].first;
                    std::memcpy(xb.data() + i * L, latent.data() + t * L, (size_t) L * sizeof(float));
                }
                const wmat w1 = wmat_of(*l.t->ffn_up_exps, e);
                const wmat w2 = wmat_of(*l.t->ffn_down_exps, e);
                yb.resize((size_t) (nb * Fx));
                matmul(w1, xb.data(), L, nb, yb.data(), Fx);
                for (float & z : yb) { z = clamped_relu2f_(z, 16.0f); }
                zb.resize((size_t) (nb * L));
                matmul(w2, yb.data(), Fx, nb, zb.data(), L);
                for (int64_t i = 0; i < nb; ++i) {
                    const int64_t t = slots[(size_t) i].first;
                    const float w = slots[(size_t) i].second;
                    float * dst = routed.data() + t * L;
                    const float * src = zb.data() + i * L;
                    for (int64_t d = 0; d < L; ++d) { dst[d] += w * src[d]; }
                }
            }
        }
        std::vector<float> routed_norm((size_t) (T * L));
        rms_norm_rows_t(routed.data(), l.ffn_routed_norm, T, L, routed_norm.data());
        std::vector<float> routed_out((size_t) (T * E));
        matmul(l.ffn_latent_up, routed_norm.data(), L, T, routed_out.data(), E);
        // shared expert
        std::vector<float> sh_pre((size_t) (T * Fx));
        matmul(l.ffn_up_shexp, ffn_in, E, T, sh_pre.data(), Fx);
        for (float & z : sh_pre) { z = clamped_relu2f_(z, 16.0f); }
        std::vector<float> sh_out((size_t) (T * E));
        matmul(l.ffn_down_shexp, sh_pre.data(), Fx, T, sh_out.data(), E);
        for (int64_t i = 0; i < T * E; ++i) { out[i] = routed_out[(size_t) i] + sh_out[(size_t) i]; }
    }

    void rms_norm_rows_t(const float * x, const vecf & w, int64_t T, int64_t n, float * y) {
        tp.parallel_for(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) {
                rms_norm_row(x + t * n, w.data(), n, rms_eps, y + t * n);
            }
        }, 1);
    }

    void mtp_forward_rows(seq_state & st, const int32_t * tokens, const float * embd, const float * h_in, int64_t T,
                          float * h_out, float * logits_out) {
        if (T <= 0) { return; }
        layer_ref & l = layers[hp.n_layer];
        std::vector<float> e((size_t) (T * E));
        if (embd) {
            std::memcpy(e.data(), embd, (size_t) (T * E) * sizeof(float));
        } else {
            const wmat emb = wmat_of(*(m.mtp_token_embd ? m.mtp_token_embd : m.token_embd));
            for (int64_t t = 0; t < T; ++t) { decode_row(emb, tokens[t], e.data() + t * E); }
        }
        std::vector<float> en((size_t) (T * E)), hn((size_t) (T * E));
        rms_norm_rows(e.data(), l.nextn_enorm, T, en.data());
        rms_norm_rows(h_in, l.nextn_hnorm, T, hn.data());
        std::vector<float> cat((size_t) (T * 2 * E));
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(cat.data() + t * 2 * E, en.data() + t * E, (size_t) E * sizeof(float));
            std::memcpy(cat.data() + t * 2 * E + E, hn.data() + t * E, (size_t) E * sizeof(float));
        }
        std::vector<float> res((size_t) (T * E));
        matmul(l.nextn_eh_proj, cat.data(), 2 * E, T, res.data(), E);
        std::vector<float> shortcut_in;
        if (l.ffn == ffn_kind::moe) { shortcut_in = res; }
        std::vector<float> normed_attn((size_t) (T * E)), attn_out((size_t) (T * E));
        rms_norm_rows(res.data(), l.attn_norm, T, normed_attn.data());
        sparse_forward_on_kv(l, st.mtp_kv, st.kv_mode, st.mtp_kv.n, normed_attn.data(), T, attn_out.data());
        for (int64_t i = 0; i < T * E; ++i) { res[(size_t) i] += attn_out[(size_t) i]; }
        if (l.ffn != ffn_kind::none) {
            std::vector<float> normed_ffn((size_t) (T * E)), ffn_out((size_t) (T * E));
            rms_norm_rows(res.data(), l.ffn_norm, T, normed_ffn.data());
            if (l.ffn == ffn_kind::dense) {
                const int64_t F = hp.n_ff[hp.n_layer];
                std::vector<float> act((size_t) (T * F));
                matmul(l.ffn_up, normed_ffn.data(), E, T, act.data(), F);
                for (int64_t i = 0; i < T * F; ++i) { act[(size_t) i] = clamped_relu2f_(act[(size_t) i], 16.0f); }
                matmul(l.ffn_down, act.data(), F, T, ffn_out.data(), E);
            } else {
                std::vector<float> shortcut_norm((size_t) (T * E));
                rms_norm_rows(shortcut_in.data(), l.ffn_pre_exp_norm, T, shortcut_norm.data());
                moe_forward(l, normed_ffn.data(), shortcut_norm.data(), T, ffn_out.data());
            }
            for (int64_t i = 0; i < T * E; ++i) { res[(size_t) i] += ffn_out[(size_t) i]; }
        }
        std::vector<float> out_h((size_t) (T * E));
        rms_norm_rows(res.data(), l.nextn_norm, T, out_h.data());
        if (h_out) { std::memcpy(h_out, out_h.data(), (size_t) (T * E) * sizeof(float)); }
        if (logits_out) {
            const wmat outw = wmat_of(*(m.mtp_output ? m.mtp_output : m.output));
            for (int64_t t = 0; t < T; ++t) {
                matmul(outw, out_h.data() + t * E, E, 1, logits_out + t * hp.n_vocab, hp.n_vocab);
            }
        }
    }

    void forward_one(seq_state & st, const int32_t * tokens, const float * embd, int64_t T, ref_logits want,
                     std::vector<float> & logits_out, bool ablate) {
        if (T <= 0) { return; }
        if (kv_auto && st.kv_mode == T_F16 && st.len + T > kv_switch) {
            if (st.len < kv_switch) {
                const int64_t t1 = kv_switch - st.len;
                const int64_t t2 = T - t1;
                std::vector<float> l1, l2;
                forward_one(st, tokens, embd, t1, want == ref_logits::all ? ref_logits::all : ref_logits::none, l1, ablate);
                convert_seq_f16_to_q8(st);
                forward_one(st, tokens ? tokens + t1 : nullptr, embd ? embd + t1 * E : nullptr, t2, want, l2, ablate);
                if (want == ref_logits::all) {
                    logits_out.swap(l1);
                    logits_out.insert(logits_out.end(), l2.begin(), l2.end());
                } else if (want == ref_logits::last) {
                    logits_out.swap(l2);
                }
                return;
            }
            convert_seq_f16_to_q8(st);
        }
        phase = profiling ? &profile[T > 1 ? 1 : 0] : nullptr;
        if (phase) { phase->tokens += T; }
        const timer total_time(phase ? &phase->total : nullptr);
        const bool capturing = ablate && ablate_capture_on();
        const ablate_capture_mode cap_mode = capturing ? ablate_capture_get_mode() : ablate_capture_mode::writes;
        const bool do_ablate = ablate && !capturing && ablate_tbl.n_embd == (int32_t) E &&
                               ablate_tbl.scale.size() == hp.n_layer;
        const int64_t old_len = st.len;
        if (mtp_ok) {
            truncate_kv(st.mtp_kv, std::max<int64_t>(0, old_len - 1));
        }
        vecf prev_h = st.last_h;
        // embeddings
        std::vector<float> streams((size_t) (T * S * E));
        if (embd) {
            for (int64_t t = 0; t < T; ++t) {
                const float * rowp = embd + t * E;
                for (int64_t s = 0; s < S; ++s) {
                    std::memcpy(streams.data() + (t * S + s) * E, rowp, (size_t) E * sizeof(float));
                }
            }
        } else {
            const wmat emb = wmat_of(*m.token_embd);
            std::vector<float> row((size_t) E);
            for (int64_t t = 0; t < T; ++t) {
                decode_row(emb, tokens[t], row.data());
                for (int64_t s = 0; s < S; ++s) {
                    std::memcpy(streams.data() + (t * S + s) * E, row.data(), (size_t) E * sizeof(float));
                }
            }
        }
        std::vector<float> x((size_t) (T * E));
        std::vector<float> shortcut((size_t) (T * E));
        std::vector<float> mixer_out((size_t) (T * E));
        std::vector<float> ffn_in((size_t) (T * E));
        std::vector<float> ffn_out((size_t) (T * E));
        std::vector<float> act((size_t) (T * std::max<int64_t>(Fx, hp.n_ff.empty() ? 0 : *std::max_element(hp.n_ff.begin(), hp.n_ff.end()))));

        std::vector<float> cap_row;
        if (capturing) { cap_row.assign((size_t) E, 0.0f); }
        auto capture_streams = [&](const vecf * factors) {
            const float * stm = streams.data() + (size_t) (T - 1) * (size_t) S * (size_t) E;
            if (factors != nullptr && (int64_t) factors->size() == S) {
                for (int64_t i = 0; i < E; ++i) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < S; ++s) { acc += (*factors)[(size_t) s] * stm[(size_t) s * (size_t) E + (size_t) i]; }
                    cap_row[(size_t) i] = acc;
                }
            } else {
                const float inv_s = 1.0f / (float) S;
                for (int64_t i = 0; i < E; ++i) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < S; ++s) { acc += stm[(size_t) s * (size_t) E + (size_t) i]; }
                    cap_row[(size_t) i] = acc * inv_s;
                }
            }
            ablate_capture_record(T, cap_row.data(), E);
        };

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            layer_ref & l = layers[il];
            if (capturing && cap_mode != ablate_capture_mode::writes) {
                capture_streams(cap_mode == ablate_capture_mode::read ? &l.hc_attn_read : nullptr);
            }
            // attention read
            wide_read(streams.data(), T, l.hc_attn_read, l.attn_norm, x.data());
            if (l.ffn == ffn_kind::moe) {
                // shortcut read from the pre-attention streams
                wide_read(streams.data(), T, l.hc_moe_read, l.ffn_pre_exp_norm, shortcut.data());
            }
            if (l.mixer == mixer_kind::gdp) {
                const timer timed(phase ? &phase->gdp : nullptr);
                gdp_forward(l, st, 0, x.data(), T, mixer_out.data());
            } else {
                const timer timed(phase ? &phase->mqa : nullptr);
                sparse_forward(l, st, old_len, x.data(), T, mixer_out.data());
            }
            if (capturing && cap_mode == ablate_capture_mode::writes) {
                ablate_capture_record(T, mixer_out.data() + (size_t) (T - 1) * (size_t) E, E);
            } else if (do_ablate) {
                steer_rows(ablate_tbl, (int64_t) il, mixer_out.data(), T, E);
            }
            wide_write(streams.data(), T, l.hc_attn_ret, l.hc_attn_write, mixer_out.data());
            if (capturing && cap_mode != ablate_capture_mode::writes) {
                capture_streams((cap_mode == ablate_capture_mode::read && l.ffn != ffn_kind::none)
                                    ? &l.hc_ffn_read
                                    : nullptr);
            }
            if (l.ffn != ffn_kind::none) {
                const timer timed(phase ? &phase->ffn : nullptr);
                wide_read(streams.data(), T, l.hc_ffn_read, l.ffn_norm, ffn_in.data());
                if (l.ffn == ffn_kind::dense) {
                    const int64_t F = hp.n_ff[il];
                    matmul(l.ffn_up, ffn_in.data(), E, T, act.data(), F);
                    for (int64_t i = 0; i < T * F; ++i) { act[(size_t) i] = clamped_relu2f_(act[(size_t) i], 16.0f); }
                    matmul(l.ffn_down, act.data(), F, T, ffn_out.data(), E);
                } else {
                    moe_forward(l, ffn_in.data(), shortcut.data(), T, ffn_out.data());
                }
                if (capturing && cap_mode == ablate_capture_mode::writes) {
                    ablate_capture_record(T, ffn_out.data() + (size_t) (T - 1) * (size_t) E, E);
                } else if (do_ablate) {
                    steer_rows(ablate_tbl, (int64_t) il, ffn_out.data(), T, E);
                }
                wide_write(streams.data(), T, l.hc_ffn_ret, l.hc_ffn_write, ffn_out.data());
            } else if (capturing && cap_mode == ablate_capture_mode::writes) {
                std::fill(cap_row.begin(), cap_row.end(), 0.0f);
                ablate_capture_record(T, cap_row.data(), E);
            }
        }
        st.len += T;

        if (want == ref_logits::none && !mtp_ok) { return; }
        // final readout + norm
        std::vector<float> final_mixed((size_t) (T * E));
        tp.parallel_for(T, [&](int64_t b, int64_t e) {
            for (int64_t t = b; t < e; ++t) {
                const float * stm = streams.data() + t * S * E;
                float * dst = final_mixed.data() + t * E;
                for (int64_t i = 0; i < E; ++i) {
                    float acc = 0.0f;
                    for (int64_t s = 0; s < S; ++s) { acc += hc_head_read[(size_t) s] * stm[s * E + i]; }
                    dst[i] = acc;
                }
            }
        }, 1);
        std::vector<float> hidden((size_t) (T * E));
        rms_norm_rows(final_mixed.data(), output_norm, T, hidden.data());

        if (want != ref_logits::none) {
            const int64_t r0 = want == ref_logits::last ? T - 1 : 0;
            const int64_t r1 = T;
            const int64_t n_rows = r1 - r0;
            const wmat outw = wmat_of(*m.output);
            logits_out.resize((size_t) (n_rows * hp.n_vocab));
            for (int64_t r = r0; r < r1; ++r) {
                matmul(outw, hidden.data() + r * E, E, 1, logits_out.data() + (r - r0) * hp.n_vocab, hp.n_vocab);
            }
        }

        if (mtp_ok) {
            st.last_h.assign(hidden.end() - E, hidden.end());
            if (old_len == 0) {
                if (T > 1) {
                    mtp_forward_rows(st, tokens ? tokens + 1 : nullptr, embd ? embd + E : nullptr,
                                     hidden.data(), T - 1, nullptr, nullptr);
                }
            } else {
                vecf h_in((size_t) (T * E));
                std::memcpy(h_in.data(), prev_h.data(), (size_t) E * sizeof(float));
                if (T > 1) {
                    std::memcpy(h_in.data() + E, hidden.data(), (size_t) ((T - 1) * E) * sizeof(float));
                }
                mtp_forward_rows(st, tokens, embd, h_in.data(), T, nullptr, nullptr);
            }
        }
    }
};

ref_engine::ref_engine(const model & m, const ref_options & opt) : p_(new impl(m, opt)) {}
ref_engine::~ref_engine() = default;

const model & ref_engine::mdl() const { return p_->m; }
const hparams & ref_engine::hp() const { return p_->hp; }
uint32_t ref_engine::n_vocab() const { return (uint32_t) p_->hp.n_vocab; }
uint32_t ref_engine::n_embd() const { return (uint32_t) p_->E; }
int ref_engine::n_threads() const { return p_->tp.size(); }

int32_t ref_engine::seq_new() {
    size_t id = 0;
    while (id < p_->seqs.size() && p_->seqs[id]) { ++id; }
    if (id == p_->seqs.size()) { p_->seqs.emplace_back(); }
    std::unique_ptr<impl::seq_state> st(new impl::seq_state());
    p_->init_state(*st);
    p_->seqs[id] = std::move(st);
    return (int32_t) id;
}
void ref_engine::seq_free(int32_t seq) {
    p_->get(seq);
    p_->seqs[(size_t) seq].reset();
}
void ref_engine::seq_clear(int32_t seq) { p_->init_state(p_->get(seq)); }
void ref_engine::seq_copy(int32_t src, int32_t dst) {
    const auto & s = p_->get(src);
    auto & d = p_->get(dst);
    if (&s != &d) { d = s; }
}
bool ref_engine::seq_exists(int32_t seq) const {
    return seq >= 0 && (size_t) seq < p_->seqs.size() && p_->seqs[(size_t) seq] != nullptr;
}
int64_t ref_engine::seq_n_tokens(int32_t seq) const { return p_->get(seq).len; }
int32_t ref_engine::seq_pos_max(int32_t seq) const { return (int32_t) (p_->get(seq).len - 1); }

std::vector<uint8_t> ref_engine::seq_save(int32_t seq) const {
    const impl & P = *p_;
    const impl::seq_state & st = P.get(seq);
    std::vector<uint8_t> out;
    writer w{out};
    w.u32(k_state_magic);
    w.u32(k_state_version);
    w.u64((uint64_t) P.E); w.u64((uint64_t) P.S); w.u64((uint64_t) P.hp.n_layer);
    w.u64((uint64_t) P.n_gdp); w.u64((uint64_t) P.n_sparse);
    w.u64((uint64_t) P.G); w.u64((uint64_t) P.K); w.u64((uint64_t) P.Vh); w.u64((uint64_t) P.D); w.u64((uint64_t) P.Id);
    w.u32(st.kv_mode);
    w.u32(P.mtp_ok ? 1u : 0u);
    w.u64((uint64_t) st.len);
    for (const auto & g : st.gdp) {
        w.f32v(g.conv_hist);
        w.f32v(g.s);
    }
    for (const auto & kv : st.kv) {
        w.u64((uint64_t) kv.n);
        w.f32v(kv.k);
        w.f32v(kv.v);
        w.f32v(kv.idx_k);
    }
    if (P.mtp_ok) {
        w.f32v(st.last_h);
        const int64_t mn = std::max<int64_t>(0, st.len - 1);
        w.u64((uint64_t) mn);
        auto push_prefix = [&](const vecf & v, int64_t stride) {
            const uint64_t cnt = (uint64_t) (mn * stride);
            w.u64(cnt);
            if (cnt) { w.bytes(v.data(), (size_t) cnt * sizeof(float)); }
        };
        push_prefix(st.mtp_kv.k, P.D);
        push_prefix(st.mtp_kv.v, P.Vd);
        push_prefix(st.mtp_kv.idx_k, P.Id);
    }
    return out;
}

void ref_engine::seq_load(int32_t seq, const void * data, size_t n_bytes) {
    impl & P = *p_;
    P.get(seq);
    if (!data && n_bytes) { throw error("sequence state: no data"); }
    reader r{(const uint8_t *) data, n_bytes};
    if (r.u32() != k_state_magic) { throw error("sequence state: not a state of this engine"); }
    if (r.u32() != k_state_version) { throw error("sequence state: unsupported version"); }
    const uint64_t geo[] = {(uint64_t) P.E, (uint64_t) P.S, (uint64_t) P.hp.n_layer, (uint64_t) P.n_gdp,
                            (uint64_t) P.n_sparse, (uint64_t) P.G, (uint64_t) P.K, (uint64_t) P.Vh,
                            (uint64_t) P.D, (uint64_t) P.Id};
    for (uint64_t g : geo) {
        if (r.u64() != g) { throw error("sequence state: saved for a model of another geometry"); }
    }
    const uint32_t saved_kv = r.u32();
    if (P.kv_auto) {
        if (saved_kv != T_F16 && saved_kv != T_Q8_0) {
            throw error("sequence state: saved with another KV type");
        }
    } else if (saved_kv != P.kv_type) {
        throw error("sequence state: saved with another KV type");
    }
    if (r.u32() != (P.mtp_ok ? 1u : 0u)) {
        throw error("sequence state: saved with MTP " + std::string(P.mtp_ok ? "off" : "on"));
    }
    const uint64_t len = r.u64();
    if (len > (uint64_t) INT32_MAX) { throw error("sequence state: invalid sequence length"); }
    impl::seq_state st;
    P.init_state(st);
    st.len = (int64_t) len;
    st.kv_mode = saved_kv;
    const uint64_t ch = (uint64_t) P.hp.gdp_channels();
    for (auto & g : st.gdp) {
        r.f32v(g.conv_hist, 3 * ch);
        r.f32v(g.s, (uint64_t) (P.G * P.Vh * P.K));
    }
    for (auto & kv : st.kv) {
        kv.n = (int64_t) r.u64();
        if (kv.n != (int64_t) len) { throw error("sequence state: K/V length differs from the cell count"); }
        r.f32v(kv.k, len * (uint64_t) P.D);
        r.f32v(kv.v, len * (uint64_t) P.Vd);
        r.f32v(kv.idx_k, len * (uint64_t) P.Id);
    }
    if (P.mtp_ok) {
        r.f32v(st.last_h, (uint64_t) P.E);
        const uint64_t mn = r.u64();
        const uint64_t want_mn = len > 0 ? len - 1 : 0;
        if (mn != want_mn) { throw error("sequence state: MTP K/V length mismatch"); }
        st.mtp_kv.n = (int64_t) mn;
        r.f32v(st.mtp_kv.k, mn * (uint64_t) P.D);
        r.f32v(st.mtp_kv.v, mn * (uint64_t) P.Vd);
        r.f32v(st.mtp_kv.idx_k, mn * (uint64_t) P.Id);
    }
    if (r.off != r.n) { throw error("sequence state: trailing bytes"); }
    P.seqs[(size_t) seq].reset(new impl::seq_state(std::move(st)));
}

std::vector<uint8_t> ref_engine::seq_save_fixed(int32_t seq) const {
    const impl & P = *p_;
    const impl::seq_state & st = P.get(seq);
    std::vector<uint8_t> out;
    writer w{out};
    w.u32(k_fixed_magic);
    w.u32(k_fixed_version);
    w.u64((uint64_t) P.E); w.u64((uint64_t) P.S); w.u64((uint64_t) P.hp.n_layer);
    w.u64((uint64_t) P.n_gdp); w.u64((uint64_t) P.n_sparse);
    w.u64((uint64_t) P.G); w.u64((uint64_t) P.K); w.u64((uint64_t) P.Vh); w.u64((uint64_t) P.D); w.u64((uint64_t) P.Id);
    w.u32(st.kv_mode);
    w.u32(P.mtp_ok ? 1u : 0u);
    w.u64((uint64_t) st.len);
    for (const auto & g : st.gdp) {
        w.f32v(g.conv_hist);
        w.f32v(g.s);
    }
    if (P.mtp_ok) {
        w.f32v(st.last_h);
    }
    return out;
}

int64_t ref_engine::fixed_n_tokens(const void * data, size_t n_bytes) const {
    const impl & P = *p_;
    if (!data && n_bytes) { throw error("restore point: no data"); }
    reader r{(const uint8_t *) data, n_bytes};
    if (r.u32() != k_fixed_magic) { throw error("restore point: not a restore point of this engine"); }
    if (r.u32() != k_fixed_version) { throw error("restore point: unsupported version"); }
    const uint64_t geo[] = {(uint64_t) P.E, (uint64_t) P.S, (uint64_t) P.hp.n_layer, (uint64_t) P.n_gdp,
                            (uint64_t) P.n_sparse, (uint64_t) P.G, (uint64_t) P.K, (uint64_t) P.Vh,
                            (uint64_t) P.D, (uint64_t) P.Id};
    for (uint64_t g : geo) {
        if (r.u64() != g) { throw error("restore point: saved for a model of another geometry"); }
    }
    const uint32_t saved_kv = r.u32();
    if (P.kv_auto) {
        if (saved_kv != T_F16 && saved_kv != T_Q8_0) {
            throw error("restore point: saved with another KV type");
        }
    } else if (saved_kv != P.kv_type) {
        throw error("restore point: saved with another KV type");
    }
    if (r.u32() != (P.mtp_ok ? 1u : 0u)) {
        throw error("restore point: saved with MTP " + std::string(P.mtp_ok ? "off" : "on"));
    }
    const uint64_t len = r.u64();
    if (len > (uint64_t) std::numeric_limits<int32_t>::max()) { throw error("restore point: length out of range"); }
    const uint64_t ch = (uint64_t) P.hp.gdp_channels();
    for (uint32_t i = 0; i < P.n_gdp; ++i) {
        const uint64_t a = r.u64();
        if (a != 3 * ch) { throw error("restore point: unexpected buffer size"); }
        if (a > (uint64_t) (r.n - r.off) / 4) { throw error("restore point: truncated data"); }
        r.off += (size_t) a * 4;
        const uint64_t b = r.u64();
        if (b != (uint64_t) (P.G * P.Vh * P.K)) { throw error("restore point: unexpected buffer size"); }
        if (b > (uint64_t) (r.n - r.off) / 4) { throw error("restore point: truncated data"); }
        r.off += (size_t) b * 4;
    }
    if (P.mtp_ok) {
        const uint64_t hlen = r.u64();
        if (hlen != (uint64_t) P.E) { throw error("restore point: unexpected last_h size"); }
        if (hlen > (uint64_t) (r.n - r.off) / 4) { throw error("restore point: truncated data"); }
        r.off += (size_t) hlen * 4;
    }
    if (r.off != r.n) { throw error("restore point: trailing bytes"); }
    return (int64_t) len;
}

void ref_engine::seq_cut_load(int32_t seq, const void * data, size_t n_bytes) {
    impl & P = *p_;
    impl::seq_state & dst = P.get(seq);
    const int64_t saved_len = fixed_n_tokens(data, n_bytes);
    if (saved_len < 0) { throw error("restore point: negative length"); }
    if (dst.len < saved_len) {
        throw error("restore cut: the sequence holds fewer inputs than the restore point");
    }
    reader r{(const uint8_t *) data, n_bytes};
    r.u32(); r.u32();
    for (int i = 0; i < 10; ++i) { r.u64(); }
    const uint32_t saved_kv = r.u32();
    r.u32();
    const uint64_t len = r.u64();
    if (len > (uint64_t) INT32_MAX) { throw error("sequence state: invalid sequence length"); }
    if (P.kv_auto && dst.kv_mode == T_F16 && saved_kv == T_Q8_0) {
        P.convert_seq_f16_to_q8(dst);
    }
    impl::seq_state st;
    P.init_state(st);
    st.len = (int64_t) len;
    const uint64_t ch = (uint64_t) P.hp.gdp_channels();
    for (uint32_t i = 0; i < P.n_gdp; ++i) {
        r.f32v(st.gdp[i].conv_hist, 3 * ch);
        r.f32v(st.gdp[i].s, (uint64_t) (P.G * P.Vh * P.K));
    }
    if (P.mtp_ok) {
        r.f32v(dst.last_h, (uint64_t) P.E);
        P.truncate_kv(dst.mtp_kv, std::max<int64_t>(0, saved_len - 1));
    }
    // truncate the cuttable caches to the saved length
    for (auto & kv : dst.kv) {
        kv.n = saved_len;
        kv.k.resize((size_t) (saved_len * P.D));
        kv.v.resize((size_t) (saved_len * P.Vd));
        kv.idx_k.resize((size_t) (saved_len * P.Id));
    }
    dst.len = saved_len;
    dst.gdp = std::move(st.gdp);
}

void ref_engine::set_ablate(const steer_table & table) {
    if (table.kind != steer_kind::ablation || table.n_embd != (int32_t) p_->E ||
        table.scale.size() != p_->hp.n_layer ||
        table.dir.size() != (size_t) p_->hp.n_layer * (size_t) p_->E) {
        throw error("ref_engine: invalid ablation steer_table shape");
    }
    p_->ablate_tbl = table;
}

void ref_engine::clear_ablate() {
    p_->ablate_tbl = steer_table{};
}

void ref_engine::forward(const std::vector<ref_span> & spans, ref_output * out) {
    if (out) { out->logits.clear(); }
    for (const ref_span & sp : spans) {
        impl::seq_state & st = p_->get(sp.seq);
        if (sp.n < 0) { throw error("forward: negative token count"); }
        if (sp.tokens && sp.embd) { throw error("forward: both tokens and embd given"); }
        if (sp.n > 0 && !sp.tokens && !sp.embd) { throw error("forward: no tokens or embeddings"); }
        if (sp.tokens) {
            for (int64_t i = 0; i < sp.n; ++i) {
                const int32_t tok = sp.tokens[i];
                if (tok < 0 || (uint32_t) tok >= p_->hp.n_vocab) {
                    throw error("forward: token id " + std::to_string(tok) + " is outside the vocabulary");
                }
            }
        }
        std::vector<float> rows;
        p_->forward_one(st, sp.tokens, sp.embd, sp.n, sp.logits, rows, sp.ablate);
        if (out && sp.logits != ref_logits::none) { out->logits.push_back(std::move(rows)); }
    }
}

std::vector<float> ref_engine::forward_tokens(int32_t seq, const std::vector<int32_t> & tokens, ref_logits logits) {
    ref_span sp;
    sp.seq = seq;
    sp.n = (int64_t) tokens.size();
    sp.tokens = tokens.data();
    sp.logits = logits;
    ref_output out;
    forward({sp}, logits == ref_logits::none ? nullptr : &out);
    if (out.logits.empty()) { return {}; }
    return out.logits[0];
}

bool ref_engine::mtp_enabled() const { return p_->mtp_ok; }

std::vector<float> ref_engine::last_hidden(int32_t seq) const { return p_->get(seq).last_h; }

void ref_engine::mtp_step(int32_t seq, int32_t token, const float * h_in, float * logits_out, float * h_out) {
    impl & P = *p_;
    if (!P.mtp_ok) { throw error("ref_engine: MTP is not enabled"); }
    impl::seq_state & st = P.get(seq);
    if (token < 0 || (uint32_t) token >= P.hp.n_vocab) {
        throw error("ref_engine::mtp_step: token " + std::to_string(token) + " is outside the vocabulary");
    }
    if (!h_in) { throw error("ref_engine::mtp_step: no hidden state"); }
    P.mtp_forward_rows(st, &token, nullptr, h_in, 1, h_out, logits_out);
}

void ref_engine::mtp_rollback(int32_t seq, int64_t n_keep) {
    impl & P = *p_;
    if (!P.mtp_ok) { throw error("ref_engine: MTP is not enabled"); }
    P.truncate_kv(P.get(seq).mtp_kv, n_keep);
}

int32_t ref_engine::mtp_draft(int32_t seq, int32_t last, int32_t n_max, float p_min,
                              std::vector<int32_t> & tokens_out, std::vector<float> & p_out) {
    tokens_out.clear();
    p_out.clear();
    impl & P = *p_;
    if (!P.mtp_ok || n_max <= 0) { return 0; }
    impl::seq_state & st = P.get(seq);
    if (st.len <= 0) { throw error("draft: sequence is empty"); }
    if (last < 0 || (uint32_t) last >= P.hp.n_vocab) {
        throw error("draft: token " + std::to_string(last) + " is outside the vocabulary");
    }
    const int64_t n_keep = std::max<int64_t>(0, st.len - 1);
    P.truncate_kv(st.mtp_kv, n_keep);
    vecf h = st.last_h, h_next((size_t) P.E), lg((size_t) P.hp.n_vocab);
    int32_t tok = last;
    try {
        for (int32_t i = 0; i < n_max; ++i) {
            P.mtp_forward_rows(st, &tok, nullptr, h.data(), 1, h_next.data(), lg.data());
            int32_t best = 0;
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0; v < P.hp.n_vocab; ++v) {
                const float x = lg[(size_t) v];
                if (std::isfinite(x) && x > mx) { mx = x; best = (int32_t) v; }
            }
            if (!std::isfinite(mx)) { break; }
            double sum = 0.0;
            for (uint32_t v = 0; v < P.hp.n_vocab; ++v) {
                const float x = lg[(size_t) v];
                if (std::isfinite(x)) { sum += std::exp((double) (x - mx)); }
            }
            const float p_top = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
            if (p_top < p_min) { break; }
            tokens_out.push_back(best);
            p_out.push_back(p_top);
            tok = best;
            h.swap(h_next);
        }
    } catch (...) {
        P.truncate_kv(st.mtp_kv, n_keep);
        throw;
    }
    P.truncate_kv(st.mtp_kv, n_keep);
    return (int32_t) tokens_out.size();
}

bool ref_engine::mtp_draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row_out, float & p_top) {
    row_out.clear();
    p_top = 0.0f;
    impl & P = *p_;
    if (!P.mtp_ok) { return false; }
    impl::seq_state & st = P.get(seq);
    if (st.len <= 0) { return false; }
    if (last < 0 || (uint32_t) last >= P.hp.n_vocab) {
        throw error("draft_row: token " + std::to_string(last) + " is outside the vocabulary");
    }
    if (first) {
        P.truncate_kv(st.mtp_kv, std::max<int64_t>(0, st.len - 1));
        st.draft_h = st.last_h;
    }
    row_out.resize((size_t) P.hp.n_vocab);
    vecf h_next((size_t) P.E);
    P.mtp_forward_rows(st, &last, nullptr, st.draft_h.data(), 1, h_next.data(), row_out.data());
    st.draft_h.swap(h_next);
    float mx = -std::numeric_limits<float>::infinity();
    for (float x : row_out) {
        if (std::isfinite(x) && x > mx) { mx = x; }
    }
    if (!std::isfinite(mx)) {
        row_out.clear();
        return false;
    }
    double sum = 0.0;
    for (float x : row_out) {
        if (std::isfinite(x)) { sum += std::exp((double) (x - mx)); }
    }
    p_top = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
    return true;
}

uint64_t ref_engine::state_per_seq_bytes() const {
    const impl & P = *p_;
    return (uint64_t) P.n_gdp * (uint64_t) (3 * (int64_t) P.hp.gdp_channels() + P.G * P.Vh * P.K) * sizeof(float) +
           (P.mtp_ok ? (uint64_t) P.E * sizeof(float) : 0ull);
}
uint64_t ref_engine::kv_per_input_bytes() const {
    const impl & P = *p_;
    return (uint64_t) (P.n_sparse + (P.mtp_ok ? 1u : 0u)) * (uint64_t) (P.D + P.Vd + P.Id) * sizeof(float);
}

}  // namespace nc
