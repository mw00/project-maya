// CPU verification harness for Chunk-Parallel Gated Delta Product (GDP) WY / UT transform
// Compares:
//   1. Exact recurrent FP32 GDP (matching nc_ref.cpp & nc_gpu_backend.cu)
//   2. Chunk-parallel WY GDP (C_T = 16 tokens, M = 48 micro-steps) in pure FP32
//   3. Chunk-parallel WY GDP with per-row power-of-2 scaled FP16 GEMMs (simulating TC FP16->FP32)
//   4. Chunk-parallel WY GDP with BF16 GEMMs (simulating RDNA BF16 WMMA->FP32)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float softplus_f(float x) { return x > 20.0f ? x : std::log1pf(std::exp(x)); }

// IEEE-754 float -> round-to-nearest-even FP16 -> float
static inline float round_fp16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((u >> 23) & 0xffu) - 127;
    uint32_t mant = u & 0x7fffffu;
    uint16_t h;
    if (exp > 15) {
        h = (uint16_t) (sign | 0x7bffu);
    } else if (exp < -14) {
        if (exp < -24) {
            h = (uint16_t) sign;
        } else {
            uint32_t m = (mant | 0x800000u) >> (uint32_t) (-14 - exp + 13);
            h = (uint16_t) (sign | m);
        }
    } else {
        uint32_t rem = mant & 0x1fffu;
        uint32_t m   = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            ++m;
            if (m == 0x400u) { m = 0; ++exp; }
        }
        if (exp > 15) {
            h = (uint16_t) (sign | 0x7bffu);
        } else {
            h = (uint16_t) (sign | ((uint32_t) (exp + 15) << 10) | m);
        }
    }
    // decode back to float
    uint32_t hs = ((uint32_t) h & 0x8000u) << 16;
    uint32_t he = (h >> 10) & 0x1fu;
    uint32_t hm = h & 0x3ffu;
    uint32_t f;
    if (he == 0) {
        if (hm == 0) {
            f = hs;
        } else {
            int e = -14;
            while ((hm & 0x400u) == 0) { hm <<= 1; --e; }
            hm &= 0x3ffu;
            f = hs | ((uint32_t) (e + 127) << 23) | (hm << 13);
        }
    } else {
        f = hs | ((uint32_t) (he - 15 + 127) << 23) | (hm << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

static inline int pow2_expo(float amax) {
    if (amax <= 0.0f) return 0;
    int e = 0;
    std::frexpf(amax, &e);
    return e - 1;  // amax / 2^(e-1) in [1, 2)
}

enum class QuantMode { FP32, SCALED_FP16, BF16 };

// Quantize row of length N according to mode; returns row scale
static float quant_row(const float * src, float * dst, int N, QuantMode mode) {
    if (mode == QuantMode::FP32) {
        std::memcpy(dst, src, (size_t) N * sizeof(float));
        return 1.0f;
    }
    if (mode == QuantMode::BF16) {
        for (int i = 0; i < N; ++i) dst[i] = round_bf16(src[i]);
        return 1.0f;
    }
    float amax = 0.0f;
    for (int i = 0; i < N; ++i) amax = std::max(amax, std::fabs(src[i]));
    int e = pow2_expo(amax);
    float inv = std::ldexp(1.0f, -e);
    float sc  = std::ldexp(1.0f, e);
    for (int i = 0; i < N; ++i) dst[i] = round_fp16(src[i] * inv);
    return sc;
}

// Reference recurrent GDP (exact copy of nc_ref.cpp / nc_gpu_backend.cu)
static void gdp_recurrent(const float * conv, const float * decay_log, const float * beta_log,
                          const float * ssm_a, const float * dt_bias,
                          float * S, float * o_all, int G, int K, int Vh, int T) {
    const int d     = G * K;
    const int dv    = G * Vh;
    const int v_off = d + 3 * d;
    const int ch    = v_off + 3 * dv;
    std::vector<float> qn(K), kn(K);
    for (int t = 0; t < T; ++t) {
        const float * ct = conv + (size_t) t * ch;
        const float * bt = beta_log + (size_t) t * (3 * G);
        float * ot = o_all + (size_t) t * dv;
        for (int h = 0; h < G; ++h) {
            float qs = 0.0f;
            for (int i = 0; i < K; ++i) { float v = ct[h * K + i]; qs += v * v; }
            float qsc = (1.0f / std::sqrt(qs + 1e-6f)) / std::sqrt((float) K);
            for (int i = 0; i < K; ++i) qn[i] = ct[h * K + i] * qsc;

            float dl  = decay_log[(size_t) t * G + h] + dt_bias[h];
            float sp  = softplus_f(dl);
            float g   = ssm_a[h] * sp;
            float dec = std::exp(g > -80.0f ? g : -80.0f);
            float * Sh = S + (size_t) h * Vh * K;
            for (int idx = 0; idx < Vh * K; ++idx) Sh[idx] *= dec;

            for (int step = 0; step < 3; ++step) {
                const float * kraw = ct + d + step * d + h * K;
                float ks = 0.0f;
                for (int i = 0; i < K; ++i) ks += kraw[i] * kraw[i];
                float ksc = 1.0f / std::sqrt(ks + 1e-6f);
                for (int i = 0; i < K; ++i) kn[i] = kraw[i] * ksc;

                float b = sigmoid_f(bt[step * G + h]);
                const float * vraw = ct + v_off + step * dv + h * Vh;
                for (int rr = 0; rr < Vh; ++rr) {
                    float * row = Sh + rr * K;
                    float u = 0.0f;
                    for (int i = 0; i < K; ++i) u += row[i] * kn[i];
                    float delta = b * (vraw[rr] - u);
                    for (int i = 0; i < K; ++i) row[i] += delta * kn[i];
                }
            }
            for (int rr = 0; rr < Vh; ++rr) {
                float ov = 0.0f;
                for (int i = 0; i < K; ++i) ov += Sh[rr * K + i] * qn[i];
                ot[h * Vh + rr] = ov;
            }
        }
    }
}

// Chunk-parallel WY GDP (C_T = 16 tokens -> M = 48 micro-steps)
template <int CT = 16>
static void gdp_chunk_wy(const float * conv, const float * decay_log, const float * beta_log,
                         const float * ssm_a, const float * dt_bias,
                         float * S, float * o_all, int G, int K, int Vh, int T, QuantMode qmode) {
    constexpr int M = 3 * CT;
    const int d     = G * K;
    const int dv    = G * Vh;
    const int v_off = d + 3 * d;
    const int ch    = v_off + 3 * dv;
    const int nch   = (T + CT - 1) / CT;

    for (int h = 0; h < G; ++h) {
        float * Sh = S + (size_t) h * Vh * K;
        for (int c = 0; c < nch; ++c) {
            const int t0 = c * CT;
            const int Cc = std::min(CT, T - t0);
            const int Mc = 3 * Cc;

            std::vector<float> Khat(Mc * K, 0.0f), Qhat(Cc * K, 0.0f), Vmat(Mc * Vh, 0.0f);
            std::vector<float> gv(Cc, 0.0f), bv(Mc, 0.0f);

            // Prep: normalize Q, K, compute g, beta
            for (int tau = 0; tau < Cc; ++tau) {
                const float * ct = conv + (size_t) (t0 + tau) * ch;
                const float * bt = beta_log + (size_t) (t0 + tau) * (3 * G);
                float qs = 0.0f;
                for (int i = 0; i < K; ++i) { float v = ct[h * K + i]; qs += v * v; }
                float qsc = (1.0f / std::sqrt(qs + 1e-6f)) / std::sqrt((float) K);
                for (int i = 0; i < K; ++i) Qhat[tau * K + i] = ct[h * K + i] * qsc;

                float dl = decay_log[(size_t) (t0 + tau) * G + h] + dt_bias[h];
                float g  = ssm_a[h] * softplus_f(dl);
                gv[tau]  = g > -80.0f ? g : -80.0f;

                for (int step = 0; step < 3; ++step) {
                    const int p = 3 * tau + step;
                    const float * kraw = ct + d + step * d + h * K;
                    float ks = 0.0f;
                    for (int i = 0; i < K; ++i) ks += kraw[i] * kraw[i];
                    float ksc = 1.0f / std::sqrt(ks + 1e-6f);
                    for (int i = 0; i < K; ++i) Khat[p * K + i] = kraw[i] * ksc;

                    const float * vraw = ct + v_off + step * dv + h * Vh;
                    for (int rr = 0; rr < Vh; ++rr) Vmat[p * Vh + rr] = vraw[rr];
                    bv[p] = sigmoid_f(bt[step * G + h]);
                }
            }

            // Quantized copies of Khat, Qhat for GEMMs
            std::vector<float> Kq(Mc * K), scK(Mc), Qq(Cc * K), scQ(Cc);
            for (int p = 0; p < Mc; ++p) scK[p] = quant_row(&Khat[p * K], &Kq[p * K], K, qmode);
            for (int tau = 0; tau < Cc; ++tau) scQ[tau] = quant_row(&Qhat[tau * K], &Qq[tau * K], K, qmode);

            // Stage 1a: D_tok[tau][sigma], eG[tau], dC[sigma]
            float D_tok[CT][CT] = {};
            float eG[CT] = {}, dC[CT] = {};
            for (int tau = 0; tau < Cc; ++tau) {
                D_tok[tau][tau] = 1.0f;
                float sr = 0.0f;
                for (int sig = tau - 1; sig >= 0; --sig) {
                    sr += gv[sig + 1];
                    D_tok[tau][sig] = std::exp(sr);
                }
                eG[tau] = std::exp(sr + gv[0]);
                if (tau == Cc - 1) {
                    for (int sig = 0; sig < Cc; ++sig) dC[sig] = D_tok[tau][sig];
                }
            }

            // Stage 1b: KK^T (strictly lower) -> A, QK^T (causal) -> Wq
            std::vector<float> A(Mc * Mc, 0.0f);
            for (int p = 0; p < Mc; ++p) {
                for (int s = 0; s < p; ++s) {
                    float dot = 0.0f;
                    for (int i = 0; i < K; ++i) dot += Kq[p * K + i] * Kq[s * K + i];
                    dot *= scK[p] * scK[s];
                    A[p * Mc + s] = bv[p] * D_tok[p / 3][s / 3] * dot;
                }
            }
            std::vector<float> Wq(Cc * Mc, 0.0f);
            for (int tau = 0; tau < Cc; ++tau) {
                for (int s = 0; s <= 3 * tau + 2; ++s) {
                    float dot = 0.0f;
                    for (int i = 0; i < K; ++i) dot += Qq[tau * K + i] * Kq[s * K + i];
                    dot *= scQ[tau] * scK[s];
                    Wq[tau * Mc + s] = D_tok[tau][s / 3] * dot;
                }
            }

            // Stage 1c: TI = (I + A)^-1 in FP32
            std::vector<float> TI(Mc * Mc, 0.0f);
            for (int col = 0; col < Mc; ++col) {
                TI[col * Mc + col] = 1.0f;
                for (int r = col + 1; r < Mc; ++r) {
                    float acc = 0.0f;
                    for (int s = col; s < r; ++s) acc += A[r * Mc + s] * TI[s * Mc + col];
                    TI[r * Mc + col] = -acc;
                }
            }

            // Stage 1d: Wk = (TI * diag(bw)) * K, Uv = (TI * diag(bv)) * V
            std::vector<float> bw(Mc);
            for (int p = 0; p < Mc; ++p) bw[p] = bv[p] * eG[p / 3];

            std::vector<float> Wk(Mc * K, 0.0f), Uv(Mc * Vh, 0.0f);
            // Prepare TI*bw and TI*bv rows (optionally quantized)
            std::vector<float> Tw_q(Mc * Mc, 0.0f), scTw(Mc), Tv_q(Mc * Mc, 0.0f), scTv(Mc);
            for (int r = 0; r < Mc; ++r) {
                std::vector<float> row_w(Mc, 0.0f), row_v(Mc, 0.0f);
                for (int s = 0; s <= r; ++s) {
                    row_w[s] = TI[r * Mc + s] * bw[s] * scK[s];  // fold scK into Tw!
                    row_v[s] = TI[r * Mc + s] * bv[s];
                }
                scTw[r] = quant_row(row_w.data(), &Tw_q[r * Mc], Mc, qmode);
                scTv[r] = quant_row(row_v.data(), &Tv_q[r * Mc], Mc, qmode);
            }
            // Quantize V columns (or rows) for Uv
            std::vector<float> Vq(Mc * Vh), scV(Vh);
            for (int rr = 0; rr < Vh; ++rr) {
                std::vector<float> col_v(Mc);
                for (int s = 0; s < Mc; ++s) col_v[s] = Vmat[s * Vh + rr];
                std::vector<float> col_q(Mc);
                scV[rr] = quant_row(col_v.data(), col_q.data(), Mc, qmode);
                for (int s = 0; s < Mc; ++s) Vq[s * Vh + rr] = col_q[s];
            }
            for (int r = 0; r < Mc; ++r) {
                for (int i = 0; i < K; ++i) {
                    float acc = 0.0f;
                    for (int s = 0; s <= r; ++s) acc += Tw_q[r * Mc + s] * Kq[s * K + i];
                    Wk[r * K + i] = acc * scTw[r];
                }
                for (int rr = 0; rr < Vh; ++rr) {
                    float acc = 0.0f;
                    for (int s = 0; s <= r; ++s) acc += Tv_q[r * Mc + s] * Vq[s * Vh + rr];
                    Uv[r * Vh + rr] = acc * scTv[r] * scV[rr];
                }
            }

            // Stage 2: State recurrence
            std::vector<float> Wkq(Mc * K), scWk(Mc), Sq(Vh * K), scS(Vh);
            for (int r = 0; r < Mc; ++r) scWk[r] = quant_row(&Wk[r * K], &Wkq[r * K], K, qmode);
            for (int rr = 0; rr < Vh; ++rr) scS[rr] = quant_row(&Sh[rr * K], &Sq[rr * K], K, qmode);

            // U = Uv - Wk * S^T
            std::vector<float> U(Mc * Vh, 0.0f);
            for (int r = 0; r < Mc; ++r) {
                for (int rr = 0; rr < Vh; ++rr) {
                    float dot = 0.0f;
                    for (int i = 0; i < K; ++i) dot += Wkq[r * K + i] * Sq[rr * K + i];
                    U[r * Vh + rr] = Uv[r * Vh + rr] - dot * scWk[r] * scS[rr];
                }
            }

            // O = diag(eG) * (Q * S^T) + Wq * U
            std::vector<float> Wqq(Cc * Mc), scWq(Cc), Ucol_q(Mc * Vh), scUcol(Vh);
            for (int tau = 0; tau < Cc; ++tau) scWq[tau] = quant_row(&Wq[tau * Mc], &Wqq[tau * Mc], Mc, qmode);
            for (int rr = 0; rr < Vh; ++rr) {
                std::vector<float> col_u(Mc), col_q(Mc);
                for (int s = 0; s < Mc; ++s) col_u[s] = U[s * Vh + rr];
                scUcol[rr] = quant_row(col_u.data(), col_q.data(), Mc, qmode);
                for (int s = 0; s < Mc; ++s) Ucol_q[s * Vh + rr] = col_q[s];
            }
            for (int tau = 0; tau < Cc; ++tau) {
                float * ot = o_all + (size_t) (t0 + tau) * dv + h * Vh;
                for (int rr = 0; rr < Vh; ++rr) {
                    float dq = 0.0f;
                    for (int i = 0; i < K; ++i) dq += Qq[tau * K + i] * Sq[rr * K + i];
                    dq *= scQ[tau] * scS[rr];
                    float wu = 0.0f;
                    for (int s = 0; s <= 3 * tau + 2; ++s) wu += Wqq[tau * Mc + s] * Ucol_q[s * Vh + rr];
                    wu *= scWq[tau] * scUcol[rr];
                    ot[rr] = eG[tau] * dq + wu;
                }
            }

            // S = eG[Cc-1] * S + (U^T * diag(dC)) * K
            // Fold dC * scK into U_scaled rows [Vh][Mc]
            std::vector<float> Udq(Vh * Mc), scUd(Vh);
            for (int rr = 0; rr < Vh; ++rr) {
                std::vector<float> row_u(Mc);
                for (int s = 0; s < Mc; ++s) row_u[s] = U[s * Vh + rr] * dC[s / 3] * scK[s];
                scUd[rr] = quant_row(row_u.data(), &Udq[rr * Mc], Mc, qmode);
            }
            const float egl = eG[Cc - 1];
            for (int rr = 0; rr < Vh; ++rr) {
                float * srow = Sh + rr * K;
                for (int i = 0; i < K; ++i) {
                    float acc = 0.0f;
                    for (int s = 0; s < Mc; ++s) acc += Udq[rr * Mc + s] * Kq[s * K + i];
                    srow[i] = srow[i] * egl + acc * scUd[rr];
                }
            }
        }
    }
}

struct ErrStats {
    float max_abs_o;
    float rel_l2_o;
    float max_abs_s;
    float rel_l2_s;
};

static ErrStats compare_vec(const std::vector<float> & a, const std::vector<float> & b,
                            const std::vector<float> & sa, const std::vector<float> & sb) {
    double num_o = 0, den_o = 0, num_s = 0, den_s = 0;
    float mo = 0, ms = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mo) mo = d;
        num_o += (double) d * d;
        den_o += (double) a[i] * a[i];
    }
    for (size_t i = 0; i < sa.size(); ++i) {
        float d = std::fabs(sa[i] - sb[i]);
        if (d > ms) ms = d;
        num_s += (double) d * d;
        den_s += (double) sa[i] * sa[i];
    }
    return {mo, (float) std::sqrt(num_o / std::max(den_o, 1e-30)),
            ms, (float) std::sqrt(num_s / std::max(den_s, 1e-30))};
}

int main() {
    const int G = 4, K = 128, Vh = 64;
    const int ch = 4 * G * K + 3 * G * Vh;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int lengths[] = {1, 7, 15, 16, 17, 32, 48, 63, 64, 100, 512};
    const char * modes_name[] = {"FP32", "SCALED_FP16", "BF16"};
    const QuantMode modes[] = {QuantMode::FP32, QuantMode::SCALED_FP16, QuantMode::BF16};

    bool ok = true;
    for (int test_case = 0; test_case < 3; ++test_case) {
        const char * cname = test_case == 0 ? "normal_decay_init0"
                           : test_case == 1 ? "nonzero_init_state"
                                            : "extreme_decay_high_beta";
        std::printf("=== Case: %s ===\n", cname);
        for (int T : lengths) {
            std::vector<float> conv((size_t) T * ch);
            std::vector<float> decay_log((size_t) T * G);
            std::vector<float> beta_log((size_t) T * 3 * G);
            std::vector<float> ssm_a(G), dt_bias(G);
            for (auto & x : conv) x = nd(rng);
            for (int h = 0; h < G; ++h) {
                ssm_a[h]   = -std::exp(0.2f * nd(rng));
                dt_bias[h] = test_case == 2 ? (h % 2 == 0 ? 5.0f : -10.0f) : 0.5f * nd(rng);
            }
            for (auto & x : decay_log) x = test_case == 2 ? (2.0f * nd(rng) + 3.0f) : nd(rng);
            for (auto & x : beta_log)  x = test_case == 2 ? (3.0f + nd(rng)) : nd(rng);

            std::vector<float> S0((size_t) G * Vh * K, 0.0f);
            if (test_case >= 1) {
                for (auto & x : S0) x = 0.25f * nd(rng);
            }

            std::vector<float> S_ref = S0, o_ref((size_t) T * G * Vh, 0.0f);
            gdp_recurrent(conv.data(), decay_log.data(), beta_log.data(),
                          ssm_a.data(), dt_bias.data(), S_ref.data(), o_ref.data(), G, K, Vh, T);

            for (int mi = 0; mi < 3; ++mi) {
                std::vector<float> S_wy = S0, o_wy((size_t) T * G * Vh, 0.0f);
                gdp_chunk_wy<16>(conv.data(), decay_log.data(), beta_log.data(),
                                 ssm_a.data(), dt_bias.data(), S_wy.data(), o_wy.data(),
                                 G, K, Vh, T, modes[mi]);
                ErrStats st = compare_vec(o_ref, o_wy, S_ref, S_wy);
                if (T == 16 || T == 64 || T == 512) {
                    std::printf("  T=%3d %-11s | O max=%.2e rel=%.2e | S max=%.2e rel=%.2e\n",
                                T, modes_name[mi], st.max_abs_o, st.rel_l2_o, st.max_abs_s, st.rel_l2_s);
                }
                if (mi == 0 && (st.rel_l2_o > 1e-4f || st.rel_l2_s > 1e-4f || !std::isfinite(st.max_abs_o))) {
                    std::printf("  FAIL FP32 T=%d!\n", T);
                    ok = false;
                }
                if (mi == 1 && (st.rel_l2_o > 5e-3f || st.rel_l2_s > 5e-3f || !std::isfinite(st.max_abs_o))) {
                    std::printf("  FAIL SCALED_FP16 T=%d!\n", T);
                    ok = false;
                }
            }
        }
    }

    // Multi-call continuity check: 512 -> 64 -> 17 -> 1
    {
        const int Ttot = 512 + 64 + 17 + 1;
        std::vector<float> conv((size_t) Ttot * ch), decay_log((size_t) Ttot * G), beta_log((size_t) Ttot * 3 * G);
        std::vector<float> ssm_a(G, -0.5f), dt_bias(G, 0.1f);
        for (auto & x : conv) x = nd(rng);
        for (auto & x : decay_log) x = nd(rng);
        for (auto & x : beta_log) x = nd(rng);
        std::vector<float> S_ref((size_t) G * Vh * K, 0.0f), o_ref((size_t) Ttot * G * Vh, 0.0f);
        gdp_recurrent(conv.data(), decay_log.data(), beta_log.data(),
                      ssm_a.data(), dt_bias.data(), S_ref.data(), o_ref.data(), G, K, Vh, Ttot);

        std::vector<float> S_wy((size_t) G * Vh * K, 0.0f), o_wy((size_t) Ttot * G * Vh, 0.0f);
        int chunks[] = {512, 64, 17, 1};
        int off = 0;
        for (int len : chunks) {
            gdp_chunk_wy<16>(conv.data() + (size_t) off * ch,
                             decay_log.data() + (size_t) off * G,
                             beta_log.data() + (size_t) off * 3 * G,
                             ssm_a.data(), dt_bias.data(),
                             S_wy.data(), o_wy.data() + (size_t) off * G * Vh,
                             G, K, Vh, len, QuantMode::FP32);
            off += len;
        }
        ErrStats st = compare_vec(o_ref, o_wy, S_ref, S_wy);
        std::printf("=== Multi-call 512+64+17+1 FP32: O max=%.2e rel=%.2e | S max=%.2e rel=%.2e ===\n",
                    st.max_abs_o, st.rel_l2_o, st.max_abs_s, st.rel_l2_s);
        if (st.rel_l2_o > 1e-4f || st.rel_l2_s > 1e-4f) ok = false;
    }

    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
