// tests/ik2_kernels_test.cu - maya-ik2's kernels (src/ik2/ik2_kernels.cu) on random data, no model, each against a
// double reference written from ref/inkling2.py's ops:
//   * rms, the scaled L2 clip (with and without the full layers' log scaling), the short conv (static and dynamic taps,
//     the history carried over calls of 1, 2, 3 and many tokens = one call over all of them), the attention residual
//     (1 and 3 queries, 1 to 9 states);
//   * a head's attention weights: the relative bias out to the extent, the window, the sink, queries and keys at
//     offsets (a chunk of a prompt against the cache);
//   * the router (the picks as a set and the weights), the softcapped SwiGLU with the experts' scales, the combine;
//   * the decodes (NVFP4, Q8_0, Q5_K, Q6_K): the device's F32 values bit for bit the host's, FP16 = F32 rounded (NVFP4:
//     exact), NVFP4 against the format's definition.  (Q8_0 / Q5_K / Q6_K against ggml's values: not here yet - the
//     real model's seams cover them.)
#include "../src/ik2/ik2_iq_tables.h"
#include "../src/ik2/ik2_kernels.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <random>
#include <vector>

namespace k = ik2::k;

namespace {

int g_fail = 0;
std::mt19937 rng(20261116);
// The cases added to a list later (Q2_0, MXFP4) draw from the generator as kept here and give it back as it was, so
// that every earlier check draws the values it always did: `first` at the first such case, `last` at the last.
std::mt19937 g_rng_kept;
struct RngHold {
    bool back;
    RngHold(bool first, bool last) : back(last) {
        if (first) g_rng_kept = rng;
    }
    ~RngHold() {
        if (back) rng = g_rng_kept;
    }
};

#define CU(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);      \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

float frand(float a = 1.0f) { return std::uniform_real_distribution<float>(-a, a)(rng); }
std::vector<float> fvec(size_t n, float a = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = frand(a);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) CU(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
T* dev_n(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    CU(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// |got - want| <= atol + rtol |want| everywhere
void expect(const char* what, const std::vector<float>& got, const std::vector<double>& want, double rtol,
            double atol = 1e-6) {
    double worst = 0.0;
    size_t bad = 0, at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double err = std::fabs((double) got[i] - want[i]), lim = atol + rtol * std::fabs(want[i]);
        if (!(err <= lim) || !std::isfinite(got[i])) {
            if (!bad) at = i;
            ++bad;
        }
        worst = std::max(worst, err / (atol + rtol * std::fabs(want[i])));
    }
    if (bad) {
        ++g_fail;
        std::printf("FAIL %-34s %zu of %zu off (first at %zu: got %g want %g)\n", what, bad, want.size(), at,
                    (double) got[at], want[at]);
    } else {
        std::printf("ok   %-34s %zu values, worst %.2f of the tolerance\n", what, want.size(), worst);
    }
}
void expect_true(const char* what, bool ok) {
    if (!ok) ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

float h2f_host(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}
uint16_t f2h_host(float f) { return (uint16_t) __half_as_ushort(__float2half_rn(f)); }

// ---------------------------------------------------------------------------------------------------------------

void test_rms() {
    const int rows = 5, D = 4608;
    auto x = fvec((size_t) rows * D, 3.0f), w = fvec(D);
    float *dx = dev(x), *dw = dev(w), *dy = dev_n<float>((size_t) rows * D);
    for (int with_w = 0; with_w < 2; ++with_w) {
        const float eps = with_w ? 1e-6f : 1e-5f;
        k::rms(dx, with_w ? dw : nullptr, rows, D, eps, dy, 0);
        std::vector<double> want((size_t) rows * D);
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int d = 0; d < D; ++d) ss += (double) x[(size_t) r * D + d] * x[(size_t) r * D + d];
            const double rs = 1.0 / std::sqrt(ss / D + eps);
            for (int d = 0; d < D; ++d) want[(size_t) r * D + d] = x[(size_t) r * D + d] * rs * (with_w ? w[d] : 1.0);
        }
        expect(with_w ? "rms (weight)" : "rms (no weight)", host(dy, want.size()), want, 2e-5);
    }
    k::rms(dx, nullptr, rows * 36, 128, 1e-6f, dy, 0);   // v's rows: [T][Hkv][128]
    std::vector<double> want((size_t) rows * D);
    for (int r = 0; r < rows * 36; ++r) {
        double ss = 0;
        for (int d = 0; d < 128; ++d) ss += (double) x[(size_t) r * 128 + d] * x[(size_t) r * 128 + d];
        for (int d = 0; d < 128; ++d) want[(size_t) r * 128 + d] = x[(size_t) r * 128 + d] / std::sqrt(ss / 128 + 1e-6);
    }
    expect("rms (rows of 128)", host(dy, want.size()), want, 2e-5);
    cudaFree(dx), cudaFree(dw), cudaFree(dy);
}

void test_l2clip() {
    const int rows = 7, th_cases = 2;
    for (int c = 0; c < 3; ++c) {
        const int G = c == 2 ? 48 : c == 1 ? 8 : 48, D = c == 2 ? 16 : 128;
        const bool scaled = c != 1, tau = c == 0;
        auto x = fvec((size_t) rows * G * D, 4.0f), sc = fvec((size_t) G * D, 2.0f);
        for (size_t i = 0; i < (size_t) G * D; ++i) x[i] *= 0.01f;   // row 0: under the threshold
        std::vector<int> pos(rows);
        for (int r = 0; r < rows; ++r) pos[r] = r == 0 ? 5 : 100000 * r + 77777;   // some past the floor
        float *dx = dev(x), *dsc = dev(sc), *dy = dev_n<float>(x.size());
        int* dpos = dev(pos);
        const float th = c == 2 ? 8.0f : 22.627416610717773f, alpha = 0.1f, n_floor = 128000.0f;
        k::l2clip(dx, scaled ? dsc : nullptr, rows, G, D, th, tau ? dpos : nullptr, alpha, n_floor, dy, 0);
        std::vector<double> want(x.size());
        int clipped = 0;
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < G; ++g) {
                const size_t o = ((size_t) r * G + g) * D;
                double ss = 0;
                for (int d = 0; d < D; ++d) {
                    const double v = (double) x[o + d] * (scaled ? sc[(size_t) g * D + d] : 1.0);
                    ss += v * v;
                }
                double f = std::min(1.0, th / (std::sqrt(ss) + 1e-6));
                clipped += f < 1.0;
                if (tau) f *= 1.0 + alpha * std::log(std::max(1.0, (pos[r] + 1.0) / n_floor));
                for (int d = 0; d < D; ++d) want[o + d] = (double) x[o + d] * (scaled ? sc[(size_t) g * D + d] : 1.0) * f;
            }
        char name[64];
        std::snprintf(name, sizeof name, "l2clip G%d D%d%s%s (%d clipped)", G, D, scaled ? " scaled" : "",
                      tau ? " tau" : "", clipped);
        expect(name, host(dy, want.size()), want, 2e-5);
        cudaFree(dx), cudaFree(dsc), cudaFree(dy), cudaFree(dpos);
    }
    (void) th_cases;
}

// the reference conv over the whole sequence (ref/inkling2.py's conv)
std::vector<double> conv_ref(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>* dyn,
                             int heads, int T, int C) {
    std::vector<double> y((size_t) T * C);
    auto xp = [&](int r, int c) -> double { return r < 3 ? 0.0 : x[(size_t) (r - 3) * C + c]; };
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < 4; ++j) a += (double) w[(size_t) c * 4 + j] * xp(t + j, c);
            if (dyn)
                for (int lag = 0; lag < 4; ++lag)
                    a += (double) (*dyn)[(size_t) t * heads * 4 + (size_t) (c / (C / heads)) * 4 + lag] * xp(t + 3 - lag, c);
            y[(size_t) t * C + c] = a;
        }
    return y;
}

void test_conv() {
    const int T = 41, C = 1024, heads = 8;
    auto x = fvec((size_t) T * C), w = fvec((size_t) C * 4), dyn = fvec((size_t) T * heads * 4);
    float *dx = dev(x), *dw = dev(w), *dd = dev(dyn), *dy = dev_n<float>((size_t) T * C);
    for (int with_dyn = 0; with_dyn < 2; ++with_dyn) {
        const auto want = conv_ref(x, w, with_dyn ? &dyn : nullptr, heads, T, C);
        // one call
        float* hist = dev_n<float>((size_t) 3 * C);
        k::conv4(dx, hist, dw, with_dyn ? dd : nullptr, heads, T, C, dy, 0);
        expect(with_dyn ? "conv4 dynamic, one call" : "conv4 static, one call", host(dy, want.size()), want, 2e-5);
        // the same tokens in calls of 1, 2, 3, 5, the rest: the history carries
        CU(cudaMemset(hist, 0, (size_t) 3 * C * sizeof(float)));
        CU(cudaMemset(dy, 0, (size_t) T * C * sizeof(float)));
        const int parts[] = {1, 2, 3, 1, 5, 1, 1, T};
        int t0 = 0;
        for (int p : parts) {
            const int n = std::min(p, T - t0);
            if (n <= 0) break;
            k::conv4(dx + (size_t) t0 * C, hist, dw, with_dyn ? dd + (size_t) t0 * heads * 4 : nullptr, heads, n, C,
                     dy + (size_t) t0 * C, 0);
            t0 += n;
        }
        expect(with_dyn ? "conv4 dynamic, in pieces" : "conv4 static, in pieces", host(dy, want.size()), want, 2e-5);
        for (int tb : {16, 17}) {
            CU(cudaMemset(hist, 0, (size_t) 3 * C * sizeof(float)));
            CU(cudaMemset(dy, 0, (size_t) T * C * sizeof(float)));
            k::conv4(dx, hist, dw, with_dyn ? dd : nullptr, heads, tb, C, dy, 0);
            k::conv4(dx + (size_t) tb * C, hist, dw, with_dyn ? dd + (size_t) tb * heads * 4 : nullptr, heads, T - tb,
                     C, dy + (size_t) tb * C, 0);
            char name[64];
            std::snprintf(name, sizeof name, "conv4 %s, split at %d", with_dyn ? "dyn" : "static", tb);
            expect(name, host(dy, want.size()), want, 2e-5);
        }
        cudaFree(hist);
    }
    cudaFree(dx), cudaFree(dw), cudaFree(dd), cudaFree(dy);
}

// --ablate: project_res against the double-precision projection, and a row's bits do not depend on the rows beside it
void test_project_res() {
    const int T = 9, C = 1536;
    auto y = fvec((size_t) T * C, 3.0f), res = fvec((size_t) T * C), r = fvec(C);
    double n2 = 0;
    for (float v : r) n2 += (double) v * v;
    for (auto& v : r) v = (float) (v / std::sqrt(n2));
    const float scale = 1.25f;
    std::vector<double> want((size_t) T * C), want0((size_t) T * C);
    for (int t = 0; t < T; ++t) {
        double dot = 0;
        for (int e = 0; e < C; ++e) dot += (double) r[e] * y[(size_t) t * C + e];
        for (int e = 0; e < C; ++e) {
            const size_t i = (size_t) t * C + e;
            want[i] = (double) res[i] + (y[i] - scale * dot * r[e]);
            want0[i] = (double) y[i] + res[i];
        }
    }
    float *dy = dev(y), *dr = dev(r), *dres = dev(res);
    k::project_res(dy, dr, scale, dres, T, C, 0);
    const auto got = host(dy, want.size());
    expect("project_res: y - s r (r.y), the residual added", got, want, 2e-5);
    // the same row alone, and in a launch of other rows: the same bits
    for (int t : {0, 4, T - 1}) {
        float* d1 = dev(std::vector<float>(y.begin() + (size_t) t * C, y.begin() + (size_t) (t + 1) * C));
        float* dres1 = dev(std::vector<float>(res.begin() + (size_t) t * C, res.begin() + (size_t) (t + 1) * C));
        k::project_res(d1, dr, scale, dres1, 1, C, 0);
        const auto one = host(d1, C);
        bool same = std::memcmp(one.data(), got.data() + (size_t) t * C, (size_t) C * sizeof(float)) == 0;
        expect_true("project_res: a row's bits do not depend on T", same);
        cudaFree(d1), cudaFree(dres1);
    }
    // no residual: y alone; scale 0: y + res as the fused conv adds it
    float* dy2 = dev(y);
    k::project_res(dy2, dr, scale, nullptr, T, C, 0);
    std::vector<double> want_nores((size_t) T * C);
    for (size_t i = 0; i < want_nores.size(); ++i) want_nores[i] = want[i] - (double) res[i];
    expect("project_res: no residual", host(dy2, want.size()), want_nores, 2e-5);
    CU(cudaMemcpy(dy2, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice));
    k::project_res(dy2, dr, 0.0f, dres, T, C, 0);
    expect("project_res: scale 0 is y + res", host(dy2, want.size()), want0, 0.0);
    cudaFree(dy), cudaFree(dr), cudaFree(dres), cudaFree(dy2);
}

void test_attn_res() {
    const int T = 9, C = 4608;
    for (int n : {1, 2, 9})
        for (int nq : {1, 3}) {
            std::vector<std::vector<float>> st(n);
            k::ResStates rs{};
            std::vector<float*> ds(n);
            for (int i = 0; i < n; ++i) st[i] = fvec((size_t) T * C, 1.0f + i), ds[i] = dev(st[i]), rs.st[i] = ds[i];
            auto q = fvec((size_t) nq * C, 3.0f);
            float *dq = dev(q), *dout = dev_n<float>((size_t) nq * T * C);
            k::attn_res(rs, n, dq, nq, T, C, 1e-6f, dout, 0);
            std::vector<double> want((size_t) nq * T * C);
            for (int t = 0; t < T; ++t) {
                std::vector<double> r(n);
                for (int i = 0; i < n; ++i) {
                    double ss = 0;
                    for (int d = 0; d < C; ++d) ss += (double) st[i][(size_t) t * C + d] * st[i][(size_t) t * C + d];
                    r[i] = 1.0 / std::sqrt(ss / C + 1e-6);
                }
                for (int qi = 0; qi < nq; ++qi) {
                    std::vector<double> sc(n);
                    double m = -1e300, sum = 0;
                    for (int i = 0; i < n; ++i) {
                        double dot = 0;
                        for (int d = 0; d < C; ++d) dot += (double) q[(size_t) qi * C + d] * st[i][(size_t) t * C + d] * r[i];
                        sc[i] = dot / std::sqrt((double) C);
                        m = std::max(m, sc[i]);
                    }
                    for (int i = 0; i < n; ++i) sum += (sc[i] = std::exp(sc[i] - m));
                    for (int d = 0; d < C; ++d) {
                        double a = 0;
                        for (int i = 0; i < n; ++i) a += sc[i] / sum * st[i][(size_t) t * C + d] * r[i];
                        want[((size_t) qi * T + t) * C + d] = a;
                    }
                }
            }
            char name[64];
            std::snprintf(name, sizeof name, "attn_res %d states, %d queries", n, nq);
            expect(name, host(dout, want.size()), want, 1e-4, 1e-6);
            for (auto* p : ds) cudaFree(p);
            cudaFree(dq), cudaFree(dout);
        }
}

void test_attn_probs() {
    struct Case {
        int Tq, nk, qpos0, kpos0, extent, window;
        const char* name;
    };
    const int d_rel = 16, H = 48;
    const Case cases[] = {
        {37, 37, 0, 0, 24, 1 << 30, "attn_probs full, from 0"},
        {20, 150, 130, 0, 64, 1 << 30, "attn_probs full, a chunk"},
        {33, 90, 200, 143, 32, 32, "attn_probs sliding window 32"},
        {1, 300, 299, 0, 1024, 1 << 30, "attn_probs one token"},
        {5, 2100, 3000, 905, 1024, 1024, "attn_probs sliding 1024"},
    };
    for (const Case& c : cases) {
        auto lg = fvec((size_t) c.Tq * c.nk, 40.0f);
        auto r = fvec((size_t) c.Tq * H * d_rel, 2.0f);        // [T][H][d_rel]; head 5's rows are used
        auto proj = fvec((size_t) c.extent * d_rel, 1.0f);
        auto sink = fvec((size_t) c.Tq * H, 3.0f);
        const int head = 5;
        const float scale = 1.0f / std::sqrt(128.0f);
        float *dl = dev(lg), *dr = dev(r), *dp = dev(proj), *dsk = dev(sink);
        k::attn_probs(dl, c.Tq, c.nk, c.qpos0, c.kpos0, scale, dr + head * d_rel, H * d_rel, d_rel, dp, c.extent,
                      c.window, dsk + head, H, 0);
        std::vector<double> want((size_t) c.Tq * c.nk);
        for (int i = 0; i < c.Tq; ++i) {
            std::vector<double> l(c.nk + 1);
            double m = -1e300;
            for (int j = 0; j < c.nk; ++j) {
                const long dist = (long) (c.qpos0 + i) - (c.kpos0 + j);
                if (dist < 0 || dist >= c.window) {
                    l[j] = -INFINITY;
                    continue;
                }
                double v = (double) lg[(size_t) i * c.nk + j] * scale;
                if (dist < c.extent)
                    for (int e = 0; e < d_rel; ++e)
                        v += (double) r[((size_t) i * H + head) * d_rel + e] * proj[(size_t) dist * d_rel + e];
                l[j] = v;
                m = std::max(m, v);
            }
            l[c.nk] = sink[(size_t) i * H + head];
            m = std::max(m, l[c.nk]);
            double sum = 0;
            for (int j = 0; j <= c.nk; ++j) sum += std::exp(l[j] - m);
            for (int j = 0; j < c.nk; ++j) want[(size_t) i * c.nk + j] = std::exp(l[j] - m) / sum;
        }
        expect(c.name, host(dl, want.size()), want, 2e-4, 1e-9);
        cudaFree(dl), cudaFree(dr), cudaFree(dp), cudaFree(dsk);
    }

    // Batched attn_probs_f16: [H][Tq][nk] F32 logits + [Tq][H][d_rel] r + [Tq][H] sink -> [H][Tq][nk] FP16
    for (const Case& c : cases) {
        auto lg = fvec((size_t) H * c.Tq * c.nk, 40.0f);
        auto r = fvec((size_t) c.Tq * H * d_rel, 2.0f);
        auto proj = fvec((size_t) c.extent * d_rel, 1.0f);
        auto sink = fvec((size_t) c.Tq * H, 3.0f);
        const float scale = 1.0f / std::sqrt(128.0f);
        float *dl = dev(lg), *dr = dev(r), *dp = dev(proj), *dsk = dev(sink);
        uint16_t* dout = dev_n<uint16_t>((size_t) H * c.Tq * c.nk);
        k::attn_probs_f16(dl, dout, H, c.Tq, c.nk, c.qpos0, c.kpos0, scale, dr, d_rel, dp, c.extent, c.window, dsk, 0);
        const auto raw = host(dout, (size_t) H * c.Tq * c.nk);
        std::vector<float> got(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) got[i] = h2f_host(raw[i]);
        std::vector<double> want(raw.size(), 0.0);
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < c.Tq; ++i) {
                std::vector<double> l(c.nk + 1);
                double m = -1e300;
                for (int j = 0; j < c.nk; ++j) {
                    const long dist = (long) (c.qpos0 + i) - (c.kpos0 + j);
                    if (dist < 0 || dist >= c.window) {
                        l[j] = -INFINITY;
                        continue;
                    }
                    double v = (double) lg[((size_t) h * c.Tq + i) * c.nk + j] * scale;
                    if (dist < c.extent)
                        for (int e = 0; e < d_rel; ++e)
                            v += (double) r[((size_t) i * H + h) * d_rel + e] * proj[(size_t) dist * d_rel + e];
                    l[j] = v;
                    m = std::max(m, v);
                }
                l[c.nk] = sink[(size_t) i * H + h];
                m = std::max(m, l[c.nk]);
                double sum = 0;
                for (int j = 0; j <= c.nk; ++j) sum += std::exp(l[j] - m);
                for (int j = 0; j < c.nk; ++j) want[((size_t) h * c.Tq + i) * c.nk + j] = std::exp(l[j] - m) / sum;
            }
        }
        char nm[64];
        std::snprintf(nm, sizeof nm, "%s (f16)", c.name);
        expect(nm, got, want, 2e-3, 1e-4);
        // the same with the bias as a table [Tq * H][extent] (the prefill's path)
        std::vector<float> bt((size_t) c.Tq * H * c.extent);
        for (int i = 0; i < c.Tq; ++i)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < c.extent; ++d) {
                    double b = 0;
                    for (int e = 0; e < d_rel; ++e)
                        b += (double) r[((size_t) i * H + h) * d_rel + e] * proj[(size_t) d * d_rel + e];
                    bt[((size_t) i * H + h) * c.extent + d] = (float) b;
                }
        float* dbt = dev(bt);
        k::attn_probs_bias_f16(dl, dout, H, c.Tq, c.nk, c.qpos0, c.kpos0, scale, dbt, c.extent, c.window, dsk, 0);
        const auto raw2 = host(dout, (size_t) H * c.Tq * c.nk);
        for (size_t i = 0; i < raw2.size(); ++i) got[i] = h2f_host(raw2[i]);
        std::snprintf(nm, sizeof nm, "%s (f16, bias table)", c.name);
        expect(nm, got, want, 2e-3, 1e-4);
        cudaFree(dl), cudaFree(dr), cudaFree(dp), cudaFree(dsk), cudaFree(dout), cudaFree(dbt);
    }
}

void test_route() {
    const int T = 300, E = 384, K = 8;
    auto lg = fvec((size_t) T * E, 6.0f), bias = fvec(E, 0.2f);
    float *dl = dev(lg), *db = dev(bias), *dw = dev_n<float>((size_t) T * K);
    int* dt = dev_n<int>((size_t) T * K);
    k::route(dl, db, T, E, K, 8.0f, dt, dw, 0);
    const auto top = host(dt, (size_t) T * K);
    const auto w = host(dw, (size_t) T * K);
    bool picks_ok = true;
    std::vector<double> want_w((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> v(E);
        for (int e = 0; e < E; ++e) v[e] = {-(1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + e])) + bias[e]), e};
        std::sort(v.begin(), v.end());
        std::vector<int> pick(K);
        for (int i = 0; i < K; ++i) pick[i] = v[i].second;
        std::sort(pick.begin(), pick.end());
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[i]]));
        for (int i = 0; i < K; ++i) {
            picks_ok &= top[(size_t) t * K + i] == pick[i];
            want_w[(size_t) t * K + i] = 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[i]])) / (sum + 1e-20) * 8.0;
        }
    }
    expect_true("route: the picks", picks_ok);
    if (picks_ok) expect("route: the weights", w, want_w, 2e-5);
    // route_token: a token's route and route_gather in one launch, the same values to the bit (ties among them:
    // the logits of the first rows repeated)
    {
        std::vector<const uint8_t*> tab(E);
        for (int e = 0; e < E; ++e) tab[e] = (const uint8_t*) (uintptr_t) (0x1000 + 64 * e);
        auto sgt = fvec(E, 2.0f), sut = fvec(E, 2.0f), sdt = fvec(E, 2.0f);
        const uint8_t** dtab = dev(tab);
        float *dsg = dev(sgt), *dsu = dev(sut), *dsd = dev(sdt);
        bool same = true;
        for (int t = 0; t < 40; ++t) {
            std::vector<float> row(lg.begin() + (size_t) t * E, lg.begin() + (size_t) (t + 1) * E);
            if (t >= 30)   // ties: a handful of equal logits and biases among the largest
                for (int e = 0; e < E; e += 7) row[e] = 5.5f;
            std::vector<float> b2 = bias;
            if (t >= 30)
                for (int e = 0; e < E; e += 7) b2[e] = 0.1f;
            float *dr = dev(row), *db2 = dev(b2);
            int *t1 = dev_n<int>(K), *t2 = dev_n<int>(K), *k1 = dev_n<int>(K), *k2 = dev_n<int>(K), *i1 = dev_n<int>(K),
                *i2 = dev_n<int>(K);
            float *w1 = dev_n<float>(K), *w2 = dev_n<float>(K), *g1 = dev_n<float>(K), *g2 = dev_n<float>(K),
                  *u1 = dev_n<float>(K), *u2 = dev_n<float>(K), *x1 = dev_n<float>(K), *x2 = dev_n<float>(K);
            const uint8_t **b1 = dev_n<const uint8_t*>(K), **bb2 = dev_n<const uint8_t*>(K);
            k::route(dr, db2, 1, E, K, 8.0f, t1, w1, 0);
            k::route_gather(t1, w1, dtab, dsg, dsu, dsd, K, K, b1, k1, i1, g1, u1, x1, 0);
            k::route_token(dr, db2, E, K, 8.0f, dtab, dsg, dsu, dsd, t2, w2, bb2, k2, i2, g2, u2, x2, 0);
            same &= host(t1, K) == host(t2, K) && host(k1, K) == host(k2, K) && host(i1, K) == host(i2, K);
            same &= host(b1, K) == host(bb2, K);
            const auto a1 = host(w1, K), a2 = host(w2, K), c1 = host(g1, K), c2 = host(g2, K), d1 = host(u1, K),
                       d2 = host(u2, K), e1 = host(x1, K), e2 = host(x2, K);
            same &= !std::memcmp(a1.data(), a2.data(), K * 4) && !std::memcmp(c1.data(), c2.data(), K * 4) &&
                    !std::memcmp(d1.data(), d2.data(), K * 4) && !std::memcmp(e1.data(), e2.data(), K * 4);
            for (int* q : {t1, t2, k1, k2, i1, i2}) cudaFree(q);
            for (float* q : {w1, w2, g1, g2, u1, u2, x1, x2, dr, db2}) cudaFree(q);
            cudaFree(b1), cudaFree(bb2);
        }
        expect_true("route_token: route and route_gather's values to the bit (40 tokens, ties among them)", same);
        cudaFree(dtab), cudaFree(dsg), cudaFree(dsu), cudaFree(dsd);
    }
    cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(dt);
}

void test_moe_pieces() {
    const int n = 37, F = 2304, C = 4608, T = 11, K = 8;
    // swiglu_cap over FP16 gate | up rows
    std::vector<uint16_t> gu((size_t) n * 2 * F);
    std::vector<float> guf(gu.size());
    {
        auto v = fvec(gu.size(), 12.0f);
        float* dv = dev(v);
        std::vector<int> idx(n * 2 * F / C);
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
        int* di = dev(idx);
        uint16_t* dg = dev_n<uint16_t>(gu.size());
        k::gather_f16(dv, di, (int) idx.size(), C, dg, 0);   // (also gather_f16 with the identity)
        gu = host(dg, gu.size());
        bool ok = true;
        for (size_t i = 0; i < gu.size(); ++i) {
            guf[i] = h2f_host(gu[i]);
            ok &= std::fabs(guf[i] - v[i]) <= 6e-4f * std::fabs(v[i]) + 1e-7f;
        }
        expect_true("gather_f16: FP16 of the rows", ok);
        cudaFree(dv), cudaFree(di), cudaFree(dg);
    }
    auto sg = fvec(n, 2.0f), su = fvec(n, 3.0f);
    uint16_t *dgu = dev(gu), *dh = dev_n<uint16_t>((size_t) n * F);
    float *dsg = dev(sg), *dsu = dev(su);
    k::swiglu_cap(dgu, n, F, dsg, dsu, 4.0f, 25.0f, dh, 0);
    const auto h = host(dh, (size_t) n * F);
    std::vector<float> hf(h.size());
    std::vector<double> want(h.size());
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < F; ++c) {
            const double g = (double) guf[(size_t) r * 2 * F + c] * sg[r], u = (double) guf[(size_t) r * 2 * F + F + c] * su[r];
            want[(size_t) r * F + c] = 4.0 * std::tanh(g / 4.0) / (1.0 + std::exp(-g)) * 25.0 * std::tanh(u / 25.0);
            hf[(size_t) r * F + c] = h2f_host(h[(size_t) r * F + c]);
        }
    expect("swiglu_cap (FP16 out)", hf, want, 6e-4, 1e-6);
    cudaFree(dgu), cudaFree(dh), cudaFree(dsg), cudaFree(dsu);

    // the combine: token t's K slots are rows inv[t][i] of y
    const int rows = T * K;
    std::vector<uint16_t> y((size_t) rows * C);
    std::vector<float> yf(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = (uint16_t) (rng() & 0x7BFF) | (uint16_t) ((rng() & 1) << 15);   // any finite FP16
        if (((y[i] >> 10) & 31) > 20) y[i] &= ~(uint16_t) (8 << 10);          // (keep the sums small)
        yf[i] = h2f_host(y[i]);
    }
    std::vector<int> inv(rows);
    for (int i = 0; i < rows; ++i) inv[i] = i;
    std::shuffle(inv.begin(), inv.end(), rng);
    auto wt = fvec(rows, 2.0f), base = fvec((size_t) T * C, 5.0f);
    uint16_t* dy = dev(y);
    int* dinv = dev(inv);
    float *dwt = dev(wt), *dout = dev(base);
    for (int add = 1; add >= 0; --add) {
        k::moe_combine(dy, dinv, dwt, T, K, C, dout, add, 0);
        std::vector<double> w2((size_t) T * C);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c) {
                double a = add ? base[(size_t) t * C + c] : 0.0;
                for (int i = 0; i < K; ++i) a += (double) wt[(size_t) t * K + i] * yf[(size_t) inv[(size_t) t * K + i] * C + c];
                w2[(size_t) t * C + c] = a;
            }
        expect(add ? "moe_combine (add)" : "moe_combine (overwrite)", host(dout, w2.size()), w2, 2e-5, 2e-4);
    }
    cudaFree(dy), cudaFree(dinv), cudaFree(dwt), cudaFree(dout);

    auto lgt = fvec(50000, 90.0f);
    float* dlg = dev(lgt);
    k::softcap(dlg, lgt.size(), 30.0f, 0);
    std::vector<double> w3(lgt.size());
    for (size_t i = 0; i < lgt.size(); ++i) w3[i] = 30.0 * std::tanh((double) lgt[i] / 30.0);
    expect("softcap", host(dlg, lgt.size()), w3, 2e-5);
    auto o = fvec(4096, 3.0f), g = fvec(4096, 8.0f);
    float *dob = dev(o), *dgb = dev(g);
    k::gate_mul(dob, dgb, o.size(), 0);
    std::vector<double> w4(o.size());
    for (size_t i = 0; i < o.size(); ++i) w4[i] = (double) o[i] / (1.0 + std::exp(-(double) g[i]));
    expect("gate_mul", host(dob, o.size()), w4, 2e-5);
    cudaFree(dlg), cudaFree(dob), cudaFree(dgb);
}

// NVFP4 by the format's definition (ggml's dequantize_row_nvfp4): 64 values in 36 bytes - four UE4M3 scales, then for
// each 16 values 8 bytes, value j < 8 the low nibble of byte j and value j + 8 its high one
double nvfp4_def(const uint8_t* blocks, size_t v) {
    static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint8_t* b = blocks + (v / 64) * 36;
    const int i = (int) (v % 64), sb = i / 16, j = i % 16;
    const uint8_t x = b[sb];
    double d = 0.0;
    if (x != 0 && x != 0x7F) {
        const int e = (x >> 3) & 0xF, m = x & 7;
        d = (e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7)) * 0.5;
    }
    const uint8_t byte = b[4 + sb * 8 + j % 8];
    return kv[j < 8 ? (byte & 0xF) : (byte >> 4)] * d;
}

// IQ1_M keeps its F16 block scale in the top nibbles of its 4 scale words (bytes 49, 51, 53, 55 of the block): the
// same finite and moderate exponent as the other types' d
void fix_iq1m_d(uint8_t* blk) {
    uint8_t* sc = blk + 48;
    uint16_t h = (uint16_t) ((sc[1] >> 4) | (sc[3] & 0xF0) | ((sc[5] & 0xF0) << 4) | ((sc[7] & 0xF0) << 8));
    h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
    for (int w = 0; w < 4; ++w) sc[2 * w + 1] = (uint8_t) ((sc[2 * w + 1] & 0x0F) | (((h >> (4 * w)) & 0xF) << 4));
}

void test_decode() {
    const int types[] = {k::kNVFP4,    k::kQ8_0,    k::kQ5_K,     k::kQ6_K,    k::kIQ3_XXS, k::kIQ4_XS,
                         k::kQ4_K,     k::kIQ2_XXS, k::kIQ2_XS,   k::kIQ2_S,   k::kIQ3_S,   k::kIQ4_NL,
                         k::kIQ1_S,    k::kIQ1_M,   k::kQ2_0,     k::kMXFP4};
    const char* names[] = {"NVFP4", "Q8_0", "Q5_K", "Q6_K", "IQ3_XXS", "IQ4_XS", "Q4_K",  "IQ2_XXS",
                           "IQ2_XS", "IQ2_S", "IQ3_S", "IQ4_NL", "IQ1_S", "IQ1_M", "Q2_0", "MXFP4"};
    for (int ti = 0; ti < 16; ++ti) {
        const int type = types[ti], bv = k::block_values(type);
        const RngHold hold(type == k::kQ2_0, type == k::kMXFP4);
        const size_t bb = k::block_bytes(type), nblk = 777, n = nblk * bv;
        std::vector<uint8_t> raw(nblk * bb);
        for (auto& b : raw) b = (uint8_t) rng();
        // the F16 scales: finite and moderate (random bits would give inf / nan scales)
        for (size_t b = 0; b < nblk; ++b) {
            auto fix = [&](size_t off) {
                uint8_t* p = raw.data() + b * bb + off;
                uint16_t h = (uint16_t) (p[0] | (p[1] << 8));
                h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
                p[0] = (uint8_t) h, p[1] = (uint8_t) (h >> 8);
            };
            if (type == k::kQ8_0) fix(0);
            if (type == k::kQ5_K) fix(0), fix(2);
            if (type == k::kQ6_K) fix(208);
        if (type == k::kIQ3_XXS || type == k::kIQ4_XS) fix(0);
            if (type == k::kQ4_K) fix(0), fix(2);
            if (type == k::kIQ2_XXS || type == k::kIQ2_XS || type == k::kIQ2_S || type == k::kIQ3_S ||
                type == k::kIQ4_NL || type == k::kIQ1_S || type == k::kQ2_0)
                fix(0);
            if (type == k::kMXFP4) raw[b * bb] = (uint8_t) (120 + raw[b * bb] % 8);   // (a moderate power of two)
            if (type == k::kIQ1_M) fix_iq1m_d(raw.data() + b * bb);
        }
        std::vector<float> hostv(n);
        k::decode_host(type, raw.data(), n, hostv.data());
        uint8_t* dr = dev(raw);
        float* d32 = dev_n<float>(n);
        uint16_t* d16 = dev_n<uint16_t>(n);
        k::decode_f32(type, dr, n, d32, 0);
        k::decode_f16(type, dr, n, d16, 0);
        const auto g32 = host(d32, n);
        const auto g16 = host(d16, n);
        bool same = std::memcmp(g32.data(), hostv.data(), n * sizeof(float)) == 0;
        char name[80];
        std::snprintf(name, sizeof name, "decode %s: device F32 = host, bit for bit", names[ti]);
        expect_true(name, same);
        bool f16_ok = true, exact = true;
        for (size_t i = 0; i < n; ++i) {
            const float back = h2f_host(g16[i]);
            f16_ok &= std::fabs(back - hostv[i]) <= 4.9e-4f * std::fabs(hostv[i]) + 6e-8f || !std::isfinite(back);
            exact &= back == hostv[i];
        }
        std::snprintf(name, sizeof name, "decode %s: FP16 = the value rounded%s", names[ti],
                      type == k::kNVFP4 ? " (exact)" : "");
        expect_true(name, f16_ok && (type != k::kNVFP4 || exact));
        if (type == k::kNVFP4) {
            bool def = true;
            for (size_t i = 0; i < n; ++i) def &= (double) hostv[i] == nvfp4_def(raw.data(), i);
            expect_true("decode NVFP4: the format's definition", def);
        }
        cudaFree(dr), cudaFree(d32), cudaFree(d16);
    }
}

// random blocks of `type` whose F16 scales are finite and moderate
std::vector<uint8_t> rand_blocks(int type, size_t n_values) {
    const size_t bb = k::block_bytes(type), nb = n_values / k::block_values(type);
    std::vector<uint8_t> raw(nb * bb);
    for (auto& b : raw) b = (uint8_t) rng();
    for (size_t b = 0; b < nb; ++b) {
        auto fix = [&](size_t off) {
            uint8_t* p = raw.data() + b * bb + off;
            uint16_t h = (uint16_t) (p[0] | (p[1] << 8));
            h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
            p[0] = (uint8_t) h, p[1] = (uint8_t) (h >> 8);
        };
        if (type == k::kQ8_0) fix(0);
        if (type == k::kQ5_K) fix(0), fix(2);
        if (type == k::kQ6_K) fix(208);
        if (type == k::kIQ3_XXS || type == k::kIQ4_XS) fix(0);
        if (type == k::kQ4_K) fix(0), fix(2);
        if (type == k::kIQ2_XXS || type == k::kIQ2_XS || type == k::kIQ2_S || type == k::kIQ3_S ||
            type == k::kIQ4_NL || type == k::kIQ1_S || type == k::kQ2_0)
            fix(0);
        if (type == k::kMXFP4) raw[b * bb] = (uint8_t) (120 + raw[b * bb] % 8);   // (a moderate power of two)
        if (type == k::kIQ1_M) fix_iq1m_d(raw.data() + b * bb);
    }
    return raw;
}

// ggml's dequantize_row_iq3_xxs / dequantize_row_iq4_xs, transcribed (ksigns_iq2xs[i] = i | parity(i) << 7)
// (ggml's tables themselves: ik2_iq_tables.h reads them from third_party/ggml/ggml-common.h)
static const uint32_t* const g_iq3xxs_grid = ik2_iq::host::iq3xxs_grid;
static const int8_t* const g_iq4nl = ik2_iq::host::kvalues_iq4nl;
void ggml_iq3_xxs(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* blk = x + i * 98;
        const float d = h2f_host((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint8_t* qs = blk + 2;
        const uint8_t* scales_and_signs = qs + 64;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t s7 = (aux32 >> 7 * l) & 127;
                uint32_t par = s7 ^ (s7 >> 4);   // (its parity, folded: portable)
                par ^= par >> 2;
                par ^= par >> 1;
                const uint8_t signs = (uint8_t) (s7 | (par & 1) << 7);
                const uint8_t* grid1 = (const uint8_t*) (g_iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* grid2 = (const uint8_t*) (g_iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * (signs & (1 << j) ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * (signs & (1 << (j + 4)) ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}
void ggml_iq4_xs(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* blk = x + i * 136;
        const float d = h2f_host((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint16_t scales_h = (uint16_t) (blk[2] | (blk[3] << 8));
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * g_iq4nl[qs[j] & 0xf];
                y[j + 16] = dl * g_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}
// ggml's ksigns_iq2xs[v]: the 7 sign bits of v, bit 7 their parity (folded here: portable)
uint32_t ksigns_host(uint32_t v) {
    v &= 127u;
    uint32_t p = v ^ (v >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return v | ((p & 1u) << 7);
}
static const uint64_t* const g_iq2xxs_grid = ik2_iq::host::iq2xxs_grid;
static const uint64_t* const g_iq2xs_grid = ik2_iq::host::iq2xs_grid;
static const uint64_t* const g_iq2s_grid = ik2_iq::host::iq2s_grid;
static const uint32_t* const g_iq3s_grid = ik2_iq::host::iq3s_grid;
// ggml's dequantize_row_iq2_xxs, transcribed
void ggml_iq2_xxs(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 66;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        uint32_t aux32[2];
        const uint8_t* aux8 = (const uint8_t*) aux32;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            std::memcpy(aux32, b + 2 + 8 * ib32, 8);
            const float db = d * (0.5f + (float) (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*) (g_iq2xxs_grid + aux8[l]);
                const uint8_t signs = (uint8_t) ksigns_host(aux32[1] >> (7 * l));
                for (int j = 0; j < 8; ++j)
                    y[i * 256 + ib32 * 32 + 8 * l + j] = db * (float) grid[j] * (signs & (1 << j) ? -1.f : 1.f);
            }
        }
    }
}
// ggml's dequantize_row_iq2_xs (qs: uint16_t[32] past d, each a 9-bit grid index and 7 sign bits)
void ggml_iq2_xs(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 74;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db[2] = {d * (0.5f + (float) (b[66 + ib32] & 0xF)) * 0.25f,
                                 d * (0.5f + (float) (b[66 + ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                uint16_t q16 = 0;
                std::memcpy(&q16, b + 2 + 8 * ib32 + 2 * l, 2);
                const uint8_t* grid = (const uint8_t*) (g_iq2xs_grid + (q16 & 511));
                const uint8_t signs = (uint8_t) ksigns_host(q16 >> 9);
                for (int j = 0; j < 8; ++j)
                    y[i * 256 + ib32 * 32 + 8 * l + j] =
                        db[l / 2] * (float) grid[j] * (signs & (1 << j) ? -1.f : 1.f);
            }
        }
    }
}
// ggml's dequantize_row_iq2_s (qs [64]: 32 grid bytes then 32 sign bytes; qh [8]; scales [8])
void ggml_iq2_s(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 82;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        const uint8_t* qs = b + 2;
        const uint8_t* qh = b + 66;
        const uint8_t* signs = b + 34;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db[2] = {d * (0.5f + (float) (b[74 + ib32] & 0xF)) * 0.25f,
                                 d * (0.5f + (float) (b[74 + ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                const int idx = qs[4 * ib32 + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                const uint8_t* grid = (const uint8_t*) (g_iq2s_grid + idx);
                const uint8_t sg = signs[4 * ib32 + l];
                for (int j = 0; j < 8; ++j)
                    y[i * 256 + ib32 * 32 + 8 * l + j] =
                        db[l / 2] * (float) grid[j] * (sg & (1 << j) ? -1.f : 1.f);
            }
        }
    }
}
// ggml's dequantize_row_iq3_s (a scale a 32-value half: 1 + 2 s)
void ggml_iq3_s(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 110;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        const uint8_t* scales = b + 106;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db = d * (float) (1 + 2 * ((scales[ib32 / 2] >> 4 * (ib32 % 2)) & 0xF));
            const uint8_t* qs = b + 2 + 8 * ib32;
            const uint8_t h = b[66 + ib32];
            const uint8_t* sg = b + 74 + 4 * ib32;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* g1 = (const uint8_t*) (g_iq3s_grid + (qs[2 * l + 0] | ((h << (8 - 2 * l)) & 256)));
                const uint8_t* g2 = (const uint8_t*) (g_iq3s_grid + (qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[i * 256 + ib32 * 32 + 8 * l + j + 0] = db * (float) g1[j] * (sg[l] & (1 << j) ? -1.f : 1.f);
                    y[i * 256 + ib32 * 32 + 8 * l + j + 4] =
                        db * (float) g2[j] * (sg[l] & (1 << (j + 4)) ? -1.f : 1.f);
                }
            }
        }
    }
}
// ggml's dequantize_row_iq4_nl
void ggml_iq4_nl(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 32; ++i) {
        const uint8_t* b = x + i * 18;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        for (int j = 0; j < 16; ++j) {
            y[i * 32 + j + 0] = d * (float) g_iq4nl[b[2 + j] & 0xF];
            y[i * 32 + j + 16] = d * (float) g_iq4nl[b[2 + j] >> 4];
        }
    }
}
// ggml's get_scale_min_k4 and dequantize_row_q4_K
void get_scale_min_k4_host(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63, m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
void ggml_q4_K(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 144;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = h2f_host((uint16_t) (b[2] | (b[3] << 8)));
        const uint8_t* q = b + 16;
        float* yy = y + i * 256;
        int v = 0, is = 0;
        for (int j = 0; j < 256; j += 64) {
            int sc, m;
            get_scale_min_k4_host(is + 0, b + 4, sc, m);
            const float d1 = d * (float) sc, m1 = mn * (float) m;
            get_scale_min_k4_host(is + 1, b + 4, sc, m);
            const float d2 = d * (float) sc, m2 = mn * (float) m;
            for (int l = 0; l < 32; ++l) yy[v++] = d1 * (float) (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) yy[v++] = d2 * (float) (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}
// ggml's dequantize_row_iq1_s / dequantize_row_iq1_m, transcribed (the host's grid: 8 int8 an entry; the delta 1/8)
static const uint64_t* const g_iq1s_grid = ik2_iq::host::iq1s_grid;
void ggml_iq1_s(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 50;
        const float d = h2f_host((uint16_t) (b[0] | (b[1] << 8)));
        const uint8_t* qs = b + 2;
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t qh = 0;
            std::memcpy(&qh, b + 34 + 2 * ib, 2);
            const float dl = d * (float) (2 * ((qh >> 12) & 7) + 1);
            const float delta = qh & 0x8000 ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = (const int8_t*) (g_iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) y[i * 256 + ib * 32 + 8 * l + j] = dl * ((float) grid[j] + delta);
            }
            qs += 4;
        }
    }
}
void ggml_iq1_m(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 256; ++i) {
        const uint8_t* b = x + i * 56;
        const uint8_t* qs = b;
        const uint8_t* qh = b + 32;
        uint16_t sc[4];
        std::memcpy(sc, b + 48, 8);
        const uint16_t u16 =
            (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = h2f_host(u16);
        float delta[4];
        uint16_t idx[4];
        for (int ib = 0; ib < 8; ++ib) {
            const float dl1 = d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            idx[0] = (uint16_t) (qs[0] | ((qh[0] << 8) & 0x700));
            idx[1] = (uint16_t) (qs[1] | ((qh[0] << 4) & 0x700));
            idx[2] = (uint16_t) (qs[2] | ((qh[1] << 8) & 0x700));
            idx[3] = (uint16_t) (qs[3] | ((qh[1] << 4) & 0x700));
            delta[0] = qh[0] & 0x08 ? -0.125f : 0.125f;
            delta[1] = qh[0] & 0x80 ? -0.125f : 0.125f;
            delta[2] = qh[1] & 0x08 ? -0.125f : 0.125f;
            delta[3] = qh[1] & 0x80 ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = (const int8_t*) (g_iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j)
                    y[i * 256 + ib * 32 + 8 * l + j] = (l < 2 ? dl1 : dl2) * ((float) grid[j] + delta[l]);
            }
            qs += 4;
            qh += 2;
        }
    }
}
// ggml's dequantize_row_q2_0 (64 values: an F16 d, 16 bytes of 2-bit codes, a value (code - 1) d) and
// dequantize_row_mxfp4 (32 values: a byte e, d = 2^(e - 127) / 2 with ggml's two denormals, 16 bytes of 4-bit codes
// of the values 0 1 2 3 4 6 8 12 and their negatives - low nibbles the first 16 values), transcribed
void ggml_q2_0(const uint8_t* x, float* y, size_t k) {
    for (size_t i = 0; i < k / 64; ++i) {
        const uint8_t* blk = x + i * 18;
        const float d = h2f_host((uint16_t) (blk[0] | (blk[1] << 8)));
        for (int j = 0; j < 64; ++j) y[i * 64 + j] = (float) ((int) ((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
    }
}
void ggml_mxfp4(const uint8_t* x, float* y, size_t k) {
    static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (size_t i = 0; i < k / 32; ++i) {
        const uint8_t* blk = x + i * 17;
        const uint32_t bits = blk[0] < 2 ? 0x00200000u << blk[0] : (uint32_t) (blk[0] - 1) << 23;
        float d;
        std::memcpy(&d, &bits, 4);
        for (int j = 0; j < 16; ++j) {
            y[i * 32 + j] = (float) kv[blk[1 + j] & 0x0F] * d;
            y[i * 32 + j + 16] = (float) kv[blk[1 + j] >> 4] * d;
        }
    }
}
void test_iq_ref() {
    struct Ref {
        int type;
        void (*fn)(const uint8_t*, float*, size_t);
        const char* name;
    };
    const Ref refs[] = {{k::kIQ3_XXS, ggml_iq3_xxs, "IQ3_XXS"}, {k::kIQ4_XS, ggml_iq4_xs, "IQ4_XS"},
                        {k::kQ4_K, ggml_q4_K, "Q4_K"},         {k::kIQ2_XXS, ggml_iq2_xxs, "IQ2_XXS"},
                        {k::kIQ2_XS, ggml_iq2_xs, "IQ2_XS"},   {k::kIQ2_S, ggml_iq2_s, "IQ2_S"},
                        {k::kIQ3_S, ggml_iq3_s, "IQ3_S"},     {k::kIQ4_NL, ggml_iq4_nl, "IQ4_NL"},
                        {k::kIQ1_S, ggml_iq1_s, "IQ1_S"},     {k::kIQ1_M, ggml_iq1_m, "IQ1_M"},
                        {k::kQ2_0, ggml_q2_0, "Q2_0"},        {k::kMXFP4, ggml_mxfp4, "MXFP4"}};
    for (const Ref& r : refs) {
        const RngHold hold(r.type == k::kQ2_0, r.type == k::kMXFP4);
        const size_t n = 256 * 333;
        auto raw = rand_blocks(r.type, n);
        std::vector<float> want(n), got(n);
        r.fn(raw.data(), want.data(), n);
        k::decode_host(r.type, raw.data(), n, got.data());
        char name[64];
        std::snprintf(name, sizeof name, "decode_host %s = ggml", r.name);
        expect(name, got, std::vector<double>(want.begin(), want.end()), 0.0, 0.0);
    }
}

void test_experts_mv() {
    const int C = 512, F = 256, S = 5;
    struct Case {
        int tg, tu, td;
        const char* name;
    };
    const Case cases[] = {{k::kNVFP4, k::kNVFP4, k::kNVFP4, "NVFP4"},
                          {k::kQ5_K, k::kQ5_K, k::kQ6_K, "Q5_K / Q6_K"},
                          {k::kQ8_0, k::kNVFP4, k::kQ6_K, "mixed"},
                          {k::kIQ3_XXS, k::kIQ3_XXS, k::kNVFP4, "IQ3_XXS / NVFP4"},
                          {k::kIQ4_XS, k::kIQ4_XS, k::kQ6_K, "IQ4_XS / Q6_K"},
                          {k::kIQ2_XXS, k::kIQ2_XXS, k::kNVFP4, "IQ2_XXS / NVFP4"},
                          {k::kIQ2_XS, k::kIQ2_XS, k::kNVFP4, "IQ2_XS / NVFP4"},
                          {k::kIQ2_S, k::kIQ2_S, k::kIQ4_NL, "IQ2_S / IQ4_NL"},
                          {k::kIQ3_S, k::kIQ3_S, k::kNVFP4, "IQ3_S / NVFP4"},
                          {k::kIQ3_XXS, k::kIQ3_XXS, k::kIQ4_NL, "IQ3_XXS / IQ4_NL"},
                          {k::kIQ4_NL, k::kIQ4_NL, k::kNVFP4, "IQ4_NL / NVFP4"},
                          {k::kQ4_K, k::kQ4_K, k::kNVFP4, "Q4_K / NVFP4"},
                          {k::kIQ1_S, k::kIQ1_S, k::kIQ1_S, "IQ1_S"},
                          {k::kIQ1_M, k::kIQ1_M, k::kIQ1_M, "IQ1_M"},
                          {k::kIQ2_XXS, k::kIQ2_XXS, k::kIQ1_S, "IQ2_XXS / IQ1_S"},
                          {k::kIQ2_XXS, k::kIQ2_XXS, k::kIQ1_M, "IQ2_XXS / IQ1_M"},
                          {k::kIQ2_S, k::kIQ2_S, k::kQ2_0, "IQ2_S / Q2_0"},
                          {k::kIQ1_S, k::kIQ1_S, k::kQ2_0, "IQ1_S / Q2_0"},
                          {k::kIQ2_S, k::kIQ2_S, k::kMXFP4, "IQ2_S / MXFP4"},
                          {k::kQ2_0, k::kMXFP4, k::kNVFP4, "Q2_0 / MXFP4 / NVFP4"}};
    for (const Case& cs : cases) {
        const RngHold hold(cs.tg == k::kIQ2_S && cs.td == k::kQ2_0, cs.tg == k::kQ2_0);
        const int E = 3;
        auto g = rand_blocks(cs.tg, (size_t) E * F * C), u = rand_blocks(cs.tu, (size_t) E * F * C),
             d = rand_blocks(cs.td, (size_t) E * C * F);
        const size_t eb0 = g.size() / E, eb1 = u.size() / E, eb2 = d.size() / E;
        // each expert's blob: gate | up | down, 256-byte aligned slots
        const size_t slot = (eb0 + eb1 + eb2 + 255) / 256 * 256;
        std::vector<uint8_t> pool(slot * E);
        for (int e = 0; e < E; ++e) {
            std::memcpy(pool.data() + e * slot, g.data() + e * eb0, eb0);
            std::memcpy(pool.data() + e * slot + eb0, u.data() + e * eb1, eb1);
            std::memcpy(pool.data() + e * slot + eb0 + eb1, d.data() + e * eb2, eb2);
        }
        uint8_t* dpool = dev(pool);
        const int pick[S] = {2, 0, 2, 1, 0}, tok[S] = {0, 1, 1, 2, 0};
        std::vector<const uint8_t*> blob(S);
        for (int i = 0; i < S; ++i) blob[i] = dpool + pick[i] * slot;
        const uint8_t** dblob = nullptr;
        CU(cudaMalloc(&dblob, S * sizeof(void*)));
        CU(cudaMemcpy(dblob, blob.data(), S * sizeof(void*), cudaMemcpyHostToDevice));
        auto x = fvec((size_t) 3 * C, 2.0f);
        float *dx = dev(x), *dgu = dev_n<float>((size_t) S * 2 * F), *dy = dev_n<float>((size_t) S * C);
        int* dtok = dev(std::vector<int>(tok, tok + S));
        k::experts_gate_up(dblob, dtok, S, cs.tg, cs.tu, eb0, dx, C, F, dgu, 0);
        std::vector<uint16_t> h((size_t) S * F);
        std::vector<float> hf(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] = (uint16_t) ((rng() & 0x3BFF) | ((rng() & 1) << 15));
            hf[i] = h2f_host(h[i]);
        }
        uint16_t* dh = dev(h);
        k::experts_down(dblob, S, cs.td, eb0 + eb1, dh, C, F, dy, 0);
        std::vector<double> want_gu((size_t) S * 2 * F), want_y((size_t) S * C);
        std::vector<float> row(C > F ? C : F);
        for (int i = 0; i < S; ++i) {
            const int e = pick[i];
            for (int r = 0; r < 2 * F; ++r) {
                const bool up = r >= F;
                const int rr = up ? r - F : r;
                const int ty = up ? cs.tu : cs.tg;
                const uint8_t* w = (up ? u.data() + e * eb1 : g.data() + e * eb0) + (size_t) rr * (eb0 / F);
                if (up) w = u.data() + e * eb1 + (size_t) rr * (eb1 / F);
                k::decode_host(ty, w, C, row.data());
                double a = 0;
                for (int c = 0; c < C; ++c) a += (double) row[c] * x[(size_t) tok[i] * C + c];
                want_gu[(size_t) i * 2 * F + r] = a;
            }
            for (int r = 0; r < C; ++r) {
                k::decode_host(cs.td, d.data() + e * eb2 + (size_t) r * (eb2 / C), F, row.data());
                double a = 0;
                for (int c = 0; c < F; ++c) a += (double) row[c] * hf[(size_t) i * F + c];
                want_y[(size_t) i * C + r] = a;
            }
        }
        char name[64];
        std::snprintf(name, sizeof name, "experts_gate_up %s", cs.name);
        expect(name, host(dgu, want_gu.size()), want_gu, 2e-4, 2e-3);
        std::snprintf(name, sizeof name, "experts_down %s", cs.name);
        expect(name, host(dy, want_y.size()), want_y, 2e-4, 2e-3);
        // S = 1 path (<4, 2> launch config)
        k::experts_gate_up(dblob, dtok, 1, cs.tg, cs.tu, eb0, dx, C, F, dgu, 0);
        k::experts_down(dblob, 1, cs.td, eb0 + eb1, dh, C, F, dy, 0);
        std::snprintf(name, sizeof name, "experts_gate_up S=1 %s", cs.name);
        expect(name, host(dgu, 2 * F), std::vector<double>(want_gu.begin(), want_gu.begin() + 2 * F), 2e-4, 2e-3);
        std::snprintf(name, sizeof name, "experts_down S=1 %s", cs.name);
        expect(name, host(dy, C), std::vector<double>(want_y.begin(), want_y.begin() + C), 2e-4, 2e-3);
        cudaFree(dpool), cudaFree(dblob), cudaFree(dx), cudaFree(dgu), cudaFree(dy), cudaFree(dtok), cudaFree(dh);
    }
}

// the grouped kernels against the per-slot ones: 8 tokens, variable group sizes (1, 2, 3, 5, 8) over all quant types
void test_experts_grouped() {
    const int C = 512, F = 256, E = 5, T = 8, K = 8, S = T * K;
    const int types[][3] = {{k::kNVFP4, k::kNVFP4, k::kNVFP4},
                            {k::kQ5_K, k::kQ5_K, k::kQ6_K},
                            {k::kQ8_0, k::kQ8_0, k::kQ8_0},
                            {k::kQ8_0, k::kNVFP4, k::kQ6_K},
                            {k::kIQ3_XXS, k::kIQ3_XXS, k::kNVFP4},
                            {k::kIQ4_XS, k::kIQ4_XS, k::kQ6_K},
                            {k::kIQ2_XXS, k::kIQ2_XS, k::kNVFP4},
                            {k::kIQ2_S, k::kIQ3_S, k::kIQ4_NL},
                            {k::kQ4_K, k::kQ4_K, k::kNVFP4},
                            {k::kIQ2_XXS, k::kIQ2_XXS, k::kIQ1_S},
                            {k::kIQ1_S, k::kIQ1_M, k::kIQ1_M}};
    const char* tnames[] = {"NVFP4", "Q5_K/Q6_K", "Q8_0", "Q8_0/NVFP4/Q6_K", "IQ3_XXS/NVFP4", "IQ4_XS/Q6_K",
                            "IQ2_XXS/IQ2_XS/NVFP4", "IQ2_S/IQ3_S/IQ4_NL", "Q4_K/NVFP4", "IQ2_XXS/IQ1_S",
                            "IQ1_S/IQ1_M"};
    for (int ti = 0; ti < 11; ++ti) {
        const auto& ty = types[ti];
        auto g = rand_blocks(ty[0], (size_t) E * F * C), u = rand_blocks(ty[1], (size_t) E * F * C),
             d = rand_blocks(ty[2], (size_t) E * C * F);
        const size_t eb0 = g.size() / E, eb1 = u.size() / E, eb2 = d.size() / E, slot = (eb0 + eb1 + eb2 + 255) / 256 * 256;
        std::vector<uint8_t> pool(slot * E);
        for (int e = 0; e < E; ++e) {
            std::memcpy(pool.data() + e * slot, g.data() + e * eb0, eb0);
            std::memcpy(pool.data() + e * slot + eb0, u.data() + e * eb1, eb1);
            std::memcpy(pool.data() + e * slot + eb0 + eb1, d.data() + e * eb2, eb2);
        }
        uint8_t* dpool = dev(pool);
        // Assign experts so group sizes hit 1, 2, 3, 5, 8 across the 5 experts (distinct within each token)
        const int want_ng[E] = {1, 2, 3, 5, 8};
        std::vector<const uint8_t*> blob(S);
        std::vector<int> tok(S), gn, gtok, grow;
        std::vector<const uint8_t*> gb;
        std::vector<int> pick(S, -1);
        for (int e = 0; e < E; ++e)
            for (int t = 0; t < want_ng[e]; ++t) pick[t * K + e] = e;
        std::vector<int> idx;   // the slots in use
        for (int i = 0; i < S; ++i)
            if (pick[i] >= 0) idx.push_back(i);
        const int n = (int) idx.size();
        std::vector<int> gi(E, -1);
        for (int r = 0; r < n; ++r) {
            const int i = idx[r], e = pick[i];
            blob[r] = dpool + e * slot;
            tok[r] = i / K;
            if (gi[e] < 0) {
                gi[e] = (int) gb.size();
                gb.push_back(dpool + e * slot);
                gn.push_back(0);
                gtok.resize(gtok.size() + k::kGroupMax);
                grow.resize(grow.size() + k::kGroupMax);
            }
            const int gg = gi[e];
            gtok[gg * k::kGroupMax + gn[gg]] = i / K;
            grow[gg * k::kGroupMax + gn[gg]] = r;
            ++gn[gg];
        }
        const uint8_t** dblob = nullptr;
        const uint8_t** dgb = nullptr;
        CU(cudaMalloc(&dblob, n * sizeof(void*)));
        CU(cudaMalloc(&dgb, gb.size() * sizeof(void*)));
        CU(cudaMemcpy(dblob, blob.data(), n * sizeof(void*), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dgb, gb.data(), gb.size() * sizeof(void*), cudaMemcpyHostToDevice));
        int *dtok = dev(tok), *dgn = dev(gn), *dgt = dev(gtok), *dgr = dev(grow);
        auto x = fvec((size_t) T * C, 2.0f);
        std::vector<uint16_t> h((size_t) n * F);
        for (auto& v : h) v = (uint16_t) ((rng() & 0x3BFF) | ((rng() & 1) << 15));
        float *dx = dev(x), *gu1 = dev_n<float>((size_t) n * 2 * F), *gu2 = dev_n<float>((size_t) n * 2 * F);
        float *y1 = dev_n<float>((size_t) n * C), *y2 = dev_n<float>((size_t) n * C);
        uint16_t* dh = dev(h);
        k::experts_gate_up(dblob, dtok, n, ty[0], ty[1], eb0, dx, C, F, gu1, 0);
        k::experts_gate_up_g(dgb, dgn, dgt, dgr, (int) gb.size(), ty[0], ty[1], eb0, dx, C, F, gu2, 0);
        k::experts_down(dblob, n, ty[2], eb0 + eb1, dh, C, F, y1, 0);
        k::experts_down_g(dgb, dgn, dgr, (int) gb.size(), ty[2], eb0 + eb1, dh, C, F, y2, 0);
        const auto a1 = host(gu1, (size_t) n * 2 * F), b1 = host(y1, (size_t) n * C);
        std::vector<double> wa(a1.begin(), a1.end()), wb(b1.begin(), b1.end());
        char name[80];
        std::snprintf(name, sizeof name, "experts_gate_up_g (%zu groups) %s", gb.size(), tnames[ti]);
        // (two F32 orders of the same sums: random NVFP4 blocks make terms of 1e3 - 1e4 that cancel to a few units,
        //  so the absolute part of the tolerance follows the terms, not the result)
        expect(name, host(gu2, wa.size()), wa, 1e-4, 2e-2);
        std::snprintf(name, sizeof name, "experts_down_g %s", tnames[ti]);
        // (the same two orders over F terms: 1 of 9728 sums went 2e-3 off at a value of 6.5, IQ4_XS / Q6_K on H200)
        expect(name, host(y2, wb.size()), wb, 1e-4, 5e-3);
        for (void* q : {(void*) dpool, (void*) dblob, (void*) dgb, (void*) dtok, (void*) dgn, (void*) dgt, (void*) dgr,
                        (void*) dx, (void*) gu1, (void*) gu2, (void*) y1, (void*) y2, (void*) dh})
            cudaFree(q);
    }
}

// several queries against attn_decode a query at a time
void test_attn_multi() {
    const int H = 48, KV = 8, D = 128, d_rel = 16, ctx = 3100, nq = 8;
    auto kc = fvec((size_t) ctx * KV * D), vc = fvec((size_t) ctx * KV * D);
    auto q = fvec((size_t) nq * H * D, 3.0f), r = fvec((size_t) nq * H * d_rel, 2.0f), sink = fvec((size_t) nq * H, 3.0f),
         proj = fvec((size_t) 1024 * d_rel);
    float *dk = dev(kc), *dv = dev(vc), *dq = dev(q), *dr = dev(r), *ds = dev(sink), *dp = dev(proj);
    float *scratch = dev_n<float>((size_t) nq * H * (ctx + 32 * 130)), *out = dev_n<float>((size_t) nq * H * D),
          *one = dev_n<float>((size_t) H * D);
    const float scale = 1.0f / std::sqrt(128.0f);
    struct Case { int pos0, window; const char* name; };
    const Case cases[] = {{3000, 1 << 30, "attn_multi full, 8 queries at 3000"}, {2500, 1024, "attn_multi sliding 1024"},
                          {0, 1 << 30, "attn_multi from position 0"}, {100, 1 << 30, "attn_multi at 100 (one run)"}};
    for (const Case& cs : cases) {
        const int k0 = cs.window < (1 << 30) ? std::max(0, cs.pos0 - cs.window + 1) : 0, nk = cs.pos0 + nq - k0;
        k::attn_multi(dq, dr, ds, dk, dv, nq, H, KV, k0, nk, cs.pos0, scale, dp, d_rel, 1024, cs.window, scratch, out, 0);
        const auto got = host(out, (size_t) nq * H * D);
        std::vector<double> want((size_t) nq * H * D);
        for (int qi = 0; qi < nq; ++qi) {
            const int qp = cs.pos0 + qi, kq = cs.window < (1 << 30) ? std::max(0, qp - cs.window + 1) : 0;
            k::attn_decode(dq + (size_t) qi * H * D, dr + (size_t) qi * H * d_rel, ds + (size_t) qi * H, dk, dv, H, KV, D,
                           kq, qp + 1 - kq, qp, scale, dp, d_rel, 1024, cs.window, scratch, one, 0);
            const auto o1 = host(one, (size_t) H * D);
            for (size_t j = 0; j < o1.size(); ++j) want[(size_t) qi * H * D + j] = o1[j];
        }
        expect(cs.name, got, want, 1e-4, 1e-6);
    }
    for (float* p : {dk, dv, dq, dr, ds, dp, scratch, out, one}) cudaFree(p);
}

void test_mv_blocks() {
    struct Case {
        int type, N, K;
        const char* name;
    };
    const Case cases[] = {
        {k::kQ8_0, 384, 4608, "Q8_0 N=384"},
        {k::kQ8_0, 1031, 6144, "Q8_0 N=1031"},
        {k::kQ8_0, 2307, 4608, "Q8_0 N=2307"},
        {k::kQ8_0, 33, 96, "Q8_0 odd nb"},
        {k::kNVFP4, 1031, 6144, "NVFP4 N=1031"},
        {k::kQ6_K, 1031, 6144, "Q6_K N=1031"},
        {k::kQ6_K, 4608, 4608, "Q6_K N=4608"},
        {k::kQ6_K, 7, 256, "Q6_K N=7 K=256"},
        {k::kQ5_K, 513, 4608, "Q5_K N=513"},
        {k::kIQ3_XXS, 1031, 4608, "IQ3_XXS N=1031"},
        {k::kIQ4_XS, 513, 4608, "IQ4_XS N=513"},
        {k::kQ4_K, 513, 4608, "Q4_K N=513"},
        {k::kIQ2_XXS, 1031, 4608, "IQ2_XXS N=1031"},
        {k::kIQ2_XS, 513, 4608, "IQ2_XS N=513"},
        {k::kIQ2_S, 1031, 4608, "IQ2_S N=1031"},
        {k::kIQ3_S, 513, 4608, "IQ3_S N=513"},
        {k::kIQ4_NL, 1031, 4608, "IQ4_NL N=1031"},
        {k::kIQ1_S, 1031, 4608, "IQ1_S N=1031"},
        {k::kIQ1_M, 513, 4608, "IQ1_M N=513"},
        {k::kQ2_0, 1031, 4608, "Q2_0 N=1031"},
        {k::kMXFP4, 513, 4608, "MXFP4 N=513"},
    };
    for (const Case& cs : cases) {
        const RngHold hold(cs.type == k::kQ2_0, cs.type == k::kMXFP4);
        const int N = cs.N, K = cs.K;
        auto raw = rand_blocks(cs.type, (size_t) N * K);
        auto x = fvec(K, 2.0f);
        uint8_t* dw = dev(raw);
        float *dx = dev(x), *dy = dev_n<float>(N);
        k::mv_blocks(cs.type, dw, N, K, dx, dy, 0);
        std::vector<double> want(N);
        std::vector<float> row(K);
        const size_t rb = raw.size() / N;
        for (int r = 0; r < N; ++r) {
            k::decode_host(cs.type, raw.data() + (size_t) r * rb, K, row.data());
            double a = 0;
            for (int c = 0; c < K; ++c) a += (double) row[c] * x[c];
            want[r] = a;
        }
        char name[64];
        std::snprintf(name, sizeof name, "mv_blocks %s", cs.name);
        // Cancellation over K=4608..6144 random blocks leaves ~1e-2 F32 rounding residual (same as test_experts_grouped).
        expect(name, host(dy, N), want, 2e-4, K > 2048 ? 3e-2 : 2e-3);
        // a window's tokens in one launch: each token's row is mv_blocks' to the bit
        for (int T : {2, 5, 8}) {
            const int x_ld = K + 16, y_ld = N + 3;
            auto xt = fvec((size_t) T * x_ld, 2.0f);
            float *dxt = dev(xt), *dyt = dev_n<float>((size_t) T * y_ld), *dy1 = dev_n<float>(N);
            k::mv_blocks_rows(cs.type, dw, N, K, dxt, x_ld, T, dyt, y_ld, 0);
            const auto got = host(dyt, (size_t) T * y_ld);
            size_t diff = 0;
            for (int t = 0; t < T; ++t) {
                k::mv_blocks_ref(cs.type, dw, N, K, dxt + (size_t) t * x_ld, dy1, 0);
                const auto one = host(dy1, N);
                diff += std::memcmp(one.data(), got.data() + (size_t) t * y_ld, (size_t) N * sizeof(float)) != 0;
                k::mv_blocks(cs.type, dw, N, K, dxt + (size_t) t * x_ld, dy1, 0);   // (a token's own kernel too)
                const auto tok = host(dy1, N);
                diff += std::memcmp(one.data(), tok.data(), (size_t) N * sizeof(float)) != 0;
            }
            std::snprintf(name, sizeof name, "mv_blocks_rows / mv_blocks %s T=%d = the row dots bit for bit", cs.name, T);
            expect_true(name, diff == 0);
            cudaFree(dxt), cudaFree(dyt), cudaFree(dy1);
        }
        cudaFree(dw), cudaFree(dx), cudaFree(dy);
    }
}

void test_attn_decode() {
    const int H = 48, KV = 8, D = 128, d_rel = 16, ctx = 3000;
    struct Case {
        int k0, nk, qpos, extent, window;
        const char* name;
    };
    const Case cases[] = {{0, 1, 0, 1024, 1 << 30, "attn_decode first token"},
                          {0, 2500, 2499, 1024, 1 << 30, "attn_decode full, 2500 keys"},
                          {1476, 1024, 2499, 1024, 1024, "attn_decode sliding 1024"},
                          {0, 200, 199, 1024, 1 << 30, "attn_decode full, 200 keys (one run)"},
                          {0, 2999, 2998, 64, 1 << 30, "attn_decode full, 2999 keys, extent 64"}};
    auto kc = fvec((size_t) ctx * KV * D), vc = fvec((size_t) ctx * KV * D);
    auto q = fvec((size_t) H * D, 3.0f), r = fvec((size_t) H * d_rel, 2.0f), sink = fvec(H, 3.0f),
         proj = fvec((size_t) 1024 * d_rel);
    float *dk = dev(kc), *dv = dev(vc), *dq = dev(q), *dr = dev(r), *ds = dev(sink), *dp = dev(proj);
    float *scratch = dev_n<float>((size_t) H * ctx + (size_t) H * 32 * 130), *dout = dev_n<float>((size_t) H * D);
    const float scale = 1.0f / std::sqrt(128.0f);
    for (const Case& cs : cases) {
        k::attn_decode(dq, dr, ds, dk, dv, H, KV, D, cs.k0, cs.nk, cs.qpos, scale, dp, d_rel, cs.extent, cs.window,
                       scratch, dout, 0);
        std::vector<double> want((size_t) H * D);
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / KV);
            std::vector<double> l(cs.nk);
            double m = sink[h];
            for (int j = 0; j < cs.nk; ++j) {
                const int dist = cs.qpos - (cs.k0 + j);
                if (dist < 0 || dist >= cs.window) {
                    l[j] = -INFINITY;
                    continue;
                }
                double a = 0;
                for (int d = 0; d < D; ++d) a += (double) q[h * D + d] * kc[((size_t) (cs.k0 + j) * KV + g) * D + d];
                a *= scale;
                if (dist < cs.extent)
                    for (int e = 0; e < d_rel; ++e) a += (double) r[h * d_rel + e] * proj[(size_t) dist * d_rel + e];
                l[j] = a;
                m = std::max(m, a);
            }
            double sum = std::exp(sink[h] - m);
            for (int j = 0; j < cs.nk; ++j) sum += std::exp(l[j] - m);
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int j = 0; j < cs.nk; ++j)
                    o += std::exp(l[j] - m) / sum * vc[((size_t) (cs.k0 + j) * KV + g) * D + d];
                want[(size_t) h * D + d] = o;
            }
        }
        expect(cs.name, host(dout, want.size()), want, 2e-4, 1e-6);
    }
    for (float* p : {dk, dv, dq, dr, ds, dp, scratch, dout}) cudaFree(p);
}

void test_argmax() {
    // argmax_sum: multi-block (200058), single-block (777), null b/c, unaligned, and tie-breaking (lower index)
    {
        const int n = 200058;
        auto a = fvec(n, 5.0f), b = fvec(n, 5.0f), c = fvec(n, 5.0f);
        // Set two exact ties across blocks (500 and 150000) above the random range
        a[500] = 20.0f, b[500] = 10.0f, c[500] = 5.0f;
        a[150000] = 20.0f, b[150000] = 10.0f, c[150000] = 5.0f;
        float *da = dev(a), *db = dev(b), *dc = dev(c);
        int* dout = dev_n<int>(1);
        k::argmax_sum(da, db, dc, n, dout, 0);
        expect_true("argmax_sum (a+b+c, tie)", host(dout, 1)[0] == 500);
        a[199999] = 50.0f;
        CU(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        k::argmax_sum(da, nullptr, nullptr, n, dout, 0);
        expect_true("argmax_sum (a only, multi)", host(dout, 1)[0] == 199999);
        k::argmax_sum(da + 1, db + 1, nullptr, n - 1, dout, 0);
        int want_unaligned = 0;
        float best_u = -1e30f;
        for (int i = 0; i < n - 1; ++i) {
            const float v = a[1 + i] + b[1 + i];
            if (v > best_u) best_u = v, want_unaligned = i;
        }
        expect_true("argmax_sum (unaligned)", host(dout, 1)[0] == want_unaligned);
        k::argmax_sum(da, db, dc, 777, dout, 0);
        expect_true("argmax_sum (single block)", host(dout, 1)[0] == 500);
        cudaFree(da), cudaFree(db), cudaFree(dc), cudaFree(dout);
    }
    // argmax_rows: 8 rows x 200058 cols with ld = 201024, plus single-block case
    {
        const int rows = 8, cols = 200058, ld = 201024;
        auto x = fvec((size_t) rows * ld, 5.0f);
        x[3 * (size_t) ld + 1234] = 30.0f;
        x[3 * (size_t) ld + 180000] = 30.0f;
        float* dx = dev(x);
        int* dout = dev_n<int>(rows);
        k::argmax_rows(dx, ld, rows, cols, dout, 0);
        const auto got = host(dout, rows);
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            int w = 0;
            for (int c = 1; c < cols; ++c)
                if (x[(size_t) r * ld + c] > x[(size_t) r * ld + w]) w = c;
            ok &= got[r] == w;
        }
        expect_true("argmax_rows (8 x 200058, tie)", ok);
        k::argmax_rows(dx, ld, 1, 500, dout, 0);
        int w1 = 0;
        for (int c = 1; c < 500; ++c)
            if (x[c] > x[w1]) w1 = c;
        expect_true("argmax_rows (1 x 500)", host(dout, 1)[0] == w1);
        cudaFree(dx), cudaFree(dout);
    }
    // argmax_gemv_f16: W [R][ld] FP16, x [R] F32, base [n] F32, bias_f16 [n] FP16
    {
        const int R = 256, n = 200058, ld = 201024;
        std::vector<uint16_t> wh((size_t) R * ld), bh(n);
        for (auto& v : wh) v = f2h_host(frand(0.5f));
        for (auto& v : bh) v = f2h_host(frand(1.0f));
        auto x = fvec(R, 0.5f), base = fvec(n, 2.0f);
        uint16_t *dw = dev(wh), *dbias = dev(bh);
        float *dx = dev(x), *dbase = dev(base);
        int* dout = dev_n<int>(1);
        k::argmax_gemv_f16(dw, ld, dx, dbase, dbias, R, n, dout, 0);
        auto ref_gemv = [&](int off_w, int w_ld, int nn, bool use_base, bool use_bias) {
            int best_i = 0;
            float best_v = -INFINITY;
            for (int v = 0; v < nn; ++v) {
                float acc = 0.0f;
                for (int r = 0; r < R; ++r) acc = std::fma(h2f_host(wh[(size_t) r * w_ld + off_w + v]), x[r], acc);
                if (use_base) acc += base[v];
                if (use_bias) acc += h2f_host(bh[v]);
                if (acc > best_v) best_v = acc, best_i = v;
            }
            return best_i;
        };
        expect_true("argmax_gemv_f16 (200058)", host(dout, 1)[0] == ref_gemv(0, ld, n, true, true));
        k::argmax_gemv_f16(dw, ld, dx, nullptr, nullptr, R, 200057, dout, 0);
        expect_true("argmax_gemv_f16 (no base/bias, tail)", host(dout, 1)[0] == ref_gemv(0, ld, 200057, false, false));
        k::argmax_gemv_f16(dw + 1, ld, dx, dbase, dbias, R, 777, dout, 0);
        expect_true("argmax_gemv_f16 (unaligned, single)", host(dout, 1)[0] == ref_gemv(1, ld, 777, true, true));
        cudaFree(dw), cudaFree(dbias), cudaFree(dx), cudaFree(dbase), cudaFree(dout);
    }
}

void test_attn_f16() {
    const int H = 48, KV = 8, D = 128, d_rel = 16, ctx = 3100, kv_cap = 1056, window = 1024, nq = 8;
    auto kc_f = fvec((size_t) ctx * KV * D), vc_f = fvec((size_t) ctx * KV * D);
    std::vector<uint16_t> kc_lin(kc_f.size()), vc_lin(vc_f.size());
    for (size_t i = 0; i < kc_f.size(); ++i) {
        kc_lin[i] = f2h_host(kc_f[i]);
        vc_lin[i] = f2h_host(vc_f[i]);
    }
    // Ring-buffer copy holding positions [1476 .. 2507] wrapped mod kv_cap
    std::vector<uint16_t> kc_ring((size_t) kv_cap * KV * D, 0), vc_ring((size_t) kv_cap * KV * D, 0);
    for (int pos = 1476; pos < 2510; ++pos) {
        const int slot = pos % kv_cap;
        std::memcpy(kc_ring.data() + (size_t) slot * KV * D, kc_lin.data() + (size_t) pos * KV * D,
                    (size_t) KV * D * sizeof(uint16_t));
        std::memcpy(vc_ring.data() + (size_t) slot * KV * D, vc_lin.data() + (size_t) pos * KV * D,
                    (size_t) KV * D * sizeof(uint16_t));
    }
    auto q = fvec((size_t) nq * H * D, 3.0f), r = fvec((size_t) nq * H * d_rel, 2.0f), sink = fvec((size_t) nq * H, 3.0f),
         proj = fvec((size_t) 1024 * d_rel);
    uint16_t *dk_lin = dev(kc_lin), *dv_lin = dev(vc_lin), *dk_ring = dev(kc_ring), *dv_ring = dev(vc_ring);
    float *dq = dev(q), *dr = dev(r), *ds = dev(sink), *dp = dev(proj);
    float *scratch = dev_n<float>((size_t) nq * H * (ctx + 32 * 130)), *out = dev_n<float>((size_t) nq * H * D),
          *one = dev_n<float>((size_t) H * D);
    const float scale = 1.0f / std::sqrt(128.0f);

    // 1. attn_decode_f16 linear (kv_cap=0, full) and ring-buffer (kv_cap=1056, sliding) vs double reference
    for (int ring = 0; ring < 2; ++ring) {
        const int k0 = ring ? 1476 : 0, nk = ring ? 1024 : 2500, qpos = 2499, w = ring ? window : (1 << 30);
        k::attn_decode_f16(dq, dr, ds, ring ? dk_ring : dk_lin, ring ? dv_ring : dv_lin, ring ? kv_cap : 0, H, KV, D,
                           k0, nk, qpos, scale, dp, d_rel, 1024, w, scratch, one, 0);
        std::vector<double> want((size_t) H * D);
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / KV);
            std::vector<double> l(nk);
            double m = sink[h];
            for (int j = 0; j < nk; ++j) {
                const int dist = qpos - (k0 + j);
                if (dist < 0 || dist >= w) {
                    l[j] = -INFINITY;
                    continue;
                }
                double a = 0;
                for (int d = 0; d < D; ++d)
                    a += (double) q[h * D + d] * h2f_host(kc_lin[((size_t) (k0 + j) * KV + g) * D + d]);
                a *= scale;
                if (dist < 1024)
                    for (int e = 0; e < d_rel; ++e) a += (double) r[h * d_rel + e] * proj[(size_t) dist * d_rel + e];
                l[j] = a;
                m = std::max(m, a);
            }
            double sum = std::exp(sink[h] - m);
            for (int j = 0; j < nk; ++j) sum += std::exp(l[j] - m);
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int j = 0; j < nk; ++j)
                    o += std::exp(l[j] - m) / sum * h2f_host(vc_lin[((size_t) (k0 + j) * KV + g) * D + d]);
                want[(size_t) h * D + d] = o;
            }
        }
        expect(ring ? "attn_decode_f16 ring 1056" : "attn_decode_f16 linear 2500", host(one, want.size()), want, 2e-4, 1e-6);
    }

    // 2. attn_multi_f16 ring-buffer (pos0 = 2500, k0 = 1477, nk = 1031) vs attn_decode_f16
    {
        const int pos0 = 2500, k0 = pos0 - window + 1, nk = pos0 + nq - k0;
        k::attn_multi_f16(dq, dr, ds, dk_ring, dv_ring, kv_cap, nq, H, KV, k0, nk, pos0, scale, dp, d_rel, 1024,
                          window, scratch, out, 0);
        const auto got = host(out, (size_t) nq * H * D);
        std::vector<double> want((size_t) nq * H * D);
        for (int qi = 0; qi < nq; ++qi) {
            const int qp = pos0 + qi, kq = qp - window + 1;
            k::attn_decode_f16(dq + (size_t) qi * H * D, dr + (size_t) qi * H * d_rel, ds + (size_t) qi * H, dk_ring,
                               dv_ring, kv_cap, H, KV, D, kq, qp + 1 - kq, qp, scale, dp, d_rel, 1024, window,
                               scratch, one, 0);
            const auto o1 = host(one, (size_t) H * D);
            for (size_t j = 0; j < o1.size(); ++j) want[(size_t) qi * H * D + j] = o1[j];
        }
        expect("attn_multi_f16 ring 1056", got, want, 1e-4, 1e-6);
    }

    for (uint16_t* p : {dk_lin, dv_lin, dk_ring, dv_ring}) cudaFree(p);
    for (float* p : {dq, dr, ds, dp, scratch, out, one}) cudaFree(p);
}

// The resident token path's kernels: the planar Q8 product (with a short conv on some rows, with rows that take
// another input) and the FP16 one against a double reference; the launches that stand for several - rms_multi,
// attn_res_jobs, moe_combine_conv, the sinks in the clips' launch - against the ones they replace, to the bit; a
// looped layer's message gate, a token's kernels and a chunk's, against a double reference.
void test_token_path() {
    const int C = 2304;
    {   // mv_q8p and mv_q8p_conv
        const int N = 300, K = C, nb = K / 32;
        std::vector<int8_t> q((size_t) N * K);
        for (auto& v : q) v = (int8_t) ((int) (rng() % 255) - 127);
        std::vector<uint16_t> d((size_t) N * nb);
        for (auto& v : d) v = f2h_host(0.001f + 0.01f * std::fabs(frand()));
        auto x = fvec(K, 2.0f), xa = fvec(K, 2.0f), xb = fvec(K, 2.0f);
        int8_t* dq = dev(q);
        uint16_t* dd = dev(d);
        float *dx = dev(x), *dxa = dev(xa), *dxb = dev(xb), *dy = dev_n<float>(N);
        auto dot = [&](int row, const std::vector<float>& in) {
            double a = 0;
            for (int b = 0; b < nb; ++b) {
                double sb = 0;
                for (int j = 0; j < 32; ++j) sb += (double) q[(size_t) row * K + b * 32 + j] * in[b * 32 + j];
                a += (double) h2f_host(d[(size_t) row * nb + b]) * sb;
            }
            return a;
        };
        k::mv_q8p(dq, dd, N, K, dx, dy, 0);
        std::vector<double> want(N);
        for (int r = 0; r < N; ++r) want[r] = dot(r, x);
        expect("mv_q8p", host(dy, N), want, 2e-4, 1e-3);
        // rows 40..99 through a conv with dynamic taps and a residual, rows 200..259 through a plain one; rows
        // 100..149 take xa, 150..199 xb
        const int n0 = 60, n1 = 60, heads = 4;
        auto h0 = fvec(3 * n0), w0 = fvec(4 * n0), dyn = fvec(heads * 4), res = fvec(n0), h1 = fvec(3 * n1), w1 = fvec(4 * n1);
        float *dh0 = dev(h0), *dw0 = dev(w0), *ddyn = dev(dyn), *dres = dev(res), *dh1 = dev(h1), *dw1 = dev(w1);
        float *dy0 = dev_n<float>(n0), *dy1 = dev_n<float>(n1);
        CU(cudaMemset(dy, 0, N * sizeof(float)));
        k::mv_q8p_conv(dq, dd, N, K, dx, dy, k::MvConv{40, n0, dh0, dw0, ddyn, heads, dres, dy0},
                       k::MvConv{200, n1, dh1, dw1, nullptr, 0, nullptr, dy1}, 0, k::MvAlt{dxa, 100, 50},
                       k::MvAlt{dxb, 150, 50});
        const auto gy = host(dy, N), gy0 = host(dy0, n0), gy1 = host(dy1, n1), gh0 = host(dh0, 3 * n0);
        std::vector<float> got;
        std::vector<double> ref;
        for (int r = 0; r < N; ++r) {
            const double v = dot(r, r >= 100 && r < 150 ? xa : r >= 150 && r < 200 ? xb : x);
            if (r >= 40 && r < 40 + n0) {
                const int c = r - 40;
                const float* dc = dyn.data() + (size_t) (c / (n0 / heads)) * 4;
                double a = (double) w0[c * 4] * h0[c] + (double) w0[c * 4 + 1] * h0[n0 + c] +
                           (double) w0[c * 4 + 2] * h0[2 * n0 + c] + (double) w0[c * 4 + 3] * v;
                a += dc[0] * v + (double) dc[1] * h0[2 * n0 + c] + (double) dc[2] * h0[n0 + c] + (double) dc[3] * h0[c];
                got.push_back(gy0[c]), ref.push_back(a + res[c]);
                got.push_back(gh0[2 * n0 + c]), ref.push_back(v);         // (the history takes the row)
                got.push_back(gh0[c]), ref.push_back(h0[n0 + c]);
            } else if (r >= 200 && r < 200 + n1) {
                const int c = r - 200;
                got.push_back(gy1[c]);
                ref.push_back((double) w1[c * 4] * h1[c] + (double) w1[c * 4 + 1] * h1[n1 + c] +
                              (double) w1[c * 4 + 2] * h1[2 * n1 + c] + (double) w1[c * 4 + 3] * v);
            } else {
                got.push_back(gy[r]), ref.push_back(v);
            }
        }
        expect("mv_q8p_conv: convs and other inputs", got, ref, 2e-4, 2e-3);
        // mv_f16
        const int Nf = 40;
        std::vector<uint16_t> wf((size_t) Nf * K);
        for (auto& v : wf) v = f2h_host(frand());
        uint16_t* dwf = dev(wf);
        float* dyf = dev_n<float>(Nf);
        k::mv_f16(dwf, Nf, K, dx, dyf, 0);
        std::vector<double> wantf(Nf);
        for (int r = 0; r < Nf; ++r)
            for (int i = 0; i < K; ++i) wantf[r] += (double) h2f_host(wf[(size_t) r * K + i]) * x[i];
        expect("mv_f16", host(dyf, Nf), wantf, 2e-4, 1e-3);
        // the sinks in the clips' launch: mv_f16's values to the bit
        {
            const int H = 24, KV = 8, D = 128, d_rel = 16;
            auto qv = fvec((size_t) H * D), kv = fvec((size_t) KV * D), vv = fvec((size_t) KV * D), rv = fvec((size_t) H * d_rel);
            float *dqv = dev(qv), *dkv = dev(kv), *dvv = dev(vv), *drv = dev(rv), *dsk = dev_n<float>(H);
            uint16_t *dkc = dev_n<uint16_t>((size_t) 4 * KV * D), *dvc = dev_n<uint16_t>((size_t) 4 * KV * D);
            std::vector<int> pos = {2};
            int* dpos = dev(pos);
            k::prep_qkv_r_f16_at(dqv, nullptr, dkv, dkc, dvv, dvc, drv, nullptr, H, KV, D, d_rel, 22.6f, 8.0f, 1e-6f, dpos,
                                 false, 0.1f, 128000.0f, 0, nullptr, 0, dwf, dx, K, dsk);
            const auto a = host(dsk, H), b = host(dyf, H);
            expect_true("prep_qkv_r_f16_at: the sinks are mv_f16's to the bit", !std::memcmp(a.data(), b.data(), H * 4));
            for (float* p : {dqv, dkv, dvv, drv, dsk}) cudaFree(p);
            cudaFree(dkc), cudaFree(dvc), cudaFree(dpos);
        }
        cudaFree(dq), cudaFree(dd), cudaFree(dwf);
        for (float* p : {dx, dxa, dxb, dy, dh0, dw0, ddyn, dres, dh1, dw1, dy0, dy1, dyf}) cudaFree(p);
    }
    {   // rms_multi against rms; moe_combine_conv against moe_combine_f32 + conv4_res; attn_res_jobs against attn_res
        auto x3 = fvec((size_t) 3 * C, 3.0f), w3 = fvec((size_t) 3 * C);
        float *dx3 = dev(x3), *dw3 = dev(w3), *ya = dev_n<float>((size_t) 3 * C), *yb = dev_n<float>((size_t) 3 * C);
        for (int j = 0; j < 3; ++j) k::rms(dx3 + (size_t) j * C, dw3 + (size_t) j * C, 1, C, 1e-6f, ya + (size_t) j * C, 0);
        k::rms_multi(k::RmsJobs{{dx3, dx3 + C, dx3 + 2 * C}, {dw3, dw3 + C, dw3 + 2 * C}, {yb, yb + C, yb + 2 * C}}, 3, C,
                     1e-6f, 0);
        const auto ra = host(ya, (size_t) 3 * C), rb = host(yb, (size_t) 3 * C);
        expect_true("rms_multi: rms's values to the bit", !std::memcmp(ra.data(), rb.data(), ra.size() * 4));

        const int K = 8;
        auto y = fvec((size_t) K * C), wt = fvec(K), hist = fvec((size_t) 3 * C), tw = fvec((size_t) 4 * C), res = fvec(C);
        std::vector<int> inv = {3, 1, 0, 2, 7, 5, 6, 4};
        float *dyk = dev(y), *dwt = dev(wt), *dha = dev(hist), *dhb = dev(hist), *dtw = dev(tw), *dres = dev(res);
        float *tmp = dev_n<float>(C), *oa = dev_n<float>(C), *ob = dev_n<float>(C);
        int* dinv = dev(inv);
        k::moe_combine_f32(dyk, dinv, dwt, 1, K, C, tmp, false, 0);
        k::conv4_res(tmp, dha, dtw, nullptr, 0, 1, C, dres, oa, 0);
        k::moe_combine_conv(dyk, dinv, dwt, K, C, dhb, dtw, dres, ob, 0);
        const auto a1 = host(oa, C), b1 = host(ob, C), a2 = host(dha, (size_t) 3 * C), b2 = host(dhb, (size_t) 3 * C);
        expect_true("moe_combine_conv: moe_combine_f32 and conv4_res's values to the bit",
                    !std::memcmp(a1.data(), b1.data(), C * 4) && !std::memcmp(a2.data(), b2.data(), a2.size() * 4));

        const int n = 5;
        auto st = fvec((size_t) n * C, 2.0f), qq = fvec((size_t) 4 * C);
        float *dst = dev(st), *dqq = dev(qq), *ra4 = dev_n<float>((size_t) 4 * C), *rb4 = dev_n<float>((size_t) 4 * C);
        k::ResStates states{};
        for (int i = 0; i < n; ++i) states.st[i] = dst + (size_t) i * C;
        k::attn_res(states, n, dqq, 2, 1, C, 1e-6f, ra4, 0);
        k::attn_res(states, n, dqq + (size_t) 2 * C, 2, 1, C, 1e-6f, ra4 + (size_t) 2 * C, 0);
        k::attn_res_jobs(states, n, dqq, 2, 2, C, 1e-6f, rb4, 0);
        const auto a4 = host(ra4, (size_t) 4 * C), b4 = host(rb4, (size_t) 4 * C);
        expect_true("attn_res_jobs: two attn_res's values to the bit", !std::memcmp(a4.data(), b4.data(), a4.size() * 4));
        for (float* p : {dx3, dw3, ya, yb, dyk, dwt, dha, dhb, dtw, dres, tmp, oa, ob, dst, dqq, ra4, rb4}) cudaFree(p);
        cudaFree(dinv);
    }
    {   // a looped layer's gate: y = (1 - tanh(F g)) x + tanh(G g) m, g = D [rms(x); rms(m)]
        const int T = 3, R = 64;
        const float eps = 1e-6f;
        auto x = fvec((size_t) T * C, 2.0f), m = fvec((size_t) T * C, 2.0f), D = fvec((size_t) R * 2 * C, 0.05f),
             F = fvec((size_t) R * C, 0.3f), G = fvec((size_t) R * C, 0.3f);
        std::vector<double> want((size_t) T * C), a1((size_t) T * R), a2((size_t) T * R), fw((size_t) T * C), gw((size_t) T * C);
        for (int t = 0; t < T; ++t) {
            double sx = 0, sm = 0;
            for (int c = 0; c < C; ++c) sx += (double) x[(size_t) t * C + c] * x[(size_t) t * C + c], sm += (double) m[(size_t) t * C + c] * m[(size_t) t * C + c];
            const double rx = 1.0 / std::sqrt(sx / C + eps), rm = 1.0 / std::sqrt(sm / C + eps);
            std::vector<double> g(R);
            for (int r = 0; r < R; ++r) {
                double p1 = 0, p2 = 0;
                for (int c = 0; c < C; ++c) {
                    p1 += (double) D[(size_t) r * 2 * C + c] * x[(size_t) t * C + c];
                    p2 += (double) D[(size_t) r * 2 * C + C + c] * m[(size_t) t * C + c];
                }
                a1[(size_t) t * R + r] = p1, a2[(size_t) t * R + r] = p2;
                g[r] = rx * p1 + rm * p2;
            }
            for (int c = 0; c < C; ++c) {
                double f = 0, gn = 0;
                for (int r = 0; r < R; ++r) f += (double) F[(size_t) r * C + c] * g[r], gn += (double) G[(size_t) r * C + c] * g[r];
                fw[(size_t) t * C + c] = f, gw[(size_t) t * C + c] = gn;
                want[(size_t) t * C + c] = (1.0 - std::tanh(f)) * x[(size_t) t * C + c] + std::tanh(gn) * m[(size_t) t * C + c];
            }
        }
        float *dx = dev(x), *dm = dev(m), *dD = dev(D), *dF = dev(F), *dG = dev(G), *dy = dev_n<float>((size_t) T * C);
        float* dsc = dev_n<float>((size_t) 3 * T * (2 * R + 2));
        const k::LoopGate gt{dx, dm, dD, dF, dG, dy};
        k::loop_gates(&gt, 1, T, C, R, eps, dsc, 0);
        expect("loop_gates (a token's kernels)", host(dy, want.size()), want, 2e-4, 2e-4);
        // a chunk's: the products given (here the reference's), the two kernels around them
        std::vector<float> a1f(a1.begin(), a1.end()), a2f(a2.begin(), a2.end());
        float *da1 = dev(a1f), *da2 = dev(a2f), *dg = dev_n<float>((size_t) T * R);
        k::loop_gate_mix(dx, dm, da1, da2, T, C, R, eps, dg, 0);
        const auto gg = host(dg, (size_t) T * R);
        std::vector<float> ff((size_t) T * C), gf((size_t) T * C);   // f = g F, gn = g G from the kernel's g
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c) {
                double f = 0, gn = 0;
                for (int r = 0; r < R; ++r) f += (double) F[(size_t) r * C + c] * gg[(size_t) t * R + r], gn += (double) G[(size_t) r * C + c] * gg[(size_t) t * R + r];
                ff[(size_t) t * C + c] = (float) f, gf[(size_t) t * C + c] = (float) gn;
            }
        float *df = dev(ff), *dgn = dev(gf);
        CU(cudaMemset(dy, 0, (size_t) T * C * sizeof(float)));
        k::loop_gate_blend(dx, dm, df, dgn, (size_t) T * C, dy, 0);
        expect("loop_gate_mix, loop_gate_blend (a chunk's)", host(dy, want.size()), want, 2e-4, 2e-4);
        for (float* p : {dx, dm, dD, dF, dG, dy, dsc, da1, da2, dg, df, dgn}) cudaFree(p);
    }
}

// cand_topk: every one of the K largest values is among the gathered, each gathered value is its token's, and the
// count says when the buffer was too small (a flat row)
void test_cand_topk() {
    const int n = 200058, K = 1000, cap = 4096;
    int* dscr = dev_n<int>(k::cand_scratch(n));
    int* dout = dev_n<int>(2 + 2 * cap);
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<float> x(n);
        std::normal_distribution<float> nd(0.0f, kind == 0 ? 3.0f : 0.5f);
        for (auto& v : x) v = kind == 2 ? 1.25f : std::max(-29.9f, std::min(29.9f, nd(rng)));
        if (kind == 1)   // (ties at the cut and above it)
            for (int i = 0; i < n; i += 97) x[i] = 1.5f;
        float* dx = dev(x);
        k::cand_topk(dx, n, -30.0f, 30.0f, K, cap, dscr, dout, 0);
        const auto out = host(dout, 2 + 2 * cap);
        const int cnt = out[0];
        if (kind == 2) {
            expect_true("cand_topk: a flat row reports more values than the buffer holds", cnt == n);
            cudaFree(dx);
            continue;
        }
        bool ok = cnt >= K && cnt <= cap;
        std::vector<char> got(n, 0);
        for (int i = 0; i < std::min(cnt, cap) && ok; ++i) {
            const int id = out[2 + i];
            float v;
            std::memcpy(&v, &out[2 + cap + i], 4);
            ok = id >= 0 && id < n && !got[id] && v == x[id];
            if (ok) got[id] = 1;
        }
        if (ok) {   // nothing left out is larger than the K-th largest value
            std::vector<float> sorted = x;
            std::nth_element(sorted.begin(), sorted.begin() + (K - 1), sorted.end(), std::greater<float>());
            const float kth = sorted[K - 1];
            for (int i = 0; i < n && ok; ++i) ok = got[i] || x[i] < kth;
        }
        char label[96];
        std::snprintf(label, sizeof label, "cand_topk: the %d largest of %d are among its %d (%s)", K, n, cnt,
                      kind ? "ties" : "spread");
        expect_true(label, ok);
        cudaFree(dx);
    }
    cudaFree(dscr), cudaFree(dout);
}

float e4m3fn_to_f32_host(uint8_t q);
// attn_decode_mma_{f16,fp8} (one token's attention, a warp straight from the cache) against a double reference:
// 1 to 8 heads a K / V head, linear and ring caches, a window, the bias within and past its extent, the sink, a
// first token, a context shorter than a step, splits with and without keys; the FP8 cache with every finite byte
// (the subnormals among them).
void test_attn_decode_mma() {
    const int D = 128, d_rel = 16;
    struct Case {
        int H, KV, qpos, window, extent, kv_cap, n_split;
        const char* name;
    };
    const Case cases[] = {
        {12, 4, 0, 1 << 30, 64, 0, 1, "first token"},
        {12, 4, 9, 1 << 30, 64, 0, 3, "10 keys, 3 blocks"},
        {24, 8, 2499, 1 << 30, 1024, 0, 5, "2500 keys, 3 heads a K/V head"},
        {8, 1, 1000, 1 << 30, 200, 0, 2, "1001 keys, 8 heads a K/V head"},
        {4, 4, 333, 1 << 30, 64, 0, 7, "334 keys, 1 head a K/V head"},
        {12, 2, 2000, 256, 256, 400, 2, "ring 400, window 256, 6 heads"},
        {10, 2, 5000, 1024, 1024, 1056, 4, "ring 1056, window 1024, 5 heads"},
    };
    for (int fp8 = 0; fp8 < 2; ++fp8)
        for (const Case& c : cases) {
            const int H = c.H, KV = c.KV, n_pos = c.qpos + 1, rows = c.kv_cap > 0 ? c.kv_cap : n_pos;
            const float k_inv = fp8 ? 1.0f / 16.0f : 1.0f, v_inv = fp8 ? 1.0f / 32.0f : 1.0f;
            // the cache's values as the kernel reads them: kf, vf [n_pos][KV * D] (before the scales)
            std::vector<float> kf((size_t) n_pos * KV * D), vf((size_t) n_pos * KV * D);
            std::vector<uint16_t> k16, v16;
            std::vector<uint8_t> k8, v8;
            if (fp8) k8.assign((size_t) rows * KV * D, 0x7e), v8.assign((size_t) rows * KV * D, 0x7e);
            else k16.assign((size_t) rows * KV * D, 0x7e00), v16.assign((size_t) rows * KV * D, 0x7e00);   // (NaN: unused)
            for (int pos = 0; pos < n_pos; ++pos) {
                const size_t pr = (size_t) (c.kv_cap > 0 ? pos % c.kv_cap : pos) * KV * D;
                for (int x = 0; x < KV * D; ++x) {
                    const size_t i = (size_t) pos * KV * D + x;
                    if (fp8) {
                        uint8_t bk = (uint8_t) (rng() & 0xFFu), bv = (uint8_t) (rng() & 0xFFu);
                        if ((bk & 0x7F) >= 0x60) bk &= 0xDFu;   // (magnitudes under 32, as a clipped K times 16)
                        if ((bv & 0x7F) >= 0x60) bv &= 0xDFu;
                        k8[pr + x] = bk, v8[pr + x] = bv;
                        kf[i] = e4m3fn_to_f32_host(bk), vf[i] = e4m3fn_to_f32_host(bv);
                    } else {
                        k16[pr + x] = f2h_host(frand(1.0f)), v16[pr + x] = f2h_host(frand(1.0f));
                        kf[i] = h2f_host(k16[pr + x]), vf[i] = h2f_host(v16[pr + x]);
                    }
                }
            }
            auto qf = fvec((size_t) H * D, fp8 ? 2.0f : 4.0f);
            std::vector<uint16_t> q16(qf.size());
            for (size_t i = 0; i < qf.size(); ++i) q16[i] = f2h_host(qf[i]);
            auto r = fvec((size_t) H * d_rel, 2.0f), proj = fvec((size_t) c.extent * d_rel), sink = fvec((size_t) H, 3.0f);
            auto gate = fvec((size_t) H * D, 3.0f);   // (the FP8 runs go through the gate and take the FP16 copy)
            const float scale = 1.0f / std::sqrt((float) D);
            uint16_t* dq = dev(q16);
            float *dr = dev(r), *dp = dev(proj), *ds = dev(sink), *dout = dev_n<float>((size_t) H * D), *dg = dev(gate);
            uint16_t* dout16 = dev_n<uint16_t>((size_t) H * D);
            float* dscr = dev_n<float>(k::attn_decode_mma_scratch(H, c.n_split));
            std::vector<int> pos_h = {c.qpos};
            int* dpos = dev(pos_h);
            // attn_decode_rdna_kernel (AMD's RDNA 3 / 4, IK2_ATTN_RDNA=1): run twice, and a window of the same token
            // twice; the checks above it run attn_decode_mma_kernel whatever the mode
            const bool rdna = fp8 && k::attn_decode_rdna_available();
            std::vector<float> rd_o[2], rd_t;
            std::vector<uint16_t> rd_h[2], rd_th;
            if (fp8) {
                uint8_t *dk = dev(k8), *dv = dev(v8);
                const int rdna_mode = k::attn_decode_rdna_mode();
                k::attn_decode_rdna_set(0);
                k::attn_decode_mma_fp8(dq, dr, ds, dk, dv, c.kv_cap, H, KV, dpos, -1, c.n_split, scale * k_inv, v_inv, dp,
                                       d_rel, c.extent, c.window, dscr, dout, dg, dout16, 0);
                CU(cudaDeviceSynchronize());
                {   // the other FP8 dequant (e4m3x4_h4 / e4m3x4_h4_s8): the same output to the bit, the FP16 copy too
                    const auto o1 = host(dout, (size_t) H * D);
                    const auto h1 = host(dout16, (size_t) H * D);
                    const bool s8 = k::attn_decode_mma_s8();
                    k::attn_decode_mma_set_s8(!s8);
                    k::attn_decode_mma_fp8(dq, dr, ds, dk, dv, c.kv_cap, H, KV, dpos, -1, c.n_split, scale * k_inv, v_inv,
                                           dp, d_rel, c.extent, c.window, dscr, dout, dg, dout16, 0);
                    CU(cudaDeviceSynchronize());
                    k::attn_decode_mma_set_s8(s8);
                    const auto o2 = host(dout, (size_t) H * D);
                    const auto h2 = host(dout16, (size_t) H * D);
                    char lb[112];
                    std::snprintf(lb, sizeof lb, "mma fp8 %s: s8 and h4 dequant the same to the bit", c.name);
                    expect_true(lb, !std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(o1[0])) &&
                                        !std::memcmp(h1.data(), h2.data(), h1.size() * sizeof(h1[0])));
                }
                if (rdna) {
                    k::attn_decode_rdna_set(1);
                    for (int md = 1; md <= 2; ++md) {
                        k::attn_decode_mma_fp8(dq, dr, ds, dk, dv, c.kv_cap, H, KV, dpos, -1, c.n_split, scale * k_inv,
                                               v_inv, dp, d_rel, c.extent, c.window, dscr, dout, dg, dout16, 0);
                        CU(cudaDeviceSynchronize());
                        rd_o[md - 1] = host(dout, (size_t) H * D);
                        rd_h[md - 1] = host(dout16, (size_t) H * D);
                    }
                    auto twice = [](auto v) { auto w = v; w.insert(w.end(), v.begin(), v.end()); return w; };
                    const std::vector<int> pos2 = {c.qpos, c.qpos};
                    uint16_t* dq2 = dev(twice(q16));
                    float *dr2 = dev(twice(r)), *ds2 = dev(twice(sink)), *dg2 = dev(twice(gate));
                    float* dout2 = dev_n<float>((size_t) 2 * H * D);
                    uint16_t* dout2h = dev_n<uint16_t>((size_t) 2 * H * D);
                    float* dscr2 = dev_n<float>(2 * k::attn_decode_mma_scratch(H, c.n_split));
                    int* dpos2 = dev(pos2);
                    const bool ran = k::attn_decode_mma_toks_fp8(dq2, H * D, dr2, H * d_rel, ds2, dk, dv, c.kv_cap, H, KV,
                                                                 dpos2, 2, c.n_split, scale * k_inv, v_inv, dp, d_rel,
                                                                 c.extent, c.window, dscr2, dout2, dg2, H * D, dout2h, 0);
                    CU(cudaDeviceSynchronize());
                    if (ran) rd_t = host(dout2, (size_t) 2 * H * D), rd_th = host(dout2h, (size_t) 2 * H * D);
                    cudaFree(dq2), cudaFree(dout2h), cudaFree(dpos2);
                    for (float* p : {dr2, ds2, dg2, dout2, dscr2}) cudaFree(p);
                }
                k::attn_decode_rdna_set(rdna_mode);
                cudaFree(dk), cudaFree(dv);
            } else {
                uint16_t *dk = dev(k16), *dv = dev(v16);
                k::attn_decode_mma_f16(dq, dr, ds, dk, dv, c.kv_cap, H, KV, nullptr, c.qpos, c.n_split, scale, dp, d_rel,
                                       c.extent, c.window, dscr, dout, nullptr, nullptr, 0);
                CU(cudaDeviceSynchronize());
                cudaFree(dk), cudaFree(dv);
            }
            const int lo = std::max(0, c.qpos - (c.window < (1 << 30) ? c.window : c.qpos + 1) + 1);
            std::vector<double> want((size_t) H * D);
            double mag = 0;   // the largest sum of |terms| of an output (the tolerance below)
            for (int h = 0; h < H; ++h) {
                const int g = h / (H / KV);
                std::vector<double> l(c.qpos + 1 - lo);
                double m = sink[h];
                for (int kp = lo; kp <= c.qpos; ++kp) {
                    double a = 0;
                    for (int d = 0; d < D; ++d)
                        a += (double) h2f_host(q16[(size_t) h * D + d]) * kf[((size_t) kp * KV + g) * D + d];
                    a *= (double) (scale * k_inv);
                    if (c.qpos - kp < c.extent)
                        for (int e = 0; e < d_rel; ++e)
                            a += (double) r[h * d_rel + e] * proj[(size_t) (c.qpos - kp) * d_rel + e];
                    l[kp - lo] = a;
                    m = std::max(m, a);
                }
                double sum = std::exp(sink[h] - m);
                for (double a : l) sum += std::exp(a - m);
                for (int d = 0; d < D; ++d) {
                    double o = 0, oa = 0;
                    for (int kp = lo; kp <= c.qpos; ++kp) {
                        const double t = std::exp(l[kp - lo] - m) / sum * vf[((size_t) kp * KV + g) * D + d];
                        o += t, oa += std::fabs(t);
                    }
                    const double gs = fp8 ? 1.0 / (1.0 + std::exp(-(double) gate[(size_t) h * D + d])) : 1.0;
                    want[(size_t) h * D + d] = o * (double) v_inv * gs;
                    mag = std::max(mag, oa * (double) v_inv);
                }
            }
            char label[96];
            std::snprintf(label, sizeof label, "mma %s %s", fp8 ? "fp8" : "f16", c.name);
            // (P is FP16 in the P V product: 2^-11 of a term)
            const auto got = host(dout, want.size());
            expect(label, got, want, 1e-2, std::max(1e-6, 1e-3 * mag));
            if (fp8) {   // the FP16 copy: the output's rounding
                const auto h16 = host(dout16, want.size());
                bool same = true;
                for (size_t i = 0; i < got.size(); ++i) same &= h16[i] == f2h_host(got[i]);
                if (!same) expect_true("mma fp8: the FP16 copy is the output rounded", false);
            }
            if (rdna) {
                std::snprintf(label, sizeof label, "rdna fp8 %s", c.name);
                expect(label, rd_o[0], want, 1e-2, std::max(1e-6, 1e-3 * mag));
                bool same = true;
                for (size_t i = 0; i < rd_o[0].size(); ++i) same &= rd_h[0][i] == f2h_host(rd_o[0][i]);
                if (!same) expect_true("rdna fp8: the FP16 copy is the output rounded", false);
            }
            if (rdna) {
                const size_t n = (size_t) H * D;
                char lb2[160];
                std::snprintf(lb2, sizeof lb2, "rdna fp8 %s: two runs the same to the bit", c.name);
                expect_true(lb2, !std::memcmp(rd_o[0].data(), rd_o[1].data(), n * sizeof(float)) &&
                                       !std::memcmp(rd_h[0].data(), rd_h[1].data(), n * sizeof(uint16_t)));
                std::snprintf(lb2, sizeof lb2, "rdna fp8 %s: a window's two tokens the one-token output to the bit",
                              c.name);
                expect_true(lb2, rd_t.size() == 2 * n &&
                                       !std::memcmp(rd_t.data(), rd_o[0].data(), n * sizeof(float)) &&
                                       !std::memcmp(rd_t.data() + n, rd_o[0].data(), n * sizeof(float)) &&
                                       !std::memcmp(rd_th.data(), rd_h[0].data(), n * sizeof(uint16_t)) &&
                                       !std::memcmp(rd_th.data() + n, rd_h[0].data(), n * sizeof(uint16_t)));
            }
            cudaFree(dq), cudaFree(dpos), cudaFree(dout16);
            for (float* p : {dr, dp, ds, dout, dscr, dg}) cudaFree(p);
        }
}

// attn_flash_f16 (the fused prefill attention) against a double reference: linear and ring caches, a window, the
// relative bias table, the sink, a chunk from 0 and one at an offset, 1 to 7 key splits (some of them empty).
void test_attn_flash() {
    const int H = 12, KV = 2, D = 128;
    struct Case {
        int Tq, qpos0, window, extent, kv_cap, n_split;
        const char* name;
    };
    const Case cases[] = {
        {130, 0, 1 << 30, 64, 0, 1, "attn_flash from 0"},
        {100, 300, 1 << 30, 64, 0, 3, "attn_flash at 300, 3 splits"},
        {77, 1500, 1 << 30, 200, 0, 7, "attn_flash at 1500, 7 splits"},
        {70, 2000, 256, 256, 400, 2, "attn_flash ring 400, window 256"},
        {9, 40, 1 << 30, 64, 0, 7, "attn_flash 9 queries, empty splits"},
    };
    for (const Case& c : cases) {
        const int n_pos = c.qpos0 + c.Tq;   // positions written so far
        const int rows = c.kv_cap > 0 ? c.kv_cap : n_pos;
        auto kf = fvec((size_t) n_pos * KV * D), vf = fvec((size_t) n_pos * KV * D);
        std::vector<uint16_t> kc((size_t) rows * KV * D, 0x7e00), vc((size_t) rows * KV * D, 0x7e00);   // (NaN: unused)
        for (int pos = 0; pos < n_pos; ++pos) {
            const int pr = c.kv_cap > 0 ? pos % c.kv_cap : pos;
            for (int x = 0; x < KV * D; ++x) {
                kc[(size_t) pr * KV * D + x] = f2h_host(kf[(size_t) pos * KV * D + x]);
                vc[(size_t) pr * KV * D + x] = f2h_host(vf[(size_t) pos * KV * D + x]);
            }
        }
        const int q_ld = H * D + 64;
        auto qf = fvec((size_t) c.Tq * q_ld, 4.0f);
        std::vector<uint16_t> q16(qf.size());
        for (size_t i = 0; i < qf.size(); ++i) q16[i] = f2h_host(qf[i]);
        auto bias = fvec((size_t) c.Tq * H * c.extent, 2.0f), sink = fvec((size_t) c.Tq * H, 3.0f);
        const float scale = 1.0f / std::sqrt((float) D);
        const int o_ld = H * D + 32;
        uint16_t *dq = dev(q16), *dk = dev(kc), *dv = dev(vc);
        float *db = dev(bias), *ds = dev(sink), *dout = dev_n<float>((size_t) c.Tq * o_ld);
        const size_t scr = (size_t) 8 * c.Tq * H * (D + 2);
        float* dscr = dev_n<float>(scr);
        k::attn_flash_f16(dq, q_ld, dk, dv, c.kv_cap, H, KV, D, c.Tq, c.qpos0, scale, db, c.extent, c.window, ds, dout,
                          o_ld, dscr, scr, c.n_split, 0);
        const auto out = host(dout, (size_t) c.Tq * o_ld);
        std::vector<float> got;
        std::vector<double> want;
        for (int i = 0; i < c.Tq; ++i) {
            const int qp = c.qpos0 + i, lo = std::max(0, qp - c.window + 1);
            for (int h = 0; h < H; ++h) {
                const int g = h / (H / KV);
                std::vector<double> l(qp + 1 - lo);
                double m = sink[(size_t) i * H + h];
                for (int kp = lo; kp <= qp; ++kp) {
                    double a = 0;
                    for (int d = 0; d < D; ++d)
                        a += (double) h2f_host(q16[(size_t) i * q_ld + h * D + d]) *
                             h2f_host(kc[((size_t) (c.kv_cap > 0 ? kp % c.kv_cap : kp) * KV + g) * D + d]);
                    a *= scale;
                    if (qp - kp < c.extent) a += bias[((size_t) i * H + h) * c.extent + (qp - kp)];
                    l[kp - lo] = a;
                    m = std::max(m, a);
                }
                double sum = std::exp(sink[(size_t) i * H + h] - m);
                for (double a : l) sum += std::exp(a - m);
                for (int d = 0; d < D; ++d) {
                    double o = 0;
                    for (int kp = lo; kp <= qp; ++kp)
                        o += std::exp(l[kp - lo] - m) / sum * h2f_host(vc[((size_t) (c.kv_cap > 0 ? kp % c.kv_cap : kp) * KV + g) * D + d]);
                    want.push_back(o);
                    got.push_back(out[(size_t) i * o_ld + h * D + d]);
                }
            }
        }
        expect(c.name, got, want, 1e-2, 2e-3);
        for (uint16_t* p : {dq, dk, dv}) cudaFree(p);
        for (float* p : {db, ds, dout, dscr}) cudaFree(p);
    }
}

void test_round2_fused() {
    // 1. rms_f16: (with/without w) x (y16+y32, y16-only, y32-only) + unaligned/non-mult4 tail
    {
        struct Case {
            int rows, D, off;
            bool with_w, w16, w32;
            const char* name;
        };
        const Case cases[] = {
            {5, 4608, 0, true, true, true, "rms_f16 w y16+y32"},
            {5, 4608, 0, false, true, false, "rms_f16 no-w y16-only"},
            {5, 128, 0, true, false, true, "rms_f16 w y32-only"},
            {4, 130, 1, true, true, true, "rms_f16 unaligned tail"},
        };
        for (const Case& cs : cases) {
            auto x = fvec((size_t) cs.rows * cs.D + cs.off, 3.0f), w = fvec(cs.D + cs.off);
            float *dx = dev(x), *dw = dev(w), *dy32 = dev_n<float>((size_t) cs.rows * cs.D + cs.off);
            uint16_t* dy16 = dev_n<uint16_t>((size_t) cs.rows * cs.D + cs.off);
            const float eps = 1e-6f;
            k::rms_f16(dx + cs.off, cs.with_w ? dw + cs.off : nullptr, cs.rows, cs.D, eps,
                       cs.w16 ? dy16 + cs.off : nullptr, cs.w32 ? dy32 + cs.off : nullptr, 0);
            std::vector<double> want((size_t) cs.rows * cs.D);
            for (int r = 0; r < cs.rows; ++r) {
                double ss = 0;
                for (int d = 0; d < cs.D; ++d) {
                    const double v = x[cs.off + (size_t) r * cs.D + d];
                    ss += v * v;
                }
                const double rs = 1.0 / std::sqrt(ss / cs.D + eps);
                for (int d = 0; d < cs.D; ++d)
                    want[(size_t) r * cs.D + d] = x[cs.off + (size_t) r * cs.D + d] * rs * (cs.with_w ? w[cs.off + d] : 1.0);
            }
            if (cs.w32) {
                const auto got32 = host(dy32 + cs.off, want.size());
                char nm[64];
                std::snprintf(nm, sizeof nm, "%s (f32)", cs.name);
                expect(nm, got32, want, 2e-5);
            }
            if (cs.w16) {
                const auto raw16 = host(dy16 + cs.off, want.size());
                std::vector<float> got16(want.size());
                for (size_t i = 0; i < want.size(); ++i) got16[i] = h2f_host(raw16[i]);
                char nm[64];
                std::snprintf(nm, sizeof nm, "%s (f16)", cs.name);
                expect(nm, got16, want, 2e-3, 1e-4);
            }
            cudaFree(dx), cudaFree(dw), cudaFree(dy32), cudaFree(dy16);
        }
    }

    // 2. gate_mul_f16: f16-only vs f16+f32, non-mult4 sizes, n < 4, and unaligned o16
    {
        struct Case {
            size_t n;
            int off16;
            bool write_f32;
            const char* name;
        };
        const Case cases[] = {
            {4096, 0, false, "gate_mul_f16 f16-only"},
            {4099, 0, true, "gate_mul_f16 tail f16+f32"},
            {3, 0, true, "gate_mul_f16 n=3"},
            {1031, 1, false, "gate_mul_f16 unaligned o16"},
        };
        for (const Case& cs : cases) {
            auto o = fvec(cs.n, 3.0f), g = fvec(cs.n, 4.0f);
            float *do_ = dev(o), *dg = dev(g);
            uint16_t* do16 = dev_n<uint16_t>(cs.n + cs.off16);
            k::gate_mul_f16(do_, dg, cs.n, do16 + cs.off16, cs.write_f32, 0);
            std::vector<double> want(cs.n), orig(o.begin(), o.end());
            for (size_t i = 0; i < cs.n; ++i) want[i] = (double) o[i] * (1.0 / (1.0 + std::exp(-(double) g[i])));
            const auto raw16 = host(do16 + cs.off16, cs.n);
            std::vector<float> got16(cs.n);
            for (size_t i = 0; i < cs.n; ++i) got16[i] = h2f_host(raw16[i]);
            expect(cs.name, got16, want, 2e-3, 1e-4);
            const auto got32 = host(do_, cs.n);
            expect(cs.write_f32 ? "gate_mul_f16 f32 updated" : "gate_mul_f16 f32 untouched", got32,
                   cs.write_f32 ? want : orig, 1e-5);
            cudaFree(do_), cudaFree(dg), cudaFree(do16);
        }
    }

    // 3. prep_qkv_r_f16: sliding (pos=nullptr, kv_cap wraparound) and full (pos!=nullptr, kv_cap=0)
    {
        const int T = 5, H = 48, KV = 8, D = 128, d_rel = 16, kv_cap = 1056;
        const float qk_clip = 22.627416610717773f, rel_clip = 8.0f, eps = 1e-6f, alpha = 0.1f, n_floor = 128000.0f;
        for (int full = 0; full < 2; ++full) {
            const int cap = full ? 0 : kv_cap, pos0 = full ? 100 : 1054;
            const int kc_rows = cap > 0 ? cap : pos0 + T;
            auto q = fvec((size_t) T * H * D, 4.0f), qc = fvec((size_t) H * D, 2.0f),
                 k_in = fvec((size_t) T * KV * D, 4.0f), v_in = fvec((size_t) T * KV * D, 3.0f),
                 r = fvec((size_t) T * H * d_rel, 4.0f), rc = fvec((size_t) H * d_rel, 2.0f);
            for (size_t i = 0; i < (size_t) H * D; ++i) q[i] *= 0.01f;
            std::vector<int> pos = {5, 130000, 200000, 127999, 300000};
            float *dq = dev(q), *dqc = dev(qc), *dk = dev(k_in), *dv = dev(v_in), *dr = dev(r), *drc = dev(rc);
            uint16_t *dkc = dev_n<uint16_t>((size_t) kc_rows * KV * D),
                     *dvc = dev_n<uint16_t>((size_t) kc_rows * KV * D);
            int* dpos = dev(pos);
            k::prep_qkv_r_f16(dq, dqc, dk, dkc, dv, dvc, dr, drc, T, H, KV, D, d_rel, qk_clip, rel_clip, eps,
                              full ? dpos : nullptr, alpha, n_floor, pos0, cap, 0);
            std::vector<double> wq(q.size()), wr(r.size()), wk((size_t) T * KV * D), wv((size_t) T * KV * D);
            for (int t = 0; t < T; ++t) {
                const double tau =
                    full ? (1.0 + alpha * std::log(std::max(1.0, ((double) pos[t] + 1.0) / n_floor))) : 1.0;
                for (int h = 0; h < H; ++h) {
                    double ss = 0;
                    for (int d = 0; d < D; ++d) {
                        const double v = (double) q[((size_t) t * H + h) * D + d] * qc[(size_t) h * D + d];
                        ss += v * v;
                    }
                    const double f = std::min(1.0, qk_clip / (std::sqrt(ss) + 1e-6)) * tau;
                    for (int d = 0; d < D; ++d)
                        wq[((size_t) t * H + h) * D + d] = (double) q[((size_t) t * H + h) * D + d] * qc[(size_t) h * D + d] * f;

                    double sr = 0;
                    for (int d = 0; d < d_rel; ++d) {
                        const double v = (double) r[((size_t) t * H + h) * d_rel + d] * rc[(size_t) h * d_rel + d];
                        sr += v * v;
                    }
                    const double fr = std::min(1.0, rel_clip / (std::sqrt(sr) + 1e-6)) * tau;
                    for (int d = 0; d < d_rel; ++d)
                        wr[((size_t) t * H + h) * d_rel + d] =
                            (double) r[((size_t) t * H + h) * d_rel + d] * rc[(size_t) h * d_rel + d] * fr;
                }
                for (int kv = 0; kv < KV; ++kv) {
                    double sk = 0, sv = 0;
                    for (int d = 0; d < D; ++d) {
                        const double kv_v = k_in[((size_t) t * KV + kv) * D + d];
                        const double vv_v = v_in[((size_t) t * KV + kv) * D + d];
                        sk += kv_v * kv_v;
                        sv += vv_v * vv_v;
                    }
                    const double fk = std::min(1.0, qk_clip / (std::sqrt(sk) + 1e-6));
                    const double rs = 1.0 / std::sqrt(sv / D + eps);
                    for (int d = 0; d < D; ++d) {
                        wk[((size_t) t * KV + kv) * D + d] = k_in[((size_t) t * KV + kv) * D + d] * fk;
                        wv[((size_t) t * KV + kv) * D + d] = v_in[((size_t) t * KV + kv) * D + d] * rs;
                    }
                }
            }
            const auto kc_all = host(dkc, (size_t) kc_rows * KV * D);
            const auto vc_all = host(dvc, (size_t) kc_rows * KV * D);
            std::vector<float> got_k((size_t) T * KV * D), got_v((size_t) T * KV * D);
            for (int t = 0; t < T; ++t) {
                const int slot = cap > 0 ? (pos0 + t) % cap : (pos0 + t);
                for (size_t j = 0; j < (size_t) KV * D; ++j) {
                    got_k[(size_t) t * KV * D + j] = h2f_host(kc_all[(size_t) slot * KV * D + j]);
                    got_v[(size_t) t * KV * D + j] = h2f_host(vc_all[(size_t) slot * KV * D + j]);
                }
            }
            expect(full ? "prep_qkv_r_f16 full q" : "prep_qkv_r_f16 ring q", host(dq, wq.size()), wq, 2e-5);
            expect(full ? "prep_qkv_r_f16 full r" : "prep_qkv_r_f16 ring r", host(dr, wr.size()), wr, 2e-5);
            expect(full ? "prep_qkv_r_f16 full k" : "prep_qkv_r_f16 ring k", got_k, wk, 2e-3, 1e-4);
            expect(full ? "prep_qkv_r_f16 full v" : "prep_qkv_r_f16 ring v", got_v, wv, 2e-3, 1e-4);
            for (float* p : {dq, dqc, dk, dv, dr, drc}) cudaFree(p);
            cudaFree(dkc), cudaFree(dvc), cudaFree(dpos);
        }
    }

    // 4. experts_gate_up_swiglu vs experts_gate_up + swiglu_cap_f32
    {
        const int C = 512, F = 256, E = 3;
        struct Case {
            int tg, tu, off;
            bool with_scale;
            const char* name;
        };
        const Case cases[] = {
            {k::kNVFP4, k::kNVFP4, 0, true, "NVFP4 scaled"},
            {k::kQ5_K, k::kQ5_K, 0, true, "Q5_K scaled"},
            {k::kQ6_K, k::kQ6_K, 0, false, "Q6_K unscaled"},
            {k::kQ8_0, k::kQ8_0, 0, true, "Q8_0 aligned"},
            {k::kQ8_0, k::kQ8_0, 2, true, "Q8_0 unaligned"},
            {k::kQ8_0, k::kNVFP4, 0, true, "Q8_0/NVFP4 mixed"},
            {k::kIQ3_XXS, k::kIQ3_XXS, 0, true, "IQ3_XXS scaled"},
            {k::kIQ4_XS, k::kIQ4_XS, 0, false, "IQ4_XS unscaled"},
            {k::kIQ2_XXS, k::kIQ2_XXS, 0, true, "IQ2_XXS scaled"},
            {k::kIQ2_XS, k::kIQ2_S, 0, true, "IQ2_XS/IQ2_S mixed"},
            {k::kIQ3_S, k::kIQ3_S, 0, false, "IQ3_S unscaled"},
            {k::kIQ4_NL, k::kIQ4_NL, 0, true, "IQ4_NL scaled"},
            {k::kQ4_K, k::kQ4_K, 0, true, "Q4_K scaled"},
            {k::kIQ1_S, k::kIQ1_S, 0, true, "IQ1_S scaled"},
            {k::kIQ1_M, k::kIQ1_S, 0, false, "IQ1_M/IQ1_S unscaled"},
        };
        for (const Case& cs : cases) {
            auto g = rand_blocks(cs.tg, (size_t) E * F * C), u = rand_blocks(cs.tu, (size_t) E * F * C);
            const size_t eb0 = g.size() / E, eb1 = u.size() / E, slot = (eb0 + eb1 + 255) / 256 * 256;
            std::vector<uint8_t> pool(slot * E + cs.off, 0);
            for (int e = 0; e < E; ++e) {
                std::memcpy(pool.data() + cs.off + e * slot, g.data() + e * eb0, eb0);
                std::memcpy(pool.data() + cs.off + e * slot + eb0, u.data() + e * eb1, eb1);
            }
            uint8_t* dpool = dev(pool);
            const int S_max = 5, pick[S_max] = {2, 0, 2, 1, 0}, tok[S_max] = {0, 1, 1, 2, 0};
            std::vector<const uint8_t*> blob(S_max);
            for (int i = 0; i < S_max; ++i) blob[i] = dpool + cs.off + pick[i] * slot;
            const uint8_t** dblob = nullptr;
            CU(cudaMalloc(&dblob, S_max * sizeof(void*)));
            CU(cudaMemcpy(dblob, blob.data(), S_max * sizeof(void*), cudaMemcpyHostToDevice));
            auto x = fvec((size_t) 3 * C, 1.5f), sg = fvec(S_max, 0.5f), su = fvec(S_max, 0.5f);
            std::vector<float> ones(S_max, 1.0f);
            for (int i = 0; i < S_max; ++i) {
                sg[i] = 0.7f + 0.1f * i;
                su[i] = 0.8f + 0.05f * i;
            }
            float *dx = dev(x), *dgu = dev_n<float>((size_t) S_max * 2 * F), *dsg = dev(sg), *dsu = dev(su),
                  *dones = dev(ones);
            int* dtok = dev(std::vector<int>(tok, tok + S_max));
            uint16_t *dh_ref = dev_n<uint16_t>((size_t) S_max * F), *dh_got = dev_n<uint16_t>((size_t) S_max * F);
            const float gcap = 20.0f, ucap = 20.0f;
            for (int S : {1, 5}) {
                k::experts_gate_up(dblob, dtok, S, cs.tg, cs.tu, eb0, dx, C, F, dgu, 0);
                k::swiglu_cap_f32(dgu, S, F, cs.with_scale ? dsg : dones, cs.with_scale ? dsu : dones, gcap, ucap,
                                  dh_ref, 0);
                k::experts_gate_up_swiglu(dblob, dtok, S, cs.tg, cs.tu, eb0, dx, C, F, cs.with_scale ? dsg : nullptr,
                                          cs.with_scale ? dsu : nullptr, gcap, ucap, dh_got, 0);
                const auto r16 = host(dh_ref, (size_t) S * F), g16 = host(dh_got, (size_t) S * F);
                std::vector<double> want((size_t) S * F);
                std::vector<float> got((size_t) S * F);
                for (size_t i = 0; i < want.size(); ++i) {
                    want[i] = h2f_host(r16[i]);
                    got[i] = h2f_host(g16[i]);
                }
                char nm[64];
                std::snprintf(nm, sizeof nm, "experts_gu_swiglu S=%d %s", S, cs.name);
                expect(nm, got, want, 3e-3, 1e-2);
            }
            cudaFree(dpool), cudaFree(dblob), cudaFree(dx), cudaFree(dgu), cudaFree(dsg), cudaFree(dsu), cudaFree(dones),
                cudaFree(dtok), cudaFree(dh_ref), cudaFree(dh_got);
        }
    }

    // 5. experts_gate_up_swiglu_g vs experts_gate_up_g + swiglu_cap_f32
    {
        const int C = 512, F = 256, E = 5, T = 8, K = 8, S = T * K;
        const int types[][2] = {{k::kNVFP4, k::kNVFP4},
                                {k::kQ5_K, k::kQ5_K},
                                {k::kQ6_K, k::kQ6_K},
                                {k::kQ8_0, k::kQ8_0},
                                {k::kQ8_0, k::kNVFP4},
                                {k::kIQ3_XXS, k::kIQ3_XXS},
                                {k::kIQ4_XS, k::kIQ4_XS},
                                {k::kIQ2_XXS, k::kIQ2_XS},
                                {k::kIQ2_S, k::kIQ3_S},
                                {k::kIQ4_NL, k::kIQ4_NL},
                                {k::kQ4_K, k::kQ4_K},
                                {k::kIQ1_S, k::kIQ1_M}};
        const char* tnames[] = {"NVFP4",    "Q5_K",    "Q6_K",          "Q8_0",    "Q8_0/NVFP4", "IQ3_XXS",
                                "IQ4_XS",   "IQ2_XXS/IQ2_XS", "IQ2_S/IQ3_S", "IQ4_NL", "Q4_K", "IQ1_S/IQ1_M"};
        const int want_ng[E] = {1, 2, 3, 5, 8};
        for (int ti = 0; ti < 12; ++ti) {
            const int tg = types[ti][0], tu = types[ti][1];
            auto g = rand_blocks(tg, (size_t) E * F * C), u = rand_blocks(tu, (size_t) E * F * C);
            const size_t eb0 = g.size() / E, eb1 = u.size() / E, slot = (eb0 + eb1 + 255) / 256 * 256;
            std::vector<uint8_t> pool(slot * E);
            for (int e = 0; e < E; ++e) {
                std::memcpy(pool.data() + e * slot, g.data() + e * eb0, eb0);
                std::memcpy(pool.data() + e * slot + eb0, u.data() + e * eb1, eb1);
            }
            uint8_t* dpool = dev(pool);
            std::vector<int> pick(S, -1), gn, gtok, grow, idx;
            std::vector<const uint8_t*> gb;
            for (int e = 0; e < E; ++e)
                for (int t = 0; t < want_ng[e]; ++t) pick[t * K + e] = e;
            for (int i = 0; i < S; ++i)
                if (pick[i] >= 0) idx.push_back(i);
            const int n = (int) idx.size();
            std::vector<int> gi(E, -1);
            for (int r = 0; r < n; ++r) {
                const int i = idx[r], e = pick[i];
                if (gi[e] < 0) {
                    gi[e] = (int) gb.size();
                    gb.push_back(dpool + e * slot);
                    gn.push_back(0);
                    gtok.resize(gtok.size() + k::kGroupMax);
                    grow.resize(grow.size() + k::kGroupMax);
                }
                const int gg = gi[e];
                gtok[gg * k::kGroupMax + gn[gg]] = i / K;
                grow[gg * k::kGroupMax + gn[gg]] = r;
                ++gn[gg];
            }
            const uint8_t** dgb = nullptr;
            CU(cudaMalloc(&dgb, gb.size() * sizeof(void*)));
            CU(cudaMemcpy(dgb, gb.data(), gb.size() * sizeof(void*), cudaMemcpyHostToDevice));
            int *dgn = dev(gn), *dgt = dev(gtok), *dgr = dev(grow);
            auto x = fvec((size_t) T * C, 1.5f), sg = fvec(n), su = fvec(n);
            std::vector<float> ones(n, 1.0f);
            for (int i = 0; i < n; ++i) {
                sg[i] = 0.6f + 0.03f * i;
                su[i] = 0.9f + 0.02f * i;
            }
            float *dx = dev(x), *dgu = dev_n<float>((size_t) n * 2 * F), *dsg = dev(sg), *dsu = dev(su),
                  *dones = dev(ones);
            uint16_t *dh_ref = dev_n<uint16_t>((size_t) n * F), *dh_got = dev_n<uint16_t>((size_t) n * F);
            const float gcap = 20.0f, ucap = 20.0f;
            for (int with_scale = 0; with_scale < 2; ++with_scale) {
                k::experts_gate_up_g(dgb, dgn, dgt, dgr, (int) gb.size(), tg, tu, eb0, dx, C, F, dgu, 0);
                k::swiglu_cap_f32(dgu, n, F, with_scale ? dsg : dones, with_scale ? dsu : dones, gcap, ucap, dh_ref,
                                  0);
                k::experts_gate_up_swiglu_g(dgb, dgn, dgt, dgr, (int) gb.size(), tg, tu, eb0, dx, C, F,
                                            with_scale ? dsg : nullptr, with_scale ? dsu : nullptr, gcap, ucap, dh_got,
                                            0);
                const auto r16 = host(dh_ref, (size_t) n * F), g16 = host(dh_got, (size_t) n * F);
                std::vector<double> want((size_t) n * F);
                std::vector<float> got((size_t) n * F);
                for (size_t i = 0; i < want.size(); ++i) {
                    want[i] = h2f_host(r16[i]);
                    got[i] = h2f_host(g16[i]);
                }
                char nm[64];
                std::snprintf(nm, sizeof nm, "experts_gu_swiglu_g %s%s", tnames[ti], with_scale ? "" : " (no scale)");
                expect(nm, got, want, 3e-3, 1e-2);
            }
            for (void* p : {(void*) dpool, (void*) dgb, (void*) dgn, (void*) dgt, (void*) dgr, (void*) dx, (void*) dgu,
                            (void*) dsg, (void*) dsu, (void*) dones, (void*) dh_ref, (void*) dh_got})
                cudaFree(p);
        }
    }
}

float e4m3fn_to_f32_host(uint8_t q) {
    const uint32_t mag = q & 0x7Fu;
    const float sgn = (q & 0x80u) ? -1.0f : 1.0f;
    if (mag == 0x7Fu) return NAN;
    const uint32_t e = (mag >> 3) & 15u, m = mag & 7u;
    if (e == 0) return sgn * std::ldexp((float) m, -9);
    return sgn * std::ldexp(1.0f + (float) m / 8.0f, (int) e - 7);
}

void test_fp8_kv() {
    // 1. All 254 finite E4M3FN byte values -> unpack_kv_fp8_to_f16 bit-for-bit equality vs exact FP16
    {
        std::vector<uint8_t> all_b(256);
        for (int i = 0; i < 256; ++i) all_b[i] = (uint8_t) i;
        uint8_t* db = dev(all_b);
        uint16_t *dk16 = dev_n<uint16_t>(256), *dv16 = dev_n<uint16_t>(256);
        k::unpack_kv_fp8_to_f16(db, db, 0, 0, 1, 256, 1.0f, 1.0f, dk16, dv16, 0);
        const auto hk = host(dk16, 256), hv = host(dv16, 256);
        bool finite_exact = true, nan_ok = true;
        for (int b = 0; b < 256; ++b) {
            if ((b & 0x7F) == 0x7F) {
                nan_ok &= ((hk[b] & 0x7FFF) > 0x7C00) && ((hv[b] & 0x7FFF) > 0x7C00);
            } else {
                const uint16_t want_bits = f2h_host(e4m3fn_to_f32_host((uint8_t) b));
#ifdef MAYA_USE_HIP
                // (AMD: -0 comes out +0 - the compiler's mixed-precision multiply by the scale; a zero's sign does
                //  not reach a dot product's value)
                if (want_bits == 0x8000u) {
                    finite_exact &= (hk[b] & 0x7FFFu) == 0 && (hv[b] & 0x7FFFu) == 0;
                    continue;
                }
#endif
                finite_exact &= (hk[b] == want_bits) && (hv[b] == want_bits);
            }
        }
        expect_true("e4m3fn_to_f16: all 254 finite bytes bit-exact", finite_exact);
        expect_true("e4m3fn_to_f16: 0x7F/0xFF NaN", nan_ok);
        cudaFree(db), cudaFree(dk16), cudaFree(dv16);
    }

    // 2. prep_qkv_r_fp8 + unpack_kv_fp8_to_f16 (ring wraparound, linear, and scalar KD=10 tail)
    {
        const int T = 5, H = 48, KV = 8, D = 128, d_rel = 16, kv_cap = 1056;
        const float qk_clip = 22.627416610717773f, rel_clip = 8.0f, eps = 1e-6f, alpha = 0.1f, n_floor = 128000.0f;
        const float k_scale = 16.0f, v_scale = 32.0f, k_inv = 1.0f / k_scale, v_inv = 1.0f / v_scale;
        for (int full = 0; full < 2; ++full) {
            const int cap = full ? 0 : kv_cap, pos0 = full ? 100 : 1054;
            const int kc_rows = cap > 0 ? cap : pos0 + T;
            auto q = fvec((size_t) T * H * D, 4.0f), qc = fvec((size_t) H * D, 2.0f),
                 k_in = fvec((size_t) T * KV * D, 4.0f), v_in = fvec((size_t) T * KV * D, 3.0f),
                 r = fvec((size_t) T * H * d_rel, 4.0f), rc = fvec((size_t) H * d_rel, 2.0f);
            for (size_t i = 0; i < (size_t) H * D; ++i) q[i] *= 0.01f;
            std::vector<int> pos = {5, 130000, 200000, 127999, 300000};
            float *dq = dev(q), *dqc = dev(qc), *dk = dev(k_in), *dv = dev(v_in), *dr = dev(r), *drc = dev(rc);
            uint8_t *dkc = dev_n<uint8_t>((size_t) kc_rows * KV * D),
                    *dvc = dev_n<uint8_t>((size_t) kc_rows * KV * D);
            int* dpos = dev(pos);
            k::prep_qkv_r_fp8(dq, dqc, dk, dkc, dv, dvc, dr, drc, T, H, KV, D, d_rel, qk_clip, rel_clip, eps,
                              full ? dpos : nullptr, alpha, n_floor, pos0, cap, k_scale, v_scale, 0);
            std::vector<double> wq(q.size()), wr(r.size()), wk((size_t) T * KV * D), wv((size_t) T * KV * D);
            for (int t = 0; t < T; ++t) {
                const double tau =
                    full ? (1.0 + alpha * std::log(std::max(1.0, ((double) pos[t] + 1.0) / n_floor))) : 1.0;
                for (int h = 0; h < H; ++h) {
                    double ss = 0;
                    for (int d = 0; d < D; ++d) {
                        const double v = (double) q[((size_t) t * H + h) * D + d] * qc[(size_t) h * D + d];
                        ss += v * v;
                    }
                    const double f = std::min(1.0, qk_clip / (std::sqrt(ss) + 1e-6)) * tau;
                    for (int d = 0; d < D; ++d)
                        wq[((size_t) t * H + h) * D + d] =
                            (double) q[((size_t) t * H + h) * D + d] * qc[(size_t) h * D + d] * f;

                    double sr = 0;
                    for (int d = 0; d < d_rel; ++d) {
                        const double v = (double) r[((size_t) t * H + h) * d_rel + d] * rc[(size_t) h * d_rel + d];
                        sr += v * v;
                    }
                    const double fr = std::min(1.0, rel_clip / (std::sqrt(sr) + 1e-6)) * tau;
                    for (int d = 0; d < d_rel; ++d)
                        wr[((size_t) t * H + h) * d_rel + d] =
                            (double) r[((size_t) t * H + h) * d_rel + d] * rc[(size_t) h * d_rel + d] * fr;
                }
                for (int kv = 0; kv < KV; ++kv) {
                    double sk = 0, sv = 0;
                    for (int d = 0; d < D; ++d) {
                        const double kv_v = k_in[((size_t) t * KV + kv) * D + d];
                        const double vv_v = v_in[((size_t) t * KV + kv) * D + d];
                        sk += kv_v * kv_v;
                        sv += vv_v * vv_v;
                    }
                    const double fk = std::min(1.0, qk_clip / (std::sqrt(sk) + 1e-6));
                    const double rs = 1.0 / std::sqrt(sv / D + eps);
                    for (int d = 0; d < D; ++d) {
                        wk[((size_t) t * KV + kv) * D + d] = k_in[((size_t) t * KV + kv) * D + d] * fk;
                        wv[((size_t) t * KV + kv) * D + d] = v_in[((size_t) t * KV + kv) * D + d] * rs;
                    }
                }
            }
            // Also check unpack_kv_fp8_to_f16 across wrapped slots [pos0 .. pos0+T)
            uint16_t *uk16 = dev_n<uint16_t>((size_t) T * KV * D), *uv16 = dev_n<uint16_t>((size_t) T * KV * D);
            k::unpack_kv_fp8_to_f16(dkc, dvc, cap, pos0, T, KV * D, k_inv, v_inv, uk16, uv16, 0);
            const auto hk_un = host(uk16, (size_t) T * KV * D), hv_un = host(uv16, (size_t) T * KV * D);
            const auto kc_raw = host(dkc, (size_t) kc_rows * KV * D), vc_raw = host(dvc, (size_t) kc_rows * KV * D);
            std::vector<float> got_k((size_t) T * KV * D), got_v((size_t) T * KV * D);
            std::vector<double> wk_exact((size_t) T * KV * D), wv_exact((size_t) T * KV * D);
            bool no_nan = true;
            for (int t = 0; t < T; ++t) {
                const int slot = cap > 0 ? (pos0 + t) % cap : (pos0 + t);
                for (size_t j = 0; j < (size_t) KV * D; ++j) {
                    const uint8_t bk = kc_raw[(size_t) slot * KV * D + j], bv = vc_raw[(size_t) slot * KV * D + j];
                    no_nan &= ((bk & 0x7F) != 0x7F) && ((bv & 0x7F) != 0x7F);
                    got_k[(size_t) t * KV * D + j] = h2f_host(hk_un[(size_t) t * KV * D + j]);
                    got_v[(size_t) t * KV * D + j] = h2f_host(hv_un[(size_t) t * KV * D + j]);
                    wk_exact[(size_t) t * KV * D + j] = (double) e4m3fn_to_f32_host(bk) * k_inv;
                    wv_exact[(size_t) t * KV * D + j] = (double) e4m3fn_to_f32_host(bv) * v_inv;
                }
            }
            expect_true(full ? "prep_qkv_r_fp8 full no NaN" : "prep_qkv_r_fp8 ring no NaN", no_nan);
            expect(full ? "prep_qkv_r_fp8 full q" : "prep_qkv_r_fp8 ring q", host(dq, wq.size()), wq, 2e-5);
            expect(full ? "prep_qkv_r_fp8 full r" : "prep_qkv_r_fp8 ring r", host(dr, wr.size()), wr, 2e-5);
            // E4M3 quantization accuracy (~1/16 max relative step)
            expect(full ? "prep_qkv_r_fp8 full k (e4m3)" : "prep_qkv_r_fp8 ring k (e4m3)", got_k, wk, 0.065, 2e-3);
            expect(full ? "prep_qkv_r_fp8 full v (e4m3)" : "prep_qkv_r_fp8 ring v (e4m3)", got_v, wv, 0.065, 2e-3);
            // unpack_kv_fp8_to_f16 exact FP16 decode of stored FP8 bytes
            expect(full ? "unpack_kv_fp8 full k" : "unpack_kv_fp8 ring k", got_k, wk_exact, 1e-3, 1e-5);
            expect(full ? "unpack_kv_fp8 full v" : "unpack_kv_fp8 ring v", got_v, wv_exact, 1e-3, 1e-5);
            for (float* p : {dq, dqc, dk, dv, dr, drc}) cudaFree(p);
            cudaFree(dkc), cudaFree(dvc), cudaFree(dpos), cudaFree(uk16), cudaFree(uv16);
        }

        // Scalar fallback for unpack_kv_fp8_to_f16 (KD=10, non-mult4, ring wraparound)
        const int nk = 7, KD_s = 10, cap_s = 5, k0_s = 3;
        std::vector<uint8_t> ks((size_t) cap_s * KD_s), vs((size_t) cap_s * KD_s);
        for (size_t i = 0; i < ks.size(); ++i) {
            ks[i] = (uint8_t) ((rng() & 0x7Eu) | ((rng() & 1u) << 7));
            vs[i] = (uint8_t) ((rng() & 0x7Eu) | ((rng() & 1u) << 7));
            if ((ks[i] & 0x7F) == 0x7F) ks[i] = 0x7E;
            if ((vs[i] & 0x7F) == 0x7F) vs[i] = 0x7E;
        }
        uint8_t *dks = dev(ks), *dvs = dev(vs);
        uint16_t *uk = dev_n<uint16_t>((size_t) nk * KD_s), *uv = dev_n<uint16_t>((size_t) nk * KD_s);
        k::unpack_kv_fp8_to_f16(dks, dvs, cap_s, k0_s, nk, KD_s, k_inv, v_inv, uk, uv, 0);
        const auto hk = host(uk, (size_t) nk * KD_s), hv = host(uv, (size_t) nk * KD_s);
        std::vector<float> gk(hk.size()), gv(hv.size());
        std::vector<double> wk(hk.size()), wv(hv.size());
        for (int j = 0; j < nk; ++j) {
            const int slot = (k0_s + j) % cap_s;
            for (int d = 0; d < KD_s; ++d) {
                const size_t idx = (size_t) j * KD_s + d;
                gk[idx] = h2f_host(hk[idx]);
                gv[idx] = h2f_host(hv[idx]);
                wk[idx] = (double) e4m3fn_to_f32_host(ks[(size_t) slot * KD_s + d]) * k_inv;
                wv[idx] = (double) e4m3fn_to_f32_host(vs[(size_t) slot * KD_s + d]) * v_inv;
            }
        }
        expect("unpack_kv_fp8 scalar k", gk, wk, 1e-3, 1e-5);
        expect("unpack_kv_fp8 scalar v", gv, wv, 1e-3, 1e-5);
        cudaFree(dks), cudaFree(dvs), cudaFree(uk), cudaFree(uv);
    }

    // 3. attn_decode_fp8 & attn_multi_fp8 (linear & ring buffer) vs double reference
    {
        const int H = 48, KV = 8, D = 128, d_rel = 16, ctx = 3100, kv_cap = 1056, window = 1024, nq = 8;
        const float k_inv = 1.0f / 16.0f, v_inv = 1.0f / 32.0f, scale = 1.0f / std::sqrt(128.0f);
        std::vector<uint8_t> kc_lin((size_t) ctx * KV * D), vc_lin((size_t) ctx * KV * D);
        for (size_t i = 0; i < kc_lin.size(); ++i) {
            uint8_t bk = (uint8_t) (rng() & 0xFFu), bv = (uint8_t) (rng() & 0xFFu);
            if ((bk & 0x7F) >= 0x7E) bk = (bk & 0x80u) | 0x60u;
            if ((bv & 0x7F) >= 0x7E) bv = (bv & 0x80u) | 0x60u;
            kc_lin[i] = bk;
            vc_lin[i] = bv;
        }
        std::vector<uint8_t> kc_ring((size_t) kv_cap * KV * D, 0), vc_ring((size_t) kv_cap * KV * D, 0);
        for (int pos = 1476; pos < 2510; ++pos) {
            const int slot = pos % kv_cap;
            std::memcpy(kc_ring.data() + (size_t) slot * KV * D, kc_lin.data() + (size_t) pos * KV * D,
                        (size_t) KV * D);
            std::memcpy(vc_ring.data() + (size_t) slot * KV * D, vc_lin.data() + (size_t) pos * KV * D,
                        (size_t) KV * D);
        }
        auto q = fvec((size_t) nq * H * D, 3.0f), r = fvec((size_t) nq * H * d_rel, 2.0f),
             sink = fvec((size_t) nq * H, 3.0f), proj = fvec((size_t) 1024 * d_rel);
        uint8_t *dk_lin = dev(kc_lin), *dv_lin = dev(vc_lin), *dk_ring = dev(kc_ring), *dv_ring = dev(vc_ring);
        float *dq = dev(q), *dr = dev(r), *ds = dev(sink), *dp = dev(proj);
        float *scratch = dev_n<float>((size_t) nq * H * (ctx + 32 * 130)), *out = dev_n<float>((size_t) nq * H * D),
              *one = dev_n<float>((size_t) H * D);

        for (int ring = 0; ring < 2; ++ring) {
            const int k0 = ring ? 1476 : 0, nk = ring ? 1024 : 2500, qpos = 2499, w = ring ? window : (1 << 30);
            k::attn_decode_fp8(dq, dr, ds, ring ? dk_ring : dk_lin, ring ? dv_ring : dv_lin, ring ? kv_cap : 0, H, KV,
                               D, k0, nk, qpos, scale * k_inv, v_inv, dp, d_rel, 1024, w, scratch, one, 0);
            std::vector<double> want((size_t) H * D);
            double mag = 0;   // the largest sum of |terms| of an output (the tolerance below)
            for (int h = 0; h < H; ++h) {
                const int g = h / (H / KV);
                std::vector<double> l(nk);
                double m = sink[h];
                for (int j = 0; j < nk; ++j) {
                    const int dist = qpos - (k0 + j);
                    if (dist < 0 || dist >= w) {
                        l[j] = -INFINITY;
                        continue;
                    }
                    double a = 0;
                    for (int d = 0; d < D; ++d)
                        a += (double) q[h * D + d] *
                             (double) e4m3fn_to_f32_host(kc_lin[((size_t) (k0 + j) * KV + g) * D + d]);
                    a *= (double) (scale * k_inv);
                    if (dist < 1024)
                        for (int e = 0; e < d_rel; ++e) a += (double) r[h * d_rel + e] * proj[(size_t) dist * d_rel + e];
                    l[j] = a;
                    m = std::max(m, a);
                }
                double sum = std::exp(sink[h] - m);
                for (int j = 0; j < nk; ++j) sum += std::exp(l[j] - m);
                for (int d = 0; d < D; ++d) {
                    double o = 0, oa = 0;
                    for (int j = 0; j < nk; ++j) {
                        const double t = std::exp(l[j] - m) / sum *
                                         (double) e4m3fn_to_f32_host(vc_lin[((size_t) (k0 + j) * KV + g) * D + d]);
                        o += t;
                        oa += std::fabs(t);
                    }
                    want[(size_t) h * D + d] = o * (double) v_inv;
                    mag = std::max(mag, oa * (double) v_inv);
                }
            }
            // (V spans E4M3's whole range, so an output is terms up to ~448 that cancel - F32 rounds each at ~6e-8,
            //  over up to 2500 of them ~sqrt(2500) x 6e-8: the absolute part follows the terms' size, 3e-6 of it)
            expect(ring ? "attn_decode_fp8 ring 1056" : "attn_decode_fp8 linear 2500", host(one, want.size()), want,
                   2e-4, std::max(1e-6, 3e-6 * mag));
        }

        const int pos0 = 2500, k0 = pos0 - window + 1, nk = pos0 + nq - k0;
        k::attn_multi_fp8(dq, dr, ds, dk_ring, dv_ring, kv_cap, nq, H, KV, k0, nk, pos0, scale * k_inv, v_inv, dp,
                           d_rel, 1024, window, scratch, out, 0);
        const auto got = host(out, (size_t) nq * H * D);
        std::vector<double> want((size_t) nq * H * D);
        for (int qi = 0; qi < nq; ++qi) {
            const int qp = pos0 + qi, kq = qp - window + 1;
            k::attn_decode_fp8(dq + (size_t) qi * H * D, dr + (size_t) qi * H * d_rel, ds + (size_t) qi * H, dk_ring,
                               dv_ring, kv_cap, H, KV, D, kq, qp + 1 - kq, qp, scale * k_inv, v_inv, dp, d_rel, 1024,
                               window, scratch, one, 0);
            const auto o1 = host(one, (size_t) H * D);
            for (size_t j = 0; j < o1.size(); ++j) want[(size_t) qi * H * D + j] = o1[j];
        }
        expect("attn_multi_fp8 ring 1056", got, want, 1e-4, 1e-6);

        for (uint8_t* p : {dk_lin, dv_lin, dk_ring, dv_ring}) cudaFree(p);
        for (float* p : {dq, dr, ds, dp, scratch, out, one}) cudaFree(p);
    }

    // 4. attn_decode_fp8 with nk > 16384 (exercises P = 128 splits and kv_cap = 0 full-layer path)
    for (int unit_kv = 0; unit_kv < 2; ++unit_kv) {
        const int H = 48, KV = 8, D = 128, d_rel = 16, nk = 16640, qpos = nk - 1, w = 1 << 30;
        const float k_inv = unit_kv ? 1.0f : 1.0f / 16.0f, v_inv = unit_kv ? 1.0f : 1.0f / 32.0f;
        const float scale = 1.0f / std::sqrt(128.0f);
        std::vector<uint8_t> kc((size_t) nk * KV * D), vc((size_t) nk * KV * D);
        for (size_t i = 0; i < kc.size(); ++i) {
            uint8_t bk = (uint8_t) (rng() & 0xFFu), bv = (uint8_t) (rng() & 0xFFu);
            if (unit_kv) {
                // Realistic unit-scale KV magnitudes (<= 4.0) without 1e4x random-walk cancellation across 16640 keys.
                bk = (bk & 0x80u) | (uint8_t) (rng() % 0x49u);
                bv = (bv & 0x80u) | (uint8_t) (rng() % 0x49u);
            } else {
                if ((bk & 0x7F) >= 0x7E) bk = (bk & 0x80u) | 0x60u;
                if ((bv & 0x7F) >= 0x7E) bv = (bv & 0x80u) | 0x60u;
            }
            kc[i] = bk;
            vc[i] = bv;
        }
        auto q = fvec((size_t) H * D, 3.0f), r = fvec((size_t) H * d_rel, 2.0f), sink = fvec((size_t) H, 3.0f),
             proj = fvec((size_t) 1024 * d_rel);
        uint8_t *dk = dev(kc), *dv = dev(vc);
        float *dq = dev(q), *dr = dev(r), *ds = dev(sink), *dp = dev(proj);
        float *scratch = dev_n<float>((size_t) H * (nk + 128 * 130)), *one = dev_n<float>((size_t) H * D);
        k::attn_decode_fp8(dq, dr, ds, dk, dv, 0, H, KV, D, 0, nk, qpos, scale * k_inv, v_inv, dp, d_rel, 1024, w,
                           scratch, one, 0);
        std::vector<double> want((size_t) H * D);
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / KV);
            std::vector<double> l(nk);
            double m = sink[h];
            for (int j = 0; j < nk; ++j) {
                const int dist = qpos - j;
                double a = 0;
                for (int d = 0; d < D; ++d)
                    a += (double) q[h * D + d] *
                         (double) e4m3fn_to_f32_host(kc[((size_t) j * KV + g) * D + d]);
                a *= (double) (scale * k_inv);
                if (dist < 1024)
                    for (int e = 0; e < d_rel; ++e) a += (double) r[h * d_rel + e] * proj[(size_t) dist * d_rel + e];
                l[j] = a;
                m = std::max(m, a);
            }
            double sum = std::exp(sink[h] - m);
            for (int j = 0; j < nk; ++j) sum += std::exp(l[j] - m);
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int j = 0; j < nk; ++j)
                    o += std::exp(l[j] - m) / sum *
                         (double) e4m3fn_to_f32_host(vc[((size_t) j * KV + g) * D + d]);
                want[(size_t) h * D + d] = o * (double) v_inv;
            }
        }
        expect(unit_kv ? "attn_decode_fp8 P=128 unit (nk=16640)" : "attn_decode_fp8 P=128 raw (nk=16640)",
               host(one, want.size()), want, 2e-4, unit_kv ? 1e-6 : 5e-6);
        for (uint8_t* p : {dk, dv}) cudaFree(p);
        for (float* p : {dq, dr, ds, dp, scratch, one}) cudaFree(p);
    }
}

void test_round6() {
    // 1. attn_res_rms_f16: C=4608 (vectorized float4/576-thread) and odd C=517 (scalar fallback), with optional w / y32
    for (int C : {4608, 517}) {
        const int T = 7, n = 9;
        for (int nq : {1, 3}) {
            std::vector<std::vector<float>> st(n);
            k::ResStates rs{};
            std::vector<float*> ds(n);
            for (int i = 0; i < n; ++i) st[i] = fvec((size_t) T * C, 1.0f + 0.5f * i), ds[i] = dev(st[i]), rs.st[i] = ds[i];
            auto q = fvec((size_t) nq * C, 2.5f);
            float* dq = dev(q);
            std::vector<std::vector<float>> w(nq);
            std::vector<float*> dw(nq, nullptr), dy32(nq, nullptr);
            std::vector<uint16_t*> dy16(nq, nullptr);
            k::RmsOuts outs{};
            for (int qi = 0; qi < nq; ++qi) {
                if (!(nq == 3 && qi == 1)) {   // leave qi==1 weight null in nq==3 case to exercise null-weight path
                    w[qi] = fvec(C, 2.0f);
                    dw[qi] = dev(w[qi]);
                }
                outs.w[qi] = dw[qi];
                dy16[qi] = dev_n<uint16_t>((size_t) T * C);
                outs.y16[qi] = dy16[qi];
                if (!(nq == 3 && qi == 2)) {   // leave qi==2 y32 null in nq==3 case
                    dy32[qi] = dev_n<float>((size_t) T * C);
                    outs.y32[qi] = dy32[qi];
                }
            }
            const float res_eps = 1e-6f, rms_eps = 1e-5f;
            k::attn_res_rms_f16(rs, n, dq, nq, T, C, res_eps, rms_eps, outs, 0);
            for (int qi = 0; qi < nq; ++qi) {
                std::vector<double> want_y((size_t) T * C);
                for (int t = 0; t < T; ++t) {
                    std::vector<double> r(n);
                    for (int i = 0; i < n; ++i) {
                        double ss = 0;
                        for (int d = 0; d < C; ++d) ss += (double) st[i][(size_t) t * C + d] * st[i][(size_t) t * C + d];
                        r[i] = 1.0 / std::sqrt(ss / C + res_eps);
                    }
                    std::vector<double> sc(n);
                    double m = -1e300, sum = 0;
                    for (int i = 0; i < n; ++i) {
                        double dot = 0;
                        for (int d = 0; d < C; ++d) dot += (double) q[(size_t) qi * C + d] * st[i][(size_t) t * C + d] * r[i];
                        sc[i] = dot / std::sqrt((double) C);
                        m = std::max(m, sc[i]);
                    }
                    for (int i = 0; i < n; ++i) sum += (sc[i] = std::exp(sc[i] - m));
                    std::vector<double> o(C);
                    double oo = 0;
                    for (int d = 0; d < C; ++d) {
                        double a = 0;
                        for (int i = 0; i < n; ++i) a += sc[i] / sum * st[i][(size_t) t * C + d] * r[i];
                        o[d] = a;
                        oo += a * a;
                    }
                    const double ir = 1.0 / std::sqrt(oo / C + rms_eps);
                    for (int d = 0; d < C; ++d)
                        want_y[(size_t) t * C + d] = o[d] * ir * (dw[qi] ? (double) w[qi][d] : 1.0);
                }
                const auto h16 = host(dy16[qi], want_y.size());
                std::vector<float> got16(want_y.size());
                for (size_t j = 0; j < want_y.size(); ++j) got16[j] = h2f_host(h16[j]);
                char label[96];
                std::snprintf(label, sizeof label, "attn_res_rms_f16 C=%d nq=%d qi=%d y16", C, nq, qi);
                expect(label, got16, want_y, 2e-3, 1e-4);
                if (dy32[qi]) {
                    std::snprintf(label, sizeof label, "attn_res_rms_f16 C=%d nq=%d qi=%d y32", C, nq, qi);
                    expect(label, host(dy32[qi], want_y.size()), want_y, 1e-4, 5e-6);
                }
            }
            for (auto* p : ds) cudaFree(p);
            for (int qi = 0; qi < nq; ++qi) cudaFree(dw[qi]), cudaFree(dy16[qi]), cudaFree(dy32[qi]);
            cudaFree(dq);
        }
    }

    // 2. conv4_res: static/dynamic with and without residual across T=1 and T=41
    for (int T : {1, 41}) {
        const int C = 1024, heads = 8;
        auto x = fvec((size_t) T * C), w = fvec((size_t) C * 4), dyn = fvec((size_t) T * heads * 4),
             res = fvec((size_t) T * C, 2.0f);
        float *dx = dev(x), *dw = dev(w), *dd = dev(dyn), *dres = dev(res), *dy = dev_n<float>((size_t) T * C);
        for (int with_dyn : {0, 1}) {
            const auto base = conv_ref(x, w, with_dyn ? &dyn : nullptr, heads, T, C);
            for (int with_res : {0, 1}) {
                std::vector<double> want(base.size());
                for (size_t i = 0; i < base.size(); ++i) want[i] = base[i] + (with_res ? (double) res[i] : 0.0);
                float* hist = dev_n<float>((size_t) 3 * C);
                k::conv4_res(dx, hist, dw, with_dyn ? dd : nullptr, heads, T, C, with_res ? dres : nullptr, dy, 0);
                char label[80];
                std::snprintf(label, sizeof label, "conv4_res T=%d %s %s", T, with_dyn ? "dyn" : "static",
                              with_res ? "+res" : "no-res");
                expect(label, host(dy, want.size()), want, 2e-5);
                cudaFree(hist);
            }
        }
        cudaFree(dx), cudaFree(dw), cudaFree(dd), cudaFree(dres), cudaFree(dy);
    }

    // 3. attn_decode_* & attn_multi_* across split boundaries nk = 10, 64, 65, 200, 1056, 2500, 16640 (F32, F16, FP8)
    {
        const int H = 48, KV = 8, D = 128, d_rel = 16, ctx = 16640, nq = 4;
        const float scale = 1.0f / std::sqrt(128.0f);
        auto kc32 = fvec((size_t) ctx * KV * D, 1.5f), vc32 = fvec((size_t) ctx * KV * D, 1.5f);
        std::vector<uint16_t> kc16(kc32.size()), vc16(vc32.size());
        std::vector<uint8_t> kc8(kc32.size()), vc8(vc32.size());
        for (size_t i = 0; i < kc32.size(); ++i) {
            kc16[i] = f2h_host(kc32[i]);
            vc16[i] = f2h_host(vc32[i]);
            kc8[i] = (uint8_t) ((rng() & 0x80u) | (uint8_t) (rng() % 0x49u));   // unit-scale finite E4M3 <= 4.0
            vc8[i] = (uint8_t) ((rng() & 0x80u) | (uint8_t) (rng() % 0x49u));
        }
        auto q = fvec((size_t) nq * H * D, 2.0f), r = fvec((size_t) nq * H * d_rel, 1.5f),
             sink = fvec((size_t) nq * H, 2.5f), proj = fvec((size_t) 1024 * d_rel, 1.0f);
        float *dk32 = dev(kc32), *dv32 = dev(vc32), *dq = dev(q), *dr = dev(r), *ds = dev(sink), *dp = dev(proj);
        uint16_t *dk16 = dev(kc16), *dv16 = dev(vc16);
        uint8_t *dk8 = dev(kc8), *dv8 = dev(vc8);
        float *scratch = dev_n<float>((size_t) nq * H * (ctx + 128 * 130)), *one = dev_n<float>((size_t) H * D),
              *multi = dev_n<float>((size_t) nq * H * D);

        for (int nk : {10, 64, 65, 200, 1056, 2500, 16640}) {
            const int qpos = nk - 1, w = nk == 1056 ? 512 : (1 << 30);   // exercise sliding mask on nk=1056 too
            for (int kind = 0; kind < 3; ++kind) {
                if (kind == 0)
                    k::attn_decode(dq, dr, ds, dk32, dv32, H, KV, D, 0, nk, qpos, scale, dp, d_rel, 1024, w, scratch,
                                   one, 0);
                else if (kind == 1)
                    k::attn_decode_f16(dq, dr, ds, dk16, dv16, 0, H, KV, D, 0, nk, qpos, scale, dp, d_rel, 1024, w,
                                       scratch, one, 0);
                else
                    k::attn_decode_fp8(dq, dr, ds, dk8, dv8, 0, H, KV, D, 0, nk, qpos, scale, 1.0f, dp, d_rel, 1024, w,
                                       scratch, one, 0);
                std::vector<double> want((size_t) H * D);
                for (int h = 0; h < H; ++h) {
                    const int g = h / (H / KV);
                    std::vector<double> l(nk);
                    double m = sink[h];
                    for (int j = 0; j < nk; ++j) {
                        const int dist = qpos - j;
                        if (dist < 0 || dist >= w) {
                            l[j] = -INFINITY;
                            continue;
                        }
                        double a = 0;
                        for (int d = 0; d < D; ++d) {
                            const size_t idx = ((size_t) j * KV + g) * D + d;
                            const double kv = kind == 0 ? kc32[idx]
                                            : kind == 1 ? h2f_host(kc16[idx])
                                                        : e4m3fn_to_f32_host(kc8[idx]);
                            a += (double) q[h * D + d] * kv;
                        }
                        a *= scale;
                        if (dist < 1024)
                            for (int e = 0; e < d_rel; ++e) a += (double) r[h * d_rel + e] * proj[(size_t) dist * d_rel + e];
                        l[j] = a;
                        m = std::max(m, a);
                    }
                    double sum = std::exp(sink[h] - m);
                    for (int j = 0; j < nk; ++j) sum += std::exp(l[j] - m);
                    for (int d = 0; d < D; ++d) {
                        double o = 0;
                        for (int j = 0; j < nk; ++j) {
                            const size_t idx = ((size_t) j * KV + g) * D + d;
                            const double vv = kind == 0 ? vc32[idx]
                                            : kind == 1 ? h2f_host(vc16[idx])
                                                        : e4m3fn_to_f32_host(vc8[idx]);
                            o += std::exp(l[j] - m) / sum * vv;
                        }
                        want[(size_t) h * D + d] = o;
                    }
                }
                const char* knames[] = {"f32", "f16", "fp8"};
                char label[64];
                std::snprintf(label, sizeof label, "attn_decode_%s nk=%d", knames[kind], nk);
                expect(label, host(one, want.size()), want, 2e-4, 1e-6);
            }
        }
        for (int nk : {64, 65, 1056, 2500}) {
            const int pos0 = nk - nq, w = nk == 1056 ? 512 : (1 << 30);
            for (int kind = 0; kind < 3; ++kind) {
                if (kind == 0)
                    k::attn_multi(dq, dr, ds, dk32, dv32, nq, H, KV, 0, nk, pos0, scale, dp, d_rel, 1024, w, scratch,
                                  multi, 0);
                else if (kind == 1)
                    k::attn_multi_f16(dq, dr, ds, dk16, dv16, 0, nq, H, KV, 0, nk, pos0, scale, dp, d_rel, 1024, w,
                                      scratch, multi, 0);
                else
                    k::attn_multi_fp8(dq, dr, ds, dk8, dv8, 0, nq, H, KV, 0, nk, pos0, scale, 1.0f, dp, d_rel, 1024, w,
                                      scratch, multi, 0);
                const auto got = host(multi, (size_t) nq * H * D);
                std::vector<double> want((size_t) nq * H * D);
                for (int qi = 0; qi < nq; ++qi) {
                    const int qp = pos0 + qi;
                    if (kind == 0)
                        k::attn_decode(dq + (size_t) qi * H * D, dr + (size_t) qi * H * d_rel, ds + (size_t) qi * H,
                                       dk32, dv32, H, KV, D, 0, qp + 1, qp, scale, dp, d_rel, 1024, w, scratch, one, 0);
                    else if (kind == 1)
                        k::attn_decode_f16(dq + (size_t) qi * H * D, dr + (size_t) qi * H * d_rel, ds + (size_t) qi * H,
                                           dk16, dv16, 0, H, KV, D, 0, qp + 1, qp, scale, dp, d_rel, 1024, w, scratch,
                                           one, 0);
                    else
                        k::attn_decode_fp8(dq + (size_t) qi * H * D, dr + (size_t) qi * H * d_rel, ds + (size_t) qi * H,
                                           dk8, dv8, 0, H, KV, D, 0, qp + 1, qp, scale, 1.0f, dp, d_rel, 1024, w,
                                           scratch, one, 0);
                    const auto o1 = host(one, (size_t) H * D);
                    for (size_t j = 0; j < o1.size(); ++j) want[(size_t) qi * H * D + j] = o1[j];
                }
                const char* knames[] = {"f32", "f16", "fp8"};
                char label[64];
                std::snprintf(label, sizeof label, "attn_multi_%s nk=%d", knames[kind], nk);
                expect(label, got, want, 1e-4, 1e-6);
            }
        }
        for (float* p : {dk32, dv32, dq, dr, ds, dp, scratch, one, multi}) cudaFree(p);
        cudaFree(dk16), cudaFree(dv16), cudaFree(dk8), cudaFree(dv8);
    }

    // 4. route: E=384 (route_warp_kernel) and E=600 (fallback route_kernel), with exact score ties
    for (int E : {384, 600}) {
        const int T = 64, K = 8;
        auto lg = fvec((size_t) T * E, 6.0f), bias = fvec(E, 0.2f);
        // Inject 10 exact duplicate top-scoring ties so K=8 must deterministically pick the 8 lowest indices
        for (int e : {5, 37, 101, 199, 255, 320, 350, 360, 370, 383}) bias[e] = 5.0f;
        for (int t = 0; t < T; ++t) {
            const float shared_lg = 2.0f + 0.05f * (t & 7);
            for (int e : {5, 37, 101, 199, 255, 320, 350, 360, 370, 383}) lg[(size_t) t * E + e] = shared_lg;
        }
        float *dl = dev(lg), *db = dev(bias), *dw = dev_n<float>((size_t) T * K);
        int* dt = dev_n<int>((size_t) T * K);
        k::route(dl, db, T, E, K, 8.0f, dt, dw, 0);
        const auto top = host(dt, (size_t) T * K);
        const auto w = host(dw, (size_t) T * K);
        bool picks_ok = true;
        std::vector<double> want_w((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> v(E);
            for (int e = 0; e < E; ++e) {
                const float sg = 1.0f / (1.0f + std::exp(-lg[(size_t) t * E + e]));
                v[e] = {-(sg + bias[e]), e};
            }
            std::sort(v.begin(), v.end());
            std::vector<int> pick(K);
            for (int i = 0; i < K; ++i) pick[i] = v[i].second;
            std::sort(pick.begin(), pick.end());
            double sum = 0;
            for (int i = 0; i < K; ++i) sum += 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[i]]));
            for (int i = 0; i < K; ++i) {
                picks_ok &= top[(size_t) t * K + i] == pick[i];
                want_w[(size_t) t * K + i] =
                    1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[i]])) / (sum + 1e-20) * 8.0;
            }
        }
        char label[64];
        std::snprintf(label, sizeof label, "route ties E=%d picks", E);
        expect_true(label, picks_ok);
        if (picks_ok) {
            std::snprintf(label, sizeof label, "route ties E=%d weights", E);
            expect(label, w, want_w, 2e-5);
        }
        cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(dt);
    }

    // 5. experts_gate_up_swiglu & experts_down (row_dot_2 + odd C=513 + launch thresholds S=1,3,5,8)
    {
        const int C = 513, F = 256, E = 3, S_max = 8;   // odd C exercises tail row in row_dot_2
        const int types[][3] = {{k::kNVFP4, k::kNVFP4, k::kNVFP4},
                                {k::kQ8_0, k::kQ8_0, k::kQ8_0},
                                {k::kQ5_K, k::kQ5_K, k::kQ5_K},
                                {k::kQ6_K, k::kQ6_K, k::kQ6_K},
                                {k::kIQ3_XXS, k::kIQ3_XXS, k::kNVFP4},
                                {k::kIQ4_XS, k::kIQ4_XS, k::kQ6_K},
                                {k::kIQ2_XXS, k::kIQ2_XS, k::kNVFP4},
                                {k::kIQ2_S, k::kIQ3_S, k::kIQ4_NL},
                                {k::kQ4_K, k::kQ4_K, k::kNVFP4},
                                {k::kIQ2_XXS, k::kIQ2_XXS, k::kIQ1_S},
                                {k::kIQ1_S, k::kIQ1_M, k::kIQ1_M}};
        const char* tnames[] = {"NVFP4",         "Q8_0",         "Q5_K",         "Q6_K",    "IQ3_XXS/NVFP4",
                                "IQ4_XS/Q6_K", "IQ2_XXS/IQ2_XS/NVFP4", "IQ2_S/IQ3_S/IQ4_NL", "Q4_K/NVFP4",
                                "IQ2_XXS/IQ1_S", "IQ1_S/IQ1_M"};
        for (int ti = 0; ti < 11; ++ti) {
            const int tg = types[ti][0], tu = types[ti][1], td = types[ti][2];
            const int Cin = 512;   // weight row width for gate/up (multiple of 256 for Q5_K/Q6_K)
            auto g = rand_blocks(tg, (size_t) E * F * Cin), u = rand_blocks(tu, (size_t) E * F * Cin),
                 d = rand_blocks(td, (size_t) E * C * F);
            const size_t eb0 = g.size() / E, eb1 = u.size() / E, eb2 = d.size() / E;
            const size_t slot = (eb0 + eb1 + eb2 + 255) / 256 * 256;
            std::vector<uint8_t> pool(slot * E);
            for (int e = 0; e < E; ++e) {
                std::memcpy(pool.data() + e * slot, g.data() + e * eb0, eb0);
                std::memcpy(pool.data() + e * slot + eb0, u.data() + e * eb1, eb1);
                std::memcpy(pool.data() + e * slot + eb0 + eb1, d.data() + e * eb2, eb2);
            }
            uint8_t* dpool = dev(pool);
            const int pick[S_max] = {2, 0, 2, 1, 0, 1, 2, 0}, tok[S_max] = {0, 1, 1, 2, 0, 2, 1, 0};
            std::vector<const uint8_t*> blob(S_max);
            for (int i = 0; i < S_max; ++i) blob[i] = dpool + pick[i] * slot;
            const uint8_t** dblob = nullptr;
            CU(cudaMalloc(&dblob, S_max * sizeof(void*)));
            CU(cudaMemcpy(dblob, blob.data(), S_max * sizeof(void*), cudaMemcpyHostToDevice));
            auto x = fvec((size_t) 3 * Cin, 1.5f), sg = fvec(S_max, 0.5f), su = fvec(S_max, 0.5f);
            float *dx = dev(x), *dgu = dev_n<float>((size_t) S_max * 2 * F), *dsg = dev(sg), *dsu = dev(su),
                  *dy = dev_n<float>((size_t) S_max * C);
            int* dtok = dev(std::vector<int>(tok, tok + S_max));
            std::vector<uint16_t> h((size_t) S_max * F);
            std::vector<float> hf(h.size());
            for (size_t i = 0; i < h.size(); ++i) {
                h[i] = (uint16_t) ((rng() & 0x3BFF) | ((rng() & 1) << 15));
                hf[i] = h2f_host(h[i]);
            }
            uint16_t *dh_in = dev(h), *dh_ref = dev_n<uint16_t>((size_t) S_max * F),
                     *dh_got = dev_n<uint16_t>((size_t) S_max * F);
            std::vector<double> want_y((size_t) S_max * C);
            std::vector<float> row(F);
            for (int i = 0; i < S_max; ++i) {
                const int e = pick[i];
                for (int r = 0; r < C; ++r) {
                    k::decode_host(td, d.data() + (size_t) e * eb2 + (size_t) r * (eb2 / C), F, row.data());
                    double a = 0;
                    for (int c = 0; c < F; ++c) a += (double) row[c] * hf[(size_t) i * F + c];
                    want_y[(size_t) i * C + r] = a;
                }
            }
            for (int S : {1, 3, 5, 8}) {
                k::experts_gate_up(dblob, dtok, S, tg, tu, eb0, dx, Cin, F, dgu, 0);
                k::swiglu_cap_f32(dgu, S, F, dsg, dsu, 20.0f, 20.0f, dh_ref, 0);
                k::experts_gate_up_swiglu(dblob, dtok, S, tg, tu, eb0, dx, Cin, F, dsg, dsu, 20.0f, 20.0f, dh_got, 0);
                const auto r16 = host(dh_ref, (size_t) S * F), g16 = host(dh_got, (size_t) S * F);
                std::vector<float> fg(g16.size());
                std::vector<double> wr(r16.size());
                for (size_t j = 0; j < g16.size(); ++j) fg[j] = h2f_host(g16[j]), wr[j] = h2f_host(r16[j]);
                char label[80];
                std::snprintf(label, sizeof label, "r6 experts_gu_swiglu S=%d %s", S, tnames[ti]);
                expect(label, fg, wr, 2e-3, 1e-3);

                k::experts_down(dblob, S, td, eb0 + eb1, dh_in, C, F, dy, 0);
                std::snprintf(label, sizeof label, "r6 experts_down C=513 S=%d %s", S, tnames[ti]);
                expect(label, host(dy, (size_t) S * C),
                       std::vector<double>(want_y.begin(), want_y.begin() + (size_t) S * C), 2e-4, 2e-3);
            }
            for (void* p : {(void*) dpool, (void*) dblob, (void*) dx, (void*) dgu, (void*) dsg, (void*) dsu,
                            (void*) dy, (void*) dtok, (void*) dh_in, (void*) dh_ref, (void*) dh_got})
                cudaFree(p);
        }
    }
}

}  // namespace

#ifdef MAYA_USE_SYCL
// Intel GPUs: the Q8_0 experts with the rows' sums in registers against the portable kernels over the same blocks -
// the same bits (h and y), for a sub-group of 1, 2 and 4 rows, aligned blobs and blobs 2 bytes off, the model's
// widths and small ones (F and C that are no whole number of rows; a down row of one block pair).
void test_xe_q8() {
    struct Shape {
        int C, F;
    };
    for (const Shape sh : {Shape{2304, 1152}, Shape{512, 96}, Shape{64, 64}, Shape{131, 192}}) {
        const int C = sh.C, F = sh.F, Cin = (C + 63) / 64 * 64, E = 3, S_max = 5;
        for (int off : {0, 2}) {
            auto g = rand_blocks(k::kQ8_0, (size_t) E * F * Cin), u = rand_blocks(k::kQ8_0, (size_t) E * F * Cin),
                 d = rand_blocks(k::kQ8_0, (size_t) E * C * F);
            const size_t eb0 = g.size() / E, eb1 = u.size() / E, eb2 = d.size() / E;
            const size_t slot = (eb0 + eb1 + eb2 + 255) / 256 * 256;
            std::vector<uint8_t> pool(slot * E + off);
            for (int e = 0; e < E; ++e) {
                std::memcpy(pool.data() + off + e * slot, g.data() + e * eb0, eb0);
                std::memcpy(pool.data() + off + e * slot + eb0, u.data() + e * eb1, eb1);
                std::memcpy(pool.data() + off + e * slot + eb0 + eb1, d.data() + e * eb2, eb2);
            }
            uint8_t* dpool = dev(pool);
            const int pick[S_max] = {2, 0, 2, 1, 0}, tok[S_max] = {0, 1, 1, 2, 0};
            std::vector<const uint8_t*> blob(S_max);
            for (int i = 0; i < S_max; ++i) blob[i] = dpool + off + pick[i] * slot;
            const uint8_t** dblob = nullptr;
            CU(cudaMalloc(&dblob, S_max * sizeof(void*)));
            CU(cudaMemcpy(dblob, blob.data(), S_max * sizeof(void*), cudaMemcpyHostToDevice));
            auto x = fvec((size_t) 3 * Cin, 1.5f), sg = fvec(S_max, 0.5f), su = fvec(S_max, 0.5f);
            for (int i = 0; i < S_max; ++i) sg[i] = 0.7f + 0.1f * i, su[i] = 0.8f + 0.05f * i;
            std::vector<uint16_t> hin((size_t) S_max * F);
            for (auto& v : hin) v = (uint16_t) ((rng() & 0x3BFF) | ((rng() & 1) << 15));
            float *dx = dev(x), *dsg = dev(sg), *dsu = dev(su), *dy = dev_n<float>((size_t) S_max * C);
            int* dtok = dev(std::vector<int>(tok, tok + S_max));
            uint16_t *dh_in = dev(hin), *dh = dev_n<uint16_t>((size_t) S_max * F);
            const int before = k::xe_q8_rows_set(0);
            for (int S : {1, 5}) {
                std::vector<uint16_t> h_ref;
                std::vector<float> y_ref;
                for (int rows : {0, 1, 2, 4}) {
                    k::xe_q8_rows_set(rows);
                    CU(cudaMemset(dh, 0, (size_t) S_max * F * sizeof(uint16_t)));
                    CU(cudaMemset(dy, 0, (size_t) S_max * C * sizeof(float)));
                    k::experts_gate_up_swiglu(dblob, dtok, S, k::kQ8_0, k::kQ8_0, eb0, dx, Cin, F, dsg, dsu, 20.0f,
                                              20.0f, dh, 0);
                    k::experts_down(dblob, S, k::kQ8_0, eb0 + eb1, dh_in, C, F, dy, 0);
                    const auto hg = host(dh, (size_t) S_max * F);
                    const auto yg = host(dy, (size_t) S_max * C);
                    if (rows == 0) {
                        h_ref = hg, y_ref = yg;
                        continue;
                    }
                    char label[96];
                    std::snprintf(label, sizeof label, "xe Q8_0 C=%d F=%d off=%d S=%d R=%d: h's bits", C, F, off, S,
                                  rows);
                    expect_true(label, std::memcmp(hg.data(), h_ref.data(), hg.size() * sizeof(uint16_t)) == 0);
                    std::snprintf(label, sizeof label, "xe Q8_0 C=%d F=%d off=%d S=%d R=%d: y's bits", C, F, off, S,
                                  rows);
                    expect_true(label, std::memcmp(yg.data(), y_ref.data(), yg.size() * sizeof(float)) == 0);
                }
            }
            k::xe_q8_rows_set(before);
            for (void* p : {(void*) dpool, (void*) dblob, (void*) dx, (void*) dsg, (void*) dsu, (void*) dy,
                            (void*) dtok, (void*) dh_in, (void*) dh})
                cudaFree(p);
        }
    }
}

// Intel GPUs: a decoded token's attention with a key read once for the heads of its K / V group, against the portable
// kernel over the same cache - the same bits of the output for 1 to 4 heads a thread, FP8 and FP16 caches, short
// and long positions, a ring cache, a window, few and many chunks, groups of 4, 2, 3 and 1 heads; and the tiled
// kernel (the default: 16 keys a sub-group step, its sums in another order) within float rounding of it.
void test_xe_attn() {
    struct Heads {
        int H, Hkv;
    };
    for (const Heads hd : {Heads{16, 4}, Heads{12, 6}, Heads{24, 8}, Heads{8, 8}}) {
        const int H = hd.H, Hkv = hd.Hkv, d_rel = 24, extent = 96, cap = 4096, KD = Hkv * 128;
        auto q = fvec((size_t) H * 128, 1.0f), r = fvec((size_t) H * d_rel, 1.0f), sink = fvec(H, 1.0f),
             proj = fvec((size_t) extent * d_rel, 0.5f);
        std::vector<uint8_t> k8((size_t) cap * KD), v8(k8.size());
        std::vector<uint16_t> k16(k8.size()), v16(k8.size());
        for (size_t i = 0; i < k8.size(); ++i) {
            k8[i] = (uint8_t) (rng() % 0x7F) | (uint8_t) ((rng() & 1) << 7);
            v8[i] = (uint8_t) (rng() % 0x7F) | (uint8_t) ((rng() & 1) << 7);
            k16[i] = (uint16_t) ((rng() & 0x3BFF) | ((rng() & 1) << 15));
            v16[i] = (uint16_t) ((rng() & 0x3BFF) | ((rng() & 1) << 15));
        }
        float *dq = dev(q), *dr = dev(r), *dsink = dev(sink), *dproj = dev(proj);
        uint8_t *dk8 = dev(k8), *dv8 = dev(v8);
        uint16_t *dk16 = dev(k16), *dv16 = dev(v16);
        float *scratch = dev_n<float>((size_t) H * 128 * 130), *dout = dev_n<float>((size_t) H * 128);
        struct Case {
            int pos, P, ring, window;
        };
        const int before = k::xe_attn_set(0);
        for (const Case c : {Case{0, 1, 0, 1 << 30}, Case{2, 128, 0, 1 << 30}, Case{285, 128, 0, 1 << 30},
                             Case{4000, 128, 0, 1 << 30}, Case{4095, 37, 0, 1 << 30}, Case{9000, 128, cap, 1 << 30},
                             Case{3000, 128, 0, 1024}, Case{7000, 16, cap, 2048}}) {
            int* dpos = dev(std::vector<int>(1, c.pos));
            for (int fp8 = 0; fp8 < 2; ++fp8) {
                std::vector<float> ref;
                for (int heads : {0, 1, 2, 3, 4, -1}) {
                    k::xe_attn_set(heads);
                    CU(cudaMemset(dout, 0, (size_t) H * 128 * sizeof(float)));
                    if (fp8)
                        k::attn_decode_fp8_at(dq, dr, dsink, dk8, dv8, c.ring, H, Hkv, dpos, c.P, 0.03f, 0.5f, dproj,
                                              d_rel, extent, c.window, scratch, dout, 0);
                    else
                        k::attn_decode_f16_at(dq, dr, dsink, dk16, dv16, c.ring, H, Hkv, dpos, c.P, 0.03f, dproj,
                                              d_rel, extent, c.window, scratch, dout, 0);
                    const auto got = host(dout, (size_t) H * 128);
                    if (!heads) {
                        ref = got;
                        continue;
                    }
                    bool finite = true;
                    for (float v : got) finite &= std::isfinite(v);
                    char label[160];
                    if (heads < 0) {   // (the tiled kernel: max |difference| within 1e-5 of max |value|)
                        double diff = 0.0, mag = 0.0;
                        for (size_t i = 0; i < got.size(); ++i)
                            diff = std::max(diff, (double) std::fabs(got[i] - ref[i])),
                            mag = std::max(mag, (double) std::fabs(ref[i]));
                        std::snprintf(label, sizeof label,
                                      "xe attention %s H=%d/%d pos=%d P=%d ring=%d window=%d tiled: %.1e of max%s",
                                      fp8 ? "FP8" : "F16", H, Hkv, c.pos, c.P, c.ring, c.window,
                                      mag > 0 ? diff / mag : diff, finite ? "" : " (not finite)");
                        expect_true(label, finite && diff <= 1e-5 * mag);
                        continue;
                    }
                    std::snprintf(label, sizeof label,
                                  "xe attention %s H=%d/%d pos=%d P=%d ring=%d window=%d heads=%d%s",
                                  fp8 ? "FP8" : "F16", H, Hkv, c.pos, c.P, c.ring, c.window, heads,
                                  finite ? "" : " (not finite)");
                    expect_true(label, std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
                }
            }
            cudaFree(dpos);
        }
        k::xe_attn_set(before);
        for (void* p : {(void*) dq, (void*) dr, (void*) dsink, (void*) dproj, (void*) dk8, (void*) dv8, (void*) dk16,
                        (void*) dv16, (void*) scratch, (void*) dout})
            cudaFree(p);
    }
}
#endif

// One token's NVFP4 experts through the tensor cores against the scalar kernels over the same blocks (every scale
// byte, the subnormal ones and 0x7F with them): gate | up with the input as two FP16 limbs, down over the FP16 h.
#ifdef MAYA_USE_HIP
// AMD: the grouped prompt experts on the matrix cores (ik2_rdna.inc) against double references - rows grouped by
// expert (37 = a tile of 32 and one of 5, 1, 6), gate / up + SwiGLU (FP16 out), down, each token's picks summed
void test_experts_rdna() {
    const int E = 3, cnt[E] = {37, 1, 6};
    const float gcap = 4.0f, ucap = 25.0f;
    // (gate / up type, down type; the IQ types' 256-value blocks want widths of 256s)
    struct Case {
        int tg, td, C, F;
        const char* nm;
    };
    const Case cases[] = {
        {k::kNVFP4, k::kNVFP4, 256, 128, "NVFP4"},
        {k::kQ8_0, k::kQ8_0, 256, 128, "Q8_0"},
        {k::kIQ2_XXS, k::kIQ1_S, 512, 256, "IQ2_XXS / IQ1_S"},
        {k::kIQ2_XXS, k::kIQ2_XXS, 512, 256, "IQ2_XXS"},
        {k::kIQ2_XXS, k::kIQ2_XS, 768, 256, "IQ2_XXS / IQ2_XS"},
        {k::kIQ2_XXS, k::kIQ1_M, 512, 512, "IQ2_XXS / IQ1_M"},
        {k::kIQ2_XS, k::kIQ1_S, 512, 256, "IQ2_XS / IQ1_S"},
        {k::kIQ1_S, k::kQ8_0, 512, 256, "IQ1_S / Q8_0"},
        {k::kIQ1_M, k::kNVFP4, 512, 256, "IQ1_M / NVFP4"},
    };
    for (const Case& cs : cases) {
        const int C = cs.C, F = cs.F, tg = cs.tg, td = cs.td;
        if (!k::experts_rdna_available(tg, tg, td, C, F)) {
            std::printf("skip experts_rdna %s: not this GPU\n", cs.nm);
            continue;
        }
        auto g = rand_blocks(tg, (size_t) E * F * C), u = rand_blocks(tg, (size_t) E * F * C),
             d = rand_blocks(td, (size_t) E * C * F);
        const size_t eb0 = g.size() / E, eb1 = u.size() / E, eb2 = d.size() / E;
        const size_t slot = (eb0 + eb1 + eb2 + 255) / 256 * 256;
        std::vector<uint8_t> pool(slot * E);
        for (int e = 0; e < E; ++e) {
            std::memcpy(pool.data() + e * slot, g.data() + e * eb0, eb0);
            std::memcpy(pool.data() + e * slot + eb0, u.data() + e * eb1, eb1);
            std::memcpy(pool.data() + e * slot + eb0 + eb1, d.data() + e * eb2, eb2);
        }
        uint8_t* dpool = dev(pool);
        std::vector<const uint8_t*> eptr(E);
        std::vector<int> tiles, row_e;
        int rows = 0;
        for (int e = 0; e < E; ++e) {
            eptr[e] = dpool + e * slot;
            for (int m0 = 0; m0 < cnt[e]; m0 += 32) tiles.insert(tiles.end(), {e, rows + m0, std::min(32, cnt[e] - m0), 0});
            for (int i = 0; i < cnt[e]; ++i) row_e.push_back(e);
            rows += cnt[e];
        }
        const uint8_t** deptr = nullptr;
        CU(cudaMalloc(&deptr, E * sizeof(void*)));
        CU(cudaMemcpy(deptr, eptr.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        int* dtiles = dev(tiles);
        std::vector<uint16_t> x16((size_t) rows * C);
        std::vector<float> xf(x16.size());
        for (size_t i = 0; i < x16.size(); ++i) x16[i] = f2h_host(frand(2.0f)), xf[i] = h2f_host(x16[i]);
        auto sg = fvec(rows, 1.5f), su = fvec(rows, 1.5f);
        uint16_t *dx = dev(x16), *dh = dev_n<uint16_t>((size_t) rows * F);
        float *dsg = dev(sg), *dsu = dev(su), *dy = dev_n<float>((size_t) rows * C);
        const int nt = (int) tiles.size() / 4;
        k::experts_rdna_gu(deptr, dtiles, nt, tg, eb0, dx, C, F, dsg, dsu, gcap, ucap, dh, 0);
        k::experts_rdna_down(deptr, dtiles, nt, td, eb0 + eb1, dh, C, F, dy, 0);
        const auto h16 = host(dh, (size_t) rows * F);
        std::vector<float> hgot(h16.size());
        for (size_t i = 0; i < h16.size(); ++i) hgot[i] = h2f_host(h16[i]);
        std::vector<double> want_h((size_t) rows * F), want_y((size_t) rows * C);
        // (the weights as the kernel holds them: FP16 - NVFP4's exact, Q8_0's d q rounded, as decode_f16's are)
        std::vector<float> row(std::max(C, F));
        auto dec = [&](int ty, const uint8_t* w, int n) {
            k::decode_host(ty, w, n, row.data());
            for (int i = 0; i < n; ++i) row[i] = h2f_host(f2h_host(row[i]));
        };
        double worst_mag = 0;   // (down's largest sum of |products|: the F32 sums' error bound scales with it)
        auto act = [&](double gg, double uu) {
            return gcap * std::tanh(gg / gcap) / (1.0 + std::exp(-gg)) * ucap * std::tanh(uu / ucap);
        };
        int gu_bad = 0, gu_at = -1;   // (h within the activation's range over gate / up +- their F32 sums' bound)
        for (int r = 0; r < rows; ++r) {
            const int e = row_e[r];
            for (int j = 0; j < F; ++j) {
                double gg = 0, uu = 0, mg = 0, mu = 0;
                dec(tg, g.data() + e * eb0 + (size_t) j * (eb0 / F), C);
                for (int c = 0; c < C; ++c) gg += (double) row[c] * xf[(size_t) r * C + c];
                for (int c = 0; c < C; ++c) mg += std::fabs((double) row[c] * xf[(size_t) r * C + c]);
                dec(tg, u.data() + e * eb1 + (size_t) j * (eb1 / F), C);
                for (int c = 0; c < C; ++c) uu += (double) row[c] * xf[(size_t) r * C + c];
                for (int c = 0; c < C; ++c) mu += std::fabs((double) row[c] * xf[(size_t) r * C + c]);
                gg *= sg[r], uu *= su[r], mg *= std::fabs(sg[r]) * 1e-6, mu *= std::fabs(su[r]) * 1e-6;
                const double w = act(gg, uu), got = hgot[(size_t) r * F + j];
                double lo = w, hi = w;
                for (double a : {gg - mg, gg + mg})
                    for (double b : {uu - mu, uu + mu}) lo = std::min(lo, act(a, b)), hi = std::max(hi, act(a, b));
                const double slack = 2e-3 + 2e-3 * std::fabs(w);   // (the FP16 output)
                if (!(got >= lo - slack && got <= hi + slack) && !gu_bad++) gu_at = r * F + j;
                want_h[(size_t) r * F + j] = w;
            }
            for (int c = 0; c < C; ++c) {   // (down over the hidden the kernel wrote: its FP16 rounding not counted)
                dec(td, d.data() + e * eb2 + (size_t) c * (eb2 / C), F);
                double a = 0, mag = 0;
                for (int j = 0; j < F; ++j) a += (double) row[j] * hgot[(size_t) r * F + j];
                for (int j = 0; j < F; ++j) mag += std::fabs((double) row[j] * hgot[(size_t) r * F + j]);
                want_y[(size_t) r * C + c] = a;
                worst_mag = std::max(worst_mag, mag);
            }
        }
        const char* nm = cs.nm;
        char name[96];
        {   // the IQ types: the same launches over the experts' FP16 rows as decode_f16 gives them - the same bits (the
            // kernel makes those FP16 values in shared memory and runs the same products in the same order).
            // (NVFP4 / Q8_0 are not held to this: their FP16 products are rounded once in FP16 there)
            auto iq = [](int t) {
                return t == k::kIQ2_XXS || t == k::kIQ2_XS || t == k::kIQ1_S || t == k::kIQ1_M;
            };
            const size_t n0 = (size_t) F * C, slot16 = 3 * n0 * 2;
            uint16_t* dp16 = dev_n<uint16_t>((size_t) E * 3 * n0);
            std::vector<const uint8_t*> eptr16(E);
            for (int e = 0; e < E; ++e) {
                eptr16[e] = (const uint8_t*) dp16 + e * slot16;
                k::decode_f16(tg, eptr[e], n0, dp16 + (size_t) e * 3 * n0, 0);
                k::decode_f16(tg, eptr[e] + eb0, n0, dp16 + (size_t) e * 3 * n0 + n0, 0);
                k::decode_f16(td, eptr[e] + eb0 + eb1, n0, dp16 + (size_t) e * 3 * n0 + 2 * n0, 0);
            }
            const uint8_t** deptr16 = nullptr;
            CU(cudaMalloc(&deptr16, E * sizeof(void*)));
            CU(cudaMemcpy(deptr16, eptr16.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
            uint16_t* dh2 = dev_n<uint16_t>((size_t) rows * F);
            float* dy2 = dev_n<float>((size_t) rows * C);
            k::experts_rdna_gu(deptr16, dtiles, nt, k::kRdnaF16Rows, n0 * 2, dx, C, F, dsg, dsu, gcap, ucap, dh2, 0);
            k::experts_rdna_down(deptr16, dtiles, nt, k::kRdnaF16Rows, n0 * 4, dh, C, F, dy2, 0);
            const auto h2 = host(dh2, (size_t) rows * F);
            const auto y1 = host(dy, (size_t) rows * C), y2 = host(dy2, (size_t) rows * C);
            std::snprintf(name, sizeof name, "experts_rdna_gu %s = over decode_f16's rows, bit for bit", nm);
            if (iq(tg)) expect_true(name, std::memcmp(h2.data(), h16.data(), h16.size() * 2) == 0);
            std::snprintf(name, sizeof name, "experts_rdna_down %s = over decode_f16's rows, bit for bit", nm);
            if (iq(td)) expect_true(name, std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0);
            for (void* p : {(void*) dp16, (void*) deptr16, (void*) dh2, (void*) dy2}) cudaFree(p);
        }
        std::snprintf(name, sizeof name, "experts_rdna_gu %s: %d of %zu off%s", nm, gu_bad, want_h.size(),
                      gu_bad ? " (first below)" : "");
        expect_true(name, gu_bad == 0);
        if (gu_bad) std::printf("     at %d: got %g want %g\n", gu_at, (double) hgot[gu_at], want_h[gu_at]);
        std::snprintf(name, sizeof name, "experts_rdna_down %s", nm);
        expect(name, host(dy, want_y.size()), want_y, 2e-4, 1e-6 * worst_mag);
        // each token's picks (K = 3, their rows in any order) summed with their weights
        const int T = 4, K = 3, inv[T * K] = {5, 0, 40, 37, 2, 43, 38, 39, 1, 10, 41, 42};
        auto wtr = fvec(rows, 1.0f);
        int* dinv = dev(std::vector<int>(inv, inv + T * K));
        float *dw = dev(wtr), *dout = dev_n<float>((size_t) T * C);
        k::moe_rows_combine(dy, dinv, dw, T, K, C, dout, 0);
        const auto yv = host(dy, (size_t) rows * C);
        std::vector<double> want_o((size_t) T * C, 0.0), mag_o((size_t) T * C, 0.0);
        for (int t = 0; t < T; ++t)
            for (int kk = 0; kk < K; ++kk)
                for (int c = 0; c < C; ++c) {
                    const double v = (double) wtr[inv[t * K + kk]] * yv[(size_t) inv[t * K + kk] * C + c];
                    want_o[(size_t) t * C + c] += v, mag_o[(size_t) t * C + c] += std::fabs(v);
                }
        // (the F32 sum's error bound scales with the largest sum of |terms|, as down's above: picks that cancel leave
        //  a small sum of large terms)
        std::snprintf(name, sizeof name, "moe_rows_combine %s", nm);
        expect(name, host(dout, want_o.size()), want_o, 1e-5,
               1e-5 + 1e-6 * *std::max_element(mag_o.begin(), mag_o.end()));
        for (void* p : {(void*) dpool, (void*) deptr, (void*) dtiles, (void*) dx, (void*) dh, (void*) dsg, (void*) dsu,
                        (void*) dy, (void*) dinv, (void*) dw, (void*) dout})
            cudaFree(p);
    }
}
#endif

void test_experts_mma() {
    constexpr int C = 256, F = 128, S = 5;
    const int ty = k::kNVFP4;
    const size_t matrix_bytes = (size_t) C * F / k::block_values(ty) * k::block_bytes(ty);
    auto pool = rand_blocks(ty, (size_t) S * 3 * C * F);
    for (size_t off = 0, i = 0; off < pool.size(); off += 36, ++i)   // a scale of each kind somewhere
        if (i % 7 == 0) pool[off + i % 4] = (uint8_t) (i % 13 == 0 ? 0x7F : i % 8);
    auto* device_pool = dev(pool);
    std::vector<const uint8_t*> ptrs;
    for (int j = 0; j < S; ++j) ptrs.push_back(device_pool + 3 * j * matrix_bytes);
    auto** blobs = dev(ptrs);
    auto* input = dev(fvec(C, 3.0f));
    auto* tokens = dev(std::vector<int>(S, 0));
    auto sgv = fvec(S), suv = fvec(S);
    auto *sg = dev(sgv), *su = dev(suv);
    auto* limbs = dev_n<uint16_t>(2 * C);
    auto *ref = dev_n<uint16_t>(S * F), *got = dev_n<uint16_t>(S * F);
    auto *y_ref = dev_n<float>(S * C), *y_got = dev_n<float>(S * C);
    k::experts_gate_up_swiglu(blobs, tokens, S, ty, ty, matrix_bytes, input, C, F, sg, su, 20, 20, ref, 0);
    k::to_f16_limbs(input, C, limbs, 0);
    k::experts_gate_up_swiglu_mma(blobs, S, matrix_bytes, limbs, C, F, sg, su, 20, 20, got, 0);
    const auto h_ref = host(ref, S * F), h_got = host(got, S * F);
    std::vector<double> expected(h_ref.size());
    std::vector<float> actual(h_ref.size());
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = h2f_host(h_ref[i]), actual[i] = h2f_host(h_got[i]);
    expect("experts_gate_up_swiglu_mma", actual, expected, 1e-3, 1e-3);
    k::experts_down(blobs, S, ty, 2 * matrix_bytes, ref, C, F, y_ref, 0);
    k::experts_down_mma(blobs, S, 2 * matrix_bytes, ref, C, F, y_got, 0);
    const auto want = host(y_ref, S * C);
    expect("experts_down_mma", host(y_got, S * C), std::vector<double>(want.begin(), want.end()), 2e-5, 0.25);   // (random scales reach 240: sums of terms of 1e4 and more that cancel)
    expect_true("experts_mma_fits", k::experts_mma_fits(ty, ty, ty, 2304, 1152) && !k::experts_mma_fits(ty, k::kQ8_0, ty, 2304, 1152));
}

// The exact verify window (drafting on = off): each of T tokens' values from the window's kernels the one-token
// path's to the bit - mv_q8p_cols vs mv_q8p, experts_*_mem vs experts_gate_up_swiglu / experts_down (NVFP4, Q8_0),
// experts_block_gu / _down vs experts_gate_up_swiglu_mma / experts_down_mma (each class's kernels: Ampere on, Turing,
// Volta's mma.m8n8k4) - Inkling-2-Mini's sizes.  And two GPUs: the groups the other GPU runs left alone on each, its
// rows taken (two_take_rows_g) - the one-GPU window to the bit.
void test_window_exact(bool mma) {
#ifdef MAYA_USE_HIP
    mma = false;   // (AMD: the token path's experts are the row dots - IK2_EXPERT_MMA's default 0 there)
#endif
    constexpr int C = 2304, F = 1280, K = 8, E = 24;   // (E 24: a window of 5 picks about 2.6x one token's experts; F
    // a multiple of 256: the IQ types' down rows whole blocks)
    {   // the dense products: rows of a planar Q8_0 matrix (N not a multiple of the rows a block)
        const int N = 1029;
        std::vector<int8_t> q((size_t) N * C);
        for (auto& v : q) v = (int8_t) (rng() & 0xFF);
        std::vector<uint16_t> d((size_t) N * (C / 32));
        for (auto& v : d) v = f2h_host(std::uniform_real_distribution<float>(0.001f, 0.02f)(rng));
        int8_t* dq = dev(q);
        float* dx = dev(fvec((size_t) 8 * C, 2.0f));
        uint16_t* dd = dev(d);
        auto *y1 = dev_n<float>((size_t) N), *yT = dev_n<float>((size_t) 8 * N);
        bool same = true;
        for (int T = 1; T <= 8; ++T) {
            k::mv_q8p_cols(dq, dd, N, C, dx, C, T, yT, N, 0);
            const auto got = host(yT, (size_t) T * N);
            for (int t = 0; t < T; ++t) {
                k::mv_q8p(dq, dd, N, C, dx + (size_t) t * C, y1, 0);
                same &= !std::memcmp(host(y1, N).data(), got.data() + (size_t) t * N, (size_t) N * 4);
            }
        }
        expect_true("mv_q8p_cols = mv_q8p for each token, to the bit (T 1 .. 8)", same);
        if (getenv("IK2_TEST_WINDOW_TIME")) {   // (the window's dense product against T one-token ones: a 2304 x 2304 matrix)
            const int NB = 2304 * 4;   // (4 such matrices' rows: about a visit's dense bytes)
            std::vector<int8_t> qb((size_t) NB * C, 3);
            std::vector<uint16_t> db((size_t) NB * (C / 32), f2h_host(0.01f));
            int8_t* dqb = dev(qb);
            uint16_t* ddb = dev(db);
            float* yb = dev_n<float>((size_t) 8 * NB);
            cudaEvent_t e0, e1;
            CU(cudaEventCreate(&e0));
            CU(cudaEventCreate(&e1));
            auto timed = [&](auto&& f) {
                CU(cudaEventRecord(e0));
                for (int i = 0; i < 20; ++i) f();
                CU(cudaEventRecord(e1));
                CU(cudaEventSynchronize(e1));
                float ms = 0;
                CU(cudaEventElapsedTime(&ms, e0, e1));
                return ms;
            };
            for (int T : {1, 2, 3, 4, 5, 6, 8}) {
                float ms_tok = 0, ms_win = 0;
                for (int rep = 0; rep < 2; ++rep) {
                    ms_tok = timed([&] {
                        for (int t = 0; t < T; ++t) k::mv_q8p(dqb, ddb, NB, C, dx + (size_t) t * C, yb + (size_t) t * NB, 0);
                    });
                    ms_win = timed([&] { k::mv_q8p_cols(dqb, ddb, NB, C, dx, C, T, yb, NB, 0); });
                }
                std::printf("  time: dense %d x %d, %d tokens: one-token %.3f ms, window %.3f ms (%.2fx one token's)\n",
                            NB, C, T, ms_tok / 20, ms_win / 20, ms_win / (ms_tok / T));
            }
            for (void* p : {(void*) dqb, (void*) ddb, (void*) yb}) CU(cudaFree(p));
        }
    }
    // the experts: a window of T tokens' picks grouped by expert (the IQ types: on NVIDIA the one-token path's own
    // kernels, experts_iq_gu_kernel / experts_iq_down_kernel, against the window's row dots)
    for (const int ty : {k::kNVFP4, k::kQ8_0, k::kIQ4_NL, k::kIQ2_XXS, k::kIQ2_XS, k::kIQ1_S, k::kIQ1_M}) {
        const char* tyn = ty == k::kNVFP4 ? "NVFP4" : ty == k::kQ8_0 ? "Q8_0" : ty == k::kIQ4_NL ? "IQ4_NL"
                        : ty == k::kIQ2_XXS ? "IQ2_XXS" : ty == k::kIQ2_XS ? "IQ2_XS" : ty == k::kIQ1_S ? "IQ1_S" : "IQ1_M";
        const size_t mb = (size_t) C * F / k::block_values(ty) * k::block_bytes(ty);
        auto pool = rand_blocks(ty, (size_t) E * 3 * C * F);
        auto* dpool = dev(pool);
        std::vector<const uint8_t*> tab;
        for (int e = 0; e < E; ++e) tab.push_back(dpool + 3 * e * mb);
        auto** dtab = dev(tab);
        auto sgt = fvec(E), sut = fvec(E);
        for (auto& v : sgt) v = 0.5f + std::fabs(v);
        for (auto& v : sut) v = 0.5f + std::fabs(v);
        auto *dsg_t = dev(sgt), *dsu_t = dev(sut);
        for (int T : {2, 5, 8}) {
            const int S = T * K;
            std::vector<int> top(S);
            std::vector<float> w(S, 0.125f);
            for (int t = 0; t < T; ++t) {   // (K distinct experts a token, out of E: groups of 1 .. T members)
                std::vector<int> e(E);
                for (int i = 0; i < E; ++i) e[i] = i;
                std::shuffle(e.begin(), e.end(), rng);
                std::sort(e.begin(), e.begin() + K);
                for (int j = 0; j < K; ++j) top[t * K + j] = e[j];
            }
            const auto xv = fvec((size_t) T * C, 2.0f);
            int* dtop = dev(top);
            float* dx = dev(xv);
            float* dw = dev(w);
            const uint8_t** gblob = dev_n<const uint8_t*>(S);
            int *gn = dev_n<int>(S), *gtok = dev_n<int>((size_t) S * k::kGroupMax), *grow = dev_n<int>((size_t) S * k::kGroupMax);
            int* ginv = dev_n<int>(S);
            float *gsg = dev_n<float>(S), *gsu = dev_n<float>(S), *gwt = dev_n<float>(S);
            k::group_route(dtop, dw, S, K, dtab, dsg_t, dsu_t, nullptr, gblob, gn, gtok, grow, gsg, gsu, gwt, ginv, 0);
            auto* h_win = dev_n<uint16_t>((size_t) S * F);
            auto* y_win = dev_n<float>((size_t) S * C);
            auto* limbs = dev_n<uint16_t>((size_t) T * 2 * C);
            const bool tc = mma && ty == k::kNVFP4;
            if (tc) {
                k::f16_limbs_rows(dx, T, C, limbs, 0);
                k::experts_block_gu(gblob, gn, gtok, grow, S, T, mb, C, F, limbs, gsg, gsu, 20, 20, h_win, 0);
                k::experts_block_down(gblob, gn, grow, S, 2 * mb, C, F, h_win, y_win, 0);
            } else {
                k::experts_gate_up_swiglu_mem(gblob, gn, gtok, grow, S, ty, ty, mb, dx, C, F, gsg, gsu, 20, 20, h_win, 0);
                k::experts_down_mem(gblob, gn, grow, S, ty, 2 * mb, h_win, C, F, y_win, 0);
            }
            const auto hw = host(h_win, (size_t) S * F);
            const auto yw = host(y_win, (size_t) S * C);
            bool h_same = true, y_same = true;
            auto* h1 = dev_n<uint16_t>((size_t) K * F);
            auto* y1 = dev_n<float>((size_t) K * C);
            auto* tok0 = dev(std::vector<int>(K, 0));
            std::vector<const uint8_t**> dbls(T);
            std::vector<float*> dsgs(T), dsus(T);
            for (int t = 0; t < T; ++t) {   // (each token as the one-token path runs it: its K slots in pick order)
                std::vector<const uint8_t*> bl(K);
                std::vector<float> sg(K), su(K);
                for (int j = 0; j < K; ++j) bl[j] = tab[top[t * K + j]], sg[j] = sgt[top[t * K + j]], su[j] = sut[top[t * K + j]];
                dbls[t] = dev(bl), dsgs[t] = dev(sg), dsus[t] = dev(su);
            }
            auto one_token = [&](int t) {
                if (tc) {
                    k::to_f16_limbs(dx + (size_t) t * C, C, limbs, 0);
                    k::experts_gate_up_swiglu_mma(dbls[t], K, mb, limbs, C, F, dsgs[t], dsus[t], 20, 20, h1, 0);
                    k::experts_down_mma(dbls[t], K, 2 * mb, h1, C, F, y1, 0);
                } else {
                    k::experts_gate_up_swiglu(dbls[t], tok0, K, ty, ty, mb, dx + (size_t) t * C, C, F, dsgs[t], dsus[t],
                                              20, 20, h1, 0);
                    k::experts_down(dbls[t], K, ty, 2 * mb, h1, C, F, y1, 0);
                }
            };
            for (int t = 0; t < T; ++t) {
                one_token(t);
                h_same &= !std::memcmp(host(h1, (size_t) K * F).data(), hw.data() + (size_t) t * K * F, (size_t) K * F * 2);
                y_same &= !std::memcmp(host(y1, (size_t) K * C).data(), yw.data() + (size_t) t * K * C, (size_t) K * C * 4);
            }
            {   // two GPUs: GPU 0's table marks the even experts kHeldElsewhere, GPU 1's holds only those
                std::vector<const uint8_t*> t0(tab), t1(tab);
                for (int e = 0; e < E; ++e) (e % 2 ? t1[e] : t0[e]) = e % 2 ? nullptr : (const uint8_t*) k::kHeldElsewhere;
                auto **dt0 = dev(t0), **dt1 = dev(t1);
                const uint8_t** gb1 = dev_n<const uint8_t*>(S);
                auto *h0 = dev_n<uint16_t>((size_t) S * F), *h1g = dev_n<uint16_t>((size_t) S * F);
                auto *y0 = dev_n<float>((size_t) S * C), *y1g = dev_n<float>((size_t) S * C);
                CU(cudaMemset(y0, 0xA5, (size_t) S * C * 4));
                CU(cudaMemset(y1g, 0x5A, (size_t) S * C * 4));
                auto run = [&](const uint8_t** tb, const uint8_t** gb, uint16_t* hh, float* yy) {
                    k::group_route(dtop, dw, S, K, tb, dsg_t, dsu_t, nullptr, gb, gn, gtok, grow, gsg, gsu, gwt, ginv, 0);
                    if (tc) {
                        k::experts_block_gu(gb, gn, gtok, grow, S, T, mb, C, F, limbs, gsg, gsu, 20, 20, hh, 0);
                        k::experts_block_down(gb, gn, grow, S, 2 * mb, C, F, hh, yy, 0);
                    } else {
                        k::experts_gate_up_swiglu_mem(gb, gn, gtok, grow, S, ty, ty, mb, dx, C, F, gsg, gsu, 20, 20, hh, 0);
                        k::experts_down_mem(gb, gn, grow, S, ty, 2 * mb, hh, C, F, yy, 0);
                    }
                };
                if (tc) k::f16_limbs_rows(dx, T, C, limbs, 0);
                run(dt1, gb1, h1g, y1g);   // (GPU 1's share)
                run(dt0, gblob, h0, y0);   // (GPU 0's, then GPU 1's rows taken)
                k::two_take_rows_g(gblob, gn, grow, y1g, S, C, y0, 0);
                const bool two_same = !std::memcmp(host(y0, (size_t) S * C).data(), yw.data(), (size_t) S * C * 4);
                char nm[160];
                std::snprintf(nm, sizeof nm, "window experts %s (%s), %d tokens, split over two GPUs: y the one-GPU "
                              "window's to the bit", tyn, tc ? "tensor cores" : "row dots", T);
                expect_true(nm, two_same);
                {   // three GPUs: GPU 0 runs the experts e % 3 == 0, GPU 1 (mark 1) e % 3 == 1, GPU 2 (mark 2) the rest;
                    // GPU 0's table marks both shares kHeldElsewhere and each take fills only its own GPU's rows
                    std::vector<const uint8_t*> u0(tab), u1(tab), u2(tab);
                    std::vector<uint8_t> hold(E);
                    for (int e = 0; e < E; ++e) {
                        hold[e] = (uint8_t) (e % 3);
                        if (e % 3) u0[e] = (const uint8_t*) k::kHeldElsewhere;
                        if (e % 3 != 1) u1[e] = nullptr;
                        if (e % 3 != 2) u2[e] = nullptr;
                    }
                    auto **du0 = dev(u0), **du1 = dev(u1), **du2 = dev(u2);
                    uint8_t* dhold = dev_n<uint8_t>(E);
                    CU(cudaMemcpy(dhold, hold.data(), E, cudaMemcpyHostToDevice));
                    auto* y2g = dev_n<float>((size_t) S * C);
                    CU(cudaMemset(y0, 0xA5, (size_t) S * C * 4));
                    CU(cudaMemset(y1g, 0x5A, (size_t) S * C * 4));
                    CU(cudaMemset(y2g, 0x3C, (size_t) S * C * 4));
                    run(du1, gb1, h1g, y1g);   // (GPU 1's share)
                    run(du2, gb1, h1g, y2g);   // (GPU 2's)
                    run(du0, gblob, h0, y0);   // (GPU 0's, then each one's rows taken by its mark)
                    k::two_take_rows_g(gblob, gn, grow, y2g, S, C, y0, 0, k::HeldBy{dtop, dhold, 2});
                    k::two_take_rows_g(gblob, gn, grow, y1g, S, C, y0, 0, k::HeldBy{dtop, dhold, 1});
                    const bool three_same = !std::memcmp(host(y0, (size_t) S * C).data(), yw.data(), (size_t) S * C * 4);
                    std::snprintf(nm, sizeof nm, "window experts %s (%s), %d tokens, split over three GPUs: y the one-GPU "
                                  "window's to the bit", tyn, tc ? "tensor cores" : "row dots", T);
                    expect_true(nm, three_same);
                    if (ty == k::kQ8_0 && T == 2) {   // (a token's take, two_take_rows: once is enough)
                        // slots s: GPU 0's own (s % 3 == 0, a block), else held elsewhere; pick s's expert s, hold
                        // s % 3: each take copies its own GPU's rows and leaves the rest as they were
                        std::vector<const uint8_t*> bt(S);
                        std::vector<int> topt(S);
                        std::vector<uint8_t> ht(S);
                        for (int s = 0; s < S; ++s)
                            bt[s] = s % 3 ? (const uint8_t*) k::kHeldElsewhere : (const uint8_t*) (uintptr_t) (0x2000 + s),
                            topt[s] = s, ht[s] = (uint8_t) (s % 3);
                        auto** dbt = dev(bt);
                        int* dtt = dev_n<int>(S);
                        uint8_t* dht = dev_n<uint8_t>(S);
                        CU(cudaMemcpy(dtt, topt.data(), (size_t) S * 4, cudaMemcpyHostToDevice));
                        CU(cudaMemcpy(dht, ht.data(), S, cudaMemcpyHostToDevice));
                        CU(cudaMemset(y0, 0, (size_t) S * C * 4));
                        k::two_take_rows(dbt, y1g, S, C, y0, 0, k::HeldBy{dtt, dht, 1});
                        k::two_take_rows(dbt, y2g, S, C, y0, 0, k::HeldBy{dtt, dht, 2});
                        const auto got = host(y0, (size_t) S * C), r1 = host(y1g, (size_t) S * C), r2 = host(y2g, (size_t) S * C);
                        bool ok = true;
                        for (int s = 0; s < S; ++s)
                            for (int i = 0; i < C; ++i) {
                                const size_t j = (size_t) s * C + i;
                                const float want = s % 3 == 0 ? 0.0f : s % 3 == 1 ? r1[j] : r2[j];
                                ok &= !std::memcmp(&got[j], &want, 4);
                            }
                        expect_true("a token's take over three GPUs (two_take_rows, HeldBy): each GPU's rows, the others "
                                    "left alone", ok);
                        for (void* p : {(void*) dbt, (void*) dtt, (void*) dht}) CU(cudaFree(p));
                    }
                    for (void* p : {(void*) du0, (void*) du1, (void*) du2, (void*) dhold, (void*) y2g}) CU(cudaFree(p));
                }
                for (void* p : {(void*) dt0, (void*) dt1, (void*) gb1, (void*) h0, (void*) h1g, (void*) y0, (void*) y1g})
                    CU(cudaFree(p));
                k::group_route(dtop, dw, S, K, dtab, dsg_t, dsu_t, nullptr, gblob, gn, gtok, grow, gsg, gsu, gwt, ginv, 0);
            }
            if (getenv("IK2_TEST_WINDOW_TIME")) {   // (T tokens' experts one token at a time against the window's)
                cudaEvent_t e0, e1;
                CU(cudaEventCreate(&e0));
                CU(cudaEventCreate(&e1));
                float ms[2] = {0, 0};
                for (int rep = 0; rep < 2; ++rep)
                    for (int way = 0; way < 2; ++way) {
                        CU(cudaEventRecord(e0));
                        for (int i = 0; i < 10; ++i) {
                            if (way == 0) {
                                for (int t = 0; t < T; ++t) one_token(t);
                            } else if (tc) {
                                k::f16_limbs_rows(dx, T, C, limbs, 0);
                                k::experts_block_gu(gblob, gn, gtok, grow, S, T, mb, C, F, limbs, gsg, gsu, 20, 20, h_win, 0);
                                k::experts_block_down(gblob, gn, grow, S, 2 * mb, C, F, h_win, y_win, 0);
                            } else {
                                k::experts_gate_up_swiglu_mem(gblob, gn, gtok, grow, S, ty, ty, mb, dx, C, F, gsg, gsu, 20,
                                                              20, h_win, 0);
                                k::experts_down_mem(gblob, gn, grow, S, ty, 2 * mb, h_win, C, F, y_win, 0);
                            }
                        }
                        CU(cudaEventRecord(e1));
                        CU(cudaEventSynchronize(e1));
                        CU(cudaEventElapsedTime(&ms[way], e0, e1));
                    }
                int groups = 0;
                {
                    std::vector<int> u(top);
                    std::sort(u.begin(), u.end());
                    groups = (int) (std::unique(u.begin(), u.end()) - u.begin());
                }
                std::printf("  time: experts %s %s, %d tokens (%d experts of %d picks): one-token %.3f ms, window %.3f ms "
                            "(%.2fx one token's)\n", tyn, tc ? "tensor cores" : "row dots", T,
                            groups, S, ms[0] / 10, ms[1] / 10, ms[1] / (ms[0] / T));
            }
            for (int t = 0; t < T; ++t)
                for (void* p : {(void*) dbls[t], (void*) dsgs[t], (void*) dsus[t]}) CU(cudaFree(p));
            char name[160];
            std::snprintf(name, sizeof name, "window experts %s (%s), %d tokens: h and y the one-token path's to the bit",
                          tyn, tc ? "tensor cores" : "row dots", T);
            expect_true(name, h_same && y_same);
            for (void* p : {(void*) dtop, (void*) dx, (void*) dw, (void*) gblob, (void*) gn, (void*) gtok, (void*) grow,
                            (void*) ginv, (void*) gsg, (void*) gsu, (void*) gwt, (void*) h_win, (void*) y_win,
                            (void*) limbs, (void*) h1, (void*) y1, (void*) tok0})
                CU(cudaFree(p));
        }
        for (void* p : {(void*) dpool, (void*) dtab, (void*) dsg_t, (void*) dsu_t}) CU(cudaFree(p));
    }
}

// The exact window's shared launches and the drafter's kernels (PR: the window's products with loads ahead, its
// tokens' attention as one launch, the drafter as a recorded graph): each against the launches it replaces, to the
// bit - mv_q8p_cols with rows that have an input of their own and K of 24 steps, attn_decode_mma_toks against
// attn_decode_mma a token at a time, loop_gates' block a (rank, gate) against a block a (rank, gate, token),
// conv_block2 and rms_f16_jobs against their single launches, draft_attn_dyn against draft_attn - and the drafter's
// own: draft_attn_fp8 and q8_tile against double references, argmax_gemv_i8 (with a sampled draft's noise too)
// against the host's sums.
void test_window_launches() {
    const bool mma = k::arch_class() >= 75;   // (Turing on: its window runs Ampere's kernels on its mma16816)
    {   // mv_q8p_cols: rows with their own inputs (one launch) against the ranges a launch each; K 3072
        for (int K : {2304, 3072}) {
            const int N = 4112, T = 5;
            std::vector<int8_t> q((size_t) N * K);
            for (auto& v : q) v = (int8_t) (rng() & 0xFF);
            std::vector<uint16_t> d((size_t) N * (K / 32));
            for (auto& v : d) v = f2h_host(std::uniform_real_distribution<float>(0.001f, 0.02f)(rng));
            int8_t* dq = dev(q);
            uint16_t* dd = dev(d);
            float *x0 = dev(fvec((size_t) T * K, 2.0f)), *x1 = dev(fvec((size_t) T * K, 2.0f)),
                  *x2 = dev(fvec((size_t) T * K, 2.0f));
            auto *ya = dev_n<float>((size_t) T * N), *yb = dev_n<float>((size_t) T * N), *y1 = dev_n<float>((size_t) N);
            const k::MvAlt a0{x1, 1024, 2048}, a1{x2, 3072, 16};
            bool same = true;
            if (k::mv_q8p_cols_alts(K, T, a0, a1)) {
                k::mv_q8p_cols(dq, dd, N, K, x0, K, T, ya, N, 0, a0, a1);
                const auto got = host(ya, (size_t) T * N);
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < 4; ++r) {   // (the four ranges, each with its input, the one-token kernel)
                        const int r0 = r == 0 ? 0 : r == 1 ? 1024 : r == 2 ? 3072 : 3088;
                        const int n = r == 0 ? 1024 : r == 1 ? 2048 : r == 2 ? 16 : N - 3088;
                        const float* x = (r == 1 ? x1 : r == 2 ? x2 : x0) + (size_t) t * K;
                        k::mv_q8p(dq + (size_t) r0 * K, dd + (size_t) r0 * (K / 32), n, K, x, y1, 0);
                        same &= !std::memcmp(host(y1, n).data(), got.data() + (size_t) t * N + r0, (size_t) n * 4);
                    }
            }
            (void) yb;
            expect_true(K == 2304 ? "mv_q8p_cols, rows with an input of their own = mv_q8p, to the bit (K 2304)"
                                  : "mv_q8p_cols, rows with an input of their own = mv_q8p, to the bit (K 3072)", same);
            cudaFree(dq), cudaFree(dd);
            for (float* p : {x0, x1, x2, ya, yb, y1}) cudaFree(p);
        }
    }
    if (mma) {   // a window's tokens' attention as one launch against a token at a time
        // (without a sliding window the tokens share a key's rows - attn_decode_mma_win_kernel: windows that cross
        //  a multiple of 16 keys (a token ends a step before the others), 1 to 3 tiles of columns, a warp of several
        //  steps, a window whose tokens' warps differ (the tokens' own blocks), a first window)
        const int D = 128, d_rel = 16, H = 24, KV = 8, HD = H * D;
        struct Case {
            int qpos, window, extent, kv_cap, n_split, T;
        };
        for (int fp8 = 0; fp8 < 2; ++fp8)
            for (const Case& c : {Case{700, 1 << 30, 1024, 0, 5, 5}, Case{3000, 1024, 1024, 1056, 4, 5},
                                  Case{2, 1 << 30, 64, 0, 3, 5}, Case{0, 1 << 30, 64, 0, 3, 2}, Case{13, 1 << 30, 8, 0, 41, 8},
                                  Case{637, 1 << 30, 1024, 0, 5, 5}, Case{6000, 1 << 30, 1024, 0, 7, 3},
                                  Case{6010, 1 << 30, 300, 0, 41, 6}, Case{20470, 1 << 30, 1024, 0, 41, 8},
                                  Case{1023, 1 << 30, 1024, 0, 16, 4}, Case{318, 1 << 30, 64, 0, 5, 2}}) {
                const int T = c.T;
                const int n_pos = c.qpos + T, rows = c.kv_cap > 0 ? c.kv_cap : n_pos;
                std::vector<uint16_t> k16, v16;
                std::vector<uint8_t> k8, v8;
                if (fp8) {
                    k8.resize((size_t) rows * KV * D), v8.resize(k8.size());
                    for (auto& b : k8) { b = (uint8_t) (rng() & 0xFFu); if ((b & 0x7F) >= 0x60) b &= 0xDFu; }
                    for (auto& b : v8) { b = (uint8_t) (rng() & 0xFFu); if ((b & 0x7F) >= 0x60) b &= 0xDFu; }
                } else {
                    k16.resize((size_t) rows * KV * D), v16.resize(k16.size());
                    for (auto& b : k16) b = f2h_host(frand(1.0f));
                    for (auto& b : v16) b = f2h_host(frand(1.0f));
                }
                const int r_ld = H * d_rel + 16, g_ld = HD + 32;   // (rows apart, as a fused matrix's output)
                auto qf = fvec((size_t) T * HD, 2.0f);
                std::vector<uint16_t> q16(qf.size());
                for (size_t i = 0; i < qf.size(); ++i) q16[i] = f2h_host(qf[i]);
                uint16_t *dqa = dev(q16), *dqb = dev(q16);   // (the outputs' FP16 copies go where the q were)
                float *dr = dev(fvec((size_t) T * r_ld, 2.0f)), *dp = dev(fvec((size_t) c.extent * d_rel)),
                      *ds = dev(fvec((size_t) T * H, 3.0f)), *dg = dev(fvec((size_t) T * g_ld, 3.0f));
                float *oa = dev_n<float>((size_t) T * HD), *ob = dev_n<float>((size_t) T * HD);
                float* scr = dev_n<float>((size_t) T * k::attn_decode_mma_scratch(H, c.n_split));
                std::vector<int> ph(T);
                for (int t = 0; t < T; ++t) ph[t] = c.qpos + t;
                int* dpos = dev(ph);
                const float scale = 1.0f / std::sqrt((float) D);
                bool ok = true;
                if (fp8) {
                    uint8_t *dk = dev(k8), *dv = dev(v8);
                    ok = k::attn_decode_mma_toks_fp8(dqa, HD, dr, r_ld, ds, dk, dv, c.kv_cap, H, KV, dpos, T, c.n_split,
                                                     scale / 16.0f, 1.0f / 32.0f, dp, d_rel, c.extent, c.window, scr, oa,
                                                     dg, g_ld, dqa, 0);
                    for (int t = 0; t < T; ++t)
                        k::attn_decode_mma_fp8(dqb + (size_t) t * HD, dr + (size_t) t * r_ld, ds + (size_t) t * H, dk, dv,
                                               c.kv_cap, H, KV, dpos + t, -1, c.n_split, scale / 16.0f, 1.0f / 32.0f, dp,
                                               d_rel, c.extent, c.window, scr, ob + (size_t) t * HD,
                                               dg + (size_t) t * g_ld, dqb + (size_t) t * HD, 0);
                    CU(cudaDeviceSynchronize());
                    cudaFree(dk), cudaFree(dv);
                } else {
                    uint16_t *dk = dev(k16), *dv = dev(v16);
                    ok = k::attn_decode_mma_toks_f16(dqa, HD, dr, r_ld, ds, dk, dv, c.kv_cap, H, KV, dpos, T, c.n_split,
                                                     scale, dp, d_rel, c.extent, c.window, scr, oa, dg, g_ld, dqa, 0);
                    for (int t = 0; t < T; ++t)
                        k::attn_decode_mma_f16(dqb + (size_t) t * HD, dr + (size_t) t * r_ld, ds + (size_t) t * H, dk, dv,
                                               c.kv_cap, H, KV, dpos + t, -1, c.n_split, scale, dp, d_rel, c.extent,
                                               c.window, scr, ob + (size_t) t * HD, dg + (size_t) t * g_ld,
                                               dqb + (size_t) t * HD, 0);
                    CU(cudaDeviceSynchronize());
                    cudaFree(dk), cudaFree(dv);
                }
                const bool same = ok && !std::memcmp(host(oa, (size_t) T * HD).data(), host(ob, (size_t) T * HD).data(),
                                                     (size_t) T * HD * 4) &&
                                  !std::memcmp(host(dqa, (size_t) T * HD).data(), host(dqb, (size_t) T * HD).data(),
                                               (size_t) T * HD * 2);
                char label[112];
                std::snprintf(label, sizeof label, "attn_decode_mma_toks %s = a token at a time, to the bit (%d at %d, %s)",
                              fp8 ? "fp8" : "f16", T, c.qpos, c.kv_cap ? "a ring" : "linear");
                expect_true(label, same);
                cudaFree(dqa), cudaFree(dqb), cudaFree(dpos);
                for (float* p : {dr, dp, ds, dg, oa, ob, scr}) cudaFree(p);
            }
    }
    {   // loop_gates: a block a (rank, gate) for every token (T <= 8) against a block a (rank, gate, token) (T 9)
        const int C = 2304, R = 64, T9 = 9;
        const float eps = 1e-6f;
        float *x = dev(fvec((size_t) 3 * T9 * C, 2.0f)), *m = dev(fvec((size_t) 3 * T9 * C, 2.0f));
        float *Dm = dev(fvec((size_t) 3 * R * 2 * C, 0.05f)), *Fm = dev(fvec((size_t) 3 * R * C, 0.05f)),
              *Gm = dev(fvec((size_t) 3 * R * C, 0.05f));
        float *y8 = dev_n<float>((size_t) 3 * T9 * C), *y9 = dev_n<float>((size_t) 3 * T9 * C);
        float* sc = dev_n<float>((size_t) 3 * T9 * (2 * R + 2));
        bool same = true;
        for (int n : {1, 3}) {
            k::LoopGate g8[3], g9[3];
            for (int j = 0; j < 3; ++j) {
                g8[j] = {x + (size_t) j * T9 * C, m + (size_t) j * T9 * C, Dm + (size_t) j * R * 2 * C,
                         Fm + (size_t) j * R * C, Gm + (size_t) j * R * C, y8 + (size_t) j * T9 * C};
                g9[j] = g8[j];
                g9[j].y = y9 + (size_t) j * T9 * C;
            }
            for (int T : {1, 5, 8}) {
                k::loop_gates(g9, n, T9, C, R, eps, sc, 0);
                k::loop_gates(g8, n, T, C, R, eps, sc, 0);
                for (int j = 0; j < n; ++j)
                    same &= !std::memcmp(host(y8 + (size_t) j * T9 * C, (size_t) T * C).data(),
                                         host(y9 + (size_t) j * T9 * C, (size_t) T * C).data(), (size_t) T * C * 4);
            }
        }
        expect_true("loop_gates of 1 .. 8 tokens = the kernel of more, to the bit (1 and 3 gates)", same);
        for (float* p : {x, m, Dm, Fm, Gm, y8, y9, sc}) cudaFree(p);
    }
    {   // conv_block2 against two conv_block; rms_f16_jobs against three rms_f16
        const int C = 1024, T = 5, N = 4112, heads = 8, DL = heads * 4;
        bool same = true;
        for (int dyn = 0; dyn < 2; ++dyn) {
            const auto xh = fvec((size_t) T * N, 2.0f), hh = fvec((size_t) 2 * 3 * C), wh = fvec((size_t) 2 * C * 4),
                       dh = fvec((size_t) 2 * T * DL);
            float* xd = dev(xh);
            float *h1 = dev(hh), *h2 = dev(hh), *wd = dev(wh), *dd = dev(dh);
            float *ya = dev_n<float>((size_t) 2 * T * C), *yb = dev_n<float>((size_t) 2 * T * C);
            float *ro1 = dev_n<float>((size_t) 2 * 3 * C), *ro2 = dev_n<float>((size_t) 2 * 3 * C);
            float *rx1 = dev_n<float>((size_t) 2 * T * C), *rx2 = dev_n<float>((size_t) 2 * T * C);
            const float *da = dyn ? dd : nullptr, *db = dyn ? dd + (size_t) T * DL : nullptr;
            k::conv_block2(xd + 16, h1, wd, da, ya, ro1, rx1, xd + 16 + C, h1 + 3 * C, wd + (size_t) C * 4, db,
                           ya + (size_t) T * C, ro1 + 3 * C, rx1 + (size_t) T * C, N, DL, heads, T, C, C, 0);
            k::conv_block(xd + 16, N, h2, wd, da, DL, heads, T, C, nullptr, 0, yb, C, ro2, rx2, 0);
            k::conv_block(xd + 16 + C, N, h2 + 3 * C, wd + (size_t) C * 4, db, DL, heads, T, C, nullptr, 0,
                          yb + (size_t) T * C, C, ro2 + 3 * C, rx2 + (size_t) T * C, 0);
            auto eq = [&](const float* a, const float* b, size_t n) {
                return !std::memcmp(host(a, n).data(), host(b, n).data(), n * 4);
            };
            same &= eq(ya, yb, (size_t) 2 * T * C) && eq(h1, h2, (size_t) 6 * C) && eq(ro1, ro2, (size_t) 6 * C) &&
                    eq(rx1, rx2, (size_t) 2 * T * C);
            for (float* p : {xd, h1, h2, wd, dd, ya, yb, ro1, ro2, rx1, rx2}) cudaFree(p);
        }
        expect_true("conv_block2 = two conv_block, to the bit (with and without dynamic taps)", same);
        const int D = 2304;
        float *x3 = dev(fvec((size_t) 3 * T * D, 3.0f)), *w3 = dev(fvec((size_t) 3 * D, 1.5f));
        float *ja = dev_n<float>((size_t) 3 * T * D), *jb = dev_n<float>((size_t) 3 * T * D);
        uint16_t *ha = dev_n<uint16_t>((size_t) 3 * T * D), *hb = dev_n<uint16_t>((size_t) 3 * T * D);
        const float* xs[3] = {x3, x3 + (size_t) T * D, x3 + (size_t) 2 * T * D};
        const float* ws[3] = {w3, w3 + D, w3 + 2 * D};
        uint16_t* y16[3] = {ha, ha + (size_t) T * D, ha + (size_t) 2 * T * D};
        float* y32[3] = {ja, ja + (size_t) T * D, ja + (size_t) 2 * T * D};
        k::rms_f16_jobs(xs, ws, y16, y32, 3, T, D, 1e-6f, 0);
        for (int j = 0; j < 3; ++j)
            k::rms_f16(xs[j], ws[j], T, D, 1e-6f, hb + (size_t) j * T * D, jb + (size_t) j * T * D, 0);
        expect_true("rms_f16_jobs = three rms_f16, to the bit",
                    !std::memcmp(host(ja, (size_t) 3 * T * D).data(), host(jb, (size_t) 3 * T * D).data(),
                                 (size_t) 3 * T * D * 4) &&
                        !std::memcmp(host(ha, (size_t) 3 * T * D).data(), host(hb, (size_t) 3 * T * D).data(),
                                     (size_t) 3 * T * D * 2));
        for (float* p : {x3, w3, ja, jb}) cudaFree(p);
        cudaFree(ha), cudaFree(hb);
    }
    {   // the drafter's attention: an FP8 context against a double reference; its position on the device = given
        const int nq = 8, H = 24, KV = 8, KD = KV * 128;
        const float scale = 1.0f / std::sqrt(128.0f), ks = 16.0f, vs = 4.0f;
        for (const auto& c : {std::array<int, 3>{0, 37, 70000}, std::array<int, 3>{1234, 2257, 70000},
                              std::array<int, 3>{2500, 5499, 3000}, std::array<int, 3>{9000, 69000, 70000}}) {
            const int k_lo = c[0], k_hi = c[1], cap = c[2];
            std::vector<uint8_t> kc((size_t) cap * KD), vc((size_t) cap * KD);
            for (auto& b : kc) { b = (uint8_t) (rng() & 0xFFu); if ((b & 0x7F) >= 0x60) b &= 0xDFu; }
            for (auto& b : vc) { b = (uint8_t) (rng() & 0xFFu); if ((b & 0x7F) >= 0x60) b &= 0xDFu; }
            const auto q = fvec((size_t) nq * H * 128, 0.3f), kb = fvec((size_t) nq * KD), vb = fvec((size_t) nq * KD);
            float *dq = dev(q), *dkb = dev(kb), *dvb = dev(vb), *o1 = dev_n<float>(q.size()), *o2 = dev_n<float>(q.size());
            float* scr = dev_n<float>(k::draft_attn_scratch(H));
            uint8_t *dk = dev(kc), *dv = dev(vc);
            k::draft_attn_fp8(dq, dk, dv, k_lo, k_hi, dkb, dvb, nq, H, KV, scale, 1.0f / ks, 1.0f / vs, scr, o1, 0, cap);
            const auto got = host(o1, q.size());
            std::vector<int> par = {k_hi, 0};
            int* dpar = dev(par);
            k::draft_attn_dyn_fp8(dq, dk, dv, dpar, k_hi - k_lo, dkb, dvb, nq, H, KV, scale, 1.0f / ks, 1.0f / vs, scr, o2,
                                  0, cap);
            const bool dyn_same = !std::memcmp(got.data(), host(o2, q.size()).data(), q.size() * 4);
            std::vector<double> want(q.size());
            const int nc = k_hi - k_lo, nk = nc + nq;
            for (int qi = 0; qi < nq; ++qi)
                for (int h = 0; h < H; ++h) {
                    const int g = h / (H / KV);
                    std::vector<double> lg(nk);
                    double mx = -1e300;
                    for (int j = 0; j < nk; ++j) {
                        double a = 0;
                        for (int e = 0; e < 128; ++e) {
                            const double kv = j < nc ? e4m3fn_to_f32_host(kc[(size_t) ((k_lo + j) % cap) * KD + g * 128 + e]) / ks
                                                     : kb[(size_t) (j - nc) * KD + g * 128 + e];
                            a += (double) q[((size_t) qi * H + h) * 128 + e] * kv;
                        }
                        lg[j] = a * scale, mx = std::max(mx, lg[j]);
                    }
                    double den = 0;
                    for (auto& v : lg) den += (v = std::exp(v - mx));
                    for (int e = 0; e < 128; ++e) {
                        double acc = 0;
                        for (int j = 0; j < nk; ++j)
                            acc += lg[j] * (j < nc ? e4m3fn_to_f32_host(vc[(size_t) ((k_lo + j) % cap) * KD + g * 128 + e]) / vs
                                                   : vb[(size_t) (j - nc) * KD + g * 128 + e]);
                        want[((size_t) qi * H + h) * 128 + e] = acc / den;
                    }
                }
            char label[96];
            std::snprintf(label, sizeof label, "draft_attn_fp8, %d keys of a ring of %d", nc, cap);
            // (on the tensor cores q and the probabilities are FP16: 2^-11 of a term)
            if (k::draft_attn_mma()) expect(label, got, want, 1e-2, 2e-3);
            else expect(label, got, want, 1e-4, 1e-5);
            if (!dyn_same) expect_true("draft_attn_dyn_fp8 = draft_attn_fp8, to the bit", false);
            for (float* p : {dq, dkb, dvb, o1, o2, scr}) cudaFree(p);
            cudaFree(dk), cudaFree(dv), cudaFree(dpar);
        }
        expect_true("draft_attn_dyn_fp8 (the position on the device) = draft_attn_fp8", true);
    }
    // q8_tile against a double reference (a value times its scale rounded to FP16) - Volta's kernel too (mma.m8n8k4:
    // a Q8_0 drafter's matrices in their 8 bits there); a window's tokens = a launch a token, to the bit; 11 tokens
    // (a second tile of tokens), a row count that is not a tile's multiple
    for (int T : {5, 11}) {
        const int N = 1029, K = T == 5 ? 2304 : 4608;
        std::vector<int8_t> q((size_t) N * K);
        for (auto& v : q) v = (int8_t) (rng() & 0xFF);
        std::vector<uint16_t> d((size_t) N * (K / 32));
        for (auto& v : d) v = f2h_host(std::uniform_real_distribution<float>(0.001f, 0.02f)(rng));
        const auto xf = fvec((size_t) T * K, 2.0f);
        std::vector<uint16_t> x16(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) x16[i] = f2h_host(xf[i]);
        int8_t* dq = dev(q);
        uint16_t *dd = dev(d), *dx = dev(x16);
        float* y = dev_n<float>((size_t) T * N);
        k::q8_tile(dq, dd, N, K, dx, T, y, N, 0);
        std::vector<double> want((size_t) T * N);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < N; ++r) {
                double a = 0;
                for (int c = 0; c < K; ++c)
                    a += (double) h2f_host(f2h_host(h2f_host(d[(size_t) r * (K / 32) + c / 32]) * (float) q[(size_t) r * K + c])) *
                         h2f_host(x16[(size_t) t * K + c]);
                want[(size_t) t * N + r] = a;
            }
        const auto got = host(y, want.size());
        expect(T == 5 ? "q8_tile (5 tokens, 1029 rows)" : "q8_tile (11 tokens, 1029 rows, K 4608)", got, want, 2e-4, 2e-3);
        float* y1 = dev_n<float>((size_t) N);
        bool same = true;
        for (int t = 0; t < T; ++t) {
            k::q8_tile(dq, dd, N, K, dx + (size_t) t * K, 1, y1, N, 0);
            same &= !std::memcmp(host(y1, N).data(), got.data() + (size_t) t * N, (size_t) N * 4);
        }
        expect_true(T == 5 ? "q8_tile, a window's tokens = a token a launch, to the bit (5 tokens)"
                           : "q8_tile, a window's tokens = a token a launch, to the bit (11 tokens)", same);
        cudaFree(dq), cudaFree(dd), cudaFree(dx), cudaFree(y), cudaFree(y1);
    }
    {   // argmax_gemv_i8: the best token of base + bias + W . xs, and with a sampled draft's noise
        const int R = 256, ld = 4104, n = 4099;
        std::vector<int8_t> w((size_t) R * ld);
        for (auto& v : w) v = (int8_t) (rng() & 0xFF);
        const auto xs = fvec(R, 0.01f), base = fvec(ld, 8.0f);
        std::vector<uint16_t> bias(ld);
        for (auto& v : bias) v = f2h_host(frand(2.0f));
        int8_t* dw = dev(w);
        float *dxs = dev(xs), *dbase = dev(base);
        uint16_t* dbias = dev(bias);
        int* dout = dev_n<int>(1);
        const uint64_t salt = 0x1234567890abcdefull;
        const float inv_t = 1.25f, cap = 30.0f;
        std::vector<int> par = {100, 0, (int) (uint32_t) salt, (int) (uint32_t) (salt >> 32), 0, 0, 0, 0};
        std::memcpy(&par[4], &inv_t, 4);
        int* dpar = dev(par);
        for (int noisy = 0; noisy < 2; ++noisy) {
            k::argmax_gemv_i8(dw, ld, dxs, dbase, dbias, R, n, dout, 0, noisy ? dpar : nullptr, 3, cap);
            const int got = host(dout, 1)[0];
            double best = -1e300, second = -1e300;
            int at = -1;
            for (int v = 0; v < n; ++v) {
                double a = 0;
                for (int r = 0; r < R; ++r) a += (double) w[(size_t) r * ld + v] * xs[r];
                a += (double) base[v] + h2f_host(bias[v]);
                if (noisy) a = (double) cap * std::tanh(a / cap) * inv_t + k::gumbel_noise(salt, 103, v);
                if (a > best) second = best, best = a, at = v;
                else if (a > second) second = a;
            }
            // (the host's sums are doubles: the same token unless the two best are within the kernels' rounding)
            expect_true(noisy ? "argmax_gemv_i8 with a sampled draft's noise" : "argmax_gemv_i8",
                        got == at || best - second < 1e-3);
        }
        cudaFree(dw), cudaFree(dxs), cudaFree(dbase), cudaFree(dbias), cudaFree(dout), cudaFree(dpar);
    }
}

// IK2_TEST_TIME=1: the row kernels' speed on matrices larger than the caches (GB of blocks a second), no checks
void time_rows() {
    struct Case {
        int type;
        const char* name;
    };
    const Case cases[] = {{k::kQ8_0, "Q8_0"}, {k::kQ6_K, "Q6_K"}, {k::kIQ2_XXS, "IQ2_XXS"}, {k::kIQ2_XS, "IQ2_XS"},
                          {k::kIQ1_S, "IQ1_S"}, {k::kIQ1_M, "IQ1_M"}};
    {   // the planar Q8_0 product (the dense matrices' default), at a few row counts
        const int K = 4608;
        for (int N : {49152, 9216, 4608}) {
            std::vector<int8_t> q((size_t) N * K);
            std::vector<uint16_t> d((size_t) N * (K >> 5), 0x3c00);
            for (auto& v : q) v = (int8_t) (std::rand() & 0xFF);
            auto x = fvec((size_t) 8 * K, 2.0f);
            int8_t* dq = dev(q);
            uint16_t* dd = dev(d);
            float *dx = dev(x), *dy = dev_n<float>((size_t) 8 * N);
            auto run = [&](int T) {
                double best = 1e30;
                for (int r = 0; r < 6; ++r) {
                    CU(cudaDeviceSynchronize());
                    const auto t0 = std::chrono::steady_clock::now();
                    if (T == 0) k::mv_q8p(dq, dd, N, K, dx, dy, 0);
                    else k::mv_q8p_cols(dq, dd, N, K, dx, K, T, dy, N, 0);
                    CU(cudaDeviceSynchronize());
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (r) best = std::min(best, dt);
                }
                return best;
            };
            const double gb = (double) N * (K + (K >> 5) * 2) / 1e9, t1 = run(0);
            std::printf("Q8 planar N=%-5d %6.1f MB: a token %7.3f ms (%5.1f GB/s) | cols T=1 %7.3f ms, T=4 %7.3f ms, "
                        "T=8 %7.3f ms\n", N, gb * 1e3, t1 * 1e3, gb / t1, run(1) * 1e3, run(4) * 1e3, run(8) * 1e3);
            cudaFree(dq), cudaFree(dd), cudaFree(dx), cudaFree(dy);
        }
    }
    const int N = 49152, K = 4608, reps = 5;
    for (const Case& cs : cases) {
        auto raw = rand_blocks(cs.type, (size_t) N * K);
        uint8_t* dw = dev(raw);
        const int x_ld = K;
        auto x = fvec((size_t) 8 * x_ld, 2.0f);
        float *dx = dev(x), *dy = dev_n<float>((size_t) 8 * N);
        auto run = [&](int T, bool rows) {
            double best = 1e30;
            for (int r = 0; r < reps + 1; ++r) {
                CU(cudaDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                if (rows) k::mv_blocks_rows(cs.type, dw, N, K, dx, x_ld, T, dy, N, 0);
                else if (T == 0) k::mv_blocks_ref(cs.type, dw, N, K, dx, dy, 0);
                else
                    for (int t = 0; t < T; ++t) k::mv_blocks(cs.type, dw, N, K, dx + (size_t) t * x_ld, dy + (size_t) t * N, 0);
                CU(cudaDeviceSynchronize());
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (r) best = std::min(best, dt);
            }
            return best;
        };
        const double gb = (double) raw.size() / 1e9;
        const double t1 = run(1, false);
        std::printf("%-8s %6.1f MB: a token %7.2f ms (%5.1f GB/s, %5.1f G values/s)", cs.name, gb * 1e3, t1 * 1e3, gb / t1,
                    (double) N * K / 1e9 / t1);
        std::printf(" | row dots %7.2f ms", run(0, false) * 1e3);
        for (int T : {2, 4, 8}) std::printf(" | T=%d rows %7.2f ms (x%.2f)", T, run(T, true) * 1e3, run(T, true) / t1);
        std::printf("\n");
        cudaFree(dw), cudaFree(dx), cudaFree(dy);
    }
}

void test_route_cape() {
    // Own PRNG so earlier tests' shared rng sequence is unchanged.
    std::mt19937 lrng(20261216);
    auto lfvec = [&](size_t n, float a) {
        std::vector<float> v(n);
        std::uniform_real_distribution<float> dist(-a, a);
        for (auto& x : v) x = dist(lrng);
        return v;
    };
    auto ref_cape = [](const std::vector<float>& lg, const std::vector<float>& bias, int T, int K, int pool_size,
                       float scale, std::array<uint32_t, 4>& want_mask, std::vector<int>& want_top,
                       std::vector<double>& want_w) {
        const int E = 128;
        std::vector<double> anchor_s(E), blend_s(E);
        for (int e = 0; e < E; ++e) {
            double sum_p = 0.0;
            for (int t = 0; t < T - 1; ++t) sum_p += 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + e]));
            const double a_prob = 1.0 / (1.0 + std::exp(-(double) lg[(size_t) (T - 1) * E + e]));
            anchor_s[e] = a_prob + (double) bias[e];
            const double prev_mean_s = sum_p / (double) (T - 1) + (double) bias[e];
            blend_s[e] = 0.5 * anchor_s[e] + 0.5 * prev_mean_s;
        }
        want_mask = {0u, 0u, 0u, 0u};
        std::vector<bool> picked(E, false);
        for (int step = 0; step < pool_size; ++step) {
            const auto& sc = step < K ? anchor_s : blend_s;
            int best_e = -1;
            for (int e = 0; e < E; ++e) {
                if (picked[e]) continue;
                if (best_e < 0 || sc[e] > sc[best_e]) best_e = e;
            }
            picked[best_e] = true;
            want_mask[best_e >> 5] |= (1u << (best_e & 31));
        }
        want_top.resize((size_t) T * K);
        want_w.resize((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<double, int>> cands;
            cands.reserve(pool_size);
            for (int e = 0; e < E; ++e) {
                if (!picked[e]) continue;
                const double s = 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + e])) + (double) bias[e];
                cands.push_back({-s, e});
            }
            std::sort(cands.begin(), cands.end());
            std::vector<int> pick(K);
            for (int k = 0; k < K; ++k) pick[k] = cands[k].second;
            std::sort(pick.begin(), pick.end());
            double sum = 0.0;
            for (int k = 0; k < K; ++k) sum += 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[k]]));
            for (int k = 0; k < K; ++k) {
                want_top[(size_t) t * K + k] = pick[k];
                want_w[(size_t) t * K + k] =
                    1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[k]])) / (sum + 1e-20) * (double) scale;
            }
        }
    };

    // 1. Targeted exact k::route() CPU reference at E=128, K=8 with ties.
    {
        const int T = 64, E = 128, K = 8;
        auto lg = lfvec((size_t) T * E, 6.0f), bias = lfvec(E, 0.2f);
        for (int e : {3, 19, 31, 32, 63, 64, 95, 96, 111, 127}) bias[e] = 4.0f;
        for (int t = 0; t < T; ++t)
            for (int e : {3, 19, 31, 32, 63, 64, 95, 96, 111, 127}) lg[(size_t) t * E + e] = 1.75f;
        float *dl = dev(lg), *db = dev(bias), *dw = dev_n<float>((size_t) T * K);
        int* dt = dev_n<int>((size_t) T * K);
        k::route(dl, db, T, E, K, 8.0f, dt, dw, 0);
        const auto top = host(dt, (size_t) T * K);
        const auto w = host(dw, (size_t) T * K);
        bool ok = true;
        std::vector<double> want_w((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<double, int>> v(E);
            for (int e = 0; e < E; ++e) v[e] = {-(1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + e])) + bias[e]), e};
            std::sort(v.begin(), v.end());
            std::vector<int> pick(K);
            for (int k = 0; k < K; ++k) pick[k] = v[k].second;
            std::sort(pick.begin(), pick.end());
            double sum = 0.0;
            for (int k = 0; k < K; ++k) sum += 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[k]]));
            for (int k = 0; k < K; ++k) {
                ok &= top[(size_t) t * K + k] == pick[k];
                want_w[(size_t) t * K + k] =
                    1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[k]])) / (sum + 1e-20) * 8.0;
            }
        }
        expect_true("route E=128 K=8 ties picks", ok);
        if (ok) expect("route E=128 K=8 ties weights", w, want_w, 2e-5);
        cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(dt);
    }

    // 2. route_cape CPU reference across boundaries (T=16, 64, 512, 4096), pool sizes (64, 96), and exact ties.
    struct CapeCase {
        int T;
        int pool;
        bool ties;
        const char* name;
    };
    const CapeCase cases[] = {
        {16, 64, false, "T=16 pool=64"},
        {64, 64, false, "T=64 pool=64"},
        {512, 64, false, "T=512 pool=64"},
        {4096, 64, false, "T=4096 pool=64"},
        {64, 96, false, "T=64 pool=96"},
        {64, 64, true, "T=64 pool=64 exact ties"},
    };
    for (const auto& cs : cases) {
        const int E = 128, K = 8;
        auto lg = lfvec((size_t) cs.T * E, 5.0f), bias = lfvec(E, 0.2f);
        if (cs.ties) {
            // Exact ties across warp boundaries in anchor top-K, pool cutoff, and per-token picks.
            for (int e = 0; e < E; ++e) bias[e] = (e < 12) ? 4.0f : (e < 80 ? 1.0f : -2.0f);
            for (int t = 0; t < cs.T; ++t) {
                for (int e = 0; e < 12; ++e) lg[(size_t) t * E + e] = 2.5f;
                for (int e = 12; e < 80; ++e) lg[(size_t) t * E + e] = 0.5f;
            }
        }
        std::array<uint32_t, 4> want_mask{};
        std::vector<int> want_top;
        std::vector<double> want_w;
        ref_cape(lg, bias, cs.T, K, cs.pool, 8.0f, want_mask, want_top, want_w);

        float *dl = dev(lg), *db = dev(bias), *dw = dev_n<float>((size_t) cs.T * K);
        int* dt = dev_n<int>((size_t) cs.T * K);
        uint32_t* dmask = dev_n<uint32_t>(4);
        k::route_cape(dl, db, cs.T, E, K, 8.0f, cs.pool, dmask, dt, dw, 0);
        const auto got_mask = host(dmask, 4);
        const auto got_top = host(dt, (size_t) cs.T * K);
        const auto got_w = host(dw, (size_t) cs.T * K);

        // Also compare anchor row (T - 1) against exact k::route() to confirm anchor top-K retention.
        int* dt_ex = dev_n<int>(K);
        float* dw_ex = dev_n<float>(K);
        k::route(dl + (size_t) (cs.T - 1) * E, db, 1, E, K, 8.0f, dt_ex, dw_ex, 0);
        const auto anc_top = host(dt_ex, K);
        const auto anc_w = host(dw_ex, K);

        bool mask_ok = true;
        for (int i = 0; i < 4; ++i) mask_ok &= got_mask[i] == want_mask[i];
        bool anchor_ok = true;
        for (int k = 0; k < K; ++k) {
            const int ae = anc_top[k];
            anchor_ok &= ((got_mask[ae >> 5] >> (ae & 31)) & 1u) != 0u;
            anchor_ok &= got_top[(size_t) (cs.T - 1) * K + k] == ae;
            anchor_ok &= std::fabs(got_w[(size_t) (cs.T - 1) * K + k] - anc_w[k]) <= 1e-6f;
        }
        bool inv_ok = got_top == want_top;
        for (int t = 0; t < cs.T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = got_top[(size_t) t * K + k];
                inv_ok &= e >= 0 && e < E && (((got_mask[e >> 5] >> (e & 31)) & 1u) != 0u);
                if (k > 0) inv_ok &= got_top[(size_t) t * K + k - 1] < e;
            }
        }
        char label[96];
        std::snprintf(label, sizeof label, "route_cape %s: pool mask & anchor retention", cs.name);
        expect_true(label, mask_ok && anchor_ok);
        std::snprintf(label, sizeof label, "route_cape %s: picks & invariants", cs.name);
        expect_true(label, inv_ok);
        if (inv_ok) {
            std::snprintf(label, sizeof label, "route_cape %s: weights", cs.name);
            expect(label, got_w, want_w, 2e-5);
        }
        cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(dt), cudaFree(dmask), cudaFree(dt_ex), cudaFree(dw_ex);
    }

    // 2b. NaN resilience: NaN scores rank deterministically below finite scores with no lane disagreement, OOB read, or NaN weight.
    {
        const int T = 16, E = 128, K = 8, pool = 9;
        const float qnan = NAN;
        std::vector<float> lg((size_t) T * E, 0.0f), bias(E, 0.0f);
        for (int e = 0; e < 8; ++e) bias[e] = 2.0f;
        bias[8] = 1.0f;
        // Row 0 has NaNs in all 8 anchor-biased experts (0..7) while expert 8 is finite; row T-1 is finite so pool = {0..8}.
        for (int e = 0; e < 8; ++e) lg[e] = qnan;
        float *dl = dev(lg), *db = dev(bias), *dw = dev_n<float>((size_t) T * K);
        int* dt = dev_n<int>((size_t) T * K);
        uint32_t* dmask = dev_n<uint32_t>(4);
        k::route_cape(dl, db, T, E, K, 8.0f, pool, dmask, dt, dw, 0);
        const auto gm = host(dmask, 4);
        const auto gt = host(dt, (size_t) T * K);
        const auto gw = host(dw, (size_t) T * K);
        const bool pool_ok = gm[0] == 0x1ffu && gm[1] == 0u && gm[2] == 0u && gm[3] == 0u;
        // Row 0 must pick finite expert 8 plus the 7 lowest NaN experts (0..6), sorted ascending: {0,1,2,3,4,5,6,8}.
        const std::vector<int> want_r0 = {0, 1, 2, 3, 4, 5, 6, 8};
        bool r0_ok = true;
        for (int k = 0; k < K; ++k) {
            r0_ok &= gt[k] == want_r0[k];
            r0_ok &= std::isfinite(gw[k]);
            const float want_w = (gt[k] == 8) ? 8.0f : 0.0f;
            r0_ok &= std::fabs(gw[k] - want_w) <= 1e-5f;
        }
        bool all_valid = true;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = gt[(size_t) t * K + k];
                all_valid &= e >= 0 && e < 9 && std::isfinite(gw[(size_t) t * K + k]);
                if (k > 0) all_valid &= gt[(size_t) t * K + k - 1] < e;
            }
        }
        expect_true("route_cape: NaN scores rank below finite (no OOB read, distinct picks, finite weights)",
                    pool_ok && r0_ok && all_valid);
        cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(dt), cudaFree(dmask);
    }

    // 3. Exact fallback parity (bit-identical to k::route) for unsupported T, E, K, pool_size, or null mask.
    {
        struct FbCase {
            int T, E, K, pool;
            bool null_mask;
            const char* name;
        };
        const FbCase fbs[] = {
            {1, 128, 8, 64, false, "T=1"},
            {15, 128, 8, 64, false, "T=15"},
            {4097, 128, 8, 64, false, "T=4097"},
            {64, 384, 8, 64, false, "E=384"},
            {64, 128, 4, 64, false, "K=4"},
            {64, 128, 8, 0, false, "pool=0"},
            {64, 128, 8, 8, false, "pool=K"},
            {64, 128, 8, 128, false, "pool=E"},
            {64, 128, 8, 64, true, "null mask"},
        };
        bool all_fb = true;
        for (const auto& fb : fbs) {
            auto lg = lfvec((size_t) fb.T * fb.E, 5.0f), bias = lfvec(fb.E, 0.2f);
            float *dl = dev(lg), *db = dev(bias);
            float *w1 = dev_n<float>((size_t) fb.T * fb.K), *w2 = dev_n<float>((size_t) fb.T * fb.K);
            int *t1 = dev_n<int>((size_t) fb.T * fb.K), *t2 = dev_n<int>((size_t) fb.T * fb.K);
            uint32_t* dmask = fb.null_mask ? nullptr : dev_n<uint32_t>(4);
            k::route(dl, db, fb.T, fb.E, fb.K, 8.0f, t1, w1, 0);
            k::route_cape(dl, db, fb.T, fb.E, fb.K, 8.0f, fb.pool, dmask, t2, w2, 0);
            const auto ht1 = host(t1, (size_t) fb.T * fb.K), ht2 = host(t2, (size_t) fb.T * fb.K);
            const auto hw1 = host(w1, (size_t) fb.T * fb.K), hw2 = host(w2, (size_t) fb.T * fb.K);
            const bool same = ht1 == ht2 && std::memcmp(hw1.data(), hw2.data(), hw1.size() * sizeof(float)) == 0;
            if (!same) std::printf("  route_cape fallback mismatch: %s\n", fb.name);
            all_fb &= same;
            cudaFree(dl), cudaFree(db), cudaFree(w1), cudaFree(w2), cudaFree(t1), cudaFree(t2);
            if (dmask) cudaFree(dmask);
        }
        expect_true("route_cape: bit-exact fallback to k::route (T=1/15/4097, E/K/pool/null)", all_fb);
    }

    // 4. Concurrent stream isolation with distinct caller-owned device masks.
    {
        const int T = 64, E = 128, K = 8, pool = 64;
        std::vector<float> lg1((size_t) T * E, -6.0f), lg2((size_t) T * E, -6.0f), bias(E, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < 64; ++e) lg1[(size_t) t * E + e] = 4.0f + 0.01f * (float) ((e + t) & 31);
            for (int e = 64; e < 128; ++e) lg2[(size_t) t * E + e] = 4.0f + 0.01f * (float) ((e + t) & 31);
        }
        float *dl1 = dev(lg1), *dl2 = dev(lg2), *db = dev(bias);
        float *dw1 = dev_n<float>((size_t) T * K), *dw2 = dev_n<float>((size_t) T * K);
        int *dt1 = dev_n<int>((size_t) T * K), *dt2 = dev_n<int>((size_t) T * K);
        uint32_t *dm1 = dev_n<uint32_t>(4), *dm2 = dev_n<uint32_t>(4);
        cudaStream_t s1 = nullptr, s2 = nullptr;
        CU(cudaStreamCreate(&s1));
        CU(cudaStreamCreate(&s2));
        bool iso_ok = true;
        for (int rep = 0; rep < 8; ++rep) {
            k::route_cape(dl1, db, T, E, K, 8.0f, pool, dm1, dt1, dw1, s1);
            k::route_cape(dl2, db, T, E, K, 8.0f, pool, dm2, dt2, dw2, s2);
            CU(cudaStreamSynchronize(s1));
            CU(cudaStreamSynchronize(s2));
            const auto m1 = host(dm1, 4), m2 = host(dm2, 4);
            const auto t1 = host(dt1, (size_t) T * K), t2 = host(dt2, (size_t) T * K);
            iso_ok &= m1[0] == 0xffffffffu && m1[1] == 0xffffffffu && m1[2] == 0u && m1[3] == 0u;
            iso_ok &= m2[0] == 0u && m2[1] == 0u && m2[2] == 0xffffffffu && m2[3] == 0xffffffffu;
            for (int v : t1) iso_ok &= v >= 0 && v < 64;
            for (int v : t2) iso_ok &= v >= 64 && v < 128;
        }
        expect_true("route_cape: overlapping-stream disjoint caller-owned masks", iso_ok);
        CU(cudaStreamDestroy(s1));
        CU(cudaStreamDestroy(s2));
        cudaFree(dl1), cudaFree(dl2), cudaFree(db), cudaFree(dw1), cudaFree(dw2);
        cudaFree(dt1), cudaFree(dt2), cudaFree(dm1), cudaFree(dm2);
    }

#ifndef MAYA_USE_SYCL
    // 5. Graph capture & replay: pool_mask is recomputed inside the captured graph when input logits change.
    {
        const int T = 64, E = 128, K = 8, pool = 64;
        std::vector<float> lg_lo((size_t) T * E, -6.0f), lg_hi((size_t) T * E, -6.0f), bias(E, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < 64; ++e) lg_lo[(size_t) t * E + e] = 4.0f + 0.01f * (float) (e & 15);
            for (int e = 64; e < 128; ++e) lg_hi[(size_t) t * E + e] = 4.0f + 0.01f * (float) (e & 15);
        }
        float *dl = dev(lg_lo), *db = dev(bias), *dw = dev_n<float>((size_t) T * K);
        int* dt = dev_n<int>((size_t) T * K);
        uint32_t* dm = dev_n<uint32_t>(4);
        cudaStream_t sg = nullptr;
        CU(cudaStreamCreate(&sg));
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CU(cudaStreamBeginCapture(sg, cudaStreamCaptureModeThreadLocal));
        k::route_cape(dl, db, T, E, K, 8.0f, pool, dm, dt, dw, sg);
        CU(cudaStreamEndCapture(sg, &graph));
        CU(cudaGraphInstantiate(&exec, graph, 0));
        bool graph_ok = true;
        CU(cudaGraphLaunch(exec, sg));
        CU(cudaStreamSynchronize(sg));
        auto gm = host(dm, 4);
        auto gt = host(dt, (size_t) T * K);
        graph_ok &= gm[0] == 0xffffffffu && gm[1] == 0xffffffffu && gm[2] == 0u && gm[3] == 0u;
        for (int v : gt) graph_ok &= v >= 0 && v < 64;

        CU(cudaMemcpy(dl, lg_hi.data(), lg_hi.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaGraphLaunch(exec, sg));
        CU(cudaStreamSynchronize(sg));
        gm = host(dm, 4);
        gt = host(dt, (size_t) T * K);
        graph_ok &= gm[0] == 0u && gm[1] == 0u && gm[2] == 0xffffffffu && gm[3] == 0xffffffffu;
        for (int v : gt) graph_ok &= v >= 64 && v < 128;
        expect_true("route_cape: CUDA graph capture & dynamic mask replay", graph_ok);
        CU(cudaGraphExecDestroy(exec));
        CU(cudaGraphDestroy(graph));
        CU(cudaStreamDestroy(sg));
        cudaFree(dl), cudaFree(db), cudaFree(dw), cudaFree(dt), cudaFree(dm);
    }
#endif
}

int main() {
    int dev_count = 0;
    CU(cudaGetDeviceCount(&dev_count));
    cudaDeviceProp p{};
    CU(cudaGetDeviceProperties(&p, 0));
    std::printf("ik2_kernels_test on %s (sm_%d%d)\n", p.name, p.major, p.minor);
    if (getenv("IK2_TEST_TIME")) {
        time_rows();
        return 0;
    }
    if (getenv("IK2_TEST_WINDOW_ONLY")) {   // (the exact window's checks alone: a GPU without the tensor-core kernels)
        test_window_exact(p.major >= 7);   // (Volta and Turing: their own tensor-core kernels)
        std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (getenv("IK2_TEST_CAPE_ONLY")) {
        test_route_cape();
        std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
#ifdef MAYA_USE_SYCL
    if (getenv("IK2_TEST_XE_ATTN_ONLY")) {   // (the Intel attention kernel alone)
        test_xe_attn();
        std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (getenv("IK2_TEST_XE_Q8_ONLY")) {   // (the Intel Q8_0 experts' kernels alone)
        test_xe_q8();
        std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
        return g_fail ? 1 : 0;
    }
#endif
    test_rms();
    test_l2clip();
    test_conv();
    test_attn_res();
    test_attn_probs();
    test_route();
    test_moe_pieces();
    test_decode();
    test_iq_ref();
    test_experts_mv();
    test_attn_decode();
    test_mv_blocks();
    test_experts_grouped();
    test_attn_multi();
    test_argmax();
    test_attn_f16();
    test_round2_fused();
    test_fp8_kv();
    test_round6();
    if (!k::attn_flash_available()) std::printf("skip attn_flash: not built for this GPU\n");
    else if (k::arch_class() >= 75) test_attn_flash();   // (last: its random data leaves the others' as they were; Turing: its one-tile
                                                          //  layouts - IK2_FLASH_TV=0 the 64-key one, run the test again with it)
    else std::printf("--   attn_flash: Ampere's and Turing's kernel (sm_%d class here)\n", k::arch_class());
    test_attn_decode_mma();
    test_cand_topk();
    test_token_path();
    test_experts_mma();
#ifdef MAYA_USE_HIP
    test_experts_rdna();
#endif
    test_window_exact(p.major >= 7);   // (Volta and Turing: their own tensor-core kernels)
    test_window_launches();
    test_project_res();   // (last: it draws no numbers from the shared rng the earlier checks use)
    test_route_cape();    // (own PRNG: leaves every earlier check's rng sequence untouched)
    {
        // CASE decode expert skipping: own PRNG so earlier checks' rng sequence is untouched.
        std::mt19937 crng(20261221);
        const int E = 128, K = 8;
        std::uniform_real_distribution<float> ldist(-4.0f, 4.0f), sdist(0.1f, 3.0f);
        std::vector<float> lg(E), bias(E), sgt(E), sut(E), sdt(E);
        std::vector<const uint8_t*> tab(E);
        for (int e = 0; e < E; ++e) {
            lg[e] = ldist(crng);
            bias[e] = ldist(crng) * 0.1f;
            sgt[e] = sdist(crng);
            sut[e] = sdist(crng);
            sdt[e] = (e & 1 ? -1.0f : 1.0f) * sdist(crng);
            tab[e] = (const uint8_t*) (uintptr_t) (0x10000u + (uintptr_t) e * 64u);
        }
        float *dl = dev(lg), *db = dev(bias), *dsg = dev(sgt), *dsu = dev(sut), *dsd = dev(sdt);
        const uint8_t** dtab = dev(tab);
        int *t0 = dev_n<int>(K), *t2 = dev_n<int>(K), *tc = dev_n<int>(K);
        int *tk = dev_n<int>(K), *iv = dev_n<int>(K);
        float *w0 = dev_n<float>(K), *w2 = dev_n<float>(K), *wc = dev_n<float>(K);
        float *g = dev_n<float>(K), *u = dev_n<float>(K), *wt0 = dev_n<float>(K), *wt2 = dev_n<float>(K), *wtc = dev_n<float>(K);
        const uint8_t **b0 = dev_n<const uint8_t*>(K), **b2 = dev_n<const uint8_t*>(K), **bc = dev_n<const uint8_t*>(K);
        std::vector<uint32_t> zheat(E, 0u);
        uint32_t* dheat = dev(zheat);

        k::route_token(dl, db, E, K, 8.0f, dtab, dsg, dsu, dsd, t0, w0, b0, tk, iv, g, u, wt0, 0, nullptr, 0, nullptr, nullptr, 0, 0);
        k::route_token(dl, db, E, K, 8.0f, dtab, dsg, dsu, dsd, t2, w2, b2, tk, iv, g, u, wt2, 0, nullptr, 0, nullptr, dheat, 0, 2);
        k::route_token(dl, db, E, K, 8.0f, dtab, dsg, dsu, dsd, tc, wc, bc, tk, iv, g, u, wtc, 0, nullptr, 0, nullptr, nullptr, 0, 12);

        const auto ht0 = host(t0, K), ht2 = host(t2, K), htc = host(tc, K);
        const auto hw0 = host(w0, K), hw2 = host(w2, K), hwc = host(wc, K);
        const auto hwt0 = host(wt0, K), hwt2 = host(wt2, K), hwtc = host(wtc, K);
        const auto hb0 = host(b0, K), hb2 = host(b2, K), hbc = host(bc, K);
        const auto hheat = host(dheat, E);

        // Compute exact reference 2 lowest sigmoid(logit_e) * |sd_t[e]| among ht0.
        std::vector<std::pair<double, int>> sal(K);
        for (int k = 0; k < K; ++k) {
            const int e = ht0[k];
            const double sl = 1.0 / (1.0 + std::exp(-(double) lg[e]));
            sal[k] = {sl * std::fabs((double) sdt[e]), k};
        }
        std::sort(sal.begin(), sal.end());
        bool ok2 = (ht0 == ht2);
        for (int k = 0; k < K; ++k) {
            const bool want_skip = (k == sal[0].second || k == sal[1].second);
            const int e = ht0[k];
            if (want_skip) {
                ok2 &= (hw2[k] == 0.0f && hwt2[k] == 0.0f && (uintptr_t) hb2[k] == 1u && hheat[e] == 0u);
            } else {
                ok2 &= (hw2[k] == hw0[k] && hwt2[k] == hwt0[k] && hb2[k] == hb0[k] && hheat[e] == 1u);
            }
        }
        int kept_clamp = 0;
        for (int k = 0; k < K; ++k) if ((uintptr_t) hbc[k] > 1u && hwc[k] != 0.0f) ++kept_clamp;
        expect_true("route_token: IK2_CASE_SKIP=2 drops 2 lowest-contribution slots without renormalizing and clamps >=K to K-1",
                    ok2 && ht0 == htc && kept_clamp == 1);

        for (int* q : {t0, t2, tc, tk, iv}) cudaFree(q);
        for (float* q : {dl, db, dsg, dsu, dsd, w0, w2, wc, g, u, wt0, wt2, wtc}) cudaFree(q);
        cudaFree(dtab), cudaFree(b0), cudaFree(b2), cudaFree(bc), cudaFree(dheat);
    }
#ifdef MAYA_USE_SYCL
    test_xe_q8();   // (after the others: their random data as before)
    test_xe_attn();
#endif
    std::printf(g_fail ? "FAILED: %d check(s)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
