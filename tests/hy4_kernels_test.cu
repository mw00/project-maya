// tests/hy4_kernels_test.cu - maya-hy4's own kernels (src/hy4/hy4_kernels.cu) against double-precision references on the
// host (no model): the hyper-connections' pre-mix (with its norm folded in), post-mix and head; RoPE and the latent
// cache rows; the MLA attention with sinks over a window ring and over a key list; the router; the indexer's pooled
// keys, scores and picks (ties included); Engram's rows and mix; a row's top token (row_top); HY4_LEND's lent slots in
// group_experts / plan_experts (`hy4_kernels_test lend`: those alone).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../src/hy4/hy4_kernels.cuh"
#include "../src/hy4/hy4_plan.hpp"
#include "../src/hy4/hy4_plan.hpp"

namespace {

int fails = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++fails;                                                          \
        }                                                                     \
    } while (0)

std::mt19937 rng(42);
std::vector<float> randn(size_t n, float sd = 1.0f) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
template <typename T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T));
    if (!h.empty()) cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <typename T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
double rel(const std::vector<float>& a, const std::vector<double>& r) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d2 += (a[i] - r[i]) * (a[i] - r[i]);
        r2 += r[i] * r[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-300));
}
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
// rel of what was added to x: (a - x) against (r - x)
double rel_delta(const std::vector<float>& a, const std::vector<double>& r, const std::vector<float>& x) {
    std::vector<float> da(a.size());
    std::vector<double> dr(r.size());
    for (size_t i = 0; i < a.size(); ++i) {
        da[i] = (float) ((double) a[i] - x[i]);
        dr[i] = r[i] - x[i];
    }
    return rel(da, dr);
}
// ggml's NORM rope of a pair i of n_rot at position p
void rope_ref(double& a, double& b, double p, int i, int n_rot, double base) {
    const double th = p * std::pow(base, -2.0 * i / n_rot), c = std::cos(th), s = std::sin(th);
    const double x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}
float h2f(__half h) { return __half2float(h); }

void test_hc() {
    const int T = 3, hc = 4, E = 3072, HE = hc * E;
    auto x = randn((size_t) T * HE), fn = randn((size_t) 2 * hc * HE, 0.02f), base = randn(2 * hc, 0.5f),
         scale = randn(2, 0.5f), nw = randn(E, 0.3f), y = randn((size_t) T * E), pw = randn(E, 0.3f);
    for (float& v : nw) v += 1.0f;
    for (float& v : pw) v += 1.0f;
    const float eps = 1e-5f, hc_eps = 1e-6f, mag = 2.0f;
    float *dx = dev(x), *dfn = dev(fn), *db = dev(base), *ds = dev(scale), *dnw = dev(nw), *dpw = dev(pw), *dy = dev(y);
    float *dcur, *dpost, *dx2;
    cudaMalloc(&dcur, sizeof(float) * T * E);
    cudaMalloc(&dpost, sizeof(float) * T * hc);
    hy4::k::hc_pre(dx, T, hc, E, dfn, ds, db, eps, hc_eps, mag, dcur, dpost, 0, dnw, eps);
    std::vector<double> rcur((size_t) T * E), rpost((size_t) T * hc), rpre((size_t) T * hc);
    for (int t = 0; t < T; ++t) {
        const float* xt = x.data() + (size_t) t * HE;
        double ss = 0;
        for (int i = 0; i < HE; ++i) ss += (double) xt[i] * xt[i];
        const double r = 1.0 / std::sqrt(ss / HE + eps);
        double mix[8];
        for (int j = 0; j < 2 * hc; ++j) {
            double a = 0;
            for (int i = 0; i < HE; ++i) a += (double) fn[(size_t) j * HE + i] * xt[i];
            mix[j] = a * r;
        }
        for (int j = 0; j < hc; ++j) {
            rpre[(size_t) t * hc + j] = sigm(mix[j] * scale[0] + base[j]) + hc_eps;
            rpost[(size_t) t * hc + j] = sigm(mix[hc + j] * scale[1] + base[hc + j]) * mag + hc_eps;
        }
        std::vector<double> c((size_t) E);
        double s2 = 0;
        for (int d = 0; d < E; ++d) {
            double v = 0;
            for (int j = 0; j < hc; ++j) v += rpre[(size_t) t * hc + j] * xt[(size_t) j * E + d];
            c[(size_t) d] = v;
            s2 += v * v;
        }
        const double r2 = 1.0 / std::sqrt(s2 / E + eps);
        for (int d = 0; d < E; ++d) rcur[(size_t) t * E + d] = c[(size_t) d] * r2 * nw[(size_t) d];
    }
    const double e1 = rel(host(dcur, (size_t) T * E), rcur), e2 = rel(host(dpost, (size_t) T * hc), rpost);
    std::printf("  hc_pre (+ norm): cur rel %.2e, post rel %.2e\n", e1, e2);
    CHECK(e1 < 1e-5 && e2 < 1e-6);
    // post-mix with the post norm
    dx2 = dev(x);
    hy4::k::hc_post_norm(dx2, T, hc, E, dy, dpost, dpw, eps, 0);
    std::vector<double> rx((size_t) T * HE);
    const std::vector<float> post = host(dpost, (size_t) T * hc);
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int d = 0; d < E; ++d) ss += (double) y[(size_t) t * E + d] * y[(size_t) t * E + d];
        const double r = 1.0 / std::sqrt(ss / E + eps);
        for (int j = 0; j < hc; ++j)
            for (int d = 0; d < E; ++d)
                rx[((size_t) t * hc + j) * E + d] =
                    x[((size_t) t * hc + j) * E + d] + y[(size_t) t * E + d] * r * pw[(size_t) d] * post[(size_t) t * hc + j];
    }
    const double e3 = rel_delta(host(dx2, (size_t) T * HE), rx, x);
    std::printf("  hc_post_norm: rel %.2e\n", e3);
    CHECK(e3 < 1e-6);
    cudaFree(dx);
    cudaFree(dfn);
    cudaFree(db);
    cudaFree(ds);
    cudaFree(dnw);
    cudaFree(dpw);
    cudaFree(dy);
    cudaFree(dcur);
    cudaFree(dpost);
    cudaFree(dx2);
}

// the latent rows and the attention over them: a window ring (positions mod R) and a key list
void test_attention() {
    const int T = 5, H = 32, KL = 512, R = 64, KR = KL + R, ring = 40, n_swa = 16;
    const float eps = 1e-5f, base = 1e4f, scale = 1.0f / 16.0f;
    const int p0 = 50;   // (positions 50 .. 54; the ring holds 40, the window 16)
    std::vector<int> pos(T);
    for (int t = 0; t < T; ++t) pos[(size_t) t] = p0 + t;
    // the cache: rows of positions p0 - 30 .. p0 + T - 1 written by kv_store (earlier ones a chunk before)
    const int first = p0 - 30, n_all = p0 + T - first;
    auto kv = randn((size_t) n_all * KR), w = randn(KL, 0.2f);
    for (float& v : w) v += 1.0f;
    std::vector<int> all_pos((size_t) n_all);
    for (int i = 0; i < n_all; ++i) all_pos[(size_t) i] = first + i;
    uint16_t* cache;
    cudaMalloc(&cache, sizeof(uint16_t) * ring * KR);
    float *dkv = dev(kv), *dw = dev(w);
    int* dpos_all = dev(all_pos);
    hy4::k::kv_store(dkv, n_all, KL, R, dw, eps, dpos_all, base, cache, ring, 0);
    // the reference rows (as F16, the cache's)
    std::vector<double> rows((size_t) n_all * KR);
    for (int i = 0; i < n_all; ++i) {
        const float* x = kv.data() + (size_t) i * KR;
        double ss = 0;
        for (int d = 0; d < KL; ++d) ss += (double) x[d] * x[d];
        const double r = 1.0 / std::sqrt(ss / KL + eps);
        for (int d = 0; d < KL; ++d) rows[(size_t) i * KR + d] = h2f(__float2half_rn((float) (x[d] * r * w[(size_t) d])));
        for (int k = 0; k < R / 2; ++k) {
            double a = x[KL + 2 * k], b = x[KL + 2 * k + 1];
            rope_ref(a, b, all_pos[(size_t) i], k, R, base);
            rows[(size_t) i * KR + KL + 2 * k] = h2f(__float2half_rn((float) a));
            rows[(size_t) i * KR + KL + 2 * k + 1] = h2f(__float2half_rn((float) b));
        }
    }
    {   // the cache's rows against them
        std::vector<uint16_t> c = host(cache, (size_t) ring * KR);
        double md = 0;
        for (int i = std::max(0, n_all - ring); i < n_all; ++i)
            for (int d = 0; d < KR; ++d) {
                __half hv;
                std::memcpy(&hv, &c[(size_t) (all_pos[(size_t) i] % ring) * KR + d], 2);
                md = std::max(md, std::fabs((double) h2f(hv) - rows[(size_t) i * KR + d]));
            }
        std::printf("  kv_store: max diff %.2e\n", md);
        CHECK(md < 2e-3);
    }
    auto q = randn((size_t) T * H * KR, 0.1f), sinks = randn(H, 1.0f);
    float *dq = dev(q), *dsink = dev(sinks), *out, *ws;
    cudaMalloc(&out, sizeof(float) * T * H * KL);
    cudaMalloc(&ws, sizeof(float) * hy4::k::attn_ws_floats(T, H, KL, 64));
    auto ref = [&](const std::vector<std::vector<int>>& keys) {
        std::vector<double> o((size_t) T * H * KL, 0.0);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h) {
                const float* qh = q.data() + ((size_t) t * H + h) * KR;
                std::vector<double> s;
                for (int p : keys[(size_t) t]) {
                    const double* row = rows.data() + (size_t) (p - first) * KR;
                    double v = 0;
                    for (int d = 0; d < KR; ++d) v += qh[d] * row[d];
                    s.push_back(v * scale);
                }
                double m = sinks[(size_t) h];
                for (double v : s) m = std::max(m, v);
                double den = std::exp(sinks[(size_t) h] - m);
                for (double v : s) den += std::exp(v - m);
                for (size_t k = 0; k < s.size(); ++k) {
                    const double pk = std::exp(s[k] - m) / den;
                    const double* row = rows.data() + (size_t) (keys[(size_t) t][k] - first) * KR;
                    for (int d = 0; d < KL; ++d) o[((size_t) t * H + h) * KL + d] += pk * row[d];
                }
            }
        return o;
    };
    {   // the window: the last n_swa positions up to each token's own, from the ring
        std::vector<int> lo(T), nk(T);
        std::vector<std::vector<int>> keys(T);
        for (int t = 0; t < T; ++t) {
            lo[(size_t) t] = std::max(0, pos[(size_t) t] - n_swa + 1);
            nk[(size_t) t] = pos[(size_t) t] - lo[(size_t) t] + 1;
            for (int p = lo[(size_t) t]; p <= pos[(size_t) t]; ++p) keys[(size_t) t].push_back(p);
        }
        int *dlo = dev(lo), *dnk = dev(nk);
        hy4::k::attention(dq, T, H, KL, R, cache, ring, nullptr, 0, dlo, dnk, n_swa, scale, dsink, ws, out, 0);
        const double e = rel(host(out, (size_t) T * H * KL), ref(keys));
        std::printf("  attention, window ring: rel %.2e\n", e);
        CHECK(e < 1e-5);
        cudaFree(dlo);
        cudaFree(dnk);
    }
    {   // a key list: scattered positions in the ring's range (ring 0 reads row = position: the full cache's way)
        uint16_t* full;
        cudaMalloc(&full, sizeof(uint16_t) * (size_t) (p0 + T) * KR);
        hy4::k::kv_store(dkv, n_all, KL, R, dw, eps, dpos_all, base, full, 0, 0);
        const int ldk = 24;
        std::vector<int> kl((size_t) T * ldk, 0), nk(T);
        std::vector<std::vector<int>> keys(T);
        std::uniform_int_distribution<int> pick(first, p0 - 1);
        for (int t = 0; t < T; ++t) {
            std::vector<int> v;
            for (int k = 0; k < 17 + t; ++k) v.push_back(pick(rng));
            v.push_back(pos[(size_t) t]);
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            nk[(size_t) t] = (int) v.size();
            for (size_t k = 0; k < v.size(); ++k) kl[(size_t) t * ldk + k] = v[k];
            keys[(size_t) t] = v;
        }
        int *dk = dev(kl), *dnk = dev(nk);
        hy4::k::attention(dq, T, H, KL, R, full, 0, dk, ldk, nullptr, dnk, ldk, scale, dsink, ws, out, 0);
        const double e = rel(host(out, (size_t) T * H * KL), ref(keys));
        std::printf("  attention, key list: rel %.2e\n", e);
        CHECK(e < 1e-5);
        // the matrix cores' form (AMD gfx11): within the split products' rounding of the reference
        cudaMemset(out, 0, sizeof(float) * (size_t) T * H * KL);
        if (hy4::k::attention_wmma(dq, T, H, KL, R, full, 0, dk, ldk, dnk, scale, dsink, out, 0)) {
            const double ew = rel(host(out, (size_t) T * H * KL), ref(keys));
            std::printf("  attention on the matrix cores, key list: rel %.2e\n", ew);
            CHECK(ew < 1e-4);
        } else {
            std::printf("  attention on the matrix cores: not on this GPU\n");
        }
        cudaFree(full);
        cudaFree(dk);
        cudaFree(dnk);
    }
    {   // the 8-bit cache (--kv q8): the latent within half a step of its values, the rotated part F16's, read back by
        // kv_deq; the attention over them the reference's over the dequantized rows (window ring and key list), and
        // near the F16 cache's
        const size_t rb = hy4::k::kv_q8_row_bytes(KL, R);
        CHECK(rb == 672);
        uint16_t *q8r, *q8f, *deq;
        cudaMalloc(&q8r, rb * ring);
        cudaMalloc(&q8f, rb * (size_t) (p0 + T));
        cudaMalloc(&deq, sizeof(uint16_t) * (size_t) n_all * KR);
        hy4::k::kv_store(dkv, n_all, KL, R, dw, eps, dpos_all, base, q8r, ring, 0, true);
        hy4::k::kv_store(dkv, n_all, KL, R, dw, eps, dpos_all, base, q8f, 0, 0, true);
        // the ring's rows (the last `ring` positions) and the full cache's, as F16
        const int nr = std::min(ring, n_all), r0 = first + n_all - nr;
        hy4::k::kv_deq(q8r, ring, KL, R, r0, nr, deq, 0);
        std::vector<uint16_t> dr = host(deq, (size_t) nr * KR);
        hy4::k::kv_deq(q8f, 0, KL, R, first, n_all, deq, 0);
        std::vector<uint16_t> df = host(deq, (size_t) n_all * KR);
        std::vector<double> rows8((size_t) n_all * KR);
        double worst = 0, same = 0, rope = 0;
        for (int i = 0; i < n_all; ++i)
            for (int b = 0; b < KR / 32; ++b) {
                double am = 0;
                for (int d = 32 * b; d < 32 * b + 32; ++d) am = std::max(am, std::fabs(rows[(size_t) i * KR + d]));
                for (int d = 32 * b; d < 32 * b + 32; ++d) {
                    __half hv;
                    std::memcpy(&hv, &df[(size_t) i * KR + d], 2);
                    rows8[(size_t) i * KR + d] = h2f(hv);
                    if (d >= KL) rope = std::max(rope, std::fabs(h2f(hv) - rows[(size_t) i * KR + d]));
                    // (the F16 reference row's own rounding: a 2^-11 of the value more)
                    worst = std::max(worst, std::fabs(h2f(hv) - rows[(size_t) i * KR + d]) /
                                                (am / 127.0 * 0.5 + std::fabs(rows[(size_t) i * KR + d]) / 1024.0 + 1e-6));
                    if (i >= n_all - nr) {
                        __half hr;
                        std::memcpy(&hr, &dr[(size_t) (i - (n_all - nr)) * KR + d], 2);
                        same = std::max(same, std::fabs((double) h2f(hr) - h2f(hv)));
                    }
                }
            }
        std::printf("  kv_store q8: worst %.2f of half a step; the rotated part F16's (max diff %.1e); ring rows = full "
                    "rows (max diff %.1e)\n", worst, rope, same);
        CHECK(worst <= 1.05 && rope < 2e-3 && same == 0.0);
        auto ref8 = [&](const std::vector<std::vector<int>>& keys) {
            std::vector<double> o((size_t) T * H * KL, 0.0);
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < H; ++h) {
                    const float* qh = q.data() + ((size_t) t * H + h) * KR;
                    std::vector<double> sc;
                    for (int p : keys[(size_t) t]) {
                        const double* row = rows8.data() + (size_t) (p - first) * KR;
                        double v = 0;
                        for (int d = 0; d < KR; ++d) v += qh[d] * row[d];
                        sc.push_back(v * scale);
                    }
                    double m = sinks[(size_t) h];
                    for (double v : sc) m = std::max(m, v);
                    double den = std::exp(sinks[(size_t) h] - m);
                    for (double v : sc) den += std::exp(v - m);
                    for (size_t k = 0; k < sc.size(); ++k) {
                        const double pk = std::exp(sc[k] - m) / den;
                        const double* row = rows8.data() + (size_t) (keys[(size_t) t][k] - first) * KR;
                        for (int d = 0; d < KL; ++d) o[((size_t) t * H + h) * KL + d] += pk * row[d];
                    }
                }
            return o;
        };
        std::vector<int> lo(T), nk(T);
        std::vector<std::vector<int>> keys(T);
        for (int t = 0; t < T; ++t) {
            lo[(size_t) t] = std::max(0, pos[(size_t) t] - n_swa + 1);
            nk[(size_t) t] = pos[(size_t) t] - lo[(size_t) t] + 1;
            for (int p = lo[(size_t) t]; p <= pos[(size_t) t]; ++p) keys[(size_t) t].push_back(p);
        }
        int *dlo = dev(lo), *dnk = dev(nk);
        hy4::k::attention(dq, T, H, KL, R, q8r, ring, nullptr, 0, dlo, dnk, n_swa, scale, dsink, ws, out, 0, true);
        const auto got = host(out, (size_t) T * H * KL);
        const double e8 = rel(got, ref8(keys)), e16 = rel(got, ref(keys));
        std::printf("  attention q8, window ring: rel %.2e to its rows, %.2e to the F16 cache's\n", e8, e16);
        CHECK(e8 < 1e-5 && e16 < 2e-2);
        const int ldk = n_all;   // (a key list: every second position of the full cache)
        std::vector<int> kl((size_t) T * ldk, 0), nk2(T);
        std::vector<std::vector<int>> keys2(T);
        for (int t = 0; t < T; ++t) {
            for (int p = first + (t & 1); p <= pos[(size_t) t]; p += 2) keys2[(size_t) t].push_back(p);
            nk2[(size_t) t] = (int) keys2[(size_t) t].size();
            for (size_t k = 0; k < keys2[(size_t) t].size(); ++k) kl[(size_t) t * ldk + k] = keys2[(size_t) t][k];
        }
        int *dk = dev(kl), *dnk2 = dev(nk2);
        float* ws2;
        cudaMalloc(&ws2, sizeof(float) * hy4::k::attn_ws_floats(T, H, KL, ldk));
        hy4::k::attention(dq, T, H, KL, R, q8f, 0, dk, ldk, nullptr, dnk2, ldk, scale, dsink, ws2, out, 0, true);
        const double ek = rel(host(out, (size_t) T * H * KL), ref8(keys2));
        std::printf("  attention q8, key list: rel %.2e\n", ek);
        CHECK(ek < 1e-5);
        cudaMemset(out, 0, sizeof(float) * (size_t) T * H * KL);
        if (hy4::k::attention_wmma(dq, T, H, KL, R, q8f, 0, dk, ldk, dnk2, scale, dsink, out, 0, true)) {
            const double ew = rel(host(out, (size_t) T * H * KL), ref8(keys2));
            std::printf("  attention q8 on the matrix cores, key list: rel %.2e\n", ew);
            CHECK(ew < 1e-4);
        }
        cudaFree(ws2);
        cudaFree(dk);
        cudaFree(dnk2);
        cudaFree(dlo);
        cudaFree(dnk);
        cudaFree(q8r);
        cudaFree(q8f);
        cudaFree(deq);
    }
    cudaFree(cache);
    cudaFree(dkv);
    cudaFree(dw);
    cudaFree(dpos_all);
    cudaFree(dq);
    cudaFree(dsink);
    cudaFree(out);
    cudaFree(ws);
}

void test_router() {
    const int T = 4, NE = 512, NU = 16;
    auto lg = randn((size_t) T * NE, 2.0f), bias = randn(NE, 0.1f);
    for (int i = 0; i < 40; ++i) lg[(size_t) i] = lg[(size_t) (i + 100)];   // (ties among the logits)
    float *dl = dev(lg), *db = dev(bias), *dw;
    int* di;
    cudaMalloc(&di, sizeof(int) * T * NU);
    cudaMalloc(&dw, sizeof(float) * T * NU);
    hy4::k::router(dl, T, NE, db, NU, true, 4.0f, di, dw, 0);
    const std::vector<int> ids = host(di, (size_t) T * NU);
    const std::vector<float> w = host(dw, (size_t) T * NU);
    int bad = 0;
    double werr = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int> o((size_t) NE);
        std::iota(o.begin(), o.end(), 0);
        auto sel = [&](int e) { return sigm(lg[(size_t) t * NE + e]) + bias[(size_t) e]; };
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return sel(a) > sel(b); });
        double sum = 0;
        for (int j = 0; j < NU; ++j) sum += sigm(lg[(size_t) t * NE + o[(size_t) j]]);
        std::vector<int> got(ids.begin() + (long) t * NU, ids.begin() + (long) (t + 1) * NU);
        std::vector<int> want(o.begin(), o.begin() + NU);
        std::sort(got.begin(), got.end());
        std::sort(want.begin(), want.end());
        bad += got != want;
        for (int j = 0; j < NU; ++j) {
            const int e = ids[(size_t) t * NU + j];
            werr = std::max(werr, std::fabs(w[(size_t) t * NU + j] - sigm(lg[(size_t) t * NE + e]) / sum * 4.0));
        }
    }
    std::printf("  router: %d tokens with other picks, max weight diff %.2e\n", bad, werr);
    {   // (its time: a token, and a window of 4)
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int tt : {1, 4}) {
            for (int r = 0; r < 20; ++r) hy4::k::router(dl, tt, NE, db, NU, true, 4.0f, di, dw, 0);
            cudaEventRecord(e0);
            for (int r = 0; r < 200; ++r) hy4::k::router(dl, tt, NE, db, NU, true, 4.0f, di, dw, 0);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  router: %d tokens, %.1f us a call\n", tt, ms * 1e3 / 200);
        }
        {   // (a launch's own cost, for scale: a 16-value add)
            for (int r = 0; r < 20; ++r) hy4::k::add(dw, dw, 16, 0);
            cudaEventRecord(e0);
            for (int r = 0; r < 200; ++r) hy4::k::add(dw, dw, 16, 0);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  (a 16-value add: %.1f us a call)\n", ms * 1e3 / 200);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    CHECK(bad == 0 && werr < 1e-5);
    cudaFree(dl);
    cudaFree(db);
    cudaFree(di);
    cudaFree(dw);
}

// the indexer: pooled keys of new groups, the scores, the picks and the tail
void test_indexer() {
    const int D = 128, KP = 4, R = 64, IH = 16, ring = 64;
    const float eps = 1e-5f, base = 1e7f;
    const int n_pos = 4 * 300;   // (positions 0 .. 1199: 300 groups)
    // every position's value | gate in a ring the size of the positions (a ring of `ring` rows suffices for a window;
    // the test pools all groups at once)
    auto ivg = randn((size_t) n_pos * 2 * D), ape = randn((size_t) KP * D, 0.3f), w = randn(D, 0.2f);
    for (float& v : w) v += 1.0f;
    float *divg = dev(ivg), *dape = dev(ape), *dw = dev(w), *pooled;
    cudaMalloc(&pooled, sizeof(float) * (n_pos / KP) * D);
    hy4::k::ix_pool(divg, n_pos, 0, n_pos / KP, KP, D, dape, dw, eps, R, base, pooled, 0);
    (void) ring;
    std::vector<double> rp((size_t) (n_pos / KP) * D);
    for (int gi = 0; gi < n_pos / KP; ++gi) {
        std::vector<double> v((size_t) D);
        for (int c = 0; c < D; ++c) {
            double m = -1e300, l[8];
            for (int k = 0; k < KP; ++k) {
                l[k] = ivg[(size_t) (gi * KP + k) * 2 * D + D + c] + ape[(size_t) k * D + c];
                m = std::max(m, l[k]);
            }
            double den = 0, num = 0;
            for (int k = 0; k < KP; ++k) {
                const double e = std::exp(l[k] - m);
                den += e;
                num += e * ivg[(size_t) (gi * KP + k) * 2 * D + c];
            }
            v[(size_t) c] = num / den;
        }
        double ss = 0;
        for (double x : v) ss += x * x;
        const double r = 1.0 / std::sqrt(ss / D + eps);
        for (int c = 0; c < D; ++c) v[(size_t) c] *= r * w[(size_t) c];
        for (int k = 0; k < R / 2; ++k) rope_ref(v[(size_t) (D - R + 2 * k)], v[(size_t) (D - R + 2 * k + 1)], gi * KP, k, R, base);
        for (int c = 0; c < D; ++c) rp[(size_t) gi * D + c] = v[(size_t) c];
    }
    const std::vector<float> pk = host(pooled, rp.size());
    const double ep = rel(pk, rp);
    std::printf("  ix_pool: rel %.2e\n", ep);
    CHECK(ep < 1e-5);
    // scores and picks for tokens past the all-pools range (nv > top)
    const int T = 3, top = 40;
    std::vector<int> pos = {n_pos - 1, n_pos - 3, 4 * 30 + 1};   // (the last one sees 30 pools: fewer than top)
    auto q = randn((size_t) T * IH * D, 0.2f), wt = randn((size_t) T * IH, 0.3f);
    float *dq = dev(q), *dwt = dev(wt), *score;
    int* dpos = dev(pos);
    const int n_pool = n_pos / KP, ld = n_pool + 8;
    cudaMalloc(&score, sizeof(float) * T * ld);
    hy4::k::ix_score(dq, dwt, T, IH, D, pooled, dpos, KP, n_pool, score, ld, 0);
    std::vector<float> sc = host(score, (size_t) T * ld);
    // the reference scores (from the device's pooled keys: the picks are compared, not the keys again)
    double emax = 0;
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < pos[(size_t) t] / KP; ++gi) {
            double s = 0;
            for (int h = 0; h < IH; ++h) {
                double d = 0;
                for (int c = 0; c < D; ++c) d += (double) q[((size_t) t * IH + h) * D + c] * pk[(size_t) gi * D + c];
                s += std::max(d, 0.0) * wt[(size_t) t * IH + h];
            }
            emax = std::max(emax, std::fabs(s - sc[(size_t) t * ld + gi]) / std::max(1.0, std::fabs(s)));
        }
    std::printf("  ix_score: max rel diff %.2e\n", emax);
    CHECK(emax < 1e-4);
    {   // the matrix cores' form (AMD gfx11): the pools rounded to F16 - within that rounding of ix_score's, -inf alike
        float* sw;
        cudaMalloc(&sw, sizeof(float) * T * ld);
        if (hy4::k::ix_score_wmma(dq, dwt, T, IH, D, pooled, dpos, KP, n_pool, sw, ld, 0)) {
            const std::vector<float> s4 = host(sw, (size_t) T * ld);
            double ew = 0;
            int bad = 0;
            for (int t = 0; t < T; ++t)
                for (int gi = 0; gi < n_pool; ++gi) {
                    const float a = s4[(size_t) t * ld + gi], b = sc[(size_t) t * ld + gi];
                    if (gi >= pos[(size_t) t] / KP) bad += !(std::isinf(a) && a < 0);
                    else ew = std::max(ew, (double) std::fabs(a - b) / std::max(1.0, (double) std::fabs(b)));
                }
            std::printf("  ix_score on the matrix cores: max rel diff %.2e, %d beyond a token's pools not -inf\n", ew, bad);
            CHECK(ew < 5e-3 && bad == 0);
        }
        cudaFree(sw);
    }
    {   // ix_reduce: the heads' products as a GEMM leaves them (column (t, h), row g - g0), in two slabs -> ix_score's
        // scores, -inf from each token's nv on
        const int cut = n_pool / 3 / 8 * 8;
        float* sr;
        cudaMalloc(&sr, sizeof(float) * T * ld);
        double er = 0;
        int bad_inf = 0;
        for (int part = 0; part < 2; ++part) {
            const int g0 = part ? cut : 0, n = part ? n_pool - cut : cut, ldS = (n + 7) / 8 * 8;
            std::vector<float> S((size_t) T * IH * ldS, 0.0f);
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < IH; ++h)
                    for (int j = 0; j < n; ++j) {
                        double d = 0;
                        for (int c = 0; c < D; ++c)
                            d += (double) q[((size_t) t * IH + h) * D + c] * pk[(size_t) (g0 + j) * D + c];
                        S[(size_t) (t * IH + h) * ldS + j] = (float) d;
                    }
            float* dS = dev(S);
            hy4::k::ix_reduce(dS, (size_t) ldS, dwt, T, IH, dpos, KP, g0, n, sr, ld, 0);
            cudaDeviceSynchronize();
            cudaFree(dS);
        }
        const std::vector<float> s3 = host(sr, (size_t) T * ld);
        for (int t = 0; t < T; ++t)
            for (int gi = 0; gi < n_pool; ++gi) {
                const float a = s3[(size_t) t * ld + gi], b = sc[(size_t) t * ld + gi];
                if (gi >= pos[(size_t) t] / KP) bad_inf += !(std::isinf(a) && a < 0 && std::isinf(b) && b < 0);
                else er = std::max(er, (double) std::fabs(a - b) / std::max(1.0, (double) std::fabs(b)));
            }
        std::printf("  ix_reduce: max rel diff to ix_score %.2e, %d beyond a token's pools not -inf\n", er, bad_inf);
        CHECK(er < 1e-4 && bad_inf == 0);
        cudaFree(sr);
    }
    {   // --kv q8's F16 rows (value | gate ring, pooled keys): the pooled values within F16's rounding, the scores
        // within its effect on them
        float *p16, *s16, *iv16;
        cudaMalloc(&p16, sizeof(uint16_t) * (n_pos / KP) * D);
        cudaMalloc(&s16, sizeof(float) * T * ld);
        cudaMalloc(&iv16, sizeof(uint16_t) * (size_t) n_pos * 2 * D);
        std::vector<int> all_p((size_t) n_pos);
        for (int i = 0; i < n_pos; ++i) all_p[(size_t) i] = i;
        int* dall = dev(all_p);
        hy4::k::store_rows(divg, n_pos, 2 * D, iv16, n_pos, dall, 0, true);   // (the F32 rows as the ring's F16)
        hy4::k::ix_pool(iv16, n_pos, 0, n_pos / KP, KP, D, dape, dw, eps, R, base, p16, 0, true);
        hy4::k::ix_score(dq, dwt, T, IH, D, p16, dpos, KP, n_pool, s16, ld, 0, true);
        const std::vector<uint16_t> h16 = host((const uint16_t*) p16, (size_t) (n_pos / KP) * D);
        std::vector<float> pf(h16.size());
        for (size_t i = 0; i < h16.size(); ++i) {
            __half hv;
            std::memcpy(&hv, &h16[i], 2);
            pf[i] = h2f(hv);
        }
        const std::vector<float> s2 = host(s16, (size_t) T * ld);
        double es = 0;
        for (int t = 0; t < T; ++t)
            for (int gi = 0; gi < pos[(size_t) t] / KP; ++gi)
                es = std::max(es, (double) std::fabs(s2[(size_t) t * ld + gi] - sc[(size_t) t * ld + gi]) /
                                      std::max(1.0, (double) std::fabs(sc[(size_t) t * ld + gi])));
        const double e16 = rel(pf, rp);
        std::printf("  ix_pool f16: rel %.2e; ix_score over them: max rel diff %.2e\n", e16, es);
        CHECK(e16 < 2e-3 && es < 1e-2);
        cudaFree(p16);
        cudaFree(s16);
        cudaFree(iv16);
        cudaFree(dall);
    }
    // ties: the second token's first 20 scores copied to pools 100 .. 119 (equal scores, some near the threshold)
    for (int gi = 0; gi < 20; ++gi) sc[(size_t) 1 * ld + gi + 100] = sc[(size_t) 1 * ld + gi];
    cudaMemcpy(score, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice);
    const int ldk = top * KP + KP;
    int *keys, *nk;
    cudaMalloc(&keys, sizeof(int) * T * ldk);
    cudaMalloc(&nk, sizeof(int) * T);
    hy4::k::ix_select(score, ld, T, dpos, KP, top, keys, ldk, nk, 0);
    const std::vector<int> hk = host(keys, (size_t) T * ldk), hn = host(nk, (size_t) T);
    // each token: nsel = min(nv, top) whole pools (all kpool positions each), no pool scored below one left out, then
    // its own group's positions up to itself (a tie at the threshold may go either way)
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int p = pos[(size_t) t], nv = p / KP, nsel = std::min(nv, top);
        std::vector<int> got(hk.begin() + (long) t * ldk, hk.begin() + (long) t * ldk + hn[(size_t) t]);
        std::sort(got.begin(), got.end());
        std::vector<int> cnt((size_t) nv, 0), tail;
        bool ok = got.size() == (size_t) (nsel * KP + p % KP + 1);
        for (int k : got) {
            if (k >= nv * KP) tail.push_back(k);
            else if (k >= 0) ++cnt[(size_t) (k / KP)];
            else ok = false;
        }
        std::vector<int> want_tail;
        for (int k = 0; k <= p % KP; ++k) want_tail.push_back(nv * KP + k);
        ok = ok && tail == want_tail;
        float lo_in = INFINITY, hi_out = -INFINITY;
        int n_in = 0;
        for (int gi = 0; gi < nv; ++gi) {
            const float v = sc[(size_t) t * ld + gi];
            if (cnt[(size_t) gi] == KP) {
                ++n_in;
                lo_in = std::min(lo_in, v);
            } else if (cnt[(size_t) gi] == 0) {
                hi_out = std::max(hi_out, v);
            } else {
                ok = false;   // (a pool in part)
            }
        }
        ok = ok && n_in == nsel && (nsel == nv || lo_in >= hi_out);
        if (!ok) {
            ++bad;
            std::fprintf(stderr, "  token %d: %zu keys (%d pools, lowest %g, highest left out %g), %d pools expected\n",
                         t, got.size(), n_in, lo_in, hi_out, nsel);
        }
    }
    std::printf("  ix_select: %d tokens with other keys\n", bad);
    CHECK(bad == 0);
    {   // the prompt path past the dense span: the pools the tokens' keys name (ix_union), their columns' mask
        // (dsa_mask_list), their rows gathered from a cache (kv_gather's list form), the softmax by the mask alone
        const int npl = n_pos / KP + 1, kend = n_pos - 2, row = 16;
        int *col, *list, *dn;
        cudaMalloc(&col, sizeof(int) * npl);
        cudaMalloc(&list, sizeof(int) * npl);
        cudaMalloc(&dn, sizeof(int));
        hy4::k::ix_union(keys, ldk, nk, T, KP, npl, col, list, dn, 0);
        const std::vector<int> hc = host(col, (size_t) npl), hl = host(list, (size_t) npl), hn1 = host(dn, 1);
        std::vector<int> want((size_t) npl, 0);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < hn[(size_t) t]; ++i) want[(size_t) (hk[(size_t) t * ldk + i] / KP)] = 1;
        int ub = 0, r = 0;
        for (int gi = 0; gi < npl; ++gi) {
            if (want[(size_t) gi]) {
                ub += hc[(size_t) gi] != r || hl[(size_t) r] != gi;
                ++r;
            } else {
                ub += hc[(size_t) gi] != -1;
            }
        }
        ub += hn1[0] != r;
        const int ncol = r * KP;
        float* mask;
        cudaMalloc(&mask, sizeof(float) * T * ncol);
        hy4::k::dsa_mask_list(keys, ldk, nk, T, col, KP, ncol, mask, (size_t) ncol, 0);
        const std::vector<float> hm = host(mask, (size_t) T * ncol);
        int mb = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<char> in((size_t) ncol, 0);
            for (int i = 0; i < hn[(size_t) t]; ++i) {
                const int p = hk[(size_t) t * ldk + i];
                in[(size_t) (hc[(size_t) (p / KP)] * KP + p % KP)] = 1;
            }
            for (int j = 0; j < ncol; ++j) {
                const float v = hm[(size_t) t * ncol + j];
                mb += in[(size_t) j] ? v != 0.0f : !(std::isinf(v) && v < 0);
            }
        }
        // a cache whose row q holds q + 1 in every value: the list's rows in order, zeros from kend on
        std::vector<uint16_t> cache((size_t) (npl * KP) * row);
        for (size_t i = 0; i < cache.size(); ++i) cache[i] = (uint16_t) (i / row + 1);
        uint16_t *dc = dev(cache), *gat;
        cudaMalloc(&gat, sizeof(uint16_t) * ncol * row);
        hy4::k::kv_gather(dc, 0, row, 0, ncol, gat, 0, list, KP, kend);
        const std::vector<uint16_t> hg = host((const uint16_t*) gat, (size_t) ncol * row);
        int gb = 0;
        for (int j = 0; j < ncol; ++j) {
            const int q = hl[(size_t) (j / KP)] * KP + j % KP;
            for (int c = 0; c < row; ++c) gb += hg[(size_t) j * row + c] != (q < kend ? (uint16_t) (q + 1) : 0);
        }
        // the softmax by the mask alone = the one over positions when every column is a position the tokens see
        const int Hh = 2, ldS = (ncol + 7) / 8 * 8;
        auto S = randn((size_t) T * Hh * ldS, 1.0f);
        std::vector<int> far((size_t) T, ncol);
        float* dS = dev(S);
        int* dfar = dev(far);
        uint16_t *P1, *P2;
        cudaMalloc(&P1, sizeof(uint16_t) * T * Hh * ldS);
        cudaMalloc(&P2, sizeof(uint16_t) * T * Hh * ldS);
        cudaMemset(P1, 0, sizeof(uint16_t) * T * Hh * ldS);
        cudaMemset(P2, 0, sizeof(uint16_t) * T * Hh * ldS);
        hy4::k::attn_softmax(dS, ldS, T, Hh, ncol, 0, dfar, 0, mask, (size_t) ncol, 0.3f, nullptr, P1, ldS, 0);
        hy4::k::attn_softmax(dS, ldS, T, Hh, ncol, 0, dpos, -1, mask, (size_t) ncol, 0.3f, nullptr, P2, ldS, 0);
        const bool same_p = host((const uint16_t*) P1, (size_t) T * Hh * ldS) ==
                            host((const uint16_t*) P2, (size_t) T * Hh * ldS);
        std::printf("  ix_union: %d pools, %d wrong; dsa_mask_list: %d wrong; kv_gather by the list: %d wrong; the "
                    "softmax by the mask alone: %s\n", r, ub, mb, gb, same_p ? "the same" : "DIFFERENT");
        CHECK(ub == 0 && mb == 0 && gb == 0 && same_p);
        {   // tensor parallel's exchange of the picks: packed into mapped host rows, unpacked over cleared keys
            const int ldw = (top + 7) / 8 * 8;
            uint16_t* wire = nullptr;
            cudaHostAlloc(&wire, sizeof(uint16_t) * T * ldw, cudaHostAllocMapped | cudaHostAllocPortable);
            int *k2, *n2;
            cudaMalloc(&k2, sizeof(int) * T * ldk);
            cudaMalloc(&n2, sizeof(int) * T);
            cudaMemset(k2, 0xff, sizeof(int) * T * ldk);
            cudaMemset(n2, 0, sizeof(int) * T);
            hy4::k::ix_pack(keys, ldk, T, dpos, KP, top, wire, ldw, 0);
            hy4::k::ix_unpack(wire, ldw, T, dpos, KP, top, k2, ldk, n2, 0);
            const std::vector<int> hk2 = host(k2, (size_t) T * ldk), hn2 = host(n2, (size_t) T);
            int xb = 0;
            for (int t = 0; t < T; ++t) {
                xb += hn2[(size_t) t] != hn[(size_t) t];
                for (int i = 0; i < hn[(size_t) t]; ++i) xb += hk2[(size_t) t * ldk + i] != hk[(size_t) t * ldk + i];
            }
            std::printf("  ix_pack / ix_unpack: %d keys or counts other than ix_select's\n", xb);
            CHECK(xb == 0);
            cudaFree(k2);
            cudaFree(n2);
            cudaFreeHost(wire);
        }
        for (int* p : {col, list, dn, dfar}) cudaFree(p);
        for (uint16_t* p : {dc, gat, P1, P2}) cudaFree(p);
        cudaFree(mask);
        cudaFree(dS);
    }
    for (float* p : {divg, dape, dw, pooled, dq, dwt, score}) cudaFree(p);
    for (int* p : {dpos, keys, nk}) cudaFree(p);
}

void test_engram() {
    const int T = 3, cols = 16, dim = 96, hc = 4, E = 3072;
    const float eps = 1.1920929e-07f;
    std::vector<uint8_t> rows((size_t) T * cols * dim);
    std::uniform_int_distribution<int> byte(0, 255);
    for (uint8_t& b : rows) {
        b = (uint8_t) byte(rng);
        if ((b & 0x7f) == 0x7f) b ^= 1;   // (no NaN codes)
    }
    std::vector<float> valid = {1.0f, 0.0f, 1.0f};
    auto ln = randn((size_t) cols * dim, 0.2f);
    for (float& v : ln) v += 1.0f;
    uint8_t* drows = dev(rows);
    float *dvalid = dev(valid), *dln = dev(ln), *r;
    cudaMalloc(&r, sizeof(float) * T * cols * dim);
    hy4::k::engram_rows(drows, dvalid, T, cols, dim, dln, eps, r, 0);
    auto f8 = [](uint8_t x) {
        const int ax = x & 0x7f, e = (ax >> 3) & 0xf, m = ax & 7;
        const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
        return (x & 0x80) ? -v : v;
    };
    std::vector<double> rr((size_t) T * cols * dim);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < cols; ++c) {
            double ss = 0;
            for (int i = 0; i < dim; ++i) ss += f8(rows[((size_t) t * cols + c) * dim + i]) * f8(rows[((size_t) t * cols + c) * dim + i]);
            const double s = 1.0 / std::sqrt(ss / dim + eps);
            for (int i = 0; i < dim; ++i)
                rr[((size_t) t * cols + c) * dim + i] = f8(rows[((size_t) t * cols + c) * dim + i]) * s * ln[(size_t) c * dim + i] * valid[(size_t) t];
        }
    const double e1 = rel(host(r, rr.size()), rr);
    std::printf("  engram_rows: rel %.2e\n", e1);
    CHECK(e1 < 1e-6);
    {   // the rows' own scales (a table of per-row scaled codes), at the BF16 run's eps: values = codes * scale
        const float eps2 = 0.0078125f;
        std::vector<float> sc((size_t) T * cols);
        std::uniform_real_distribution<float> us(1e-5f, 3e-4f);
        for (float& v : sc) v = us(rng);
        float* dsc = dev(sc);
        hy4::k::engram_rows(drows, dvalid, T, cols, dim, dln, eps2, r, 0, dsc);
        std::vector<double> rs((size_t) T * cols * dim);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const size_t b = ((size_t) t * cols + c) * dim;
                const double sv = sc[(size_t) t * cols + c];
                double ss = 0;
                for (int i = 0; i < dim; ++i) ss += f8(rows[b + i]) * sv * f8(rows[b + i]) * sv;
                const double s = 1.0 / std::sqrt(ss / dim + eps2);
                for (int i = 0; i < dim; ++i) rs[b + i] = f8(rows[b + i]) * sv * s * ln[(size_t) c * dim + i] * valid[(size_t) t];
            }
        const double e1s = rel(host(r, rs.size()), rs);
        std::printf("  engram_rows (row scales, eps %g): rel %.2e\n", (double) eps2, e1s);
        CHECK(e1s < 1e-6);
        cudaFree(dsc);
    }
    // the mix
    auto x = randn((size_t) T * hc * E), kv = randn((size_t) T * (hc + 1) * E), kvb = randn((size_t) (hc + 1) * E, 0.1f),
         eg = randn((size_t) hc * E, 0.5f), gam = randn(E, 0.3f), hcs = randn((size_t) hc * E, 0.1f);
    float *dx = dev(x), *dkv = dev(kv), *dkvb = dev(kvb), *deg = dev(eg), *dgam = dev(gam), *dhcs = dev(hcs);
    hy4::k::engram_mix(dx, dkv, dkvb, T, hc, E, deg, dgam, dhcs, dvalid, eps, 0);
    std::vector<double> rx(x.begin(), x.end());
    for (int t = 0; t < T; ++t) {
        if (valid[(size_t) t] == 0.0f) continue;
        auto rms = [&](const double* v) {
            double ss = 0;
            for (int d = 0; d < E; ++d) ss += v[d] * v[d];
            return 1.0 / std::sqrt(ss / E + eps);
        };
        std::vector<double> key((size_t) (hc + 1) * E);
        for (int j = 0; j < (hc + 1) * E; ++j) key[(size_t) j] = (double) kv[(size_t) t * (hc + 1) * E + j] + kvb[(size_t) j];
        double gate[8];
        for (int s = 0; s < hc; ++s) {
            std::vector<double> xs(x.begin() + (long) ((size_t) t * hc + s) * E, x.begin() + (long) ((size_t) t * hc + s + 1) * E);
            const double rx2 = rms(xs.data()), rk = rms(key.data() + (size_t) s * E);
            double dot = 0;
            for (int d = 0; d < E; ++d) dot += xs[(size_t) d] * rx2 * key[(size_t) s * E + d] * rk * eg[(size_t) s * E + d];
            dot /= std::sqrt((double) E);
            const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
            gate[s] = sigm(dot < 0 ? -mag : mag);
        }
        const double rv = rms(key.data() + (size_t) hc * E);
        for (int d = 0; d < E; ++d) {
            const double sig = key[(size_t) hc * E + d] * rv * gam[(size_t) d];
            for (int s = 0; s < hc; ++s) rx[((size_t) t * hc + s) * E + d] += sig * (gate[s] + hcs[(size_t) s * E + d]);
        }
    }
    const double e2 = rel_delta(host(dx, rx.size()), rx, x);
    std::printf("  engram_mix: rel %.2e\n", e2);
    CHECK(e2 < 1e-6);
    cudaFree(drows);
    for (float* p : {dvalid, dln, r, dx, dkv, dkvb, deg, dgam, dhcs}) cudaFree(p);
}

// row_top: each row's largest value's first index (the host's walk), the value beside it; -1 for a row with a NaN or
// nothing above -inf - over a row's part (an offset i0, rows ld apart)
void test_row_top() {
    const int rows = 6, n = 13424, ld = 13440, i0 = 26848;
    std::vector<float> x = randn((size_t) rows * ld);
    // row 1: its largest value twice (the lower index wins), at a block-stride apart; row 2: equal values everywhere;
    // row 3: a NaN; row 4: all -inf; row 5: the largest in the last column
    x[(size_t) 1 * ld + 700] = 9.0f;
    x[(size_t) 1 * ld + 700 + 256] = 9.0f;
    x[(size_t) 1 * ld + 5000] = 9.0f;
    for (int i = 0; i < n; ++i) x[(size_t) 2 * ld + i] = 0.5f;
    x[(size_t) 3 * ld + 4321] = std::nanf("");
    for (int i = 0; i < n; ++i) x[(size_t) 4 * ld + i] = -INFINITY;
    x[(size_t) 5 * ld + n - 1] = 99.0f;
    float* dx = dev(x);
    float* dout = nullptr;
    cudaMalloc(&dout, sizeof(float) * 2 * rows);
    hy4::k::row_top(dx, rows, n, (size_t) ld, i0, dout, 0);
    const std::vector<float> out = host(dout, (size_t) 2 * rows);
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const float* row = x.data() + (size_t) r * ld;
        int b = 0;
        bool nan = false;
        for (int i = 0; i < n; ++i) {
            nan |= std::isnan(row[i]);
            if (row[i] > row[b]) b = i;
        }
        const bool none = nan || !(row[b] > -INFINITY);
        int id;
        std::memcpy(&id, &out[(size_t) 2 * r], 4);
        const int want = none ? -1 : i0 + b;
        if (id != want || (!none && out[(size_t) 2 * r + 1] != row[b])) {
            std::fprintf(stderr, "  row_top row %d: %d, the walk %d\n", r, id, want);
            ++bad;
        }
    }
    std::printf("  row_top: %d of %d rows as the walk (ties, a NaN, -inf)\n", rows - bad, rows);
    CHECK(bad == 0);
    cudaFree(dx);
    cudaFree(dout);
}

}  // namespace

// KV streaming: a VRAM ring with tags and every row in (mapped) host memory read as the cache with every row in VRAM -
// the rows themselves, the spans in order, the picked rows (side by side, and each once), the attention over them:
// the same bits, F16 rows and 8-bit rows
void test_kv_streaming() {
    const int n = 200, H = 32, KL = 512, R = 64, KR = KL + R, ring = 48, T = 5, ldk = 24;
    const float eps = 1e-5f, base = 1e4f, scale = 1.0f / 16.0f;
    auto kv = randn((size_t) n * KR), w = randn(KL, 0.2f), q = randn((size_t) T * H * KR), sink = randn(H);
    std::vector<int> all((size_t) n);
    std::iota(all.begin(), all.end(), 0);
    float *dkv = dev(kv), *dw = dev(w), *dq = dev(q), *dsink = dev(sink);
    int* dall = dev(all);
    // the keys: scattered positions, most of them out of the ring by the end (the newest 48 are in it)
    std::vector<int> kl((size_t) T * ldk, 0), nk(T);
    std::uniform_int_distribution<int> pick(0, n - 1);
    for (int t = 0; t < T; ++t) {
        std::vector<int> v;
        for (int k = 0; k < 16 + t; ++k) v.push_back(pick(rng));
        v.push_back(n - 1 - t);
        v.push_back(7);   // (a position every token picks)
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        nk[(size_t) t] = (int) v.size();
        for (size_t k = 0; k < v.size(); ++k) kl[(size_t) t * ldk + k] = v[k];
    }
    int *dk = dev(kl), *dnk = dev(nk);
    std::vector<int> lo(T), minus((size_t) n, -1);
    for (int t = 0; t < T; ++t) lo[(size_t) t] = t * ldk;
    int *dlo = dev(lo), *slot = dev(minus), *count, *list, *keys2;
    cudaMalloc(&count, sizeof(int));
    cudaMalloc(&list, sizeof(int) * T * ldk);
    cudaMalloc(&keys2, sizeof(int) * T * ldk);
    float *ws, *out;
    cudaMalloc(&ws, sizeof(float) * hy4::k::attn_ws_floats(T, H, KL, ldk));
    cudaMalloc(&out, sizeof(float) * T * H * KL);
    for (int q8 = 0; q8 < 2; ++q8) {
        const size_t rb = q8 ? hy4::k::kv_q8_row_bytes(KL, R) : (size_t) KR * 2;
        uint16_t *full, *rc, *hrows, *picked, *span, *span0;
        int* tag;
        cudaMalloc(&full, rb * n);
        cudaMalloc(&rc, rb * ring);
        cudaMalloc(&tag, sizeof(int) * ring);
        cudaMalloc(&picked, rb * T * ldk);
        cudaMalloc(&span, sizeof(uint16_t) * n * KR);
        cudaMalloc(&span0, sizeof(uint16_t) * n * KR);
        cudaMemset(tag, 0xff, sizeof(int) * ring);
        CHECK(cudaHostAlloc((void**) &hrows, rb * n, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        std::memset(hrows, 0x5a, rb * n);
        const hy4::k::KvHost hs{tag, hrows};
        hy4::k::kv_store(dkv, n, KL, R, dw, eps, dall, base, full, 0, 0, q8 != 0);
        for (int p0 = 0; p0 < n; p0 += 40)   // (windows of 40 positions: the ring of 48 wraps four times)
            hy4::k::kv_store(dkv + (size_t) p0 * KR, std::min(40, n - p0), KL, R, dw, eps, dall + p0, base, rc, ring, 0,
                             q8 != 0, hs);
        cudaDeviceSynchronize();
        const auto hf = host((const uint8_t*) full, rb * n);
        const bool rows_same = std::memcmp(hf.data(), hrows, rb * n) == 0;
        const auto tg = host(tag, (size_t) ring);
        bool tags_ok = true;
        for (int p = n - ring; p < n; ++p) tags_ok = tags_ok && tg[(size_t) (p % ring)] == p;
        // a span in order (the prompt path's dense read): [0, n) from the ring and the host = from the full cache
        if (q8) {
            hy4::k::kv_deq(rc, ring, KL, R, 0, n, span, 0, nullptr, 1, 0, hs);
            hy4::k::kv_deq(full, 0, KL, R, 0, n, span0, 0);
        } else {
            hy4::k::kv_gather(rc, ring, KR, 0, n, span, 0, nullptr, 1, 0, hs);
            hy4::k::kv_gather(full, 0, KR, 0, n, span0, 0);
        }
        const bool span_same = host(span, (size_t) n * KR) == host(span0, (size_t) n * KR);
        // the attention over the key list: the full cache's, the picked rows', the rows' picked once
        hy4::k::attention(dq, T, H, KL, R, full, 0, dk, ldk, nullptr, dnk, ldk, scale, dsink, ws, out, 0, q8 != 0);
        const auto o0 = host(out, (size_t) T * H * KL);
        hy4::k::kv_pick(rc, ring, rb, dk, ldk, dnk, T, picked, 0, hs);
        hy4::k::attention(dq, T, H, KL, R, picked, 0, nullptr, 0, dlo, dnk, ldk, scale, dsink, ws, out, 0, q8 != 0);
        const auto o1 = host(out, (size_t) T * H * KL);
        cudaMemset(picked, 0, rb * T * ldk);
        hy4::k::kv_pick_union(rc, ring, rb, dk, ldk, dnk, T, slot, count, list, keys2, picked, 0, hs);
        const int n_union = host(count, 1)[0];
        std::vector<int> seen;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < nk[(size_t) t]; ++k) seen.push_back(kl[(size_t) t * ldk + k]);
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        hy4::k::attention(dq, T, H, KL, R, picked, 0, keys2, ldk, nullptr, dnk, ldk, scale, dsink, ws, out, 0, q8 != 0);
        const auto o2 = host(out, (size_t) T * H * KL);
        const bool slot_clean = host(slot, (size_t) n) == minus;
        const bool a1 = std::memcmp(o0.data(), o1.data(), sizeof(float) * o0.size()) == 0;
        const bool a2 = std::memcmp(o0.data(), o2.data(), sizeof(float) * o0.size()) == 0;
        std::printf("  kv streaming, %s rows: host rows %s, tags %s, span %s, picked attention %s, union (%d rows of %zu "
                    "picks) %s, slots %s\n", q8 ? "8-bit" : "F16", rows_same ? "same" : "DIFFER", tags_ok ? "ok" : "BAD",
                    span_same ? "same" : "DIFFERS", a1 ? "same bits" : "DIFFERS", n_union, seen.size(),
                    a2 ? "same bits" : "DIFFERS", slot_clean ? "clean" : "LEFT");
        CHECK(rows_same && tags_ok && span_same && a1 && a2 && slot_clean && n_union == (int) seen.size());
        cudaFree(full);
        cudaFree(rc);
        cudaFree(tag);
        cudaFree(picked);
        cudaFree(span);
        cudaFree(span0);
        cudaFreeHost(hrows);
    }
    for (void* d : {(void*) dkv, (void*) dw, (void*) dq, (void*) dsink, (void*) dall, (void*) dk, (void*) dnk, (void*) dlo,
                    (void*) slot, (void*) count, (void*) list, (void*) keys2, (void*) ws, (void*) out})
        cudaFree(d);
}

// dfly_expand_keys: the GPU kernel matches hy4::dfly_keys on the host bit-for-bit across layers, rows, and edge cases.
// The second case is model-sized (picks spread over all 8 warps of the block, several per thread): its block scan
// is the one #1384 trapped on AMD.
void test_dfly_expand_keys(int maxk, int ldk, const int (&picks_per_layer)[4]) {
    const int n_layers = 4, W = 8, row = 3, T = 5;
    std::vector<int> snap_nk((size_t) n_layers * W, 0);
    std::vector<int> snap((size_t) n_layers * W * maxk, -1);
    std::uniform_int_distribution<int> pick(0, 50000);
    for (int l = 0; l < n_layers; ++l) {
        const int np = picks_per_layer[l];
        snap_nk[(size_t) l * W + row] = np;
        std::vector<int> v((size_t) np);
        for (int& x : v) x = pick(rng);
        // Include a few positions near typical pos values to exercise overlap with the recent tail [pos-7, pos+T-1]
        if (np >= 5) {
            v[0] = 0;
            v[1] = 4;
            v[2] = 998;
            v[3] = 1000;
            v[4] = 1002;
        }
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        snap_nk[(size_t) l * W + row] = (int) v.size();
        for (size_t i = 0; i < v.size(); ++i)
            snap[((size_t) l * W + row) * maxk + i] = v[i];
    }
    int *dsnap = dev(snap), *dsnap_nk = dev(snap_nk), *dkeys = nullptr, *dnk = nullptr;
    cudaMalloc(&dkeys, sizeof(int) * n_layers * W * ldk);
    cudaMalloc(&dnk, sizeof(int) * n_layers * W);
    int bad = 0;
    for (int pos : {0, 1, 7, 8, 9, 1000, 12345, 60000}) {
        cudaMemset(dkeys, 0xaa, sizeof(int) * n_layers * W * ldk);
        cudaMemset(dnk, 0xaa, sizeof(int) * n_layers * W);
        hy4::k::dfly_expand_keys(dsnap, dsnap_nk, n_layers, W, row, maxk, pos, T, dkeys, ldk, dnk, 0);
        const std::vector<int> gk = host(dkeys, (size_t) n_layers * W * ldk);
        const std::vector<int> gn = host(dnk, (size_t) n_layers * W);
        for (int l = 0; l < n_layers; ++l) {
            const int np = snap_nk[(size_t) l * W + row];
            std::vector<int> rk((size_t) W * ldk, -1), rn((size_t) W, 0);
            const int ok = hy4::dfly_keys(snap.data() + ((size_t) l * W + row) * maxk, np, pos, T, rk.data(), ldk,
                                          rn.data());
            CHECK(ok != 0);
            for (int r = 0; r < T; ++r) {
                const int gn_r = gn[(size_t) l * W + r];
                if (gn_r != rn[(size_t) r]) {
                    ++bad;
                    continue;
                }
                for (int i = 0; i < gn_r; ++i)
                    bad += gk[((size_t) l * W + r) * ldk + i] != rk[(size_t) r * ldk + i];
            }
        }
    }
    std::printf("  dfly_expand_keys: %d mismatches across %d positions x %d layers x %d rows (maxk %d)\n", bad, 8, n_layers, T,
                maxk);
    CHECK(bad == 0);
    for (int* p : {dsnap, dsnap_nk, dkeys, dnk}) cudaFree(p);
}

static void test_rms_reserve_graph_capture() {
    // #2053: rms_reserve() pre-allocates rms_wsum_buf() on the current device so rmsnorm(rows <= 32)
    // inside a ThreadLocal stream graph capture never triggers a lazy cudaMalloc.
    hy4::k::rms_reserve();
    constexpr int E = 2048;
    std::vector<float> hx(E), hw(E, 1.0f);
    for (int i = 0; i < E; ++i) hx[i] = 0.01f * (float) ((i % 17) - 8);
    float *dx = nullptr, *dw = nullptr, *dy = nullptr;
    cudaMalloc(&dx, E * sizeof(float));
    cudaMalloc(&dw, E * sizeof(float));
    cudaMalloc(&dy, E * sizeof(float));
    cudaMemcpy(dx, hx.data(), E * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), E * sizeof(float), cudaMemcpyHostToDevice);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    cudaGraph_t gr = nullptr;
    const cudaError_t e0 = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    if (e0 == cudaSuccess) {
        hy4::k::rmsnorm(dx, (size_t) E, 1, E, dw, 1e-6f, dy, (size_t) E, st);
        const cudaError_t e1 = cudaStreamEndCapture(st, &gr);
        CHECK(e1 == cudaSuccess && gr != nullptr);
        if (gr != nullptr) cudaGraphDestroy(gr);
    }
    cudaStreamDestroy(st);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    std::printf("  rms_reserve_graph_capture: ok\n");
}

// HY4_LEND's lent slots: group_experts / plan_experts with a lend table - a slot below n1 (the layer's n_res) is
// base + slot * stride, a lent one (>= n1) its table's entry lend[slot - n1] - against a host walk, through whichever
// of group_par2_kernel / group_par_kernel / group_kernel group_experts picks (HY4_GROUP_PAR2=0, HY4_GROUP_SERIAL: the
// ctest entries hy4_kernels_test_lend_par / _lend_serial); lend == nullptr byte for byte as the arguments left out
// (v1.1.86); eptr (the GPU fetch) over the table; who's entries left out; no slot map (slot = expert); 64-bit offsets
namespace lend {

using u64 = unsigned long long;

// group_experts' own choice: n_exp <= 1024 and T n_used <= 256 in every case here, so the environment alone decides
const char* group_kernel_name() {
    if (std::getenv("HY4_GROUP_SERIAL") != nullptr) return "group_kernel";
    const char* p = std::getenv("HY4_GROUP_PAR2");
    if (p != nullptr && p[0] == '0') return "group_par_kernel";
    return "group_par2_kernel";
}

// the address of slot s: the contract's slot_addr, written out here (not the header's)
u64 addr_of(u64 base, size_t stride, int s, const std::vector<u64>* lend, int n1) {
    if (lend != nullptr && s >= n1) return (*lend)[(size_t) (s - n1)];
    return base + (u64) s * (u64) stride;
}

struct Groups {
    int n = 0;
    std::vector<u64> ptr;
    std::vector<int> start, ent;
    std::vector<float> w;
};

// the host walk: entries by expert (ascending), then t 16 + j; left out: who's flag, else no blob in eptr, else no slot
Groups group_ref(const std::vector<int>& ids, int T, int n_used, int n_exp, u64 base, size_t stride,
                 const std::vector<int>* slot, std::vector<float> w, const std::vector<u64>* eptr,
                 const std::vector<int>* who, const std::vector<u64>* lend, int n1, int cap = 0) {
    auto out_of = [&](int i, int e) {
        return who ? (*who)[(size_t) i] != 0 : eptr ? (*eptr)[(size_t) e] == 0ull : slot && (*slot)[(size_t) e] < 0;
    };
    std::vector<std::vector<int>> by((size_t) n_exp);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < n_used; ++j) {
            const int i = t * n_used + j, e = ids[(size_t) i];
            if (out_of(i, e)) w[(size_t) i] = 0.0f;
            else by[(size_t) e].push_back(t * 16 + j);
        }
    Groups g;
    int off = 0;
    for (int e = 0; e < n_exp; ++e) {
        if (by[(size_t) e].empty()) continue;
        const int s = slot ? (*slot)[(size_t) e] : e;
        const u64 wp = eptr ? (*eptr)[(size_t) e] : addr_of(base, stride, s, lend, n1);
        const int c = (int) by[(size_t) e].size();
        const int ng = cap > 0 && c > cap ? (c + cap - 1) / cap : 1;
        for (int q = 0; q < ng; ++q) {
            g.ptr.push_back(wp);
            g.start.push_back(off + q * cap);
        }
        for (int x : by[(size_t) e]) g.ent.push_back(x);
        off += c;
    }
    g.start.push_back(off);
    g.n = (int) g.ptr.size();
    g.w = std::move(w);
    return g;
}

// a layer: n1 resident slots (0 .. n1 - 1) and n_lent lent ones (n1 .. n1 + n_lent - 1) shuffled over the experts,
// the rest the CPU lane's (-1); each lent slot's blob its own allocation (the table's entries, not base-relative)
struct Layer {
    int n_exp = 0, n1 = 0, n_lent = 0;
    size_t stride = 0;
    bool real = false;
    std::vector<int> slot;                          // expert -> slot
    std::vector<u64> table;                         // lent slot k -> its blob
    std::vector<int> resident, lent, outside;       // experts by kind
    int at_last_res = -1, at_first_lent = -1;       // the experts in slots n1 - 1 and n1 (the boundary)
    uint8_t* base = nullptr;                        // (null where only the arithmetic matters: a 30 GB span)
    std::vector<void*> blobs;
    int* d_slot = nullptr;
    u64* d_table = nullptr;
};

Layer make_layer(int n_exp, int n1, int n_lent, size_t stride, bool real) {
    Layer L;
    L.n_exp = n_exp;
    L.n1 = n1;
    L.n_lent = n_lent;
    L.stride = stride;
    L.real = real;
    std::vector<int> perm((size_t) n_exp);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    L.slot.assign((size_t) n_exp, -1);
    for (int s = 0; s < n1 + n_lent; ++s) L.slot[(size_t) perm[(size_t) s]] = s;
    for (int e = 0; e < n_exp; ++e) {
        const int s = L.slot[(size_t) e];
        (s < 0 ? L.outside : s < n1 ? L.resident : L.lent).push_back(e);
        if (n1 > 0 && s == n1 - 1) L.at_last_res = e;
        if (s == n1) L.at_first_lent = e;
    }
    if (real) {
        cudaMalloc((void**) &L.base, std::max<size_t>(1, (size_t) n1) * stride);
        for (int k = 0; k < n_lent; ++k) {
            void* p = nullptr;
            cudaMalloc(&p, stride);
            L.blobs.push_back(p);
            L.table.push_back((u64) (uintptr_t) p);
        }
    } else {
        L.base = reinterpret_cast<uint8_t*>((uintptr_t) 0x7f0000000000ull);   // (never read: addresses only)
        for (int k = 0; k < n_lent; ++k) L.table.push_back(0x7e0000000000ull + (u64) (n_lent - k) * 0x10000ull);
    }
    L.d_slot = dev(L.slot);
    L.d_table = dev(L.table);
    return L;
}
void free_layer(Layer& L) {
    if (L.real) cudaFree(L.base);
    for (void* p : L.blobs) cudaFree(p);
    cudaFree(L.d_slot);
    cudaFree(L.d_table);
}

// T tokens' n_used distinct experts each: every token one resident and one lent at least, token 0 the two at the
// boundary (slots n1 - 1 and n1), the rest from every kind
std::vector<int> make_ids(const Layer& L, int T, int n_used) {
    std::vector<int> ids((size_t) T * n_used);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        auto add = [&](int e) {
            if (e >= 0 && (int) pick.size() < n_used && std::find(pick.begin(), pick.end(), e) == pick.end())
                pick.push_back(e);
        };
        if (t == 0) {
            add(L.at_last_res);
            add(L.at_first_lent);
        }
        if (!L.resident.empty()) add(L.resident[rng() % L.resident.size()]);
        if (!L.lent.empty()) add(L.lent[rng() % L.lent.size()]);
        if (!L.outside.empty()) add(L.outside[rng() % L.outside.size()]);
        while ((int) pick.size() < n_used) add((int) (rng() % (unsigned) L.n_exp));
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int j = 0; j < n_used; ++j) ids[(size_t) t * n_used + j] = pick[(size_t) j];
    }
    return ids;
}

// the device outputs of one call, every byte of the buffers (a fill first, so stray writes show)
struct GroupOut {
    std::vector<u64> ptr;
    std::vector<int> start, ent, n;
    std::vector<float> w;
};
struct GroupBufs {
    u64* ptr = nullptr;
    int *start = nullptr, *ent = nullptr, *n = nullptr;
    float* w = nullptr;
    int n_exp = 0, n_ent = 0;
};
GroupBufs group_bufs(int n_exp, int n_ent) {
    GroupBufs b;
    b.n_exp = n_exp;
    b.n_ent = n_ent;
    cudaMalloc(&b.ptr, sizeof(u64) * (n_exp + n_ent + 1));
    cudaMalloc(&b.start, sizeof(int) * (n_exp + n_ent + 2));
    cudaMalloc(&b.ent, sizeof(int) * (n_ent + 1));
    cudaMalloc(&b.n, sizeof(int));
    cudaMalloc(&b.w, sizeof(float) * n_ent);
    return b;
}
void free_bufs(GroupBufs& b) {
    for (void* p : {(void*) b.ptr, (void*) b.start, (void*) b.ent, (void*) b.n, (void*) b.w}) cudaFree(p);
}
void group_fill(const GroupBufs& b, const std::vector<float>& w) {
    cudaMemset(b.ptr, 0xab, sizeof(u64) * (b.n_exp + b.n_ent + 1));
    cudaMemset(b.start, 0xab, sizeof(int) * (b.n_exp + b.n_ent + 2));
    cudaMemset(b.ent, 0xab, sizeof(int) * (b.n_ent + 1));
    cudaMemset(b.n, 0xab, sizeof(int));
    cudaMemcpy(b.w, w.data(), sizeof(float) * w.size(), cudaMemcpyHostToDevice);
}
GroupOut group_read(const GroupBufs& b) {
    GroupOut o;
    o.ptr = host(b.ptr, (size_t) b.n_exp + (size_t) b.n_ent + 1);
    o.start = host(b.start, (size_t) b.n_exp + (size_t) b.n_ent + 2);
    o.ent = host(b.ent, (size_t) b.n_ent + 1);
    o.n = host(b.n, 1);
    o.w = host(b.w, (size_t) b.n_ent);
    return o;
}
bool same_bytes(const GroupOut& a, const GroupOut& b) {
    return a.ptr == b.ptr && a.start == b.start && a.ent == b.ent && a.n == b.n &&
           std::memcmp(a.w.data(), b.w.data(), sizeof(float) * a.w.size()) == 0;
}
// the call's groups as the walk's: count, addresses, starts, entries, weights (bit for bit)
int group_diff(const GroupOut& o, const Groups& r, const char* what) {
    int bad = 0;
    if (o.n[0] != r.n) {
        std::fprintf(stderr, "  %s: %d groups, the walk %d\n", what, o.n[0], r.n);
        return 1;
    }
    for (int g = 0; g < r.n; ++g)
        if (o.ptr[(size_t) g] != r.ptr[(size_t) g]) {
            if (bad < 4)
                std::fprintf(stderr, "  %s: group %d at %#llx, the walk %#llx\n", what, g, o.ptr[(size_t) g],
                             r.ptr[(size_t) g]);
            ++bad;
        }
    for (int g = 0; g <= r.n; ++g) bad += o.start[(size_t) g] != r.start[(size_t) g];
    for (size_t i = 0; i < r.ent.size(); ++i) bad += o.ent[i] != r.ent[i];
    bad += std::memcmp(o.w.data(), r.w.data(), sizeof(float) * r.w.size()) != 0;
    if (bad) std::fprintf(stderr, "  %s: %d differences from the walk\n", what, bad);
    return bad;
}

struct Case {
    int T, n_used, n_exp, n1, n_lent;
    size_t stride;
    bool real;   // (real allocations; else a fake base and table: a 50 MB stride, slots past 600)
};

int run_group_case(const Case& c) {
    Layer L = make_layer(c.n_exp, c.n1, c.n_lent, c.stride, c.real);
    const int n_ent = c.T * c.n_used;
    const std::vector<int> ids = make_ids(L, c.T, c.n_used);
    std::vector<float> w((size_t) n_ent);
    for (float& x : w) x = 0.25f + (float) (rng() % 1000) / 1000.0f;
    int* d_ids = dev(ids);
    GroupBufs b = group_bufs(c.n_exp, n_ent);
    const u64 base = (u64) (uintptr_t) L.base;
    int bad = 0;
    char what[160];
    std::snprintf(what, sizeof what, "group_experts T %d n_used %d n_exp %d n1 %d lent %d stride %zu", c.T, c.n_used,
                  c.n_exp, c.n1, c.n_lent, c.stride);
    // the lend table: slots >= n1 through it
    group_fill(b, w);
    hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start, b.ent, b.n, 0, L.d_slot,
                          b.w, nullptr, nullptr, 0, L.d_table, c.n1);
    const GroupOut lent = group_read(b);
    bad += group_diff(lent, group_ref(ids, c.T, c.n_used, c.n_exp, base, c.stride, &L.slot, w, nullptr, nullptr,
                                      &L.table, c.n1), what);
    // capped grouping (cap = 8, as experts_token calls for T > 8): split lent experts must also resolve through lend table
    if (c.T > 8) {
        group_fill(b, w);
        const bool capped = hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start,
                                                  b.ent, b.n, 0, L.d_slot, b.w, nullptr, nullptr, 8, L.d_table, c.n1);
        bad += group_diff(group_read(b), group_ref(ids, c.T, c.n_used, c.n_exp, base, c.stride, &L.slot, w, nullptr,
                                                   nullptr, &L.table, c.n1, capped ? 8 : 0), what);
    }
    {   // every group's address: a resident slot's inside the base's span, a lent one's its blob
        int wrong = 0, n_res = 0, n_lent = 0;
        for (int g = 0; g < lent.n[0]; ++g) {
            const int e0 = lent.ent[(size_t) lent.start[(size_t) g]];
            const int e = ids[(size_t) (e0 / 16) * c.n_used + e0 % 16];
            const int s = L.slot[(size_t) e];
            if (s < c.n1) {
                ++n_res;
                wrong += lent.ptr[(size_t) g] != base + (u64) s * c.stride;
            } else {
                ++n_lent;
                wrong += lent.ptr[(size_t) g] != L.table[(size_t) (s - c.n1)];
            }
        }
        bad += wrong;
        if (n_lent == 0 || (c.n1 > 0 && n_res == 0)) {
            std::fprintf(stderr, "  %s: %d resident and %d lent groups (both wanted)\n", what, n_res, n_lent);
            ++bad;
        }
    }
    // lend == nullptr (any n1): byte for byte the call without the two arguments, and v1.1.86's addresses
    group_fill(b, w);
    hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start, b.ent, b.n, 0, L.d_slot,
                          b.w, nullptr, nullptr);
    const GroupOut v86 = group_read(b);
    for (int n1 : {0, c.n1}) {
        group_fill(b, w);
        hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start, b.ent, b.n, 0, L.d_slot,
                              b.w, nullptr, nullptr, 0, nullptr, n1);
        if (!same_bytes(group_read(b), v86)) {
            std::fprintf(stderr, "  %s: lend nullptr (n1 %d) not the call without it\n", what, n1);
            ++bad;
        }
    }
    bad += group_diff(v86, group_ref(ids, c.T, c.n_used, c.n_exp, base, c.stride, &L.slot, w, nullptr, nullptr,
                                     nullptr, 0), what);
    // eptr (the GPU fetch) wins over the table: every group at eptr[e], an expert without a blob left out
    {
        std::vector<u64> eptr((size_t) c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) eptr[(size_t) e] = rng() % 5 == 0 ? 0ull : 0x6d0000000000ull + (u64) e * 64;
        u64* d_eptr = dev(eptr);
        group_fill(b, w);
        hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start, b.ent, b.n, 0, L.d_slot,
                              b.w, d_eptr, nullptr, 0, L.d_table, c.n1);
        bad += group_diff(group_read(b), group_ref(ids, c.T, c.n_used, c.n_exp, base, c.stride, &L.slot, w, &eptr,
                                                   nullptr, &L.table, c.n1), what);
        cudaFree(d_eptr);
    }
    // who (the CPU lane's entries by token): those left out, the rest through the slot map and the table
    {
        std::vector<int> who((size_t) n_ent);
        for (int& x : who) x = rng() % 4 == 0;
        int* d_who = dev(who);
        group_fill(b, w);
        hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start, b.ent, b.n, 0, L.d_slot,
                              b.w, nullptr, d_who, 0, L.d_table, c.n1);
        bad += group_diff(group_read(b), group_ref(ids, c.T, c.n_used, c.n_exp, base, c.stride, &L.slot, w, nullptr,
                                                   &who, &L.table, c.n1), what);
        cudaFree(d_who);
    }
    // no slot map (slot = expert): experts >= n1 through the table too
    if (c.real) {
        std::vector<u64> table((size_t) (c.n_exp - c.n1));
        for (size_t k = 0; k < table.size(); ++k) table[k] = 0x7c0000000000ull + (u64) k * 0x2000ull;
        u64* d_t = dev(table);
        group_fill(b, w);
        hy4::k::group_experts(d_ids, c.T, c.n_used, c.n_exp, L.base, c.stride, b.ptr, b.start, b.ent, b.n, 0, nullptr,
                              b.w, nullptr, nullptr, 0, d_t, c.n1);
        bad += group_diff(group_read(b), group_ref(ids, c.T, c.n_used, c.n_exp, base, c.stride, nullptr, w, nullptr,
                                                   nullptr, &table, c.n1), what);
        cudaFree(d_t);
    }
    free_bufs(b);
    cudaFree(d_ids);
    free_layer(L);
    return bad;
}

// plan_experts (a token's own): plan[j] = the slot's address, 0 and its weight zeroed for the CPU lane's
int run_plan_case(const Case& c) {
    Layer L = make_layer(c.n_exp, c.n1, c.n_lent, c.stride, c.real);
    const std::vector<int> ids = make_ids(L, 1, c.n_used);
    std::vector<float> w((size_t) c.n_used);
    for (float& x : w) x = 0.25f + (float) (rng() % 1000) / 1000.0f;
    int* d_ids = dev(ids);
    u64* d_plan = nullptr;
    float* d_w = nullptr;
    cudaMalloc(&d_plan, sizeof(u64) * 32);
    cudaMalloc(&d_w, sizeof(float) * c.n_used);
    const u64 base = (u64) (uintptr_t) L.base;
    auto run = [&](const int* slot, const u64* eptr, const int* who, const u64* table, int n1, bool args) {
        cudaMemset(d_plan, 0xab, sizeof(u64) * 32);
        cudaMemcpy(d_w, w.data(), sizeof(float) * w.size(), cudaMemcpyHostToDevice);
        if (args)
            hy4::k::plan_experts(d_ids, c.n_used, L.base, c.stride, d_plan, 0, slot, d_w, eptr, who, table, n1);
        else
            hy4::k::plan_experts(d_ids, c.n_used, L.base, c.stride, d_plan, 0, slot, d_w, eptr, who);
        return std::make_pair(host(d_plan, 32), host(d_w, (size_t) c.n_used));
    };
    // the walk: eptr first (who's flag or no blob: 0), else the slot (slot map or the expert itself) through the table
    auto ref = [&](const std::vector<int>* slot, const std::vector<u64>* eptr, const std::vector<int>* who,
                   const std::vector<u64>* table, int n1) {
        std::vector<u64> plan((size_t) 32, 0xababababababababull);
        std::vector<float> rw = w;
        for (int j = 0; j < c.n_used; ++j) {
            const int e = ids[(size_t) j];
            if (eptr) {
                plan[(size_t) j] = who && (*who)[(size_t) j] != 0 ? 0ull : (*eptr)[(size_t) e];
                if (plan[(size_t) j] == 0ull) rw[(size_t) j] = 0.0f;
                continue;
            }
            const int s = slot ? (*slot)[(size_t) e] : e;
            plan[(size_t) j] = s >= 0 ? addr_of(base, c.stride, s, table, n1) : 0ull;
            if (s < 0) rw[(size_t) j] = 0.0f;
        }
        return std::make_pair(plan, rw);
    };
    auto same = [&](const std::pair<std::vector<u64>, std::vector<float>>& a,
                    const std::pair<std::vector<u64>, std::vector<float>>& b) {
        return a.first == b.first && std::memcmp(a.second.data(), b.second.data(), sizeof(float) * w.size()) == 0;
    };
    int bad = 0;
    // the table
    const auto lent = run(L.d_slot, nullptr, nullptr, L.d_table, c.n1, true);
    bad += !same(lent, ref(&L.slot, nullptr, nullptr, &L.table, c.n1));
    {   // the boundary pair (token 0's first picks): slot n1 - 1 at base + (n1 - 1) stride, slot n1 at lend[0]
        for (int j = 0; j < c.n_used; ++j) {
            const int s = L.slot[(size_t) ids[(size_t) j]];
            if (c.n1 > 0 && s == c.n1 - 1) bad += lent.first[(size_t) j] != base + (u64) (c.n1 - 1) * c.stride;
            if (s == c.n1) bad += lent.first[(size_t) j] != L.table[0];
        }
    }
    // lend == nullptr: the call without the arguments, byte for byte, and v1.1.86's addresses
    const auto v86 = run(L.d_slot, nullptr, nullptr, nullptr, 0, false);
    bad += !same(run(L.d_slot, nullptr, nullptr, nullptr, c.n1, true), v86);
    bad += !same(run(L.d_slot, nullptr, nullptr, nullptr, 0, true), v86);
    bad += !same(v86, ref(&L.slot, nullptr, nullptr, nullptr, 0));
    {   // eptr wins (who's flags: 0)
        std::vector<u64> eptr((size_t) c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) eptr[(size_t) e] = rng() % 5 == 0 ? 0ull : 0x6d0000000000ull + (u64) e * 64;
        std::vector<int> who((size_t) c.n_used);
        for (int& x : who) x = rng() % 4 == 0;
        u64* d_eptr = dev(eptr);
        int* d_who = dev(who);
        bad += !same(run(L.d_slot, d_eptr, nullptr, L.d_table, c.n1, true),
                     ref(&L.slot, &eptr, nullptr, &L.table, c.n1));
        bad += !same(run(L.d_slot, d_eptr, d_who, L.d_table, c.n1, true), ref(&L.slot, &eptr, &who, &L.table, c.n1));
        cudaFree(d_eptr);
        cudaFree(d_who);
    }
    if (c.real) {   // no slot map: experts >= n1 through the table
        std::vector<u64> table((size_t) (c.n_exp - c.n1));
        for (size_t k = 0; k < table.size(); ++k) table[k] = 0x7c0000000000ull + (u64) k * 0x2000ull;
        u64* d_t = dev(table);
        bad += !same(run(nullptr, nullptr, nullptr, d_t, c.n1, true), ref(nullptr, nullptr, nullptr, &table, c.n1));
        cudaFree(d_t);
    }
    if (bad)
        std::fprintf(stderr, "  plan_experts n_used %d n_exp %d n1 %d lent %d stride %zu: %d differences\n", c.n_used,
                     c.n_exp, c.n1, c.n_lent, c.stride, bad);
    cudaFree(d_ids);
    cudaFree(d_plan);
    cudaFree(d_w);
    free_layer(L);
    return bad;
}

}  // namespace lend

void test_lend_slots() {
    const size_t big = 50ull * 1024 * 1024 + 4096;   // (a ~50 MB expert: slot 600 is 30 GB past the base)
    const lend::Case cases[] = {
        {1, 8, 256, 96, 40, 4352, true},     // a decode token
        {5, 8, 384, 200, 64, 4352, true},    // a short window
        {16, 16, 1024, 512, 300, 4352, true},   // the largest window (256 entries, 1024 experts)
        {4, 16, 64, 1, 30, 640, true},       // one resident slot
        {3, 6, 128, 0, 100, 640, true},      // every slot lent (n1 0)
        {8, 8, 1024, 650, 120, big, false},  // 64-bit: resident slots past 600 at a 50 MB stride
    };
    int bad = 0, n = 0;
    for (const lend::Case& c : cases) {
        for (int r = 0; r < 3; ++r) {   // (three draws of the slot map and the picks)
            bad += lend::run_group_case(c);
            ++n;
        }
    }
    const lend::Case plans[] = {
        {1, 8, 256, 96, 40, 4352, true},
        {1, 16, 1024, 512, 300, 4352, true},
        {1, 32, 384, 100, 150, 640, true},   // (plan_kernel's whole block)
        {1, 6, 128, 0, 100, 640, true},
        {1, 8, 1024, 650, 120, big, false},
    };
    for (const lend::Case& c : plans)
        for (int r = 0; r < 3; ++r) {
            bad += lend::run_plan_case(c);
            ++n;
        }
    std::printf("  lent slots: %d differences over %d draws (group_experts -> %s, plan_experts -> plan_kernel)\n", bad,
                n, lend::group_kernel_name());
    CHECK(bad == 0);
}

static float f16_normal_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (uint32_t) ((h >> 10) & 0x1fu);
    const uint32_t m = (uint32_t) (h & 0x3ffu);
    const uint32_t u = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

#if defined(MAYA_USE_HIP)
// A chunk's head-major rows made a sub-batch at a time, the last under the WMMA kernel's 128 rows (attn_prompt's o):
// each piece in its own tokens of every head, the row padding untouched
void test_pack_heads_pieces() {
    const int H = 16, K = 512, T = 68, ldd = K + 64;
    std::vector<uint16_t> x((size_t) T * H * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (uint16_t) (i * 40503u >> 7);
    std::vector<float> xf((size_t) T * H * K);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = (float) ((int) (i % 2039) - 1019);   // (whole numbers: F16 holds them)
    uint16_t* dx = dev(x);
    float* dxf = dev(xf);
    for (const bool f16 : {true, false}) {
        uint16_t* whole = dev(std::vector<uint16_t>((size_t) H * T * ldd, 0x1234));
        uint16_t* parts = dev(std::vector<uint16_t>((size_t) H * T * ldd, 0x1234));
        const auto at = [&](int t) {
            return f16 ? (const void*) (dx + (size_t) t * H * K) : (const void*) (dxf + (size_t) t * H * K);
        };
        hy4::k::pack_heads_f16(at(0), f16, (size_t) H * K, K, T, H, K, whole, ldd, nullptr);
        for (const auto& [t0, n] : {std::pair<int, int>{64, 4}, {0, 64}})
            hy4::k::pack_heads_f16(at(t0), f16, (size_t) H * K, K, n, H, K, parts, ldd, nullptr, T, t0);
        const std::vector<uint16_t> a = host(whole, (size_t) H * T * ldd), b = host(parts, (size_t) H * T * ldd);
        CHECK(a == b);
        bool right = true;
        for (int h = 0; f16 && h < H; ++h)
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < ldd; ++c)
                    right = right && b[((size_t) h * T + t) * ldd + c] ==
                                         (c < K ? x[((size_t) t * H + h) * K + c] : (uint16_t) 0x1234);
        CHECK(right);
        cudaFree(whole);
        cudaFree(parts);
    }
    cudaFree(dx);
    cudaFree(dxf);
}
#endif

void test_large_grid_y() {
    // Regression test for #2218: gridDim.y > 65535 (T = 1094, H = 64 -> 70016 rows) in f16_to_f32_2d and q8_heads.
    const int T = 1094, H = 64, rows = T * H;   // 70016 > 65535
    const int check_rows[] = {0, 65534, 65535, rows - 1};
    const int err0 = hy4::k::errors();

    // 1. f16_to_f32_2d with non-packed stride ldy > N
    {
        const int N = 64;
        const size_t ldy = 96;
        std::vector<uint16_t> h_src((size_t) rows * N);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < N; ++c) {
                const uint32_t sign = ((uint32_t) (r + c) & 1u) << 15;
                const uint32_t exp = (uint32_t) (10 + ((r * 7 + c * 3) % 10));   // normal half exponent in [10..19]
                const uint32_t mant = (uint32_t) ((r * 131 + c * 17) & 0x3ff);
                h_src[(size_t) r * N + c] = (uint16_t) (sign | (exp << 10) | mant);
            }
        }
        uint16_t* d_src = dev(h_src);
        std::vector<float> h_zero((size_t) rows * ldy, -12345.0f);
        float* d_dst = dev(h_zero);
        hy4::k::f16_to_f32_2d(d_src, d_dst, ldy, rows, N, nullptr);
        std::vector<float> h_dst = host(d_dst, (size_t) rows * ldy);
        int bad = 0;
        for (int r : check_rows) {
            for (int c = 0; c < N; ++c) {
                const float want = f16_normal_to_f32_host(h_src[(size_t) r * N + c]);
                const float got = h_dst[(size_t) r * ldy + c];
                uint32_t wb = 0, gb = 0;
                std::memcpy(&wb, &want, 4);
                std::memcpy(&gb, &got, 4);
                if (wb != gb) ++bad;
            }
            for (size_t c = (size_t) N; c < ldy; ++c) {
                if (h_dst[(size_t) r * ldy + c] != -12345.0f) ++bad;
            }
        }
        cudaFree(d_src);
        cudaFree(d_dst);
        std::printf("  f16_to_f32_2d (%d rows > 65535): %d bit mismatches\n", rows, bad);
        CHECK(bad == 0);
        CHECK(hy4::k::errors() == err0);
    }

    // 2. q8_heads with T * H = 70016 > 65535
    {
        const int K = 64;
        const size_t ldh = (size_t) K, ldt = (size_t) H * ldh;
        std::vector<float> h_x((size_t) T * ldt);
        // Pick exact power-of-two block scales so am/127 and v/sc are exact integers with zero rounding ties.
        auto block_scale = [](int r, int b) -> float {
            const float scales[4] = {0.0625f, 0.125f, 0.25f, 0.5f};
            return scales[(r + b) & 3];
        };
        auto block_code = [](int r, int b, int lane) -> int8_t {
            if (lane == 0) return (int8_t) ((r & 1) ? -127 : 127);
            const int v = ((r * 19 + b * 7 + lane * 11) % 253) - 126;
            return (int8_t) v;
        };
        for (int r = 0; r < rows; ++r) {
            const int h = r / T, t = r % T;
            for (int b = 0; b < K / 32; ++b) {
                const float sc = block_scale(r, b);
                for (int lane = 0; lane < 32; ++lane) {
                    h_x[(size_t) t * ldt + (size_t) h * ldh + (size_t) b * 32 + lane] =
                        (float) block_code(r, b, lane) * sc;
                }
            }
        }
        float* d_x = dev(h_x);
        int8_t* d_q = nullptr;
        float* d_d = nullptr;
        cudaMalloc(&d_q, (size_t) rows * K);
        cudaMalloc(&d_d, (size_t) rows * (K / 32) * sizeof(float));
        cudaMemset(d_q, 0x5a, (size_t) rows * K);
        cudaMemset(d_d, 0, (size_t) rows * (K / 32) * sizeof(float));
        hy4::k::q8_heads(d_x, ldt, ldh, T, H, K, d_q, d_d, nullptr);
        std::vector<int8_t> h_q = host(d_q, (size_t) rows * K);
        std::vector<float> h_d = host(d_d, (size_t) rows * (K / 32));
        int bad_q = 0, bad_d = 0;
        for (int r : check_rows) {
            for (int b = 0; b < K / 32; ++b) {
                const float want_sc = block_scale(r, b);
                const float got_sc = h_d[(size_t) r * (K / 32) + b];
                uint32_t wb = 0, gb = 0;
                std::memcpy(&wb, &want_sc, 4);
                std::memcpy(&gb, &got_sc, 4);
                if (wb != gb) ++bad_d;
                for (int lane = 0; lane < 32; ++lane) {
                    const int8_t want_q = block_code(r, b, lane);
                    const int8_t got_q = h_q[(size_t) r * K + (size_t) b * 32 + lane];
                    if (want_q != got_q) ++bad_q;
                }
            }
        }
        cudaFree(d_x);
        cudaFree(d_q);
        cudaFree(d_d);
        std::printf("  q8_heads (T=%d H=%d -> %d rows > 65535): %d code mismatches, %d scale mismatches\n", T, H, rows,
                    bad_q, bad_d);
        CHECK(bad_q == 0);
        CHECK(bad_d == 0);
        CHECK(hy4::k::errors() == err0);
    }
}

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("hy4_kernels_test: no GPU, skipped\n");
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "lend") == 0) {   // (the lent slots alone: the ctest entries per group kernel)
        test_lend_slots();
        CHECK(hy4::k::errors() == 0);
        std::printf("hy4_kernels_test lend: %s\n", fails ? "FAILED" : "ok");
        return fails ? 1 : 0;
    }
    test_rms_reserve_graph_capture();
    test_hc();
    test_attention();
    test_kv_streaming();
    test_router();
    test_indexer();
    test_engram();
    test_row_top();
    test_dfly_expand_keys(200, 256, {180, 0, 5, 195});
    test_dfly_expand_keys(2112, 2176, {2100, 1, 700, 1333});
    test_lend_slots();
    test_large_grid_y();
#if defined(MAYA_USE_HIP)
    test_pack_heads_pieces();
#endif
    CHECK(hy4::k::errors() == 0);
    std::printf("hy4_kernels_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
