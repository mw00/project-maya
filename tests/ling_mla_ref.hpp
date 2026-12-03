// tests/ling_mla_ref.hpp - double-precision host reference of maya-ling's MLA decode attention (ling::k::mla_dec_wmma)
// for tests/ling_kernels_test.cu and tests/ling_mla_dec_bench.cu, and of the prefill attention (mla_pf_row) for
// tests/ling_mla_pf_bench.cu.  The operands are what the kernels compute with: the
// query rounded to FP16, the cache's FP16 entries (or the INT8 records unpacked to FP16 as the kernels do); the rest
// (scores, softmax, P.V) in double, so the difference to a kernel is that kernel's own rounding.
#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ling_mla_ref {

constexpr int kH = 32, kKL = 512, kR = 64, kRec = 544;   // heads, latent, rope, INT8 record bytes

inline double h2d(__half h) { return (double) __half2float(h); }
inline double rn16(float x) { return h2d(__float2half_rn(x)); }

// Cache entry k unpacked to the kernels' FP16 values (576: latent then rope)
inline void unpack_row(const void* lat, int q8, const __half* kpe, int k, double* out) {
    if (q8 != 0) {
        const uint8_t* rec = (const uint8_t*) lat + (size_t) k * kRec;
        for (int c = 0; c < kKL; ++c) {
            __half sc;
            std::memcpy(&sc, rec + kKL + (c / 32) * 2, 2);
            out[c] = rn16((float) (int8_t) rec[c] * __half2float(sc));
        }
    } else {
        const __half* row = (const __half*) lat + (size_t) k * kKL;
        for (int c = 0; c < kKL; ++c) out[c] = h2d(row[c]);
    }
    for (int c = 0; c < kR; ++c) out[kKL + c] = h2d(kpe[(size_t) k * kR + c]);
}

// ctx[T][32][512] for rows t = 0..T-1 of a window: row t attends to entries k_start .. n - (T-1-t) - 1
inline void mla_dec(const float* q_abs, const float* q, int q_stride, int q_pe_off, const void* lat, int q8,
                    const __half* kpe, int n, int T, int k_start, float scale, std::vector<double>& ctx) {
    ctx.assign((size_t) T * kH * kKL, 0.0);
    const int n_max = n - k_start;
    if (n_max <= 0) return;
    std::vector<double> kv((size_t) n_max * (kKL + kR));
    for (int k = 0; k < n_max; ++k) unpack_row(lat, q8, kpe, k_start + k, &kv[(size_t) k * (kKL + kR)]);
    std::vector<double> qh(kKL + kR), sc(n_max);
    for (int t = 0; t < T; ++t) {
        const int nr = n - (T - 1 - t) - k_start;
        if (nr <= 0) continue;
        for (int h = 0; h < kH; ++h) {
            for (int c = 0; c < kKL; ++c) qh[c] = rn16(q_abs[((size_t) t * kH + h) * kKL + c]);
            for (int c = 0; c < kR; ++c) qh[kKL + c] = rn16(q[((size_t) t * kH + h) * q_stride + q_pe_off + c]);
            double mx = -INFINITY;
            for (int k = 0; k < nr; ++k) {
                const double* r = &kv[(size_t) k * (kKL + kR)];
                double d = 0.0;
                for (int c = 0; c < kKL + kR; ++c) d += qh[c] * r[c];
                sc[k] = d * (double) scale;
                mx = std::max(mx, sc[k]);
            }
            double sum = 0.0;
            for (int k = 0; k < nr; ++k) {
                sc[k] = std::exp(sc[k] - mx);
                sum += sc[k];
            }
            double* o = &ctx[((size_t) t * kH + h) * kKL];
            for (int k = 0; k < nr; ++k) {
                const double p = sc[k] / sum;
                const double* r = &kv[(size_t) k * (kKL + kR)];
                for (int c = 0; c < kKL; ++c) o[c] += p * r[c];
            }
        }
    }
}

// The prefill's unabsorbed attention (Model::mla_prefill, cuBLAS path and LING_MLA_PF=2/3) for one head and row at
// absolute position pos (causal: keys 0..pos), in double on the FP16 operands the kernels use: qn [128] / qp [64] the
// row's query, kn [n][128] the expanded K_nope, kpe [n][64], v [n][128] the expanded V (rows of the head; kpe shared
// by the heads); o [128] = softmax(scale * (qn . kn + qp . kpe)) . v.  sc: scratch of >= pos + 1
inline void mla_pf_row(const __half* qn, const __half* qp, const __half* kn, const __half* kpe, const __half* v, int pos,
                       double scale, double* o, std::vector<double>& sc) {
    constexpr int QN = 128, R = 64, VH = 128;
    const int n = pos + 1;
    if ((int) sc.size() < n) sc.resize((size_t) n);
    double mx = -INFINITY;
    for (int j = 0; j < n; ++j) {
        double a = 0.0;
        for (int d = 0; d < QN; ++d) a += h2d(qn[d]) * h2d(kn[(size_t) j * QN + d]);
        for (int d = 0; d < R; ++d) a += h2d(qp[d]) * h2d(kpe[(size_t) j * R + d]);
        sc[(size_t) j] = a * scale;
        mx = std::max(mx, sc[(size_t) j]);
    }
    double z = 0.0;
    for (int j = 0; j < n; ++j) z += std::exp(sc[(size_t) j] - mx);
    for (int d = 0; d < VH; ++d) o[d] = 0.0;
    for (int j = 0; j < n; ++j) {
        const double p = std::exp(sc[(size_t) j] - mx) / z;
        for (int d = 0; d < VH; ++d) o[d] += p * h2d(v[(size_t) j * VH + d]);
    }
}

// max |a - ref| / max(|ref|_max, tiny): one number per comparison, relative to the context's scale
inline double max_rel(const float* a, const std::vector<double>& ref) {
    double mx = 0.0, ref_mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::max(mx, std::fabs((double) a[i] - ref[i]));
        ref_mx = std::max(ref_mx, std::fabs(ref[i]));
    }
    return mx / std::max(ref_mx, 1e-30);
}

// Synthetic cache and queries (FP16 and INT8 records with sane scales); fixed seeds
struct Inputs {
    int n = 0, T = 0, q_stride = 192, q_pe_off = 128;
    std::vector<float> q_abs, q;
    std::vector<__half> lat16, kpe;
    std::vector<uint8_t> lat8;
};

inline uint32_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (s >> 33);
}
inline float urand(uint64_t& s, float a) { return a * (2.0f * (float) (lcg(s) & 0xffffff) / 16777216.0f - 1.0f); }

inline void make_inputs(Inputs& in, int n, int T, uint64_t seed, float q_amp = 0.5f) {
    in.n = n;
    in.T = T;
    uint64_t s = seed;
    in.q_abs.resize((size_t) T * kH * kKL);
    in.q.resize((size_t) T * kH * in.q_stride);
    for (auto& x : in.q_abs) x = urand(s, q_amp);
    for (auto& x : in.q) x = urand(s, q_amp);
    in.lat16.resize((size_t) n * kKL);
    in.kpe.resize((size_t) n * kR);
    in.lat8.resize((size_t) n * kRec);
    for (auto& x : in.lat16) x = __float2half_rn(urand(s, 0.5f));
    for (auto& x : in.kpe) x = __float2half_rn(urand(s, 0.5f));
    for (size_t i = 0; i < in.lat8.size(); ++i) in.lat8[i] = (uint8_t) (lcg(s) & 0xffu);
    for (int k = 0; k < n; ++k)
        for (int g = 0; g < 16; ++g) {
            const __half sc = __float2half_rn(0.002f + 0.0001f * (float) g);
            std::memcpy(&in.lat8[(size_t) k * kRec + kKL + g * 2], &sc, 2);
        }
}

}  // namespace ling_mla_ref
