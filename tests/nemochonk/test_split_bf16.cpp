// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// MAYA_NC_ROUTE_WMMA on the host: the split-precision BF16 products of src/nemochonk/gpu/nc_split_bf16.h (3 and 6
// segments) against an exact (double) dot product and against gemm_f32_tile_kernel's F32 order, at the router's
// shape (5632 inputs, 512 experts) on Gaussian and router-like data, and what the errors do to a top-10 pick of 512
// sigmoid scores plus bias (router_topk_256_kernel).
//
// The GPU path multiplies the BF16 segments on WMMA with F32 accumulation; here the same BF16 operands are multiplied
// exactly (8 x 8 significant bits fit an F32) and added in F32 in the kernel's depth order, 16 at a time (a WMMA
// step) into the accumulator - each of the 16 with an F32 rounding, at least as much as the hardware does.
#include "nc_split_bf16.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

// A row's three BF16 pieces as floats: pc[p][i]
struct Pieces {
    std::vector<float> pc[3];
    void set(const float * v, int n) {
        for (auto & p : pc) { p.resize((size_t) n); }
        for (int i = 0; i < n; ++i) {
            uint16_t a, b, c;
            nc_split::split3(v[i], a, b, c);
            pc[0][(size_t) i] = nc_split::bf16_to_f32(a);
            pc[1][(size_t) i] = nc_split::bf16_to_f32(b);
            pc[2][(size_t) i] = nc_split::bf16_to_f32(c);
        }
    }
};

// One output of the depth-nseg BF16 GEMM, in its depth order (zero padding adds nothing): a WMMA step sums 16
// products (exact: 8 x 8 significant bits), here in F32 one by one, and adds them to the F32 accumulator.
float split_dot(const Pieces & x, const Pieces & w, int n, int nseg) {
    float acc = 0.0f;
    for (int seg = 0; seg < nseg; ++seg) {
        const float * a = x.pc[nc_split::x_piece(nseg, seg)].data();
        const float * b = w.pc[nc_split::w_piece(nseg, seg)].data();
        for (int i0 = 0; i0 < n; i0 += 16) {
            float s = 0.0f;
            for (int i = i0; i < i0 + 16 && i < n; ++i) { s += a[i] * b[i]; }
            acc += s;
        }
    }
    return acc;
}

// gemm_f32_tile_kernel's order: 32 lanes, each a float4 stride, then the lanes' tree sum
float tile_dot(const float * x, const float * w, int n) {
    float lane[32] = {};
    for (int i = 0; i < n / 4; ++i) {
        lane[i & 31] += w[4 * i] * x[4 * i] + w[4 * i + 1] * x[4 * i + 1] + w[4 * i + 2] * x[4 * i + 2] +
                        w[4 * i + 3] * x[4 * i + 3];
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) { lane[l] += lane[l + off]; }
    }
    return lane[0];
}

void test_split_scalar() {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> mant(1.0, 2.0);
    std::uniform_int_distribution<int>     ex(-100, 100);
    double worst2 = 0.0, worst3 = 0.0;
    for (int i = 0; i < 1000000; ++i) {
        const float v = (float) (std::ldexp(mant(rng), ex(rng)) * ((i & 1) ? -1.0 : 1.0));
        uint16_t a, b, c;
        nc_split::split3(v, a, b, c);
        const double r2 = (double) v - nc_split::bf16_to_f32(a) - nc_split::bf16_to_f32(b);
        const double r3 = r2 - nc_split::bf16_to_f32(c);
        worst2 = std::max(worst2, std::fabs(r2 / v));
        worst3 = std::max(worst3, std::fabs(r3 / v));
    }
    std::printf("split: worst |v - p0 - p1| / |v| = 2^%.2f, |v - p0 - p1 - p2| / |v| = %s2^%.2f (1M values, exponents "
                "-100..100)\n", std::log2(worst2), worst3 > 0 ? "" : "0, ", worst3 > 0 ? std::log2(worst3) : 0.0);
    CHECK(worst2 <= std::ldexp(1.0, -17), "two-piece residual %.3g above 2^-17", worst2);
    CHECK(worst3 <= std::ldexp(1.0, -24), "three-piece residual %.3g above 2^-24", worst3);
    // the edges: no overflow of p0, infinities and NaN carry zero pieces after p0
    uint16_t a, b, c;
    nc_split::split3(FLT_MAX, a, b, c);
    CHECK(std::isfinite(nc_split::bf16_to_f32(a)) && std::isfinite(nc_split::bf16_to_f32(b)), "FLT_MAX overflowed");
    CHECK((double) FLT_MAX - nc_split::bf16_to_f32(a) - nc_split::bf16_to_f32(b) - nc_split::bf16_to_f32(c) == 0.0,
          "FLT_MAX split inexact");
    nc_split::split3(INFINITY, a, b, c);
    CHECK(std::isinf(nc_split::bf16_to_f32(a)) && b == 0 && c == 0, "inf split");
    nc_split::split3(-INFINITY, a, b, c);
    CHECK(nc_split::bf16_to_f32(a) == -INFINITY && b == 0 && c == 0, "-inf split");
    nc_split::split3(NAN, a, b, c);
    CHECK(std::isnan(nc_split::bf16_to_f32(a)) && b == 0 && c == 0, "NaN split");
    nc_split::split3(0.0f, a, b, c);
    CHECK(a == 0 && b == 0 && c == 0, "zero split");
    // every (x piece, w piece) pair of a layout once, the dropped ones only below the kept order
    for (int nseg : {3, 6}) {
        int seen[3][3] = {};
        for (int s = 0; s < nseg; ++s) { ++seen[nc_split::x_piece(nseg, s)][nc_split::w_piece(nseg, s)]; }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const int want = (nseg == 3) ? (i + j <= 1 && i < 2 && j < 2) : (i + j <= 2);
                CHECK(seen[i][j] == want, "nseg %d: pair (%d, %d) taken %d times", nseg, i, j, seen[i][j]);
            }
        }
    }
    CHECK(nc_split::seg_k(5632) == 5632 && nc_split::seg_k(5633) == 5696 && nc_split::seg_k(1) == 64, "seg_k");
}

struct Stats {
    double max_abs = 0.0, sum2 = 0.0, max_rel = 0.0;
    long   n = 0;
    long   flips = 0;
    void add(double err, double absdot) {
        max_abs = std::max(max_abs, err);
        sum2 += err * err;
        ++n;
        if (absdot > 0.0) { max_rel = std::max(max_rel, err / absdot); }
    }
    double rms() const { return n ? std::sqrt(sum2 / (double) n) : 0.0; }
};

// Top-k of the selection keys sigmoid(l) + bias (bias in score space), as a sorted id list.
std::vector<int> topk(const std::vector<double> & logits, const std::vector<float> & bias, int k) {
    const int n = (int) logits.size();
    std::vector<std::pair<double, int>> key((size_t) n);
    for (int e = 0; e < n; ++e) { key[(size_t) e] = {1.0 / (1.0 + std::exp(-logits[(size_t) e])) + bias[(size_t) e], e}; }
    std::partial_sort(key.begin(), key.begin() + k, key.end(), [](const auto & a, const auto & b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    std::vector<int> ids((size_t) k);
    for (int j = 0; j < k; ++j) { ids[(size_t) j] = key[(size_t) j].second; }
    std::sort(ids.begin(), ids.end());
    return ids;
}

// T rows of n_in inputs against n_out matrix rows.  real = 1: RMS-normed inputs with a gain and a few large
// channels, matrix rows of mixed scales with a few heavy columns, a small bias; real = 0: plain Gaussians.
// st[0] bf16x3, st[1] bf16x6, st[2] the F32 tile order.
void run_shape(int real, int T, int n_in, int n_out, Stats st[3], double & logit_sd) {
    std::mt19937_64 rng(11 + real);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> x((size_t) T * n_in), w((size_t) n_out * n_in), bias((size_t) n_out);
    std::vector<float> gain((size_t) n_in, 1.0f), colw((size_t) n_in, 1.0f);
    if (real) {
        for (int i = 0; i < n_in; ++i) {
            gain[(size_t) i] = 0.5f + 0.5f * std::fabs(g(rng));
            if (i % 701 == 3) { gain[(size_t) i] *= 20.0f; }
            colw[(size_t) i] = (i % 997 == 5) ? 8.0f : 1.0f;
        }
    }
    for (int t = 0; t < T; ++t) {
        float * xr = &x[(size_t) t * n_in];
        double ss = 0.0;
        for (int i = 0; i < n_in; ++i) { xr[i] = g(rng); ss += (double) xr[i] * xr[i]; }
        const float rs = real ? (float) (1.0 / std::sqrt(ss / n_in + 1e-6)) : 1.0f;
        for (int i = 0; i < n_in; ++i) { xr[i] *= rs * gain[(size_t) i]; }
    }
    const float ws = 2.5f / std::sqrt((float) n_in);
    std::vector<Pieces> wp((size_t) n_out);
    for (int r = 0; r < n_out; ++r) {
        const float rsc = real ? (0.5f + std::fabs(g(rng))) : 1.0f;
        for (int i = 0; i < n_in; ++i) { w[(size_t) r * n_in + i] = g(rng) * ws * rsc * colw[(size_t) i]; }
        bias[(size_t) r] = real ? 0.05f * g(rng) : 0.0f;
        wp[(size_t) r].set(&w[(size_t) r * n_in], n_in);
    }
    double lsum2 = 0.0;
    Pieces xp;
    for (int t = 0; t < T; ++t) {
        std::vector<double> l_ref((size_t) n_out), l_m[3];
        for (auto & v : l_m) { v.resize((size_t) n_out); }
        const float * xr = &x[(size_t) t * n_in];
        xp.set(xr, n_in);
        for (int r = 0; r < n_out; ++r) {
            const float * wr = &w[(size_t) r * n_in];
            double ref = 0.0, absdot = 0.0;
            for (int i = 0; i < n_in; ++i) {
                ref += (double) xr[i] * (double) wr[i];
                absdot += std::fabs((double) xr[i] * (double) wr[i]);
            }
            const double v[3] = {split_dot(xp, wp[(size_t) r], n_in, 3), split_dot(xp, wp[(size_t) r], n_in, 6),
                                 tile_dot(xr, wr, n_in)};
            for (int m = 0; m < 3; ++m) {
                st[m].add(std::fabs(v[m] - ref), absdot);
                l_m[m][(size_t) r] = v[m];
            }
            // bounds: the dropped terms (3 x 2^-16 / 3 x 2^-24 a product) plus F32 rounding of nseg x n_in adds
            const double b3 = (3.0 * std::ldexp(1.0, -16) + 3.0 * n_in * std::ldexp(1.0, -24)) * absdot;
            const double b6 = (3.0 * std::ldexp(1.0, -24) + 6.0 * n_in * std::ldexp(1.0, -24)) * absdot;
            CHECK(std::fabs(v[0] - ref) <= b3, "bf16x3 row %d out %d: error %.3g above %.3g", t, r, std::fabs(v[0] - ref), b3);
            CHECK(std::fabs(v[1] - ref) <= b6, "bf16x6 row %d out %d: error %.3g above %.3g", t, r, std::fabs(v[1] - ref), b6);
            l_ref[(size_t) r] = ref;
            lsum2 += ref * ref;
        }
        const std::vector<int> want = topk(l_ref, bias, 10);
        for (int m = 0; m < 3; ++m) {
            if (topk(l_m[m], bias, 10) != want) { ++st[m].flips; }
        }
    }
    logit_sd = std::sqrt(lsum2 / ((double) T * n_out));
}

// How often logit noise of a given sd flips a top-10 of 512 router-like rows (sd logit_sd, bias sd 0.05).
double flip_rate(double logit_sd, double err_sd, int rows, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<float> bias(512);
    for (auto & b : bias) { b = (float) (0.05 * g(rng)); }
    long flips = 0;
    std::vector<double> l(512), lp(512);
    for (int t = 0; t < rows; ++t) {
        for (int e = 0; e < 512; ++e) {
            l[(size_t) e]  = logit_sd * g(rng);
            lp[(size_t) e] = l[(size_t) e] + err_sd * g(rng);
        }
        if (topk(l, bias, 10) != topk(lp, bias, 10)) { ++flips; }
    }
    return (double) flips / (double) rows;
}

}  // namespace

int main() {
    test_split_scalar();
    const char * names[3] = {"bf16x3", "bf16x6", "f32 tile order"};
    for (int real = 0; real <= 1; ++real) {
        Stats st[3];
        double lsd = 0.0;
        const int T = 24;
        run_shape(real, T, 5632, 512, st, lsd);
        std::printf("%s rows, 5632 -> 512, %d rows, logit sd %.3f:\n", real ? "router-like" : "Gaussian", T, lsd);
        for (int m = 0; m < 3; ++m) {
            std::printf("  %-14s max abs err %.3g  rms %.3g  (max %.3g of sum|x w|)  top-10 changed in %ld of %d rows\n",
                        names[m], st[m].max_abs, st[m].rms(), st[m].max_rel, st[m].flips, T);
        }
        CHECK(st[0].max_rel < 4.0 * std::ldexp(1.0, -16), "bf16x3 error %.3g of sum|x w|", st[0].max_rel);
        CHECK(st[1].max_rel < 8.0 * std::ldexp(1.0, -24) * 5632, "bf16x6 error %.3g of sum|x w|", st[1].max_rel);
        // (bf16x6 drops only terms of ~2^-24: what is left is the rounding of a sequential F32 sum of 16-term steps,
        //  a few times the 32-lane tree's of the tile kernel; bf16x3 adds its ~2^-16 terms on top)
        CHECK(st[1].rms() <= 4.0 * st[2].rms(), "bf16x6 rms %.3g not at the F32 order's %.3g", st[1].rms(), st[2].rms());
        if (real) {
#ifndef NC_SPLIT_FLIP_ROWS
#define NC_SPLIT_FLIP_ROWS 40000
#endif
            const int rows = NC_SPLIT_FLIP_ROWS;
            std::printf("  top-10 of 512 changed by independent logit noise of that rms (%d rows):", rows);
            for (int m = 0; m < 3; ++m) { std::printf(" %s %.1e", names[m], flip_rate(lsd, st[m].rms(), rows, 5)); }
            std::printf(" a row\n");
            CHECK(flip_rate(lsd, st[0].rms(), rows, 5) < 1e-3, "bf16x3 flips");
        }
    }
    if (g_fail) {
        std::fprintf(stderr, "test_split_bf16: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_split_bf16: OK\n");
    return 0;
}
