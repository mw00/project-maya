// sycl/tests/kda_chunk_parity.cpp - sycl/native/kda_chunk.cpp against the recurrence in double on the host, and its
// rate.
//
// The reference is the twin kernel's arithmetic: a token decays the state by the key dim, reads A = k . (S D) a value
// column, delta = b (v - A), S[i][j] += k[i] delta[j] on the decayed state, O[j] = q . S_new.  The inputs are made by
// the preparation kernel's formulas on the host, once, so that the kernel and the reference read the same float values.
// Checked, per chunk size (8 and 16), at T = 1, 5, 16, 17, 33, 100 and 256 (every one of 64 heads) and at 2048 (the
// first 8 heads, for the reference's arithmetic):
//   - the raw outputs' and the state's largest error and rms error against the reference;
//   - that the output buffer and the state buffer moved: a kernel that did not run must not pass.
// Then the kernel's rate on 2048 tokens x 64 heads, both chunk sizes.
// The queue is in order (a copy back must wait for the kernel) and the copies are asked for their errors.
// It needs a GPU and no model.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "maya/sycl_kda_chunk.hpp"

namespace {

constexpr int kHD = 128, kHeads = 64, kT = 2048;
// the measured worst: 1.1e-07 on the outputs, 8.6e-08 on the state, 4.5e-09 as an rms
constexpr double kMost = 2e-6, kMostRms = 2e-7;
int failures = 0;

struct Input {
    std::vector<float> qn, kn, dec, v, beta_raw, state0;
    std::vector<double> beta;
};

// the preparation kernel's formulas, in double, kept as floats; and b a token and a head
Input make_input() {
    Input in;
    const size_t nv = (size_t)kT * kHeads * kHD, nb = (size_t)kT * kHeads, ns = (size_t)kHeads * kHD * kHD;
    std::vector<float> q(nv), k(nv), g1(nv), hdtb(kHeads * kHD), ha(kHeads);
    in.qn.resize(nv);
    in.kn.resize(nv);
    in.dec.resize(nv);
    in.v.resize(nv);
    in.beta_raw.resize(nb);
    in.state0.resize(ns);
    in.beta.resize(nb);
    uint32_t seed = 20261204;
    const auto u01 = [&] {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) / 16777216.0f;
    };
    const auto normal = [&] { return (u01() + u01() + u01() + u01() - 2.0f) * 1.732f; };
    for (auto& x : q) x = normal();
    for (auto& x : k) x = normal();
    for (auto& x : in.v) x = normal();
    for (auto& x : g1) x = normal();
    for (auto& x : in.beta_raw) x = normal();
    for (auto& x : in.state0) x = 0.3f * normal();
    for (auto& x : hdtb) x = 0.5f * normal();
    for (auto& x : ha) x = 0.5f + u01();
    for (size_t b = 0; b < nb; ++b) in.beta[b] = 1.0 / (1.0 + std::exp(-(double)in.beta_raw[b]));
    for (int t = 0; t < kT; ++t)
        for (int h = 0; h < kHeads; ++h) {
            double ssq = 0, ssk = 0;
            for (int i = 0; i < kHD; ++i) {
                const size_t p = ((size_t)t * kHeads + h) * kHD + i;
                ssq += (double)q[p] * q[p];
                ssk += (double)k[p] * k[p];
            }
            for (int i = 0; i < kHD; ++i) {
                const size_t p = ((size_t)t * kHeads + h) * kHD + i;
                in.qn[p] = (float)((double)q[p] / std::sqrt(ssq + 1e-6));
                in.kn[p] = (float)((double)k[p] / std::sqrt(ssk + 1e-6));
                const double x = -((double)g1[p] + hdtb[h * kHD + i]) * ha[h], s = 1.0 / (1.0 + std::exp(x));
                in.dec[p] = (float)std::exp(-80.0 * s * (1.0 - s));
            }
        }
    return in;
}

// the heads [0, h1) in turn, T tokens: o [head][t][j] over a copy of the values, st [head][128][128] from the state
// given
void reference(const Input& in, int T, int h1, std::vector<double>& o, std::vector<double>& st) {
    std::vector<double> sd(kHD * kHD), kk(kHD), qq(kHD), dd(kHD), dv(kHD);
    for (int h = 0; h < h1; ++h) {
        double* S = &st[(size_t)h * kHD * kHD];
        for (int t = 0; t < T; ++t) {
            const size_t base = ((size_t)t * kHeads + h) * kHD;
            for (int i = 0; i < kHD; ++i) {
                kk[i] = in.kn[base + i];
                qq[i] = in.qn[base + i];
                dd[i] = in.dec[base + i];
            }
            const double b = in.beta[(size_t)t * kHeads + h];
            for (int i = 0; i < kHD; ++i)
                for (int j = 0; j < kHD; ++j) sd[i * kHD + j] = S[i * kHD + j] * dd[i];    // the decay is a key dim's
            double oq = 0.0;
            for (int i = 0; i < kHD; ++i) oq += qq[i] * kk[i];    // the new state's row is (S D)_i + k_i delta
            for (int j = 0; j < kHD; ++j) {
                double ak = 0, aq = 0;
                for (int i = 0; i < kHD; ++i) {
                    ak += kk[i] * sd[i * kHD + j];
                    aq += qq[i] * sd[i * kHD + j];
                }
                dv[j] = b * ((double)in.v[base + j] - ak);    // the twin's token step: the read, then delta = b (v - A)
                o[((size_t)h * T + t) * kHD + j] = aq + dv[j] * oq;
            }
            for (int i = 0; i < kHD; ++i)
                for (int j = 0; j < kHD; ++j) S[i * kHD + j] = sd[i * kHD + j] + kk[i] * dv[j];
        }
    }
}

struct Error {
    double most, rms;
};

// the largest and the rms of c - r over count values, and the largest of r
Error error_of(const float* c, const double* r, size_t count, double& largest_r) {
    double most = 0, sum = 0, sum_r = 0;
    for (size_t i = 0; i < count; ++i) {
        const double e = (double)c[i] - r[i];
        most = std::max(most, std::abs(e));
        sum += e * e;
        sum_r += r[i] * r[i];
        largest_r = std::max(largest_r, std::abs(r[i]));
    }
    return {most, std::sqrt(sum / count) / std::sqrt(sum_r / count)};
}

// one length at one chunk size: the kernel over 64 heads (the reference over h1 of them), compared
void check(sycl::queue& q, const Input& in, int chunk, int T, int h1, float* qn, float* kn, float* dec, float* beta,
           float* v, float* state) {
    const size_t DI = (size_t)kHeads * kHD, ns = DI * kHD, n = (size_t)T * DI;
    q.memcpy(v, in.v.data(), n * 4);
    q.memcpy(state, in.state0.data(), ns * 4);
    q.wait_and_throw();
    const bool took = maya::gpuport::kda_rec_chunked_forced(qn, kn, v, dec, beta, state, kHeads, T, &q, chunk);
    std::vector<float> hc(n), hsc(ns);
    q.memcpy(hc.data(), v, n * 4);
    q.memcpy(hsc.data(), state, ns * 4);
    q.wait_and_throw();
    std::vector<double> ro((size_t)h1 * T * kHD), rs((size_t)h1 * ns / kHeads);
    for (size_t i = 0; i < rs.size(); ++i) rs[i] = in.state0[i];
    reference(in, T, h1, ro, rs);
    double moved = 0, moved_state = 0, largest = 0;
    for (size_t i = 0; i < n; ++i) moved = std::max(moved, (double)std::abs(hc[i] - in.v[i]));
    for (size_t i = 0; i < ns; ++i) moved_state = std::max(moved_state, (double)std::abs(hsc[i] - in.state0[i]));
    // the outputs are [t][head][j], the reference [head][t][j]: gathered a head at a time
    std::vector<float> oh((size_t)h1 * T * kHD);
    for (int h = 0; h < h1; ++h)
        for (int t = 0; t < T; ++t)
            std::memcpy(&oh[((size_t)h * T + t) * kHD], &hc[((size_t)t * kHeads + h) * kHD], kHD * 4);
    const Error eo = error_of(oh.data(), ro.data(), oh.size(), largest), es = error_of(hsc.data(), rs.data(), rs.size(), largest);
    const bool ok = took && moved > 0.0 && moved_state > 0.0 && eo.most <= kMost && eo.rms <= kMostRms && es.most <= kMost &&
                    es.rms <= kMostRms;
    if (!ok) ++failures;
    std::printf("chunk %2d, T %5d, %2d heads: %s; the outputs: the largest error %.3g, rms %.3g of the reference's; the "
                "state: the largest error %.3g, rms %.3g (the values to %.4g)\n",
                chunk, T, h1, ok ? "ok" : (took ? "FAILED" : "NOT LAUNCHED"), eo.most, eo.rms, es.most, es.rms, largest);
}

void rate(sycl::queue& q, int chunk, int T, float* qn, float* kn, float* dec, float* beta, float* v, float* state) {
    double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 3; ++i) maya::gpuport::kda_rec_chunked_forced(qn, kn, v, dec, beta, state, kHeads, T, &q, chunk);
        q.wait_and_throw();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3);
    }
    std::printf("chunk %2d: %.3f ms for 2048 tokens x 64 heads of 128\n", chunk, best);
}

}  // namespace

int main() {
    sycl::device d;
    try {
        d = sycl::device(sycl::default_selector_v);
    } catch (const std::exception& x) {
        std::printf("no GPU for the test (%s)\n", x.what());
        return 77;
    }
    int rc = 1;
    try {
        // the queue is in order: a copy back must wait for the kernel
        sycl::queue q{d, sycl::property_list{sycl::property::queue::in_order()}};
        std::printf("device: %s; the most a work-group's memory can be %zu KB\n",
                    d.get_info<sycl::info::device::name>().c_str(),
                    (size_t)d.get_info<sycl::info::device::local_mem_size>() / 1024);
        std::fflush(stdout);
        const Input in = make_input();
        const size_t nv = in.qn.size(), nb = in.beta_raw.size(), ns = in.state0.size();
        float* qn = sycl::malloc_device<float>(nv, q);
        float* kn = sycl::malloc_device<float>(nv, q);
        float* dec = sycl::malloc_device<float>(nv, q);
        float* beta = sycl::malloc_device<float>(nb, q);
        float* v = sycl::malloc_device<float>(nv, q);
        float* state = sycl::malloc_device<float>(ns, q);
        if (!qn || !kn || !dec || !beta || !v || !state) {
            std::printf("kda_chunk_parity: FAILED: no room on the device for %zu MB\n", (nv * 4 * 5 + ns * 4) >> 20);
        } else {
            q.memcpy(qn, in.qn.data(), nv * 4);
            q.memcpy(kn, in.kn.data(), nv * 4);
            q.memcpy(dec, in.dec.data(), nv * 4);
            q.memcpy(beta, in.beta_raw.data(), nb * 4);
            q.wait_and_throw();
            for (int T : {1, 5, 16, 17, 33, 100, 256, kT}) {
                const int h1 = T <= 256 ? kHeads : 8;
                for (int chunk : {8, 16}) check(q, in, chunk, T, h1, qn, kn, dec, beta, v, state);
                std::fflush(stdout);
            }
            if (!failures)
                for (int chunk : {8, 16}) rate(q, chunk, kT, qn, kn, dec, beta, v, state);
            rc = failures ? 1 : 0;
            std::printf("%s\n", rc ? "kda_chunk_parity: FAILED" : "kda_chunk_parity: passed");
        }
        sycl::free(qn, q);
        sycl::free(kn, q);
        sycl::free(dec, q);
        sycl::free(beta, q);
        sycl::free(v, q);
        sycl::free(state, q);
    } catch (const sycl::exception& x) {
        std::printf("kda_chunk_parity: FAILED: %s\n", x.what());
    }
    return rc;
}
