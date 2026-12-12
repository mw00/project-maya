// tests/ds4_gguf_test.cu - maya-ds4's GGUF kernels (src/ds4/ds4_gguf.cu, ds4_gguf_cpu.cpp) against a plain
// double-precision reference of random BF16 matrices and MXFP4 experts: the GEMVs (BF16 / MXFP4, 1..16 activations,
// aligned or not), the token experts (gate / up / swiglu / down / combine, experts off the device, the CPU part, the
// shared expert), a window's grouped experts (bit for bit the token path's), the prompt path's expert sets and the CPU
// lane's rows - for MXFP4 and every low-bit type (IQ1_S .. Q6_K, IQ4_NL; their decode equal to ggml's dequantize_row_*
// on random blocks), and layers that put MXFP4 beside a low-bit role; the large codebooks' persistent grids (bit for
// bit the full grids'); the PCIe lane's streamed experts (bit for bit the VRAM ones'); and the KV caches' packed rows
// (ds4_kernels.cu) against the BF16 rows bit for bit.  Needs a GPU, no model.
// ds4_gguf_test [n_embd n_ff] | --kv (the caches alone) | --lane (the PCIe lane alone) | --ar <device> <device> [rows]
// (a group of two's chunk all-reduce: DS4_AR2 against the old one, then their times) | --trims (the decode trims alone:
// test_decode_trims) | --persist (the persistent grids alone) | --devices (every GPU in one process: each one's default
// stream and its own, bit for bit).  MAYA_DS4_BF16_TC=2 ds4_gguf_test runs the BF16 GEMVs on the tensor cores
// (bf16_tc_kernel), where the one-activation checks below cover its admission (bf16_tc_ok) too
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "../src/ds4/ds4_gguf.dp.hpp"
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_iq.dp.hpp"
#include "../src/ds4/ds4_kernels.dp.hpp"
#include "../src/ds4/ds4_lane_parity.hpp"
#include "../src/ds4/ds4_markov_q8.hpp"
#include "../src/ds4/ds4_par_exp.h"
#include "../src/ds4/ds4_pcie.dp.hpp"
#include "../src/ds4/ds4_q6k.dp.hpp"

#include "ggml.h"   // (the low-bit types' reference values: ggml's own dequantize_row_*)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace x3 = maya::kernels::exl3;

namespace {

int g_fail = 0;
std::mt19937 rng(1234);

/*
DPCT1009: SYCL reports errors using exceptions and does not use error
codes. Please replace the "get_error_string_dummy(...)" with a real
error-handling function.
*/
#define CU(x)                                                                  \
    do {                                                                       \
        dpct::err0 e_ = (x);                                                   \
                                                                               \
    } while (0)

float frand(float a = 1.0f) { return std::uniform_real_distribution<float>(-a, a)(rng); }

float bf16f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf(float f) {   // truncating is fine: the reference reads back the same bits
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}
const float kVal[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
double e8m0_half(int e) { return std::ldexp(1.0, e - 128); }

// random MXFP4 rows [n][k]: scales around 2^-6, every code
std::vector<uint8_t> mx_rand(int n, int k) {
    std::vector<uint8_t> w(gg::mx_bytes(n, k));
    for (size_t b = 0; b < w.size() / 17; ++b) {
        w[b * 17] = (uint8_t) (120 + rng() % 6);
        for (int j = 1; j < 17; ++j) w[b * 17 + j] = (uint8_t) (rng() & 0xff);
    }
    return w;
}
double mx_val(const uint8_t* row, int j) {   // value j of a row
    const uint8_t* p = row + (size_t) (j / 32) * 17;
    const int jj = j % 32;
    const int code = jj < 16 ? (p[1 + jj] & 15) : (p[1 + jj - 16] >> 4);
    return kVal[code] * e8m0_half(p[0]);
}
// random Q8_0 rows [n][k], and a value of one
std::vector<uint8_t> q8_rand(int n, int k) {
    std::vector<uint8_t> w(gg::q8_row_bytes(k) * n);
    for (size_t b = 0; b < w.size() / 34; ++b) {
        const sycl::half d =
            sycl::vec<float, 1>(0.001f + 0.002f * std::fabs(frand()))
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        std::memcpy(&w[b * 34], &d, 2);
        for (int j = 2; j < 34; ++j) w[b * 34 + j] = (uint8_t) (rng() & 0xff);
    }
    return w;
}
double q8_val(const uint8_t* row, int j) {
    const uint8_t* p = row + (size_t) (j / 32) * 34;
    sycl::half d;
    std::memcpy(&d, p, 2);
    return (double)sycl::vec<sycl::half, 1>(d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           (int8_t)p[2 + j % 32];
}
double mx_dot(const uint8_t* w, int k, int row, const float* x) {
    const uint8_t* r = w + (size_t) row * gg::mx_row_bytes(k);
    double s = 0;
    for (int j = 0; j < k; ++j) s += mx_val(r, j) * x[j];
    return s;
}
// x rounded as the kernels' q8_quant: per 32 values sc = max|x| / 127 (F32), q = round-half-even(x / sc)
std::vector<float> q8_round(const float* x, int k) {
    std::vector<float> v(k);
    for (int b = 0; b < k / 32; ++b) {
        float am = 0.0f;
        for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(x[b * 32 + j]));
        const float sc = am / 127.0f;
        for (int j = 0; j < 32; ++j) {
            const float q = am > 0.0f ? std::nearbyint(x[b * 32 + j] / sc) : 0.0f;
            v[b * 32 + j] = (float) ((double) q * sc);
        }
    }
    return v;
}
// x rounded as the low-bit experts' kernels round it (iq_act_quant): ggml's Q8_K per 256 values (max = the signed
// value of the largest magnitude, the first one; iscale = -127 / max; q = min(127, round-half-even(iscale x)), the
// product rounded to F32 first; d = 1 / iscale), or q8_round's per 32 with DS4_IQ_Q8K=0 or k not a multiple of 256
std::vector<float> act_round(const float* x, int k) {
    const char* on = std::getenv("DS4_IQ_Q8K");
    if ((on != nullptr && std::atoi(on) == 0) || k % 256 != 0) return q8_round(x, k);
    std::vector<float> v(k, 0.0f);
    for (int b = 0; b < k / 256; ++b) {
        const float* xb = x + (size_t) b * 256;
        int at = 0;
        for (int j = 1; j < 256; ++j)
            if (std::fabs(xb[j]) > std::fabs(xb[at])) at = j;
        if (xb[at] == 0.0f) continue;
        const float iscale = -127.0f / xb[at], d = 1.0f / iscale;
        for (int j = 0; j < 256; ++j) {
            const float q = std::min(127.0f, std::nearbyint(iscale * xb[j]));
            v[(size_t) b * 256 + j] = (float) ((double) q * d);
        }
    }
    return v;
}
double swiglu(double g, double u, double lim) {
    if (lim > 0) {
        g = std::min(g, lim);
        u = std::min(std::max(u, -lim), lim);
    }
    return g / (1.0 + std::exp(-g)) * u;
}

void expect(const char* what, const float* got, const double* want, size_t n, double rtol) {
    // every value finite first, on both sides: a NaN would drop out of the max below (and the next finite error take
    // its place), an Inf in want would make the scale infinite
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            ++g_fail;
            std::printf("%-44s FAIL  not finite (at %zu: %.6g vs %.6g)\n", what, i, (double) got[i], want[i]);
            return;
        }
    double worst = 0, scale = 1e-30;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, std::fabs(want[i]));
    size_t at = 0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(got[i] - want[i]) / scale;
        if (!(e <= worst)) {
            worst = e;
            at = i;
        }
    }
    const bool ok = worst <= rtol;
    if (!ok) ++g_fail;
    std::printf("%-44s %s  max rel err %.2e (at %zu: %.6g vs %.6g)\n", what, ok ? "ok  " : "FAIL", worst, at,
                (double) got[at], want[at]);
}

template <class T> T *dev(const std::vector<T> &h) try {
    T* p = nullptr;
    CU(DPCT_CHECK_ERROR(
        p = (T *)sycl::malloc_device(std::max<size_t>(1, h.size()) * sizeof(T),
                                     dpct::get_in_order_queue())));
    if (!h.empty())
        CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(p, h.data(), h.size() * sizeof(T))
                                .wait()));
    return p;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
template <class T> std::vector<T> host(const T *p, size_t n) try {
    std::vector<T> h(n);
    CU(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(h.data(), p, n * sizeof(T)).wait()));
    return h;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void test_mv(dpct::queue_ptr s) try {
    for (int fmt : {gg::kFmtBF16, gg::kFmtMXFP4, gg::kFmtQ8_0})
        for (int nc : {1, 3, 16})
            for (int off : {0, 1}) {   // off 1: activations not 16-byte aligned (the scalar kernels)
                const int k = 1280, n = 520;
                std::vector<uint16_t> wb;
                std::vector<uint8_t> wm;
                if (fmt == gg::kFmtBF16) {
                    wb.resize((size_t) n * k);
                    for (auto& v : wb) v = f2bf(frand(0.05f));
                } else {
                    wm = fmt == gg::kFmtMXFP4 ? mx_rand(n, k) : q8_rand(n, k);
                }
                const size_t xcs = (size_t) k + 4 + off;
                std::vector<float> x(xcs * nc + 8), bias(n);
                for (auto& v : x) v = frand();
                for (auto& v : bias) v = frand(0.1f);
                float* dx = dev(x);
                float* db = dev(bias);
                std::vector<float> y0((size_t) n * nc, 0.0f);
                float* dy = dev(y0);
                void* dw = fmt == gg::kFmtBF16 ? (void*) dev(wb) : (void*) dev(wm);
                x3::Mat m;
                m.fmt = fmt;
                m.raw = dw;
                m.k = k;
                m.n = n;
                x3::MvJob j;
                j.m = &m;
                j.xf = dx + off;
                j.y = dy;
                j.bias = db;
                j.alpha = 0.5f;
                j.ncol = nc;
                j.xf_cs = xcs;
                j.y_cs = n;
                if (!gg::mv(&j, 1, s)) ++g_fail;
                CU(DPCT_CHECK_ERROR(s->wait()));
                std::vector<float> y = host(dy, (size_t) n * nc);
                std::vector<double> want((size_t) n * nc);
                for (int c = 0; c < nc; ++c)
                    for (int r = 0; r < n; ++r) {
                        const float* xc = x.data() + off + c * xcs;
                        double d = 0;
                        if (fmt == gg::kFmtBF16)
                            for (int i = 0; i < k; ++i) d += (double) bf16f(wb[(size_t) r * k + i]) * xc[i];
                        else if (fmt == gg::kFmtMXFP4)
                            d = mx_dot(wm.data(), k, r, xc);
                        else {
                            const std::vector<float> xr = q8_round(xc, k);
                            for (int i = 0; i < k; ++i) d += q8_val(wm.data() + (size_t) r * gg::q8_row_bytes(k), i) * xr[i];
                        }
                        want[(size_t) c * n + r] = 0.5 * d + bias[r];
                    }
                char what[96];
                std::snprintf(what, sizeof(what), "mv %s, %d activations%s", fmt == gg::kFmtBF16 ? "BF16" : fmt == gg::kFmtMXFP4 ? "MXFP4" : "Q8_0", nc,
                              off ? ", unaligned" : "");
                expect(what, y.data(), want.data(), want.size(), 2e-5);
                // the first activation alone gives the same bits as in the batch
                if (nc > 1) {
                    j.ncol = 1;
                    std::vector<float> y1(n, 0.0f);
                    float* dy1 = dev(y1);
                    j.y = dy1;
                    gg::mv(&j, 1, s);
                    CU(DPCT_CHECK_ERROR(s->wait()));
                    y1 = host(dy1, n);
                    const bool same = std::memcmp(y1.data(), y.data(), (size_t) n * 4) == 0;
                    if (!same) ++g_fail;
                    std::printf("%-44s %s\n", "  ... one activation alone, bit for bit", same ? "ok" : "FAIL");
                    // ... and with an unused column stride of 1 or 3 mod 4: a lone column never reads it, so it must not
                    // keep the job off its batch's kernel (MAYA_DS4_BF16_TC=2: off the tensor cores)
                    if (fmt == gg::kFmtBF16)
                        for (const size_t odd : {(size_t) 1, (size_t) 3}) {
                            j.xf_cs = (size_t) k + odd;
                            CU(DPCT_CHECK_ERROR(
                                (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memset(dy1, 0, (size_t)n * 4)
                                    .wait()));
                            gg::mv(&j, 1, s);
                            CU(DPCT_CHECK_ERROR(s->wait()));
                            const std::vector<float> y2 = host(dy1, n);
                            const bool same2 = std::memcmp(y2.data(), y.data(), (size_t) n * 4) == 0;
                            if (!same2) ++g_fail;
                            std::printf("  ... alone, unused stride %zu mod 4, bit for bit %s\n", odd, same2 ? "ok" : "FAIL");
                        }
                    j.xf_cs = xcs;
                    sycl::free(dy1, dpct::get_in_order_queue());
                }
                DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
                    DPCT_CHECK_ERROR(
                        sycl::free(db, dpct::get_in_order_queue())),
                    DPCT_CHECK_ERROR(
                        sycl::free(dy, dpct::get_in_order_queue())),
                    DPCT_CHECK_ERROR(
                        sycl::free(dw, dpct::get_in_order_queue()));
            }
    // rows(): BF16 -> F16 of a view
    {
        const int k = 256, n = 384;
        std::vector<uint16_t> wb((size_t) n * k);
        for (auto& v : wb) v = f2bf(frand(2.0f));
        uint16_t* dw = dev(wb);
        x3::Mat m;
        m.fmt = gg::kFmtBF16;
        m.raw = dw;
        m.k = k;
        m.n = n;
        const x3::Mat v = gg::view(m, 128, 128);
        std::vector<uint16_t> z((size_t) 128 * k);
        uint16_t* dd = dev(z);
        gg::rows(v, dd, false, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        z = host(dd, z.size());
        std::vector<float> got(z.size());
        std::vector<double> want(z.size());
        for (size_t i = 0; i < z.size(); ++i) {
            got[i] = sycl::vec<sycl::half, 1>(*(const sycl::half *)&z[i])
                         .convert<float, sycl::rounding_mode::automatic>()[0];
            want[i] = bf16f(wb[(size_t) 128 * k + i]);
        }
        expect("rows BF16 -> F16 (a view)", got.data(), want.data(), want.size(), 1e-3);
        DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dd, dpct::get_in_order_queue()));
    }
    {   // rows(): Q8_0 -> F16 of a view
        const int k = 256, n = 384;
        std::vector<uint8_t> wq = q8_rand(n, k);
        uint8_t* dw = dev(wq);
        x3::Mat m;
        m.fmt = gg::kFmtQ8_0;
        m.raw = dw;
        m.k = k;
        m.n = n;
        const x3::Mat v = gg::view(m, 128, 128);
        std::vector<uint16_t> z((size_t) 128 * k);
        uint16_t* dd = dev(z);
        gg::rows(v, dd, false, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        z = host(dd, z.size());
        std::vector<float> got(z.size());
        std::vector<double> want(z.size());
        for (size_t i = 0; i < z.size(); ++i) {
            got[i] = sycl::vec<sycl::half, 1>(*(const sycl::half *)&z[i])
                         .convert<float, sycl::rounding_mode::automatic>()[0];
            want[i] = q8_val(wq.data() + (128 + i / k) * gg::q8_row_bytes(k), (int) (i % k));
        }
        expect("rows Q8_0 -> F16 (a view)", got.data(), want.data(), want.size(), 1e-3);
        DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dd, dpct::get_in_order_queue()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

struct Experts {
    int D, F, n_exp;
    x3::ExpertLayout lay;
    size_t blob;
    std::vector<uint8_t> host;   // n_exp blobs
    uint8_t* dev = nullptr;
};
Experts make_experts(int D, int F, int n_exp) {
    Experts E{D, F, n_exp, {}, 0, {}, nullptr};
    size_t off = 0;
    for (int r = 0; r < 3; ++r) {
        E.lay.trellis[r] = off;
        off += (gg::mx_bytes(r < 2 ? F : D, r < 2 ? D : F) + 255) / 256 * 256;
    }
    E.lay.fmt = gg::kFmtMXFP4;
    E.blob = off;
    E.host.assign(E.blob * n_exp, 0);
    for (int e = 0; e < n_exp; ++e)
        for (int r = 0; r < 3; ++r) {
            const std::vector<uint8_t> m = mx_rand(r < 2 ? F : D, r < 2 ? D : F);
            std::memcpy(E.host.data() + e * E.blob + E.lay.trellis[r], m.data(), m.size());
        }
    E.dev = dev(E.host);
    return E;
}
const uint8_t* emat(const Experts& E, int e, int r) { return E.host.data() + e * E.blob + E.lay.trellis[r]; }
// reference of one token's expert e: h then the down output
// (x and h rounded to int8 per 32 first, as the dp4a kernels round them)
void ref_expert(const Experts& E, int e, const float* x, double lim, std::vector<float>& h, std::vector<double>& y) {
    const std::vector<float> xr = q8_round(x, E.D);
    h.resize(E.F);
    for (int f = 0; f < E.F; ++f)
        h[f] = (float) swiglu(mx_dot(emat(E, e, 0), E.D, f, xr.data()), mx_dot(emat(E, e, 1), E.D, f, xr.data()), lim);
    const std::vector<float> hr = q8_round(h.data(), E.F);
    y.resize(E.D);
    for (int d = 0; d < E.D; ++d) y[d] = mx_dot(emat(E, e, 2), E.F, d, hr.data());
}

void test_experts(int D, int F, dpct::queue_ptr s) try {
    const int n_exp = 12, k = 6, T = 5;
    const float lim = 10.0f;
    Experts E = make_experts(D, F, n_exp);
    // T tokens' plans [T][8]: picks, weights, some picks off the device (ptr 0), token 1 with a CPU part
    std::vector<int> pick((size_t) T * 8, 0);
    std::vector<float> pw((size_t) T * 8, 0.0f);
    std::vector<unsigned long long> pp((size_t) T * 8, 0ull);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(n_exp);
        for (int i = 0; i < n_exp; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (int i = 0; i < k; ++i) {
            pick[t * 8 + i] = all[i];
            pw[t * 8 + i] = 0.2f + 0.1f * frand();
            const bool on = !(t == 2 && i == 3) && !(t == 4 && i == 0);
            pp[t * 8 + i] = on ? (unsigned long long) (E.dev + (size_t) all[i] * E.blob) : 0ull;
        }
    }
    std::vector<float> x((size_t) T * D), sh((size_t) T * D), cpu((size_t) T * D);
    for (auto& v : x) v = frand();
    for (auto& v : sh) v = frand(0.1f);
    for (auto& v : cpu) v = frand(0.1f);
    std::vector<int> cflag(T, 0);
    cflag[1] = 1;
    float *dx = dev(x), *dsh = dev(sh), *dcpu = dev(cpu), *dpw = dev(pw);
    unsigned long long* dpp = dev(pp);
    int* dflag = dev(cflag);
    // reference outputs
    std::vector<double> want((size_t) T * D, 0.0);
    std::vector<float> hh;
    std::vector<double> yy;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) want[(size_t) t * D + d] = 0;
        for (int i = 0; i < k; ++i) {
            if (pp[t * 8 + i] == 0ull) continue;
            ref_expert(E, pick[t * 8 + i], x.data() + (size_t) t * D, lim, hh, yy);
            for (int d = 0; d < D; ++d) want[(size_t) t * D + d] += pw[t * 8 + i] * yy[d];
        }
        for (int d = 0; d < D; ++d)
            want[(size_t) t * D + d] += (cflag[t] ? cpu[(size_t) t * D + d] : 0.0f) + sh[(size_t) t * D + d];
    }
    // the token path, token by token
    std::vector<float> tok((size_t) T * D);
    float* dh = dev(std::vector<float>((size_t) 8 * F));
    float* dout = dev(std::vector<float>(D));
    for (int t = 0; t < T; ++t) {
        x3::MoeArgs a;
        a.plan_ptr = dpp + t * 8;
        a.plan_w = dpw + t * 8;
        a.cpu_part = dcpu + (size_t) t * D;
        a.cpu_flag = dflag + t;
        a.lay = E.lay;
        a.k = k;
        a.n_embd = D;
        a.n_ff = F;
        a.limit = lim;
        gg::moe_gate_up(a, dx + (size_t) t * D, dh, s);
        gg::moe_down(a, dh, dsh + (size_t) t * D, dout, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                .memcpy(tok.data() + (size_t)t * D, dout, (size_t)D * 4)
                .wait()));
    }
    char what[96];
    std::snprintf(what, sizeof(what), "token experts (D %d, F %d)", D, F);
    expect(what, tok.data(), want.data(), want.size(), 1e-3);   // (an h value can round to its other int8)
    // the window: groups by expert (the device ones), entries e = t * 8 + i
    std::vector<unsigned long long> gptr;
    std::vector<int> gstart, gent;
    for (int x0 = 0; x0 < n_exp; ++x0) {
        std::vector<int> ents;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < k; ++i)
                if (pick[t * 8 + i] == x0 && pp[t * 8 + i] != 0ull) ents.push_back(t * 8 + i);
        if (ents.empty()) continue;
        gptr.push_back((unsigned long long) (E.dev + (size_t) x0 * E.blob));
        gstart.push_back((int) gent.size());
        for (int e : ents) gent.push_back(e);
    }
    gstart.push_back((int) gent.size());
    std::vector<int> ng(1, (int) gptr.size());
    unsigned long long* dgp = dev(gptr);
    int *dgs = dev(gstart), *dge = dev(gent), *dng = dev(ng);
    float* dwh = dev(std::vector<float>((size_t) T * 8 * F));
    float* dpart = dev(std::vector<float>((size_t) T * 8 * D));
    float* dwo = dev(std::vector<float>((size_t) T * D));
    x3::WinArgs w;
    w.grp_ptr = dgp;
    w.grp_start = dgs;
    w.grp_ent = dge;
    w.n_groups = dng;
    w.plan_ptr = dpp;
    w.plan_w = dpw;
    w.cpu_part = dcpu;
    w.cpu_stride = D;
    w.cpu_flag = dflag;
    w.x = dx;
    w.x_stride = D;
    w.h = dwh;
    w.part = dpart;
    w.sh_out = dsh;
    w.out = dwo;
    w.out_stride = D;
    w.lay = E.lay;
    w.T = T;
    w.k = k;
    w.n_embd = D;
    w.n_ff = F;
    w.limit = lim;
    if (!gg::win_experts(w, s)) ++g_fail;
    CU(DPCT_CHECK_ERROR(s->wait()));
    std::vector<float> win = host(dwo, (size_t) T * D);
    std::snprintf(what, sizeof(what), "window experts (T %d)", T);
    expect(what, win.data(), want.data(), want.size(), 1e-3);
    const bool same = std::memcmp(win.data(), tok.data(), win.size() * 4) == 0;
    if (!same) ++g_fail;
    std::printf("%-44s %s\n", "  ... bit for bit the token path's", same ? "ok" : "FAIL");

    // the prompt path's set: rows sorted by expert (bounds), each row a token index (row_idx) - experts of a few rows (the
    // light kernels), then of more (the tiles)
    for (int R : {100, 200, 400}) {
        std::vector<int> owner(R), idx(R);
        for (int r = 0; r < R; ++r) owner[r] = (int) (rng() % n_exp);
        std::sort(owner.begin(), owner.end());
        std::vector<int> bounds(n_exp + 1, 0);
        for (int e = 0, r = 0; e <= n_exp; ++e) {
            while (r < R && owner[r] < e) ++r;
            bounds[e] = r;
        }
        int max_rows = 0;
        for (int e = 0; e < n_exp; ++e) max_rows = std::max(max_rows, bounds[e + 1] - bounds[e]);
        const int NT = 40;
        std::vector<float> xs((size_t) NT * D);
        for (auto& v : xs) v = frand();
        for (int r = 0; r < R; ++r) idx[r] = (int) (rng() % NT);
        float* dxs = dev(xs);
        int *dbd = dev(bounds), *didx = dev(idx);
        uint16_t* dh16 = dev(std::vector<uint16_t>((size_t) R * F));
        float* dy = dev(std::vector<float>((size_t) R * D));
        x3::SetArgs sa;
        sa.wbase = E.dev;
        sa.stride = E.blob;
        sa.lay = E.lay;
        sa.n_exp = n_exp;
        sa.bounds = dbd;
        sa.row0 = 0;
        sa.max_rows = max_rows;
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = lim;
        gg::set_gate_up(sa, dxs, D, didx, dh16, F, s);
        gg::set_down(sa, dh16, F, dy, D, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        std::vector<uint16_t> h16 = host(dh16, (size_t) R * F);
        std::vector<float> y = host(dy, (size_t) R * D);
        {   // gate / up given the rows in FP16 too (the prompt path's x16: rows_f16 of the same rows) - bit for bit
            std::vector<uint16_t> x16(xs.size());
            for (size_t i = 0; i < xs.size(); ++i) {
                const sycl::half h =
                    sycl::vec<float, 1>(xs[i])
                        .convert<sycl::half, sycl::rounding_mode::rte>()[0];
                std::memcpy(&x16[i], &h, 2);
            }
            uint16_t* dx16 = dev(x16);
            uint16_t* dh2 = dev(std::vector<uint16_t>((size_t) R * F));
            gg::set_gate_up(sa, dxs, D, didx, dh2, F, s, dx16);
            CU(DPCT_CHECK_ERROR(s->wait()));
            const bool same = host(dh2, (size_t) R * F) == h16;
            std::printf("  set gate/up, %d rows, F16 rows given       %s\n", R, same ? "ok    (bit for bit the F32 rows')" : "FAIL");
            if (!same) ++g_fail;
            DPCT_CHECK_ERROR(sycl::free(dx16, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(dh2, dpct::get_in_order_queue()));
        }
        std::vector<float> hgot((size_t) R * F);
        std::vector<double> hwant((size_t) R * F), ywant((size_t) R * D);
        // (an expert of at most 16 rows takes the light kernels: its inputs rounded to int8 per 32, as the token path's)
        int n_light = 0;
        for (int e = 0; e < n_exp; ++e) n_light += bounds[e + 1] - bounds[e] <= 16 ? bounds[e + 1] - bounds[e] : 0;
        for (int r = 0; r < R; ++r) {
            const bool light = bounds[owner[r] + 1] - bounds[owner[r]] <= 16;
            const std::vector<float> xq = light ? q8_round(xs.data() + (size_t) idx[r] * D, D) : std::vector<float>();
            const float* xr = light ? xq.data() : xs.data() + (size_t) idx[r] * D;
            std::vector<float> hr(F);
            for (int f = 0; f < F; ++f) {
                hwant[(size_t) r * F + f] =
                    swiglu(mx_dot(emat(E, owner[r], 0), D, f, xr), mx_dot(emat(E, owner[r], 1), D, f, xr), lim);
                hgot[(size_t)r * F + f] =
                    sycl::vec<sycl::half, 1>(
                        *(const sycl::half *)&h16[(size_t)r * F + f])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
                hr[f] = hgot[(size_t) r * F + f];   // the down from the F16 h the kernel kept
            }
            if (light) hr = q8_round(hr.data(), F);
            for (int d = 0; d < D; ++d) ywant[(size_t) r * D + d] = mx_dot(emat(E, owner[r], 2), F, d, hr.data());
        }
        char sw[64];
        std::snprintf(sw, sizeof(sw), "set gate/up (F16 h), %d rows, %d light", R, n_light);
        expect(sw, hgot.data(), hwant.data(), hwant.size(), 2e-3);
        std::snprintf(sw, sizeof(sw), "set down, %d rows, %d light", R, n_light);
        expect(sw, y.data(), ywant.data(), ywant.size(), n_light > 0 ? 1e-4 : 5e-5);
        DPCT_CHECK_ERROR(sycl::free(dxs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dbd, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(didx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh16, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
    }
    // the CPU lane's rows
    {
        const int n = 3;
        const float* xp[n] = {x.data(), x.data() + D, x.data() + 2 * D};
        std::vector<float> y((size_t) n * 100);
        float* yp[n] = {y.data(), y.data() + 100, y.data() + 200};
        gg::mx_cpu_rows(emat(E, 5, 0), gg::mx_row_bytes(D), D, 7, 107, xp, n, yp);
        std::vector<double> want2((size_t) n * 100);
        for (int i = 0; i < n; ++i)
            for (int r = 7; r < 107; ++r) want2[(size_t) i * 100 + r - 7] = mx_dot(emat(E, 5, 0), D, r, xp[i]);
        expect("CPU lane rows", y.data(), want2.data(), want2.size(), 5e-5);
    }
    // the CPU lane's int8 rows (gg::mx_rows), every tier this CPU runs: the gate and the down shapes, 1..9 tokens (past
    // a call's 8), against the double reference on the q8-rounded activations; the tiers against the scalar one; the
    // activation's bytes (vector and scalar quant, whole and by bands) against q8_round's values
    {
        const int NT = 9, R0 = 5, R1 = 69;
        for (int down = 0; down < 2; ++down) {
            const int k = down ? F : D;
            const uint8_t* w = emat(E, 7, down ? 2 : 0);
            const size_t rb = gg::mx_row_bytes(k), ab = gg::mx_act_bytes(k);
            std::vector<float> xs((size_t) NT * k);
            for (auto& v : xs) v = down ? frand(0.05f) : frand();
            for (int j = 0; j < 32; ++j) xs[(size_t) 2 * k + 32 + j] = 0.0f;   // (an all-zero block: scale 0)
            std::vector<uint8_t> act((size_t) NT * ab), act_s(ab), act_b(ab);
            const void* ap[NT];
            bool q_ok = true;
            for (int i = 0; i < NT; ++i) {
                uint8_t* a = act.data() + (size_t) i * ab;
                gg::mx_quant(xs.data() + (size_t) i * k, k, a);
                gg::mx_quant_blocks_scalar(xs.data() + (size_t) i * k, 0, k / 32, act_s.data(), k);
                for (int b0 = 0; b0 < k / 32; b0 += 2)   // (by bands of 2 blocks, as the lane's jobs write h)
                    gg::mx_quant_blocks(xs.data() + (size_t) i * k + 32 * b0, b0, b0 + 2, act_b.data(), k);
                q_ok = q_ok && std::memcmp(a, act_s.data(), ab) == 0 && std::memcmp(a, act_b.data(), ab) == 0;
                const std::vector<float> xr = q8_round(xs.data() + (size_t) i * k, k);
                for (int b = 0; b < k / 32; ++b)
                    for (int j = 0; j < 32; ++j) {
                        const int q = gg::mx_act_value(a, b, j);
                        const float sc = gg::mx_act_scale(a, k, b);
                        q_ok = q_ok && (float) ((double) q * sc) == xr[(size_t) b * 32 + j];
                    }
                ap[i] = a;
            }
            if (!q_ok) ++g_fail;
            std::printf("%-44s %s\n", down ? "CPU int8 quant (down's k)" : "CPU int8 quant (gate's k)",
                        q_ok ? "ok    vector = scalar = bands = q8_round" : "FAIL");
            std::vector<double> want3((size_t) NT * (R1 - R0));
            for (int i = 0; i < NT; ++i) {
                const std::vector<float> xr = q8_round(xs.data() + (size_t) i * k, k);
                for (int r = R0; r < R1; ++r) want3[(size_t) i * (R1 - R0) + r - R0] = mx_dot(w, k, r, xr.data());
            }
            std::vector<float> ref((size_t) NT * (R1 - R0));
            for (int t = 0; t < gg::kMxTiers; ++t) {
                if (!gg::mx_tier_ok(t)) continue;
                for (int n : {1, 2, 3, 8, 9}) {
                    std::vector<float> y((size_t) n * (R1 - R0));
                    std::vector<float*> yp((size_t) n);
                    for (int i = 0; i < n; ++i) yp[(size_t) i] = y.data() + (size_t) i * (R1 - R0);
                    gg::mx_rows_tier(t, w, rb, k, R0, R1, ap, n, yp.data(), t == gg::kMxScalar ? 0 : 256);
                    char what[96];
                    std::snprintf(what, sizeof what, "CPU int8 rows %s %s n=%d", down ? "down" : "gate",
                                  gg::mx_tier_name(t), n);
                    expect(what, y.data(), want3.data(), y.size(), 5e-5);
                    if (t == gg::kMxScalar && n == NT) ref = y;
                    if (t != gg::kMxScalar && !ref.empty()) {   // (every tier the same bits as the scalar one)
                        const bool same = std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) == 0;
                        if (!same) ++g_fail;
                        std::printf("  %-42s %s\n", what, same ? "ok    bit-identical to the scalar tier" : "FAIL  differs from the scalar tier");
                    }
                }
            }
        }
        std::printf("CPU int8 rows: this CPU's tier %s\n", gg::mx_tier_name(gg::mx_tier()));
    }
    DPCT_CHECK_ERROR(sycl::free(E.dev, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dsh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dcpu, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dflag, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dgp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dgs, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dge, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dng, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dwh, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(dpart, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dwo, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- the low-bit types (ds4_iq)
// random blocks of a type: random bytes, the block scales small normal values (every grid index, sign and code);
// MXFP4: mx_rand's (a role of a layer that mixes it with the low-bit types)
std::vector<uint8_t> q_rand(int type, int n, int k) {
    if (type == gg::kTypeMXFP4) return mx_rand(n, k);
    const size_t rb = gg::type_row_bytes(type, k), bb = (size_t) gg::iq::block_bytes(type);
    std::vector<uint8_t> w(rb * n);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    auto put = [&](size_t at, float f) {
        const sycl::half h =
            sycl::vec<float, 1>(f)
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        std::memcpy(&w[at], &h, 2);
    };
    for (size_t o = 0; o < w.size(); o += bb) {
        const float d = 0.001f + 0.002f * std::fabs(frand());
        switch (type) {
            case gg::iq::kQ4_K:
            case gg::iq::kQ5_K: put(o, d), put(o + 2, 0.5f * d); break;
            case gg::iq::kQ2_K: put(o + 80, d), put(o + 82, 0.5f * d); break;
            case gg::iq::kQ3_K: put(o + 108, d); break;
            case gg::iq::kQ6_K: put(o + 208, d); break;
            case gg::iq::kIQ1_M: {   // (d: an F16 in the top nibbles of the 4 scale words, bytes 48..55)
                const sycl::half h =
                    sycl::vec<float, 1>(d)
                        .convert<sycl::half,
                                 sycl::rounding_mode::automatic>()[0];
                uint16_t u;
                std::memcpy(&u, &h, 2);
                for (int i = 0; i < 4; ++i) {
                    uint16_t sw;
                    std::memcpy(&sw, &w[o + 48 + 2 * i], 2);
                    sw = (uint16_t) ((sw & 0x0FFFu) | (((u >> (4 * i)) & 0xFu) << 12));
                    std::memcpy(&w[o + 48 + 2 * i], &sw, 2);
                }
                break;
            }
            default: put(o, d); break;   // (the i-quants: d first)
        }
    }
    return w;
}
// a row's dot with x in double, the weights ggml's dequantize_row_* values
double q_dot(int type, const uint8_t* row, int k, const float* x) {
    static thread_local std::vector<float> w;
    w.resize(k);
    ggml_get_type_traits((ggml_type) type)->to_float(row, w.data(), k);
    double s = 0;
    for (int i = 0; i < k; ++i) s += (double) w[i] * x[i];
    return s;
}
const char* tn(int t) { return gg::type_name(t); }
const int kQTypes[] = {gg::iq::kIQ2_XXS, gg::iq::kIQ2_S, gg::iq::kIQ3_XXS, gg::iq::kIQ3_S, gg::iq::kIQ4_XS,
                       gg::iq::kQ2_K,    gg::iq::kQ3_K, gg::iq::kQ4_K,    gg::iq::kIQ1_S, gg::iq::kIQ1_M,
                       gg::iq::kIQ4_NL,  gg::iq::kIQ2_XS,  gg::iq::kQ5_K,  gg::iq::kQ6_K};   // (the last three: dense
                                                                                             //  weights / other GGUFs'
                                                                                             //  experts)

// n rows of type t (k values each) through the decode kernels and the prompt path's f16_rows against ggml's own
// dequantize_row_* values: the kernels' F32 values equal, f16_rows' halves equal to ggml's rounded to F16
bool check_rows(int t, const std::vector<uint8_t> &w, int k, int n,
                const char *label, dpct::queue_ptr s) try {
    std::vector<float> want((size_t) n * k);
    ggml_get_type_traits((ggml_type) t)->to_float(w.data(), want.data(), (int64_t) n * k);
    uint8_t* dw = dev(w);
    float* dsub = dev(std::vector<float>((size_t) n * k, -1.0f));
    float* dtile = dev(std::vector<float>((size_t) n * k, -1.0f));
    uint16_t* dh = nullptr;
    CU(DPCT_CHECK_ERROR(dh = (uint16_t *)sycl::malloc_device(
                            (size_t)n * k * 2, dpct::get_in_order_queue())));
    const bool ran = gg::iq::decode_values(t, dw, k, n, dsub, dtile, s);
    const bool ran16 = gg::iq::f16_rows(t, dw, k, n, dh, k, s);
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> gs = host(dsub, (size_t) n * k), gt = host(dtile, (size_t) n * k);
    std::vector<uint16_t> gh((size_t) n * k);
    CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                            .memcpy(gh.data(), dh, gh.size() * 2)
                            .wait()));
    size_t bs = 0, bt = 0, bh = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        bs += !(gs[i] == want[i]);
        bt += !(gt[i] == want[i]);
        const sycl::half wh =
            sycl::vec<float, 1>(want[i])
                .convert<sycl::half, sycl::rounding_mode::rte>()[0];
        uint16_t u;
        std::memcpy(&u, &wh, 2);
        bh += gh[i] != u && !((gh[i] | u) == 0x8000u);   // (a zero's sign aside)
    }
    const bool ok = ran && ran16 && bs == 0 && bt == 0 && bh == 0;
    if (!ok) ++g_fail;
    std::printf("%-52s %s  %d values: kernels %zu, tiles %zu, f16_rows %zu differ%s\n", label, ok ? "ok  " : "FAIL",
                n * k, bs, bt, bh, ran && ran16 ? "" : " (not run)");
    DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dsub, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dtile, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue()));
    return ok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the prompt path's rows (f16_rows) for every type on random blocks
void test_f16_rows(dpct::queue_ptr s) {
    for (int t : kQTypes) {
        char what[96];
        std::snprintf(what, sizeof what, "rows %s = ggml's (kernels, tiles, f16_rows)", tn(t));
        check_rows(t, q_rand(t, 24, 2048), 2048, 24, what, s);
    }
}

// every low-bit type's decode against ggml's own dequantize_row_* on random blocks: the token / window / light
// kernels' codes times their scales, and the prompt tiles' loader - each value equal to ggml's (a zero's sign aside);
// IQ1_M with the persistent kernels on (its code table) and off (the grid)
void test_decode_values(dpct::queue_ptr s) try {
    std::vector<std::pair<int, int>> runs;   // (type, set_persist's: -1 the environment's)
    for (int t : kQTypes) {
        if (t != gg::iq::kIQ1_M) runs.push_back({t, -1});
        else runs.push_back({t, 0}), runs.push_back({t, 1});
    }
    for (const auto& [t, pm] : runs) {
        gg::iq::set_persist(pm);
        const bool table = t == gg::iq::kIQ1_M && gg::iq::persist_on();
        const int k = 2048, n = 40;
        const std::vector<uint8_t> w = q_rand(t, n, k);
        std::vector<float> want((size_t) n * k);
        ggml_get_type_traits((ggml_type) t)->to_float(w.data(), want.data(), (int64_t) n * k);
        uint8_t* dw = dev(w);
        float* dsub = dev(std::vector<float>((size_t) n * k, -1.0f));
        float* dtile = dev(std::vector<float>((size_t) n * k, -1.0f));
        const bool ran = gg::iq::decode_values(t, dw, k, n, dsub, dtile, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        const std::vector<float> gs = host(dsub, (size_t) n * k), gt = host(dtile, (size_t) n * k);
        size_t bs = 0, bt = 0, at = want.size();
        for (size_t i = 0; i < want.size(); ++i) {
            const bool a = !(gs[i] == want[i]), b = !(gt[i] == want[i]);
            bs += a;
            bt += b;
            if ((a || b) && at == want.size()) at = i;
        }
        const bool ok = ran && bs == 0 && bt == 0;
        if (!ok) ++g_fail;
        char what[96];
        std::snprintf(what, sizeof what, "decode %s%s = ggml's dequantize_row", tn(t), table ? " (code table)" : "");
        if (ok) std::printf("%-44s ok    %d values, kernels and tiles\n", what, n * k);
        else
            std::printf("%-44s FAIL  %s%zu kernel / %zu tile values differ (first at %zu: %.9g / %.9g vs %.9g)\n", what,
                        ran ? "" : "not run; ", bs, bt, at, at < want.size() ? gs[at] : 0.0f,
                        at < want.size() ? gt[at] : 0.0f, at < want.size() ? want[at] : 0.0f);
        DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dsub, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dtile, dpct::get_in_order_queue()));
    }
    gg::iq::set_persist(-1);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void test_mv_q(int type, dpct::queue_ptr s) try {
    for (int nc : {1, 3, 16}) {
        const int k = 768, n = 136;
        std::vector<uint8_t> wq = q_rand(type, n, k);
        const size_t xcs = (size_t) k + 8;
        std::vector<float> x(xcs * nc), bias(n);
        for (auto& v : x) v = frand();
        for (auto& v : bias) v = frand(0.1f);
        float *dx = dev(x), *db = dev(bias), *dy = dev(std::vector<float>((size_t) n * nc));
        uint8_t* dw = dev(wq);
        x3::Mat m;
        m.fmt = gg::kFmtGG;
        m.gg_type = type;
        m.raw = dw;
        m.k = k;
        m.n = n;
        x3::MvJob j;
        j.m = &m;
        j.xf = dx;
        j.y = dy;
        j.bias = db;
        j.alpha = 0.5f;
        j.ncol = nc;
        j.xf_cs = xcs;
        j.y_cs = n;
        if (!gg::mv(&j, 1, s)) ++g_fail;
        CU(DPCT_CHECK_ERROR(s->wait()));
        std::vector<float> y = host(dy, (size_t) n * nc);
        std::vector<double> want((size_t) n * nc);
        for (int c = 0; c < nc; ++c) {
            const std::vector<float> xr = q8_round(x.data() + c * xcs, k);
            for (int r = 0; r < n; ++r)
                want[(size_t) c * n + r] = 0.5 * q_dot(type, wq.data() + r * gg::type_row_bytes(type, k), k, xr.data()) + bias[r];
        }
        char what[96];
        std::snprintf(what, sizeof(what), "mv %s, %d activations", tn(type), nc);
        expect(what, y.data(), want.data(), want.size(), 2e-5);
        DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(db, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// --parallel's multi step (maya-ds4 Model::step_multi): the rows of several conversations through one mv - each
// activation's outputs bit for bit its own mv alone, whatever its place among the others (every dense format, every
// low-bit one; the decode's activation counts)
void test_mv_rows(dpct::queue_ptr s) try {
    std::vector<int> fmts = {-gg::kFmtBF16 - 1, -gg::kFmtMXFP4 - 1, -gg::kFmtQ8_0 - 1};   // (negative: a dense format)
    for (int t : kQTypes) fmts.push_back(t);
    for (int f : fmts) {
        const bool lowbit = f >= 0;
        const int fmt = lowbit ? gg::kFmtGG : -f - 1;
        const int k = 1024, n = 264;
        std::vector<uint16_t> wb;
        std::vector<uint8_t> wm;
        if (fmt == gg::kFmtBF16) {
            wb.resize((size_t) n * k);
            for (auto& v : wb) v = f2bf(frand(0.05f));
        } else if (lowbit) wm = q_rand(f, n, k);
        else wm = fmt == gg::kFmtMXFP4 ? mx_rand(n, k) : q8_rand(n, k);
        void* dw = fmt == gg::kFmtBF16 ? (void*) dev(wb) : (void*) dev(wm);
        x3::Mat m;
        m.fmt = fmt;
        if (lowbit) m.gg_type = f;
        m.raw = dw;
        m.k = k;
        m.n = n;
        bool same = true;
        for (int nc : {2, 4, 8, 16}) {
            const size_t xcs = (size_t) k;
            std::vector<float> x(xcs * nc);
            for (auto& v : x) v = frand();
            float* dx = dev(x);
            float* dy = dev(std::vector<float>((size_t) n * nc, 0.0f));
            float* dy1 = dev(std::vector<float>((size_t) n, 0.0f));
            x3::MvJob j;
            j.m = &m;
            j.xf = dx;
            j.y = dy;
            j.ncol = nc;
            j.xf_cs = xcs;
            j.y_cs = n;
            if (!gg::mv(&j, 1, s)) ++g_fail;
            CU(DPCT_CHECK_ERROR(s->wait()));
            const std::vector<float> y = host(dy, (size_t) n * nc);
            for (int c = 0; c < nc; ++c) {
                x3::MvJob j1 = j;
                j1.xf = dx + (size_t) c * xcs;
                j1.y = dy1;
                j1.ncol = 1;
                if (!gg::mv(&j1, 1, s)) ++g_fail;
                CU(DPCT_CHECK_ERROR(s->wait()));
                const std::vector<float> y1 = host(dy1, (size_t) n);
                same = same && std::memcmp(y1.data(), y.data() + (size_t) c * n, (size_t) n * 4) == 0;
            }
            DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(dy1, dpct::get_in_order_queue()));
        }
        if (!same) ++g_fail;
        char what[96];
        std::snprintf(what, sizeof(what), "mv rows %s: each of 2 / 4 / 8 / 16 alone, bit for bit",
                      lowbit ? tn(f) : fmt == gg::kFmtBF16 ? "BF16" : fmt == gg::kFmtMXFP4 ? "MXFP4" : "Q8_0");
        std::printf("%-60s %s\n", what, same ? "ok" : "FAIL");
        sycl::free(dw, dpct::get_in_order_queue());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

struct QExperts {
    int D, F, n_exp, tg, td;
    x3::ExpertLayout lay;
    size_t blob;
    std::vector<uint8_t> host;
    uint8_t* dev = nullptr;
    const uint8_t* mat(int e, int r) const { return host.data() + e * blob + lay.trellis[r]; }
    size_t rb(int r) const { return gg::type_row_bytes(r < 2 ? tg : td, r < 2 ? D : F); }
    double dot(int e, int r, int row, const float* x) const {
        return q_dot(r < 2 ? tg : td, mat(e, r) + row * rb(r), r < 2 ? D : F, x);
    }
};
QExperts make_q(int D, int F, int n_exp, int tg, int td) {
    QExperts E{D, F, n_exp, tg, td, {}, 0, {}, nullptr};
    size_t off = 0;
    for (int r = 0; r < 3; ++r) {
        E.lay.trellis[r] = off;
        E.lay.gg_type[r] = r < 2 ? tg : td;
        off += ((r < 2 ? F : D) * gg::type_row_bytes(E.lay.gg_type[r], r < 2 ? D : F) + 255) / 256 * 256;
    }
    E.lay.fmt = gg::kFmtMXFP4;
    E.blob = off;
    E.host.assign(E.blob * n_exp, 0);
    for (int e = 0; e < n_exp; ++e)
        for (int r = 0; r < 3; ++r) {
            const std::vector<uint8_t> m = q_rand(E.lay.gg_type[r], r < 2 ? F : D, r < 2 ? D : F);
            std::memcpy(E.host.data() + e * E.blob + E.lay.trellis[r], m.data(), m.size());
        }
    E.dev = dev(E.host);
    return E;
}

// ---- DS4_LANE_PARITY (MAYA_DS4_LANE_PARITY, mw00/project-maya#644)
// exp_portable on the device and on the host: the same bits over a sweep of inputs (every 4099th float bit pattern with
// |x| < 100, NaNs and infinities), and within 1 ulp of e^x where the result is normal
__dpct_inline__ void par_exp_kernel(const float *x, float *y, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = (int)(item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                        item_ct1.get_local_id(2));
    if (i < n) y[i] = maya::ds4::par::exp_portable(x[i]);
}
void test_par_exp(dpct::queue_ptr s) try {
    std::vector<float> x;
    for (uint64_t b = 0; b <= 0xFFFFFFFFull; b += 4099) {
        const uint32_t u = (uint32_t) b;
        float f;
        std::memcpy(&f, &u, 4);
        if (!(std::fabs(f) < 100.0f) && !(std::isinf(f) || std::isnan(f))) continue;
        x.push_back(f);
    }
    for (float f : {0.0f, -0.0f, 88.72283f, 88.7228f, -87.0f, -86.99999f, 1e-30f, -1e-30f}) x.push_back(f);
    const int n = (int) x.size();
    float* dx = dev(x);
    float* dy = dev(std::vector<float>(x.size()));
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class par_exp_kernel_ad9b07>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                par_exp_kernel(dx, dy, n);
            });
    }
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> got = host(dy, x.size());
    long diff = 0;
    double worst = 0.0;
    for (int i = 0; i < n; ++i) {
        const float h = maya::ds4::par::exp_portable(x[i]);
        if (std::memcmp(&h, &got[(size_t) i], 4) != 0) ++diff;
        const double want = std::exp((double) x[i]);
        if (x[i] >= -87.0f && std::isfinite(want) && want <= 3.4028234663852886e38) {   // (below e^-87: 0 by design)
            const double ulp = std::ldexp(1.0, std::ilogb(want) - 23);
            worst = std::max(worst, std::fabs((double) h - want) / ulp);
        }
    }
    const bool ok = diff == 0 && worst <= 1.0;
    if (!ok) ++g_fail;
    std::printf("%-52s %s  %d inputs, %ld differ, worst %.3f ulp\n", "exp_portable: device == host, <= 1 ulp (x >= -87)", ok ? "ok  " : "FAIL",
                n, diff, worst);
    DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
// an expert on the CPU lane in the device's arithmetic: the token path and the window with some picks answered by the
// lane (par:: rows, their outputs as cpu_picks) bit for bit the same as with every pick in VRAM, and the lane's h bit for
// bit the device's
void test_lane_parity(int D, int F, int tg, int td, dpct::queue_ptr s) try {
    namespace par = maya::ds4::par;
    char what[112];
    std::snprintf(what, sizeof(what), "lane parity %s/%s (D %d, F %d)", tn(tg), tn(td), D, F);
    if (!gg::lane_parity()) {
        std::printf("%-52s skip  (DS4_IQ_Q8K=0, or an AMD build)\n", what);
        return;
    }
    const int n_exp = 10, k = 6, T = 4;
    const float lim = 10.0f;
    QExperts E = make_q(D, F, n_exp, tg, td);
    std::vector<int> pick((size_t) T * 8, 0);
    std::vector<float> pw((size_t) T * 8, 0.0f);
    std::vector<unsigned long long> pa((size_t) T * 8, 0ull), pb((size_t) T * 8, 0ull);
    std::vector<int> pmask(T, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(n_exp);
        for (int i = 0; i < n_exp; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (int i = 0; i < k; ++i) {
            pick[t * 8 + i] = all[i];
            pw[t * 8 + i] = 0.05f + 0.3f * std::fabs(frand());
            pa[t * 8 + i] = (unsigned long long) (E.dev + (size_t) all[i] * E.blob);
            const bool lane = (t + i) % 3 == 0 || (t == 3 && i < 4);   // (token 3: most of its picks on the lane)
            pb[t * 8 + i] = lane ? 0ull : pa[t * 8 + i];
            if (lane) pmask[t] |= 1 << i;
        }
    }
    std::vector<float> x((size_t) T * D), sh((size_t) T * D);
    for (auto& v : x) v = frand();
    for (auto& v : sh) v = frand(0.1f);
    float *dx = dev(x), *dsh = dev(sh), *dpw = dev(pw);
    unsigned long long *dpa = dev(pa), *dpb = dev(pb);
    int* dpm = dev(pmask);
    float* dh = dev(std::vector<float>((size_t) 8 * F));
    float* dout = dev(std::vector<float>(D));
    // A: every pick in VRAM, the token path
    std::vector<float> outA((size_t) T * D), hA((size_t) T * 8 * F);
    for (int t = 0; t < T; ++t) {
        x3::MoeArgs a;
        a.plan_ptr = dpa + t * 8;
        a.plan_w = dpw + t * 8;
        a.lay = E.lay;
        a.k = k;
        a.n_embd = D;
        a.n_ff = F;
        a.limit = lim;
        gg::moe_gate_up(a, dx + (size_t) t * D, dh, s);
        gg::moe_down(a, dh, dsh + (size_t) t * D, dout, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                .memcpy(outA.data() + (size_t)t * D, dout, (size_t)D * 4)
                .wait()));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                .memcpy(hA.data() + (size_t)t * 8 * F, dh, (size_t)8 * F * 4)
                .wait()));
    }
    // the lane's picks: each expert's tokens in one call (nt up to 3), its h checked against the device's
    std::vector<float> picks((size_t) T * 8 * D, 0.0f);
    long hdiff = 0, hn = 0;
    for (int e = 0; e < n_exp; ++e) {
        std::vector<std::pair<int, int>> ti;   // (t, i) of the lane's picks of e
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < k; ++i)
                if (pick[t * 8 + i] == e && ((pmask[t] >> i) & 1)) ti.push_back({t, i});
        if (ti.empty()) continue;
        const int nt = (int) ti.size();
        std::vector<std::vector<uint8_t>> xa(nt, std::vector<uint8_t>(par::act_bytes(D))),
            ha(nt, std::vector<uint8_t>(par::act_bytes(F)));
        std::vector<std::vector<float>> hh(nt, std::vector<float>(F));
        const void* ap[8];
        const void* hp[8];
        float* hw[8];
        float* yw[8];
        for (int j = 0; j < nt; ++j) {
            par::quant(tg, x.data() + (size_t) ti[j].first * D, D, xa[j].data());
            ap[j] = xa[j].data();
            hw[j] = hh[j].data();
        }
        par::gate_up(tg, E.mat(e, 0), E.mat(e, 1), D, ap, nt, hw, 0, F, lim);
        for (int j = 0; j < nt; ++j) {
            const float* hd = hA.data() + ((size_t) ti[j].first * 8 + ti[j].second) * F;
            for (int f = 0; f < F; ++f) hdiff += std::memcmp(&hh[j][f], &hd[f], 4) != 0, ++hn;
            par::quant(td, hh[j].data(), F, ha[j].data());
            hp[j] = ha[j].data();
            yw[j] = picks.data() + ((size_t) ti[j].first * 8 + ti[j].second) * D;
        }
        par::down(td, E.mat(e, 2), F, hp, nt, yw, 0, D);
    }
    float* dpk = dev(picks);
    // B: the token path with the lane's picks
    std::vector<float> outB((size_t) T * D);
    for (int t = 0; t < T; ++t) {
        x3::MoeArgs a;
        a.plan_ptr = dpb + t * 8;
        a.plan_w = dpw + t * 8;
        a.cpu_picks = dpk + (size_t) t * 8 * D;
        a.cpu_pick_stride = (size_t) D;
        a.cpu_pmask = dpm + t;
        a.lay = E.lay;
        a.k = k;
        a.n_embd = D;
        a.n_ff = F;
        a.limit = lim;
        gg::moe_gate_up(a, dx + (size_t) t * D, dh, s);
        gg::moe_down(a, dh, dsh + (size_t) t * D, dout, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                .memcpy(outB.data() + (size_t)t * D, dout, (size_t)D * 4)
                .wait()));
    }
    // C: the window with the lane's picks
    std::vector<unsigned long long> gptr;
    std::vector<int> gstart, gent;
    for (int x0 = 0; x0 < n_exp; ++x0) {
        std::vector<int> ents;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < k; ++i)
                if (pick[t * 8 + i] == x0 && pb[t * 8 + i] != 0ull) ents.push_back(t * 8 + i);
        if (ents.empty()) continue;
        gptr.push_back((unsigned long long) (E.dev + (size_t) x0 * E.blob));
        gstart.push_back((int) gent.size());
        for (int e : ents) gent.push_back(e);
    }
    gstart.push_back((int) gent.size());
    std::vector<int> ng(1, (int) gptr.size());
    unsigned long long* dgp = dev(gptr);
    int *dgs = dev(gstart), *dge = dev(gent), *dng = dev(ng);
    float* dwh = dev(std::vector<float>((size_t) T * 8 * F));
    float* dpart = dev(std::vector<float>((size_t) T * 8 * D));
    float* dwo = dev(std::vector<float>((size_t) T * D));
    x3::WinArgs w;
    w.grp_ptr = dgp;
    w.grp_start = dgs;
    w.grp_ent = dge;
    w.n_groups = dng;
    w.plan_ptr = dpb;
    w.plan_w = dpw;
    w.cpu_picks = dpk;
    w.cpu_pick_stride = (size_t) D;
    w.cpu_pmask = dpm;
    w.x = dx;
    w.x_stride = D;
    w.h = dwh;
    w.part = dpart;
    w.sh_out = dsh;
    w.out = dwo;
    w.out_stride = D;
    w.lay = E.lay;
    w.T = T;
    w.k = k;
    w.n_embd = D;
    w.n_ff = F;
    w.limit = lim;
    if (!gg::win_experts(w, s)) ++g_fail;
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> winB = host(dwo, (size_t) T * D);
    const bool tokB = std::memcmp(outB.data(), outA.data(), outA.size() * 4) == 0;
    const bool winOk = std::memcmp(winB.data(), outA.data(), outA.size() * 4) == 0;
    double md = 0.0;
    for (size_t i = 0; i < outA.size(); ++i) md = std::max(md, (double) std::fabs(outB[i] - outA[i]));
    const bool ok = hdiff == 0 && tokB && winOk;
    if (!ok) ++g_fail;
    int nl = 0;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < 8; ++i) nl += (pmask[t] >> i) & 1;
    std::printf("%-52s %s  %d of %d picks on the lane (%s rows): h %ld/%ld differ, token %s, window %s%s\n", what,
                ok ? "ok  " : "FAIL", nl, T * k, par::form(), hdiff, hn, tokB ? "same" : "DIFFERS", winOk ? "same" : "DIFFERS",
                tokB ? "" : (" (max |d| " + std::to_string(md) + ")").c_str());
    DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dsh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpa, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpb, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpm, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(dpk, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dgp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dgs, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dge, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dng, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dwh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpart, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dwo, dpct::get_in_order_queue()));
    sycl::free(E.dev, dpct::get_in_order_queue());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
void test_lane_parity_all(
    dpct::queue_ptr s) { // (on for these, whatever MAYA_DS4_LANE_PARITY says)
#if defined(MAYA_USE_HIP)
    std::printf("%-52s skip  (an AMD build: the setting is ignored there)\n", "lane parity");
    return;
#endif
    test_par_exp(s);
    gg::lane_parity_mode(1);
    const int pairs[5][2] = {{GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS}, {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S},
                             {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S}, {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S},
                             {gg::kTypeMXFP4, gg::kTypeMXFP4}};   // (a GGUF's MXFP4 experts: both roles)
    for (const auto& pr : pairs)
        for (const auto& df : {std::make_pair(5120, 2304), std::make_pair(512, 256), std::make_pair(1024, 768)})
            test_lane_parity(df.first, df.second, pr[0], pr[1], s);
    gg::lane_parity_mode(-1);
}

// test_experts' checks for low-bit experts: the token path, the window (bit for bit the token path's), the prompt sets
// and the CPU lane (ggml-cpu's arithmetic: Q8_K activations, so against a reference on those)
void test_experts_q(int D, int F, int tg, int td, dpct::queue_ptr s) {
    const int n_exp = 10, k = 6, T = 4;
    const float lim = 10.0f;
    QExperts E = make_q(D, F, n_exp, tg, td);
    std::vector<int> pick((size_t) T * 8, 0);
    std::vector<float> pw((size_t) T * 8, 0.0f);
    std::vector<unsigned long long> pp((size_t) T * 8, 0ull);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(n_exp);
        for (int i = 0; i < n_exp; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (int i = 0; i < k; ++i) {
            pick[t * 8 + i] = all[i];
            pw[t * 8 + i] = 0.2f + 0.1f * frand();
            const bool on = !(t == 2 && i == 3);
            pp[t * 8 + i] = on ? (unsigned long long) (E.dev + (size_t) all[i] * E.blob) : 0ull;
        }
    }
    std::vector<float> x((size_t) T * D), sh((size_t) T * D), cpu((size_t) T * D);
    for (auto& v : x) v = frand();
    for (auto& v : sh) v = frand(0.1f);
    for (auto& v : cpu) v = frand(0.1f);
    std::vector<int> cflag(T, 0);
    cflag[1] = 1;
    float *dx = dev(x), *dsh = dev(sh), *dcpu = dev(cpu), *dpw = dev(pw);
    unsigned long long* dpp = dev(pp);
    int* dflag = dev(cflag);
    std::vector<float> tok((size_t) T * D), gh((size_t) T * 8 * F);
    float* dh = dev(std::vector<float>((size_t) 8 * F));
    float* dout = dev(std::vector<float>(D));
    for (int t = 0; t < T; ++t) {
        x3::MoeArgs a;
        a.plan_ptr = dpp + t * 8;
        a.plan_w = dpw + t * 8;
        a.cpu_part = dcpu + (size_t) t * D;
        a.cpu_flag = dflag + t;
        a.lay = E.lay;
        a.k = k;
        a.n_embd = D;
        a.n_ff = F;
        a.limit = lim;
        gg::moe_gate_up(a, dx + (size_t) t * D, dh, s);
        gg::moe_down(a, dh, dsh + (size_t) t * D, dout, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                .memcpy(tok.data() + (size_t)t * D, dout, (size_t)D * 4)
                .wait()));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                .memcpy(gh.data() + (size_t)t * 8 * F, dh, (size_t)8 * F * 4)
                .wait()));
    }
    // the reference: gate / up in double on the int8 x, then the down on the device's own h rounded as the kernels
    // round it (an h within F32 rounding of the double one can still round to the next int8 - a test artefact, not the
    // kernels': the GPU's swiglu is F32), the h checked against the double one apart.  Each role's input rounded as its
    // kernels round it: an MXFP4 role's per 32 (q8_quant), a low-bit one's as act_round
    auto role_round = [](int type, const float* v, int kk) {
        return type == gg::kTypeMXFP4 ? q8_round(v, kk) : act_round(v, kk);
    };
    std::vector<double> want((size_t) T * D, 0.0), hwant;
    std::vector<float> hgot;
    for (int t = 0; t < T; ++t) {
        const std::vector<float> xr = role_round(tg, x.data() + (size_t) t * D, D);
        for (int i = 0; i < k; ++i) {
            if (pp[t * 8 + i] == 0ull) continue;
            const int e = pick[t * 8 + i];
            const float* h = gh.data() + ((size_t) t * 8 + i) * F;
            for (int f = 0; f < F; ++f) {
                hwant.push_back(swiglu(E.dot(e, 0, f, xr.data()), E.dot(e, 1, f, xr.data()), lim));
                hgot.push_back(h[f]);
            }
            const std::vector<float> hr = role_round(td, h, F);
            for (int d = 0; d < D; ++d) want[(size_t) t * D + d] += pw[t * 8 + i] * E.dot(e, 2, d, hr.data());
        }
        for (int d = 0; d < D; ++d)
            want[(size_t) t * D + d] += (cflag[t] ? cpu[(size_t) t * D + d] : 0.0f) + sh[(size_t) t * D + d];
    }
    char what[96];
    std::snprintf(what, sizeof(what), "%s/%s token experts (D %d, F %d)", tn(tg), tn(td), D, F);
    expect(what, tok.data(), want.data(), want.size(), 1e-3);
    // (1e-3 as the output's: on HIP / Windows one token's host-emulated Q8_K x took an int8 apart from the device's -
    // 2e-4 at full size; the device's Q8_K is byte for byte the CPU lane's, test_q8k)
    expect("  ... their h (gate / up, swiglu)", hgot.data(), hwant.data(), hwant.size(), 1e-3);
    // the window
    std::vector<unsigned long long> gptr;
    std::vector<int> gstart, gent;
    for (int x0 = 0; x0 < n_exp; ++x0) {
        std::vector<int> ents;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < k; ++i)
                if (pick[t * 8 + i] == x0 && pp[t * 8 + i] != 0ull) ents.push_back(t * 8 + i);
        if (ents.empty()) continue;
        gptr.push_back((unsigned long long) (E.dev + (size_t) x0 * E.blob));
        gstart.push_back((int) gent.size());
        for (int e : ents) gent.push_back(e);
    }
    gstart.push_back((int) gent.size());
    std::vector<int> ng(1, (int) gptr.size());
    unsigned long long* dgp = dev(gptr);
    int *dgs = dev(gstart), *dge = dev(gent), *dng = dev(ng);
    float* dwh = dev(std::vector<float>((size_t) T * 8 * F));
    float* dpart = dev(std::vector<float>((size_t) T * 8 * D));
    float* dwo = dev(std::vector<float>((size_t) T * D));
    x3::WinArgs w;
    w.grp_ptr = dgp;
    w.grp_start = dgs;
    w.grp_ent = dge;
    w.n_groups = dng;
    w.plan_ptr = dpp;
    w.plan_w = dpw;
    w.cpu_part = dcpu;
    w.cpu_stride = D;
    w.cpu_flag = dflag;
    w.x = dx;
    w.x_stride = D;
    w.h = dwh;
    w.part = dpart;
    w.sh_out = dsh;
    w.out = dwo;
    w.out_stride = D;
    w.lay = E.lay;
    w.T = T;
    w.k = k;
    w.n_embd = D;
    w.n_ff = F;
    w.limit = lim;
    if (!gg::win_experts(w, s)) ++g_fail;
    CU(DPCT_CHECK_ERROR(s->wait()));
    std::vector<float> win = host(dwo, (size_t) T * D);
    std::snprintf(what, sizeof(what), "  window experts (T %d)", T);
    expect(what, win.data(), want.data(), want.size(), 1e-3);
    const bool same = std::memcmp(win.data(), tok.data(), win.size() * 4) == 0;
    if (!same) ++g_fail;
    std::printf("%-44s %s\n", "  ... bit for bit the token path's", same ? "ok" : "FAIL");
    for (int R : {90, 200, 400}) {   // the prompt path's set: experts of a few rows (the light kernels), then of more
        const int NT = 30;
        std::vector<int> owner(R), idx(R);
        for (int r = 0; r < R; ++r) owner[r] = (int) (rng() % n_exp);
        std::sort(owner.begin(), owner.end());
        std::vector<int> bounds(n_exp + 1, 0);
        for (int e = 0, r = 0; e <= n_exp; ++e) {
            while (r < R && owner[r] < e) ++r;
            bounds[e] = r;
        }
        int max_rows = 0;
        for (int e = 0; e < n_exp; ++e) max_rows = std::max(max_rows, bounds[e + 1] - bounds[e]);
        std::vector<float> xs((size_t) NT * D);
        for (auto& v : xs) v = frand();
        for (int r = 0; r < R; ++r) idx[r] = (int) (rng() % NT);
        float* dxs = dev(xs);
        int *dbd = dev(bounds), *didx = dev(idx);
        uint16_t* dh16 = dev(std::vector<uint16_t>((size_t) R * F));
        float* dy = dev(std::vector<float>((size_t) R * D));
        x3::SetArgs sa;
        sa.wbase = E.dev;
        sa.stride = E.blob;
        sa.lay = E.lay;
        sa.n_exp = n_exp;
        sa.bounds = dbd;
        sa.row0 = 0;
        sa.max_rows = max_rows;
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = lim;
        gg::set_gate_up(sa, dxs, D, didx, dh16, F, s);
        gg::set_down(sa, dh16, F, dy, D, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        std::vector<uint16_t> h16 = host(dh16, (size_t) R * F);
        std::vector<float> y = host(dy, (size_t) R * D);
        {   // gate / up given the rows in FP16 too (the prompt path's x16: rows_f16 of the same rows) - bit for bit
            std::vector<uint16_t> x16(xs.size());
            for (size_t i = 0; i < xs.size(); ++i) {
                const sycl::half h =
                    sycl::vec<float, 1>(xs[i])
                        .convert<sycl::half, sycl::rounding_mode::rte>()[0];
                std::memcpy(&x16[i], &h, 2);
            }
            uint16_t* dx16 = dev(x16);
            uint16_t* dh2 = dev(std::vector<uint16_t>((size_t) R * F));
            gg::set_gate_up(sa, dxs, D, didx, dh2, F, s, dx16);
            CU(DPCT_CHECK_ERROR(s->wait()));
            const bool same = host(dh2, (size_t) R * F) == h16;
            std::printf("  set gate/up, %d rows, F16 rows given       %s\n", R, same ? "ok    (bit for bit the F32 rows')" : "FAIL");
            if (!same) ++g_fail;
            DPCT_CHECK_ERROR(sycl::free(dx16, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(dh2, dpct::get_in_order_queue()));
        }
        std::vector<float> hgot((size_t) R * F);
        std::vector<double> hwant((size_t) R * F), ywant((size_t) R * D);
        // (the light kernels, experts of <= 16 rows: the inputs rounded to int8 per 32 as the token path rounds them; the
        // GEMM tiles: F16 inputs and weights - a low-bit weight is not always an F16 value)
        int n_light = 0;
        for (int e = 0; e < n_exp; ++e) n_light += bounds[e + 1] - bounds[e] <= 16 ? bounds[e + 1] - bounds[e] : 0;
        for (int r = 0; r < R; ++r) {
            const bool light = bounds[owner[r] + 1] - bounds[owner[r]] <= 16;
            const std::vector<float> xq = light ? q8_round(xs.data() + (size_t) idx[r] * D, D) : std::vector<float>();
            const float* xr = light ? xq.data() : xs.data() + (size_t) idx[r] * D;
            std::vector<float> hr(F);
            for (int f = 0; f < F; ++f) {
                hwant[(size_t) r * F + f] = swiglu(E.dot(owner[r], 0, f, xr), E.dot(owner[r], 1, f, xr), lim);
                hgot[(size_t)r * F + f] =
                    sycl::vec<sycl::half, 1>(
                        *(const sycl::half *)&h16[(size_t)r * F + f])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
                hr[f] = hgot[(size_t) r * F + f];
            }
            if (light) hr = q8_round(hr.data(), F);
            for (int d = 0; d < D; ++d) ywant[(size_t) r * D + d] = E.dot(owner[r], 2, d, hr.data());
        }
        char sw[64];
        std::snprintf(sw, sizeof(sw), "  set gate/up (F16 h), %d rows, %d light", R, n_light);
        expect(sw, hgot.data(), hwant.data(), hwant.size(), n_light == R ? 2e-3 : 8e-3);   // (IQ4_XS: the widest weights in F16)
        std::snprintf(sw, sizeof(sw), "  set down, %d rows, %d light", R, n_light);
        expect(sw, y.data(), ywant.data(), ywant.size(), n_light == R ? 1e-4 : 2e-3);
        DPCT_CHECK_ERROR(sycl::free(dxs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dbd, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(didx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh16, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
    }
    if (tg == gg::kTypeMXFP4 || td == gg::kTypeMXFP4) {   // (a mixed layer's CPU lane: each role its kind's rows)
        std::printf("%-44s skip  (an MXFP4 role: the engine's cpu_experts_both, DS4_LANE_CHECK)\n", "  CPU lane");
    } else {   // the CPU lane: 3 tokens of expert 4, gate / up rows [7, 107) then all its down rows from the CPU's own h
        gg::IqCpu fm;
        std::string err;
        if (!gg::iq_cpu_fmt(tg, td, D, F, fm, err)) {
            std::printf("%-44s FAIL  %s\n", "  CPU lane", err.c_str());
            ++g_fail;
        } else {
            const int n = 3, e = 4, r0 = 7, r1 = std::min(107, F);
            std::vector<std::vector<uint8_t>> aq(n, std::vector<uint8_t>(fm.act_bytes)),
                hq(n, std::vector<uint8_t>(fm.h_bytes));
            std::vector<std::vector<float>> ff(n, std::vector<float>(F, 0.0f)), yo(n, std::vector<float>(D, 0.0f));
            const void* ap[n];
            const void* hp[n];
            float* fp[n];
            float* yp[n];
            for (int i = 0; i < n; ++i) {
                gg::iq_cpu_quant(fm.gu_act, x.data() + (size_t) i * D, D, aq[i].data());
                ap[i] = aq[i].data();
                fp[i] = ff[i].data();
            }
            gg::iq_cpu_gate_up(fm, E.mat(e, 0), E.mat(e, 1), ap, n, fp, r0, r1, lim);
            gg::iq_cpu_gate_up(fm, E.mat(e, 0), E.mat(e, 1), ap, n, fp, 0, r0, lim);
            gg::iq_cpu_gate_up(fm, E.mat(e, 0), E.mat(e, 1), ap, n, fp, r1, F, lim);
            for (int i = 0; i < n; ++i) {
                gg::iq_cpu_quant(fm.d_act, ff[i].data(), F, hq[i].data());
                hp[i] = hq[i].data();
                yp[i] = yo[i].data();
            }
            gg::iq_cpu_down(fm, E.mat(e, 2), hp, n, yp, 0, D);
            // the reference on the activation values the CPU took: its type's vec_dot_type - Q8_K (block_q8_K: F32 d,
            // int8 qs[256], int16 bsums[16]) or IQ4_NL's Q8_0 (F16 d, int8 qs[32])
            auto act_vals = [](int at, const std::vector<uint8_t>& q, int kk) {
                std::vector<float> v(kk);
                if (at == GGML_TYPE_Q8_0) {
                    for (int b = 0; b < kk / 32; ++b) {
                        const uint8_t* p = q.data() + (size_t) b * 34;
                        sycl::half hd;
                        std::memcpy(&hd, p, 2);
                        const float d =
                            sycl::vec<sycl::half, 1>(hd)
                                .convert<float,
                                         sycl::rounding_mode::automatic>()[0];
#pragma unroll
                        for (int j = 0; j < 32; ++j)
                            v[b * 32 + j] = d * (float)(int8_t)p[2 + j];
                    }
                    return v;
                }
                for (int b = 0; b < kk / 256; ++b) {
                    const uint8_t* p = q.data() + (size_t) b * 292;
                    float d;
                    std::memcpy(&d, p, 4);
#pragma unroll
                    for (int j = 0; j < 256; ++j)
                        v[b * 256 + j] = d * (float)(int8_t)p[4 + j];
                }
                return v;
            };
            auto known = [](int at) { return at == GGML_TYPE_Q8_K || at == GGML_TYPE_Q8_0; };
            const bool k8 = known(fm.gu_act) && known(fm.d_act);
            std::vector<float> got_h, got_y;
            std::vector<double> want_h, want_y;
            for (int i = 0; i < n && k8; ++i) {
                const std::vector<float> xa = act_vals(fm.gu_act, aq[i], D), ha = act_vals(fm.d_act, hq[i], F);
                for (int f = 0; f < F; ++f) {
                    got_h.push_back(ff[i][f]);
                    want_h.push_back(swiglu(E.dot(e, 0, f, xa.data()), E.dot(e, 1, f, xa.data()), lim));
                }
                for (int d = 0; d < D; ++d) {
                    got_y.push_back(yo[i][d]);
                    want_y.push_back(E.dot(e, 2, d, ha.data()));
                }
            }
            if (!k8) {
                std::printf("%-44s FAIL  activation types %d / %d\n", "  CPU lane", fm.gu_act, fm.d_act);
                ++g_fail;
            } else {
                char lw[64];
                std::snprintf(lw, sizeof lw, "  CPU lane gate/up (%s)", ggml_type_name((ggml_type) fm.gu_act));
                expect(lw, got_h.data(), want_h.data(), want_h.size(), 1e-4);
                std::snprintf(lw, sizeof lw, "  CPU lane down (%s)", ggml_type_name((ggml_type) fm.d_act));
                expect(lw, got_y.data(), want_y.data(), want_y.size(), 1e-4);
            }
        }
    }
    DPCT_CHECK_ERROR(sycl::free(E.dev, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dsh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dcpu, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dflag, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dgp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dgs, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dge, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dng, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dwh, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(dpart, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dwo, dpct::get_in_order_queue()));
}

// the role pairs the tests take: every type as gate / up and as down
const std::pair<int, int> kQPairs[] = {
    {gg::iq::kIQ2_XXS, gg::iq::kIQ3_XXS}, {gg::iq::kIQ2_S, gg::iq::kIQ3_S},  {gg::iq::kIQ3_XXS, gg::iq::kIQ3_S},
    {gg::iq::kIQ4_XS, gg::iq::kQ4_K},     {gg::iq::kQ2_K, gg::iq::kQ3_K},    {gg::iq::kQ4_K, gg::iq::kIQ4_XS},
    {gg::iq::kQ3_K, gg::iq::kQ2_K},       {gg::iq::kIQ3_S, gg::iq::kIQ2_XXS}, {gg::iq::kIQ3_S, gg::iq::kIQ2_S},
    {gg::iq::kIQ1_S, gg::iq::kIQ1_M},     {gg::iq::kIQ1_M, gg::iq::kIQ1_S},   {gg::iq::kIQ1_M, gg::iq::kIQ2_XXS},
    // (MXFP4 beside a low-bit role: orcarouter's Mix-256G - IQ3 gate / ups over MXFP4 downs, and the other way round)
    {gg::iq::kIQ3_XXS, gg::kTypeMXFP4},   {gg::kTypeMXFP4, gg::iq::kIQ3_S},   {gg::iq::kIQ2_S, gg::kTypeMXFP4},
    // (IQ4_NL: blocks of 32 values - alone, and beside the 256-value types in either role)
    {gg::iq::kIQ4_NL, gg::iq::kIQ4_NL},   {gg::iq::kIQ4_NL, gg::iq::kIQ2_S},   {gg::iq::kIQ1_M, gg::iq::kIQ4_NL}};
constexpr int kQPairIQ1 = 9;   // (the first IQ1 pair)

// ---------------------------------------------------------------- one layer's outputs, compared between runs
// a low-bit layer's outputs on the token, window and light paths (on stream s, the current device; ex: the experts'
// blobs there): 3 tokens' experts (one pick off the device: an empty group), their window, and two prompt sets - one of
// experts of at most 4 rows, one of at most 12 (the light kernels' two forms) - all in one vector
std::vector<float> iq_outputs(const QExperts &E, const uint8_t *ex,
                              dpct::queue_ptr s) {
    const int D = E.D, F = E.F, n_exp = E.n_exp, k = 6, T = 3;
    const float lim = 10.0f;
    std::mt19937 r2(77);   // (the same inputs whichever run asks)
    auto fr = [&](float a) { return std::uniform_real_distribution<float>(-a, a)(r2); };
    std::vector<int> pick((size_t) T * 8, 0);
    std::vector<float> pw((size_t) T * 8, 0.0f);
    std::vector<unsigned long long> pp((size_t) T * 8, 0ull);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < k; ++i) {
            pick[t * 8 + i] = (3 * t + 2 * i) % n_exp;
            pw[t * 8 + i] = 0.2f + 0.1f * fr(1.0f);
            pp[t * 8 + i] = t == 1 && i == 2 ? 0ull : (unsigned long long) (ex + (size_t) pick[t * 8 + i] * E.blob);
        }
    std::vector<float> x((size_t) T * D), sh((size_t) T * D);
    for (auto& v : x) v = fr(1.0f);
    for (auto& v : sh) v = fr(0.1f);
    float *dx = dev(x), *dsh = dev(sh), *dpw = dev(pw);
    unsigned long long* dpp = dev(pp);
    float* dh = dev(std::vector<float>((size_t) 8 * F));
    float* dout = dev(std::vector<float>(D));
    std::vector<float> out;
    for (int t = 0; t < T; ++t) {
        x3::MoeArgs a;
        a.plan_ptr = dpp + t * 8;
        a.plan_w = dpw + t * 8;
        a.lay = E.lay;
        a.k = k;
        a.n_embd = D;
        a.n_ff = F;
        a.limit = lim;
        gg::moe_gate_up(a, dx + (size_t) t * D, dh, s);
        gg::moe_down(a, dh, dsh + (size_t) t * D, dout, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        for (const auto& v : {host(dout, (size_t) D), host(dh, (size_t) k * F)}) out.insert(out.end(), v.begin(), v.end());
    }
    {   // the window
        std::vector<unsigned long long> gptr;
        std::vector<int> gstart, gent;
        for (int x0 = 0; x0 < n_exp; ++x0) {
            std::vector<int> ents;
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < k; ++i)
                    if (pick[t * 8 + i] == x0 && pp[t * 8 + i] != 0ull) ents.push_back(t * 8 + i);
            if (ents.empty()) continue;
            gptr.push_back((unsigned long long) (ex + (size_t) x0 * E.blob));
            gstart.push_back((int) gent.size());
            for (int e : ents) gent.push_back(e);
        }
        gstart.push_back((int) gent.size());
        std::vector<int> ng(1, (int) gptr.size()), cflag(T, 0);
        unsigned long long* dgp = dev(gptr);
        int *dgs = dev(gstart), *dge = dev(gent), *dng = dev(ng), *dflag = dev(cflag);
        float* dcpu = dev(std::vector<float>((size_t) T * D, 0.0f));
        float* dwh = dev(std::vector<float>((size_t) T * 8 * F));
        float* dpart = dev(std::vector<float>((size_t) T * 8 * D));
        float* dwo = dev(std::vector<float>((size_t) T * D));
        x3::WinArgs w;
        w.grp_ptr = dgp;
        w.grp_start = dgs;
        w.grp_ent = dge;
        w.n_groups = dng;
        w.plan_ptr = dpp;
        w.plan_w = dpw;
        w.cpu_part = dcpu;
        w.cpu_stride = D;
        w.cpu_flag = dflag;
        w.x = dx;
        w.x_stride = D;
        w.h = dwh;
        w.part = dpart;
        w.sh_out = dsh;
        w.out = dwo;
        w.out_stride = D;
        w.lay = E.lay;
        w.T = T;
        w.k = k;
        w.n_embd = D;
        w.n_ff = F;
        w.limit = lim;
        if (!gg::win_experts(w, s)) ++g_fail;
        CU(DPCT_CHECK_ERROR(s->wait()));
        const std::vector<float> wo = host(dwo, (size_t) T * D);
        out.insert(out.end(), wo.begin(), wo.end());
        DPCT_CHECK_ERROR(sycl::free(dgp, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dgs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dge, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dng, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dflag, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dcpu, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dwh, dpct::get_in_order_queue()));
        DPCT_CHECK_ERROR(sycl::free(dpart, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dwo, dpct::get_in_order_queue()));
    }
    for (int mul : {1, 3}) {   // the prompt sets: experts of 0 .. 4 rows, then 0 .. 12
        std::vector<int> bounds(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) bounds[e + 1] = bounds[e] + mul * ((e * 7 + 3) % 5);
        const int R = bounds[n_exp], NT = 16;
        int max_rows = 0;
        for (int e = 0; e < n_exp; ++e) max_rows = std::max(max_rows, bounds[e + 1] - bounds[e]);
        std::vector<int> idx(R);
        for (int r = 0; r < R; ++r) idx[r] = (r * 5) % NT;
        std::vector<float> xs((size_t) NT * D);
        for (auto& v : xs) v = fr(1.0f);
        float* dxs = dev(xs);
        int *dbd = dev(bounds), *didx = dev(idx);
        uint16_t* dh16 = dev(std::vector<uint16_t>((size_t) R * F));
        float* dy = dev(std::vector<float>((size_t) R * D));
        x3::SetArgs sa;
        sa.wbase = ex;
        sa.stride = E.blob;
        sa.lay = E.lay;
        sa.n_exp = n_exp;
        sa.bounds = dbd;
        sa.row0 = 0;
        sa.max_rows = max_rows;
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = lim;
        gg::set_gate_up(sa, dxs, D, didx, dh16, F, s);
        gg::set_down(sa, dh16, F, dy, D, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        for (uint16_t v : host(dh16, (size_t) R * F)) out.push_back((float) v);   // (the F16 bits)
        const std::vector<float> y = host(dy, (size_t) R * D);
        out.insert(out.end(), y.begin(), y.end());
        DPCT_CHECK_ERROR(sycl::free(dxs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dbd, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(didx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh16, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
    }
    DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dsh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue()));
    return out;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// the persistent grids (DS4_IQ_PERSIST): the large-codebook types (IQ1_S, IQ1_M, IQ2_S) in either role with them and
// with the full grids, every output bit for bit the same (the token experts, the window, the light sets of <= 4 and
// <= 12 rows)
void test_persist(dpct::queue_ptr s) {
    struct P {
        int tg, td, D, F;
    };
    const P cases[] = {{gg::iq::kIQ1_M, gg::iq::kIQ1_S, 1024, 512}, {gg::iq::kIQ1_S, gg::iq::kIQ1_M, 1024, 512},
                       {gg::iq::kIQ2_S, gg::iq::kIQ1_M, 1024, 512}, {gg::iq::kIQ1_M, gg::iq::kIQ2_S, 1024, 512},
                       {gg::iq::kIQ2_S, gg::kTypeMXFP4, 1024, 512}, {gg::iq::kIQ1_M, gg::iq::kIQ1_S, 5120, 2304}};
    for (const P& c : cases) {
        QExperts E = make_q(c.D, c.F, 10, c.tg, c.td);
        gg::iq::set_persist(0);
        const std::vector<float> full = iq_outputs(E, E.dev, s);
        gg::iq::set_persist(1);
        const bool on = gg::iq::persist_on();
        const std::vector<float> pers = iq_outputs(E, E.dev, s);
        gg::iq::set_persist(-1);
        const bool same = same_bits(full, pers);
        if (!same) ++g_fail;
        char what[96];
        std::snprintf(what, sizeof what, "persistent grids %s/%s (D %d, F %d)", tn(c.tg), tn(c.td), c.D, c.F);
        std::printf("%-52s %s\n", what, !on ? "skip  (not on this platform)"
                                     : same ? "ok    bit for bit the full grids' (token, window, light sets)"
                                            : "FAIL  differs from the full grids'");
        sycl::free(E.dev, dpct::get_in_order_queue());
    }
}

// --devices: every GPU in this process - a low-bit layer's token experts, window and light sets on each one's default
// stream (one handle on every device: the light sets' scratch and the tensor-core check are the device's own) and on a
// stream of its own, bit for bit the same; and, between GPUs of one compute capability, the same as the first one's
void test_devices() try {
    int n = 0;
    CU(DPCT_CHECK_ERROR(n = dpct::device_count()));
    std::vector<std::vector<float>> first;   // (each compute capability's first results)
    std::vector<int> first_cc;
    for (int round = 0; round < 2; ++round)   // (twice round: a GPU after another on the default stream, both ways)
        for (int d = 0; d < n; ++d) {
            /*
            DPCT1093: The "d" device may be not the one intended for use.
            Adjust the selected device if needed.
            */
            CU(DPCT_CHECK_ERROR(dpct::select_device(d)));
            int major = 0, minor = 0;
            CU(DPCT_CHECK_ERROR(major =
                                    dpct::get_device(d).get_major_version()));
            CU(DPCT_CHECK_ERROR(minor =
                                    dpct::get_device(d).get_minor_version()));
            dpct::queue_ptr own;
            CU(DPCT_CHECK_ERROR(
                own = dpct::get_current_device().create_queue(true)));
            if (!gg::prepare(own) ||
                !gg::prepare(&dpct::get_in_order_queue())) {
                ++g_fail;
                std::printf("device %d: prepare failed\n", d);
                continue;
            }
            rng.seed(4321);   // (the same experts on every GPU)
            QExperts E = make_q(1024, 512, 10, gg::iq::kIQ1_M, gg::iq::kIQ2_S);
            const std::vector<float> a = iq_outputs(E, E.dev, own),
                                     b = iq_outputs(
                                         E, E.dev, &dpct::get_in_order_queue());
            const bool same = same_bits(a, b);
            if (!same) ++g_fail;
            std::printf("device %d (sm_%d%d) round %d: default stream vs its own  %s\n", d, major, minor, round,
                        same ? "ok    bit for bit" : "FAIL  differ");
            const int cc = 10 * major + minor;
            size_t at = 0;
            while (at < first_cc.size() && first_cc[at] != cc) ++at;
            if (at == first_cc.size()) {
                if (!first.empty())   // (another generation: its own math library's expf - told, not failed)
                    std::printf("device %d: the first GPU's results (sm_%d)          %s\n", d, first_cc[0],
                                same_bits(first[0], a) ? "same bits" : "differ (another compute capability)");
                first_cc.push_back(cc);
                first.push_back(a);
            } else {
                const bool eq = same_bits(first[at], a);
                if (!eq) ++g_fail;
                std::printf("device %d: the first sm_%d's results                 %s\n", d, cc, eq ? "ok    bit for bit" : "FAIL  differ");
            }
            CU(DPCT_CHECK_ERROR(own->wait()));
            CU(DPCT_CHECK_ERROR(dpct::get_current_device().destroy_queue(own)));
            sycl::free(E.dev, dpct::get_in_order_queue());
        }
    /*
    DPCT1093: The "0" device may be not the one intended for use. Adjust
    the selected device if needed.
    */
    CU(DPCT_CHECK_ERROR(dpct::select_device(0)));
    if (n < 2) std::printf("devices: one GPU - nothing between GPUs to compare\n");
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// a token's 6 low-bit experts at full size: GB/s of the weights read (only: the token experts of the first pair - the
// reference - and of the pairs with a type whose name holds it, e.g. "IQ1"; no prompt sets)
// --bench-set [rows]: the prompt path's expert sets of the low-bit pairs a GGUF of DeepSeek-V4.1 uses (GSQ-RCO
// IQ2_XXS: IQ1_M / IQ2_XXS / IQ2_XS) - 64 experts x rows each, random activations - their median time of 7, TFLOP/s and
// an FNV-1a hash of the FP16 H and the F32 Y (the same hash: the same arithmetic)
void bench_set(dpct::queue_ptr s, int R) try {
    using namespace gg::iq;
    const int D = 5120, F = 2304, NE = 64;
    const std::pair<int, int> pairs[] = {{kIQ1_M, kIQ1_M}, {kIQ2_XXS, kIQ1_M}, {kIQ2_XXS, kIQ2_XXS}, {kIQ2_XS, kIQ2_XS}};
    dpct::event_ptr a, b;
    a = new sycl::event();
    b = new sycl::event();
    std::vector<float> x((size_t) NE * R * D);
    uint32_t r = 12345u;
    for (float& v : x) {
        r = r * 1664525u + 1013904223u;
        v = ((float) (r >> 9) / 8388608.0f - 1.0f) * 0.5f;
    }
    std::vector<int> bounds(NE + 1), idx(NE * R);
    for (int e = 0; e <= NE; ++e) bounds[e] = e * R;
    for (int i = 0; i < NE * R; ++i) idx[i] = (int) (((long long) i * 7919) % (NE * R));   // (rows gathered out of order)
    int *db = dev(bounds), *di = dev(idx);
    float* xs = dev(x);
    uint16_t* h16 = dev(std::vector<uint16_t>((size_t) NE * R * F));
    float* y = dev(std::vector<float>((size_t) NE * R * D));
    for (const auto& pr : pairs) {
        QExperts E = make_q(D, F, NE, pr.first, pr.second);
        x3::SetArgs sa;
        sa.wbase = E.dev;
        sa.stride = E.blob;
        sa.lay = E.lay;
        sa.n_exp = NE;
        sa.bounds = db;
        sa.max_rows = R;
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = 10.0f;
        std::vector<float> gu_ms, dn_ms;
        for (int i = 0; i < 8; ++i) {
            dpct::sync_barrier(a, s);
            gg::set_gate_up(sa, xs, D, di, h16, F, s);
            dpct::sync_barrier(b, s);
            CU(DPCT_CHECK_ERROR(b->wait_and_throw()));
            float ms = 0;
            ms = (b->get_profiling_info<
                      sycl::info::event_profiling::command_end>() -
                  a->get_profiling_info<
                      sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            if (i > 0) gu_ms.push_back(ms);
            dpct::sync_barrier(a, s);
            gg::set_down(sa, h16, F, y, D, s);
            dpct::sync_barrier(b, s);
            CU(DPCT_CHECK_ERROR(b->wait_and_throw()));
            ms = (b->get_profiling_info<
                      sycl::info::event_profiling::command_end>() -
                  a->get_profiling_info<
                      sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            if (i > 0) dn_ms.push_back(ms);
        }
        std::sort(gu_ms.begin(), gu_ms.end());
        std::sort(dn_ms.begin(), dn_ms.end());
        const double g = gu_ms[gu_ms.size() / 2], d = dn_ms[dn_ms.size() / 2];
        std::vector<uint16_t> hh((size_t) NE * R * F);
        std::vector<uint32_t> yy((size_t) NE * R * D);
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(hh.data(), h16, hh.size() * 2)));
        CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(yy.data(), y, yy.size() * 4)
                                .wait()));
        uint64_t hash = 0xcbf29ce484222325ull;
        for (uint16_t v : hh) hash = (hash ^ v) * 0x100000001b3ull;
        for (uint32_t v : yy) hash = (hash ^ v) * 0x100000001b3ull;
        const double fl = 2.0 * NE * R * (double) D * F;   // one matrix's FLOPs
        std::printf("bench-set %-8s/%-8s %d experts x %d rows: gate/up %7.2f ms (%5.1f TFLOP/s), down %7.2f ms (%5.1f "
                    "TFLOP/s), hash %016llx\n",
                    tn(pr.first), tn(pr.second), NE, R, g, 2 * fl / (g * 1e-3) / 1e12, d, fl / (d * 1e-3) / 1e12,
                    (unsigned long long) hash);
        sycl::free(E.dev, dpct::get_in_order_queue());
    }
    DPCT_CHECK_ERROR(sycl::free(db, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(di, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(xs, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(h16, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(y, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void bench_q(dpct::queue_ptr s, const char *only = nullptr) try {
    dpct::event_ptr a, b;
    a = new sycl::event();
    b = new sycl::event();
    const int D = 5120, F = 2304;
    for (const auto& pr : kQPairs) {
        if (only != nullptr && &pr != &kQPairs[0] && std::strstr(tn(pr.first), only) == nullptr &&
            std::strstr(tn(pr.second), only) == nullptr)
            continue;
        QExperts E = make_q(D, F, 6, pr.first, pr.second);
        // 8 copies of the 6 experts, the token's plan going round them: 48 experts' weights, past the GPU's last-level
        // caches (Strix Halo's 32 MB Infinity Cache would otherwise hold one token's IQ1 experts between the calls)
        constexpr int NS = 8;
        uint8_t* big = nullptr;
        CU(DPCT_CHECK_ERROR(
            big = (uint8_t *)sycl::malloc_device((size_t)NS * 6 * E.blob,
                                                 dpct::get_in_order_queue())));
        for (int c = 0; c < NS; ++c)
            CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                big + (size_t)c * 6 * E.blob, E.dev, 6 * E.blob)));
        std::vector<unsigned long long> pp((size_t) 8 * NS, 0ull);
        std::vector<float> pw(8, 0.1f);
        for (int c = 0; c < NS; ++c)
            for (int i = 0; i < 6; ++i) pp[(size_t) c * 8 + i] = (unsigned long long) (big + ((size_t) c * 6 + i) * E.blob);
        unsigned long long* dpp = dev(pp);
        float* dpw = dev(pw);
        float* dx = dev(std::vector<float>(D, 0.01f));
        float* dh = dev(std::vector<float>((size_t) 8 * F));
        float* dout = dev(std::vector<float>(D));
        x3::MoeArgs ma;
        ma.plan_ptr = dpp;
        ma.plan_w = dpw;
        int turn = 0;
        auto next = [&] { ma.plan_ptr = dpp + (size_t) 8 * (turn++ % NS); };
        ma.lay = E.lay;
        ma.k = 6;
        ma.n_embd = D;
        ma.n_ff = F;
        ma.limit = 10.0f;
        const double gu = 6.0 * 2 * F * E.rb(0), dn = 6.0 * D * E.rb(2);
        auto timed = [&](const char* what, double bytes, auto&& fn) {
            fn();
            CU(DPCT_CHECK_ERROR(s->wait()));
            dpct::sync_barrier(a, s);
#pragma unroll
            for (int i = 0; i < 50; ++i) fn();
            dpct::sync_barrier(b, s);
            CU(DPCT_CHECK_ERROR(b->wait_and_throw()));
            float ms = 0;
            ms = (b->get_profiling_info<
                      sycl::info::event_profiling::command_end>() -
                  a->get_profiling_info<
                      sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            std::printf("bench %-40s %8.1f us  %6.0f GB/s\n", what, ms * 1000 / 50, bytes / (ms / 50 * 1e-3) / 1e9);
        };
        char what[96];
        std::snprintf(what, sizeof(what), "6 %s/%s experts (gate/up + down)", tn(pr.first), tn(pr.second));
        timed(what, gu + dn, [&] {
            next();
            gg::moe_gate_up(ma, dx, dh, s);
            gg::moe_down(ma, dh, nullptr, dout, s);
        });
        timed("  gate/up alone", gu, [&] {
            next();
            gg::moe_gate_up(ma, dx, dh, s);
        });
        timed("  down + combine alone", dn, [&] {
            next();
            gg::moe_down(ma, dh, nullptr, dout, s);
        });
        {   // one of the 6 picks on the device (the others the CPU lane's): the grid mostly empty groups
            std::vector<unsigned long long> p1(pp);
            for (int c = 0; c < NS; ++c)
                for (int i = 1; i < 6; ++i) p1[(size_t) c * 8 + i] = 0ull;
            unsigned long long* dp1 = dev(p1);
            unsigned long long* keep = dpp;
            dpp = dp1;
            timed("  1 of the 6 on the device (gate/up + down)", (gu + dn) / 6, [&] {
                next();
                gg::moe_gate_up(ma, dx, dh, s);
                gg::moe_down(ma, dh, nullptr, dout, s);
            });
            dpp = keep;
            sycl::free(dp1, dpct::get_in_order_queue());
        }
        DPCT_CHECK_ERROR(sycl::free(E.dev, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(big, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue()));
    }
    if (only != nullptr) return;
    // the prompt path's sets: 32 experts x R rows (128: an 8K chunk's share of 384 experts; 8: a short prompt's - the
    // weights' bandwidth; 2: a draft's verify - the light sets of <= 4 rows, persistent for the large codebooks), the
    // MXFP4 ones first
    for (int R : {128, 8, 2}) {
        const int NE = 32;
        for (int pi = -1; pi < (int) (sizeof(kQPairs) / sizeof(kQPairs[0])); ++pi) {
            x3::ExpertLayout lay;
            size_t blob;
            double wbytes;
            uint8_t* wdev;
            char what[96];
            if (pi < 0) {
                Experts M = make_experts(D, F, NE);
                lay = M.lay, blob = M.blob, wdev = M.dev;
                wbytes = 3.0 * gg::mx_bytes(F, D);
                std::snprintf(what, sizeof(what), "set MXFP4, %d experts x %d rows", NE, R);
            } else {
                QExperts E = make_q(D, F, NE, kQPairs[pi].first, kQPairs[pi].second);
                lay = E.lay, blob = E.blob, wdev = E.dev;
                wbytes = 2.0 * F * E.rb(0) + (double) D * E.rb(2);
                std::snprintf(what, sizeof(what), "set %s/%s, %d experts x %d rows", tn(kQPairs[pi].first),
                              tn(kQPairs[pi].second), NE, R);
            }
            std::vector<int> bounds(NE + 1), idx(NE * R);
            for (int e = 0; e <= NE; ++e) bounds[e] = e * R;
            for (int i = 0; i < NE * R; ++i) idx[i] = i;
            int *db = dev(bounds), *di = dev(idx);
            float* xs = dev(std::vector<float>((size_t) NE * R * D, 0.01f));
            uint16_t* h16 = dev(std::vector<uint16_t>((size_t) NE * R * F));
            float* y = dev(std::vector<float>((size_t) NE * R * D));
            x3::SetArgs sa;
            sa.wbase = wdev;
            sa.stride = blob;
            sa.lay = lay;
            sa.n_exp = NE;
            sa.bounds = db;
            sa.max_rows = R;
            sa.n_embd = D;
            sa.n_ff = F;
            sa.limit = 10.0f;
            auto one = [&] {
                gg::set_gate_up(sa, xs, D, di, h16, F, s);
                gg::set_down(sa, h16, F, y, D, s);
            };
            one();
            CU(DPCT_CHECK_ERROR(s->wait()));
            dpct::sync_barrier(a, s);
            for (int i = 0; i < 5; ++i) one();
            dpct::sync_barrier(b, s);
            CU(DPCT_CHECK_ERROR(b->wait_and_throw()));
            float ms = 0;
            ms = (b->get_profiling_info<
                      sycl::info::event_profiling::command_end>() -
                  a->get_profiling_info<
                      sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            ms /= 5;
            std::printf("bench %-40s %8.2f ms  %6.1f TFLOP/s  %6.0f GB/s of weights\n", what, ms,
                        2.0 * NE * R * 3.0 * D * F / (ms * 1e-3) / 1e12, NE * wbytes / (ms * 1e-3) / 1e9);
            DPCT_CHECK_ERROR(sycl::free(wdev, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(db, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(di, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(xs, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(h16, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(y, dpct::get_in_order_queue()));
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the CPU lane's speed: one full-size expert (gate / up rows, then down rows) for 1 and 4 tokens, on `nth` threads (rows
// split between them), GB/s of weights read - MXFP4 (mx_cpu_rows) and the low-bit pairs (ggml-cpu's rows)
void bench_cpu(int nth) {
    const int D = 5120, F = 2304, reps = 6;
    auto run = [&](const char* what, double bytes, const std::function<void(int, int)>& rows, int n_rows) {
        auto pass = [&] {
            std::vector<std::thread> th;
#pragma unroll
            for (int t = 0; t < nth; ++t)
                th.emplace_back([&, t] { rows(n_rows * t / nth, n_rows * (t + 1) / nth); });
            for (auto& x : th) x.join();
        };
        pass();
        const auto t0 = std::chrono::steady_clock::now();
#pragma unroll
        for (int i = 0; i < reps; ++i) pass();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
        std::printf("cpu %-46s %8.2f ms  %6.1f GB/s (%d threads)\n", what, s * 1e3, bytes / s / 1e9, nth);
    };
    std::vector<float> x((size_t) 4 * D), h((size_t) 4 * F);
    for (auto& v : x) v = frand();
    for (auto& v : h) v = frand(0.2f);
    for (int n : {1, 4}) {
        Experts M = make_experts(D, F, 1);
        const float* xp[4] = {x.data(), x.data() + D, x.data() + 2 * D, x.data() + 3 * D};
        const float* hp[4] = {h.data(), h.data() + F, h.data() + 2 * F, h.data() + 3 * F};
        std::vector<float> yo((size_t) 4 * D), yg((size_t) 4 * F);
        char what[96];
        std::snprintf(what, sizeof(what), "MXFP4 expert, %d token%s", n, n > 1 ? "s" : "");
        run(what, 2.0 * gg::mx_bytes(F, D), [&](int r0, int r1) {
            float* yp[4] = {yg.data(), yg.data() + F, yg.data() + 2 * F, yg.data() + 3 * F};
#pragma unroll
            for (int i = 0; i < n; ++i) yp[i] += r0;
            gg::mx_cpu_rows(emat(M, 0, 0), gg::mx_row_bytes(D), D, r0, r1, xp, n, yp);
            gg::mx_cpu_rows(emat(M, 0, 1), gg::mx_row_bytes(D), D, r0, r1, xp, n, yp);
        }, F);
        run("  down", (double) gg::mx_bytes(D, F), [&](int r0, int r1) {
            float* yp[4] = {yo.data() + r0, yo.data() + D + r0, yo.data() + 2 * D + r0, yo.data() + 3 * D + r0};
            gg::mx_cpu_rows(emat(M, 0, 2), gg::mx_row_bytes(F), F, r0, r1, hp, n, yp);
        }, D);
        sycl::free(M.dev, dpct::get_in_order_queue());
        for (const auto& pr : kQPairs) {
            QExperts E = make_q(D, F, 1, pr.first, pr.second);
            gg::IqCpu fm;
            std::string err;
            if (!gg::iq_cpu_fmt(pr.first, pr.second, D, F, fm, err)) continue;
            std::vector<uint8_t> aq((size_t) 4 * fm.act_bytes), hq((size_t) 4 * fm.h_bytes);
            const void* ap[4];
            const void* hqp[4];
            for (int i = 0; i < 4; ++i) {
                gg::iq_cpu_quant(fm.gu_act, xp[i], D, aq.data() + i * fm.act_bytes);
                gg::iq_cpu_quant(fm.d_act, hp[i], F, hq.data() + i * fm.h_bytes);
                ap[i] = aq.data() + i * fm.act_bytes;
                hqp[i] = hq.data() + i * fm.h_bytes;
            }
            std::snprintf(what, sizeof(what), "%s/%s expert, %d token%s", tn(pr.first), tn(pr.second), n, n > 1 ? "s" : "");
            run(what, 2.0 * F * E.rb(0), [&](int r0, int r1) {
                float* fp[4] = {yg.data(), yg.data() + F, yg.data() + 2 * F, yg.data() + 3 * F};
                gg::iq_cpu_gate_up(fm, E.mat(0, 0), E.mat(0, 1), ap, n, fp, r0, r1, 10.0f);
            }, F);
            run("  down", (double) D * E.rb(2), [&](int r0, int r1) {
                float* yp[4] = {yo.data(), yo.data() + D, yo.data() + 2 * D, yo.data() + 3 * D};
                gg::iq_cpu_down(fm, E.mat(0, 2), hqp, n, yp, r0, r1);
            }, D);
            sycl::free(E.dev, dpct::get_in_order_queue());
        }
    }
}

// the decode kernels' speed: GB/s of weights read (a token's dense GEMVs and its experts)
void bench(dpct::queue_ptr s) try {
    dpct::event_ptr a, b;
    a = new sycl::event();
    b = new sycl::event();
    auto timed = [&](const char* what, double bytes, auto&& fn) {
        fn();
        CU(DPCT_CHECK_ERROR(s->wait()));
        dpct::sync_barrier(a, s);
        const int reps = 50;
#pragma unroll
        for (int i = 0; i < reps; ++i) fn();
        dpct::sync_barrier(b, s);
        CU(DPCT_CHECK_ERROR(b->wait_and_throw()));
        float ms = 0;
        ms =
            (b->get_profiling_info<sycl::info::event_profiling::command_end>() -
             a->get_profiling_info<
                 sycl::info::event_profiling::command_start>()) /
            1000000.0f;
        std::printf("bench %-40s %8.1f us  %6.0f GB/s\n", what, ms * 1000 / reps, bytes / (ms / reps * 1e-3) / 1e9);
    };
    const std::pair<int, int> shapes[] = {{1280, 32768}, {5120, 1280}, {8192, 5120}, {5120, 129280}};
    for (int fmt : {gg::kFmtBF16, gg::kFmtQ8_0})
        for (const auto& kn : shapes) {
            const int k = kn.first, n = kn.second;
            const size_t bytes = fmt == gg::kFmtBF16 ? (size_t) n * k * 2 : gg::q8_row_bytes(k) * n;
            uint8_t* dw;
            CU(DPCT_CHECK_ERROR(dw = (uint8_t *)sycl::malloc_device(
                                    bytes, dpct::get_in_order_queue())));
            CU(DPCT_CHECK_ERROR(
                (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(dw, 0, bytes).wait()));
            float *dx, *dy;
            CU(DPCT_CHECK_ERROR(
                dx = (float *)sycl::malloc_device((size_t)k * 4,
                                                  dpct::get_in_order_queue())));
            CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memset(dx, 0, (size_t)k * 4)
                                    .wait()));
            CU(DPCT_CHECK_ERROR(
                dy = (float *)sycl::malloc_device((size_t)n * 4,
                                                  dpct::get_in_order_queue())));
            x3::Mat m;
            m.fmt = fmt;
            m.raw = dw;
            m.k = k;
            m.n = n;
            x3::MvJob j;
            j.m = &m;
            j.xf = dx;
            j.y = dy;
            char what[64];
            std::snprintf(what, sizeof(what), "mv %s %dx%d", fmt == gg::kFmtBF16 ? "BF16" : "Q8_0", n, k);
            timed(what, (double) bytes, [&] { gg::mv(&j, 1, s); });
            DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
        }
    {   // a token's 6 experts at full size
        const int D = 5120, F = 2304;
        Experts E = make_experts(D, F, 6);
        std::vector<unsigned long long> pp(8, 0ull);
        std::vector<float> pw(8, 0.1f);
        for (int i = 0; i < 6; ++i) pp[i] = (unsigned long long) (E.dev + (size_t) i * E.blob);
        unsigned long long* dpp = dev(pp);
        float* dpw = dev(pw);
        float* dx = dev(std::vector<float>(D, 0.01f));
        float* dh = dev(std::vector<float>((size_t) 8 * F));
        float* dout = dev(std::vector<float>(D));
        x3::MoeArgs ma;
        ma.plan_ptr = dpp;
        ma.plan_w = dpw;
        ma.lay = E.lay;
        ma.k = 6;
        ma.n_embd = D;
        ma.n_ff = F;
        ma.limit = 10.0f;
        timed("6 MXFP4 experts (gate/up + down)", 6.0 * (2 * gg::mx_bytes(F, D) + gg::mx_bytes(D, F)), [&] {
            gg::moe_gate_up(ma, dx, dh, s);
            gg::moe_down(ma, dh, nullptr, dout, s);
        });
        sycl::free(E.dev, dpct::get_in_order_queue());
        {   // the prompt path: 32 experts x 128 rows each (an 8K chunk's share of 384 experts)
            const int NE = 32, R = 128;
            Experts S = make_experts(D, F, NE);
            std::vector<int> bounds(NE + 1), idx(NE * R);
            for (int e = 0; e <= NE; ++e) bounds[e] = e * R;
            for (int i = 0; i < NE * R; ++i) idx[i] = i;
            int *db = dev(bounds), *di = dev(idx);
            float* xs = dev(std::vector<float>((size_t) NE * R * D, 0.01f));
            uint16_t* h16 = dev(std::vector<uint16_t>((size_t) NE * R * F));
            float* y = dev(std::vector<float>((size_t) NE * R * D));
            x3::SetArgs sa;
            sa.wbase = S.dev;
            sa.stride = S.blob;
            sa.lay = S.lay;
            sa.n_exp = NE;
            sa.bounds = db;
            sa.max_rows = R;
            sa.n_embd = D;
            sa.n_ff = F;
            sa.limit = 10.0f;
            const double flops = 2.0 * NE * R * 3.0 * D * F;
            dpct::event_ptr a0, a1;
            a0 = new sycl::event();
            a1 = new sycl::event();
            gg::set_gate_up(sa, xs, D, di, h16, F, s);
            gg::set_down(sa, h16, F, y, D, s);
            dpct::sync_barrier(a0, s);
            for (int i = 0; i < 5; ++i) {
                gg::set_gate_up(sa, xs, D, di, h16, F, s);
                gg::set_down(sa, h16, F, y, D, s);
            }
            dpct::sync_barrier(a1, s);
            CU(DPCT_CHECK_ERROR(a1->wait_and_throw()));
            float ms = 0;
            ms = (a1->get_profiling_info<
                      sycl::info::event_profiling::command_end>() -
                  a0->get_profiling_info<
                      sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            std::printf("bench %-40s %8.1f ms  %6.1f TFLOP/s\n", "prompt set: 32 experts x 128 rows", ms / 5,
                        flops / (ms / 5 * 1e-3) / 1e12);
            DPCT_CHECK_ERROR(sycl::free(S.dev, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(db, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(di, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(xs, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(h16, dpct::get_in_order_queue())),
                DPCT_CHECK_ERROR(sycl::free(y, dpct::get_in_order_queue()));
        }
        E.dev = nullptr;
        E = make_experts(D, F, 6);
        for (int i = 0; i < 6; ++i) pp[i] = (unsigned long long) (E.dev + (size_t) i * E.blob);
        /*
        DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
        assuming in the original code the source host memory is pageable memory.
        If the memory is not pageable, call wait() on event return by memcpy API
        to ensure synchronization behavior.
        */
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(dpp, pp.data(), pp.size() * 8)));
        timed("  gate/up alone", 6.0 * 2 * gg::mx_bytes(F, D), [&] { gg::moe_gate_up(ma, dx, dh, s); });
        timed("  down + combine alone", 6.0 * gg::mx_bytes(D, F), [&] { gg::moe_down(ma, dh, nullptr, dout, s); });
        DPCT_CHECK_ERROR(sycl::free(E.dev, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---- the caches' packed rows (ds4_kernels.cu): DeepSeek's FP8 / FP4 roundings kept as codes and scales.  Each packed
// row against the BF16 row the same finish writes - a host decode of every value bit for bit - then the readers (the
// window ring and its rollback, the sparse attention over the compressed KV, the indexer's scores) the same bits from
// either, at full size (a 64K context's compressed rows)
namespace dk = maya::ds4;

float h_e2m1(uint32_t c) {
    static const float m[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = m[c & 7u];
    return (c & 8u) ? -v : v;
}
float h_e4m3(uint32_t q) {
    const int e = (int) ((q >> 3) & 15u), m = (int) (q & 7u);
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return (q & 0x80u) ? -v : v;
}
float h_ue8m0(uint32_t b) {
    const uint32_t u = b << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// value i of a packed row of d values
float h_unpack(int fmt, const uint8_t* row, int d, int i) {
    if (fmt == dk::kKvFp8) return h_e4m3(row[i]) * h_ue8m0(row[d + i / 32]);
    const uint32_t c = (uint32_t) row[i / 2] >> (4 * (i & 1));
    return h_e2m1(c) * (fmt == dk::kKvFp4 ? h_e4m3(row[d / 2 + i / 16]) : h_ue8m0(row[d / 2 + i / 32]));
}

// n rows of d values: groups of 16 at scales 2^-30 .. 2^10, some all zero, some with negative zeros, some tiny
std::vector<float> kv_rows(int n, int d) {
    std::vector<float> x((size_t) n * d);
    for (int r = 0; r < n; ++r)
        for (int g0 = 0; g0 < d; g0 += 16) {
            const int kind = (int) (rng() % 16u);
            const float sc = std::ldexp(1.0f, (int) (rng() % 41u) - 30);
            for (int e = g0; e < g0 + 16; ++e) {
                float v = frand(sc);
                if (kind == 0) v = 0.0f;
                else if (kind == 1 && e % 3 == 0) v = -0.0f;
                else if (kind == 2) v = frand(1e-7f);
                else if (kind == 3 && e == g0) v = sc * 1000.0f;   // (one value far above the rest)
                x[(size_t) r * d + e] = v;
            }
        }
    return x;
}

// finish(quant) of n rows of d: the BF16 rows (dst) and the packed rows (pdst), both from the same input
void kv_finish(const float *x, int n, int d, int quant, uint16_t *bf,
               uint8_t *pk, dpct::queue_ptr s) {
    dk::Finish f;
    f.quant = quant;
    f.dst = bf;
    f.dst_stride = d;
    dk::finish(const_cast<float*>(x), n, d, d, f, s);
    dk::Finish p;
    p.quant = quant;
    p.pdst = pk;
    p.pdst_stride = (long long) dk::kv_row_bytes(quant, d);
    dk::finish(const_cast<float*>(x), n, d, d, p, s);
}

// every packed value decoded on the host against the BF16 row's bits
void kv_check_rows(const char* what, int fmt, const std::vector<uint16_t>& bf, const std::vector<uint8_t>& pk, int n,
                   int d) {
    const size_t rb = dk::kv_row_bytes(fmt, d);
    size_t bad = 0, at = 0;
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < d; ++i) {
            const float v = h_unpack(fmt, pk.data() + (size_t) r * rb, d, i);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            if ((u & 0xffffu) != 0u || (uint16_t) (u >> 16) != bf[(size_t) r * d + i]) {
                if (bad++ == 0) at = (size_t) r * d + i;
            }
        }
    if (bad) ++g_fail;
    std::printf("%-44s %s  %d rows x %d, %zu of %zu values differ (first at %zu), %zu B a row vs %d\n", what,
                bad ? "FAIL" : "ok  ", n, d, bad, (size_t) n * d, at, rb, d * 2);
}

void kv_same(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    if (!ok) ++g_fail;
    std::printf("%-44s %s  %zu bytes %s\n", what, ok ? "ok  " : "FAIL", bytes, ok ? "identical" : "DIFFER");
}

// the router's F32 GEMV over a prompt's rows (gemv_f32_rows_kernel, kGemvT tokens a block) against a launch a token -
// bit for bit, so the prompt and the token path route alike (DeepSeek-V4.1's 384 x 5120; odd row and token counts)
void test_router_rows(dpct::queue_ptr s) try {
    for (int T : {2, 37, 300}) {
        const int n = 384, k = 5120;
        std::vector<float> w((size_t) n * k), x((size_t) T * k);
        for (auto& v : w) v = frand(0.05f);
        for (auto& v : x) v = frand(2.0f);
        float *dw = dev(w), *dx = dev(x), *y1 = nullptr, *yt = nullptr;
        CU(DPCT_CHECK_ERROR(
            y1 = (float *)sycl::malloc_device((size_t)T * 1024 * 4,
                                              dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            yt = (float *)sycl::malloc_device((size_t)T * 1024 * 4,
                                              dpct::get_in_order_queue())));
        maya::ds4::gemv_f32(dw, dx, n, k, T, yt, 1024, s);
        for (int t = 0; t < T; ++t) maya::ds4::gemv_f32(dw, dx + (size_t) t * k, n, k, 1, y1 + (size_t) t * 1024, 1024, s);
        std::vector<float> a((size_t) T * 1024), b((size_t) T * 1024);
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(a.data(), yt, a.size() * 4)));
        CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memcpy(b.data(), y1, b.size() * 4)
                                .wait()));
        int diff = 0;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < n; ++r) diff += std::memcmp(&a[(size_t) t * 1024 + r], &b[(size_t) t * 1024 + r], 4) != 0;
        std::printf("router rows, %d tokens vs a launch a token     %s    %d of %d logits differ\n", T,
                    diff ? "FAIL" : "ok  ", diff, T * n);
        if (diff) ++g_fail;
        DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(y1, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(yt, dpct::get_in_order_queue()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void test_kv_pack(dpct::queue_ptr s) try {
    const int HD = 512, IX = 128, NC = 65536 / 4 + 1, WIN = 128;
    // the compressed KV (FP4, an E4M3 scale per 16) and the index keys (FP4, a power-of-two scale per 32)
    std::vector<float> xc = kv_rows(NC, HD), xi = kv_rows(NC, IX);
    float *d_xc = dev(xc), *d_xi = dev(xi);
    uint16_t *c16 = nullptr, *i16 = nullptr;
    uint8_t *c4 = nullptr, *i4 = nullptr;
    CU(DPCT_CHECK_ERROR(c16 = (uint16_t *)sycl::malloc_device(
                            (size_t)NC * HD * 2, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(i16 = (uint16_t *)sycl::malloc_device(
                            (size_t)NC * IX * 2, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(c4 = (uint8_t *)sycl::malloc_device(
                            (size_t)NC * dk::kv_row_bytes(dk::kKvFp4, HD),
                            dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(i4 = (uint8_t *)sycl::malloc_device(
                            (size_t)NC * dk::kv_row_bytes(dk::kKvFp4p, IX),
                            dpct::get_in_order_queue())));
    kv_finish(d_xc, NC, HD, dk::kKvFp4, c16, c4, s);
    kv_finish(d_xi, NC, IX, dk::kKvFp4p, i16, i4, s);
    CU(DPCT_CHECK_ERROR(s->wait()));
    kv_check_rows("kv pack: compressed KV (FP4 + E4M3 / 16)", dk::kKvFp4, host(c16, (size_t) NC * HD),
                  host(c4, (size_t) NC * dk::kv_row_bytes(dk::kKvFp4, HD)), NC, HD);
    kv_check_rows("kv pack: index keys (FP4 + 2^k / 32)", dk::kKvFp4p, host(i16, (size_t) NC * IX),
                  host(i4, (size_t) NC * dk::kv_row_bytes(dk::kKvFp4p, IX)), NC, IX);
    kv_same("kv pack: finish leaves its input", xc.data(), host(d_xc, xc.size()).data(), xc.size() * 4);

    // the window ring (FP8, a power-of-two scale per 32): batches of 128 rows through the finish's BF16 rows, into the
    // ring (its scales derived from the BF16 values) and back out
    {
        const size_t rb = dk::kv_row_bytes(dk::kKvFp8, HD);
        std::vector<float> xw = kv_rows(WIN, HD);
        float* d_xw = dev(xw);
        uint16_t *ext = nullptr, *ext2 = nullptr;
        uint8_t *ring = nullptr, *pk = nullptr, *bak = nullptr;
        CU(DPCT_CHECK_ERROR(
            ext = (uint16_t *)sycl::malloc_device((size_t)2 * WIN * HD * 2,
                                                  dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            ext2 = (uint16_t *)sycl::malloc_device(
                (size_t)WIN * HD * 2, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(ring = (uint8_t *)sycl::malloc_device(
                                (size_t)WIN * rb, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(pk = (uint8_t *)sycl::malloc_device(
                                (size_t)WIN * rb, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            bak = (uint8_t *)sycl::malloc_device((size_t)dk::kWin * rb,
                                                 dpct::get_in_order_queue())));
        size_t bad = 0, bad_pk = 0, n_vals = 0;
        for (int b = 0; b < 64; ++b) {
            if (b > 0) {
                xw = kv_rows(WIN, HD);
                CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                        .memcpy(d_xw, xw.data(), xw.size() * 4)
                                        .wait()));
            }
            kv_finish(d_xw, WIN, HD, dk::kKvFp8, ext + (size_t) WIN * HD, pk, s);
            dk::ext_to_ring(ext, ring, 0, WIN, WIN, HD, s);
            dk::ring_to_ext(ring, ext2, WIN, WIN, HD, s);   // (p0 = n: the rows as they lie)
            CU(DPCT_CHECK_ERROR(s->wait()));
            const std::vector<uint16_t> want = host(ext + (size_t) WIN * HD, (size_t) WIN * HD),
                                        got = host(ext2, (size_t) WIN * HD);
            for (size_t i = 0; i < want.size(); ++i) bad += want[i] != got[i];
            const std::vector<uint8_t> hr = host(ring, (size_t) WIN * rb), hp = host(pk, (size_t) WIN * rb);
            for (int r = 0; r < WIN; ++r)   // the ring's codes against the finish's own packing: the same values
                for (int i = 0; i < HD; ++i)
                    bad_pk += h_unpack(dk::kKvFp8, hr.data() + (size_t) r * rb, HD, i) !=
                                  h_unpack(dk::kKvFp8, hp.data() + (size_t) r * rb, HD, i) ||
                              std::signbit(h_unpack(dk::kKvFp8, hr.data() + (size_t) r * rb, HD, i)) !=
                                  std::signbit(h_unpack(dk::kKvFp8, hp.data() + (size_t) r * rb, HD, i));
            n_vals += want.size();
        }
        if (bad || bad_pk) ++g_fail;
        std::printf("%-44s %s  %zu values, %zu differ through the ring, %zu from the finish's packing; %zu B a row vs %d\n",
                    "kv pack: window ring (FP8 + 2^k / 32)", bad || bad_pk ? "FAIL" : "ok  ", n_vals, bad, bad_pk, rb,
                    HD * 2);
        // a speculative window's rollback: 16 rows over the ring at position 1000 (backed up), the first 5 kept
        const std::vector<uint8_t> before = host(ring, (size_t) WIN * rb);
        xw = kv_rows(dk::kWin, HD);
        /*
        DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
        assuming in the original code the source host memory is pageable memory.
        If the memory is not pageable, call wait() on event return by memcpy API
        to ensure synchronization behavior.
        */
        CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
            d_xw, xw.data(), (size_t)dk::kWin * HD * 4)));
        kv_finish(d_xw, dk::kWin, HD, dk::kKvFp8, ext + (size_t) WIN * HD, pk, s);
        dk::ext_to_ring(ext, ring, 1000, WIN, dk::kWin, HD, s, bak);
        CU(DPCT_CHECK_ERROR(s->wait()));
        std::vector<uint8_t> want = before;
        const std::vector<uint8_t> after = host(ring, (size_t) WIN * rb);
        for (int t = 0; t < 5; ++t) {
            const size_t r = (size_t) ((1000 + t) % WIN);
            std::memcpy(want.data() + r * rb, after.data() + r * rb, rb);
        }
        dk::ring_restore(ring, bak, 1000, WIN, 5, dk::kWin, HD, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        kv_same("kv pack: window ring rollback", want.data(), host(ring, (size_t) WIN * rb).data(), want.size());
        CU(DPCT_CHECK_ERROR(sycl::free(d_xw, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(ext, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(ext2, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(ring, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(pk, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(bak, dpct::get_in_order_queue())));
    }

    // the sparse attention: the window rows and 512 selected compressed rows each, 64 heads - the BF16 rows' kernel
    // against the packed rows' every way (decoded once a query into the scratch; staged, every number of heads a
    // block), and the time of each (a decode step's query, a few, a verification's 16, chunk slabs of 16 and 256)
    {
        const int TM = 256, NH = 64, SEL = 512, ST = 16;
        std::vector<float> q((size_t) TM * NH * HD), sink(NH);
        for (float& v : q) v = frand(0.2f);
        for (float& v : sink) v = frand(1.0f);
        std::vector<int> sel((size_t) TM * SEL);
        for (int& v : sel) v = (int) (rng() % (unsigned) NC);
        std::vector<float> xw = kv_rows(WIN + TM, HD);
        float *d_q = dev(q), *d_sink = dev(sink), *d_xw = dev(xw), *o1 = nullptr, *o2 = nullptr;
        int* d_sel = dev(sel);
        uint16_t* ext = nullptr;
        uint8_t* pk = nullptr;
        dk::AttnScratch scr;
        scr.max_t = ST;
        scr.cap = SEL;
        CU(DPCT_CHECK_ERROR(
            scr.rows = (uint16_t *)sycl::malloc_device(
                (size_t)ST * SEL * HD * 2, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            ext = (uint16_t *)sycl::malloc_device((size_t)(WIN + TM) * HD * 2,
                                                  dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            pk = (uint8_t *)sycl::malloc_device(
                (size_t)(WIN + TM) * dk::kv_row_bytes(dk::kKvFp8, HD),
                dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(o1 = (float *)sycl::malloc_device(
                                q.size() * 4, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(o2 = (float *)sycl::malloc_device(
                                q.size() * 4, dpct::get_in_order_queue())));
        kv_finish(d_xw, WIN + TM, HD, dk::kKvFp8, ext, pk, s);
        dpct::event_ptr e0, e1;
        CU(DPCT_CHECK_ERROR(e0 = new sycl::event()));
        CU(DPCT_CHECK_ERROR(e1 = new sycl::event()));
        const float scale = 1.0f / std::sqrt((float) HD);
        // (kAttnWmma's slabs on CUDA compute capability 7.x: the FP16 tensor-core kernel, unless DS4_ATTN_V7=0)
        bool fp16_slabs = false;
#if !defined(MAYA_USE_HIP)
        {
            int dev = 0;
            dpct::device_info p{};
            const char* v7 = std::getenv("DS4_ATTN_V7");
            fp16_slabs =
                DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) == 0 &&
                DPCT_CHECK_ERROR(dpct::get_device(dev).get_device_info(p)) ==
                    0 &&
                /*
                DPCT1005: The SYCL device version is different from CUDA
                Compute Compatibility. You may need to rewrite this code.
                */
                p.get_major_version() == 7 &&
                !(v7 != nullptr && std::atoi(v7) == 0);
        }
#endif
        const struct {
            int T, gen, iters;
            const char* what;
        } shapes[] = {{1, 0, 400, "1 query"},   {2, 0, 400, "2 queries"},  {4, 0, 200, "4 queries"},
                      {8, 0, 200, "8 queries"}, {16, 0, 100, "16 queries"}, {16, 1, 100, "a chunk slab of 16"},
                      {256, 1, 10, "a chunk slab of 256"}};
        for (const auto& sh : shapes) {
            const int T = sh.T;
            dk::AttnRows ar;
            if (sh.gen) {   // a chunk's rows at 40000.. (ratio 4: every query its 512)
                ar.gen = 1;
                ar.p0 = 40000;
                ar.t0 = 0;
                ar.win = WIN;
                ar.R = 4;
                ar.kcap = SEL;
            } else
                for (int t = 0; t < T; ++t) {
                    ar.win0[t] = t + 1;
                    ar.nwin[t] = WIN;
                    ar.nsel[t] = SEL - 31 * t;
                }
            const size_t n = (size_t) T * NH * HD;
            dk::sparse_attn(d_q, ext, c16, d_sel, SEL, ar, d_sink, NH, HD, T, scale, o1, s, dk::kKvBf16);
            CU(DPCT_CHECK_ERROR(s->wait()));
            const std::vector<float> want = host(o1, n);
            bool same = true;
            for (int g : {-1, 0, 1, 2, 4, 8}) {
                CU(DPCT_CHECK_ERROR(
                    (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(o2, 0xff, n * 4).wait()));
                dk::sparse_attn(d_q, ext, c4, d_sel, SEL, ar, d_sink, NH, HD, T, scale, o2, s, dk::kKvFp4, g, &scr);
                CU(DPCT_CHECK_ERROR(s->wait()));
                same = same && std::memcmp(want.data(), host(o2, n).data(), n * 4) == 0;
            }
            // the time: BF16 rows; packed as the engine runs it (0), through the scratch (-1), staged (its own G)
            float us[4];
            const int ways[4] = {99, 0, -1, -2};
            for (int w = 0; w < 4; ++w) {
                /*
                DPCT1024: The original code returned the error code that
                was further consumed by the program logic. This original code
                was replaced with 0. You may need to rewrite the program logic
                consuming the error code.
                */
                CU(DPCT_CHECK_ERROR(dpct::sync_barrier(e0, s)));
                for (int it = 0; it < sh.iters; ++it) {
                    if (ways[w] == 99)
                        dk::sparse_attn(d_q, ext, c16, d_sel, SEL, ar, d_sink, NH, HD, T, scale, o1, s, dk::kKvBf16);
                    else
                        dk::sparse_attn(d_q, ext, c4, d_sel, SEL, ar, d_sink, NH, HD, T, scale, o1, s, dk::kKvFp4,
                                        ways[w] == -2 ? 0 : ways[w], ways[w] == -2 ? nullptr : &scr);
                }
                /*
                DPCT1024: The original code returned the error code that
                was further consumed by the program logic. This original code
                was replaced with 0. You may need to rewrite the program logic
                consuming the error code.
                */
                CU(DPCT_CHECK_ERROR(dpct::sync_barrier(e1, s)));
                CU(DPCT_CHECK_ERROR(e1->wait_and_throw()));
                float ms = 0.0f;
                CU(DPCT_CHECK_ERROR(
                    ms = (e1->get_profiling_info<
                              sycl::info::event_profiling::command_end>() -
                          e0->get_profiling_info<
                              sycl::info::event_profiling::command_start>()) /
                         1000000.0f));
                us[w] = ms * 1000.0f / sh.iters;
            }
            // (a V100 / RTX 20 takes kAttnWmma's prompt slabs through FP16 tensor cores, sparse_attn_v7_kernel: this
            //  broad-range fixture's rows reach ~1e6, past the ~2e5 its 2^-4 scaling keeps inside FP16 - the model's
            //  rows stay below that - so it is checked on the bounded rows' WMMA cases below; DS4_ATTN_V7=0: here too)
            if (T >= 16 && fp16_slabs) {
                std::printf("kv pack: sparse attention, %-22s skip  matrix cores: sm_7x's FP16 kernel - the bounded "
                            "rows' WMMA cases below check it\n", sh.what);
            } else if (T >= 16) {   // kAttnWmma: the matrix cores (RDNA 3/4; elsewhere the packed kernel)
                CU(DPCT_CHECK_ERROR(
                    (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(o2, 0xff, n * 4).wait()));
                dk::sparse_attn(d_q, ext, c4, d_sel, SEL, ar, d_sink, NH, HD, T, scale, o2, s, dk::kKvFp4, dk::kAttnWmma,
                                &scr);
                CU(DPCT_CHECK_ERROR(s->wait()));
                const std::vector<float> got = host(o2, n);
                double e2 = 0, r2 = 0, worst = 0;
                bool finite = true;
                for (size_t i = 0; i < n; ++i) {
                    finite = finite && std::isfinite(got[i]) && std::isfinite(want[i]);
                    const double dv = (double) got[i] - want[i];
                    e2 += dv * dv;
                    r2 += (double) want[i] * want[i];
                    worst = std::max(worst, std::fabs(dv));
                }
                const double rel = std::sqrt(e2 / std::max(r2, 1e-30)), rms = std::sqrt(r2 / (double) n);
                /*
                DPCT1024: The original code returned the error code that
                was further consumed by the program logic. This original code
                was replaced with 0. You may need to rewrite the program logic
                consuming the error code.
                */
                CU(DPCT_CHECK_ERROR(dpct::sync_barrier(e0, s)));
                for (int it = 0; it < sh.iters; ++it)
                    dk::sparse_attn(d_q, ext, c4, d_sel, SEL, ar, d_sink, NH, HD, T, scale, o2, s, dk::kKvFp4,
                                    dk::kAttnWmma, &scr);
                /*
                DPCT1024: The original code returned the error code that
                was further consumed by the program logic. This original code
                was replaced with 0. You may need to rewrite the program logic
                consuming the error code.
                */
                CU(DPCT_CHECK_ERROR(dpct::sync_barrier(e1, s)));
                CU(DPCT_CHECK_ERROR(e1->wait_and_throw()));
                float ms = 0.0f;
                CU(DPCT_CHECK_ERROR(
                    ms = (e1->get_profiling_info<
                              sycl::info::event_profiling::command_end>() -
                          e0->get_profiling_info<
                              sycl::info::event_profiling::command_start>()) /
                         1000000.0f));
                const bool ok = finite && rel < 2e-3 && worst < 2e-2 * std::max(rms, 1e-6) * 10;
                if (!ok) ++g_fail;
                std::printf("kv pack: sparse attention, %-22s %s  matrix cores: finite %d, max_abs %.2e, rel %.2e, "
                            "worst/rms %.2e, %.1f us a call\n", sh.what, ok ? "ok  " : "FAIL", (int) finite, worst,
                            rel, worst / std::max(rms, 1e-30), ms * 1000.0f / sh.iters);
            }
            if (!same) ++g_fail;
            char what[96];
            std::snprintf(what, sizeof what, "kv pack: sparse attention, %s", sh.what);
            std::printf("%-44s %s  %s every way; BF16 rows %.1f us a call, packed %.1f (decoded once a query %.1f, "
                        "staged %.1f)\n",
                        what, same ? "ok  " : "FAIL", same ? "identical" : "DIFFER", us[0], us[1], us[2], us[3]);
        }
        // Keep the broad-range quantization fixture above; the extra shapes below use bounded KV values.
        // Its 2^20 spikes can make tiny dot-product differences flip a saturated softmax's winning row.
        // DS4_ATTN_TEST_EXTREME=1 reproduces that numerical stress with the same queries and error limits.
        const bool extreme = std::getenv("DS4_ATTN_TEST_EXTREME") != nullptr;
        if (!extreme) {
            for (float& v : xc) v = std::ldexp(v, -20);
            for (float& v : xw) v = std::ldexp(v, -20);
            CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memcpy(d_xc, xc.data(), xc.size() * 4)
                                    .wait()));
            CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                    .memcpy(d_xw, xw.data(), xw.size() * 4)
                                    .wait()));
            kv_finish(d_xc, NC, HD, dk::kKvFp4, c16, c4, s);
            kv_finish(d_xw, WIN + TM, HD, dk::kKvFp8, ext, pk, s);
        }
        // The same gfx11 error limits on layout/tile edges and the model's real prompt slab dimensions.
        // Exercise each 16-head group with distinct data, including zero/tiny/large queries and sink domination.
        const auto wmma_case = [&](const char* what, int T, int heads, const dk::AttnRows& ar) {
            const size_t n = (size_t) T * heads * HD;
#pragma unroll
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < heads; ++h) {
                    const float mag = h % 16 == 0 ? 0.0f : h % 16 == 1 ? 1e-6f : h % 16 == 2 ? 1e3f : 0.2f;
#pragma unroll
                    for (int k = 0; k < HD; ++k)
                        q[((size_t)t * heads + h) * HD + k] = frand(mag);
                }
#pragma unroll
            for (int h = 0; h < heads; ++h) sink[h] = h % 16 == 3   ? 1e6f
                                                      : h % 16 == 4 ? -1e6f
                                                                    : frand();
            /*
            DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
            assuming in the original code the source host memory is pageable
            memory. If the memory is not pageable, call wait() on event return
            by memcpy API to ensure synchronization behavior.
            */
            CU(DPCT_CHECK_ERROR(
                (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(d_q, q.data(), n * 4)));
            /*
            DPCT1114: cudaMemcpy is migrated to asynchronization memcpy,
            assuming in the original code the source host memory is pageable
            memory. If the memory is not pageable, call wait() on event return
            by memcpy API to ensure synchronization behavior.
            */
            CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(
                d_sink, sink.data(), heads * 4)));
            CU(DPCT_CHECK_ERROR(
                (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(o1, 0xff, n * 4).wait()));
            CU(DPCT_CHECK_ERROR(
                (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(o2, 0xff, n * 4).wait()));
            dk::sparse_attn(d_q, ext, c16, d_sel, SEL, ar, d_sink, heads, HD, T, scale, o1, s, dk::kKvBf16);
            dk::sparse_attn(d_q, ext, c4, d_sel, SEL, ar, d_sink, heads, HD, T, scale, o2, s, dk::kKvFp4,
                            dk::kAttnWmma, &scr);
            CU(DPCT_CHECK_ERROR(s->wait()));
            const auto want = host(o1, n), got = host(o2, n);
            double e2 = 0, r2 = 0, worst = 0;
            size_t worst_i = 0;
            std::vector<double> head_e2(heads, 0.0), head_r2(heads, 0.0), head_worst(heads, 0.0);
            bool finite = true;
            for (size_t i = 0; i < n; ++i) {
                finite = finite && sycl::isfinite((float)(got[i])) &&
                         sycl::isfinite((float)(want[i]));
                const double dv = (double) got[i] - want[i];
                e2 += dv * dv;
                r2 += (double) want[i] * want[i];
                if (std::fabs(dv) > worst) worst_i = i;
                worst = std::max(worst, std::fabs(dv));
                const int h = (int) ((i / HD) % heads);
                head_e2[h] += dv * dv;
                head_r2[h] += (double) want[i] * want[i];
                head_worst[h] = std::max(head_worst[h], std::fabs(dv));
            }
            const double rel = sycl::sqrt(e2 / std::max(r2, 1e-30)),
                         rms = sycl::sqrt(r2 / (double)n);
            const bool ok = finite && rel < 2e-3 && worst < 2e-2 * std::max(rms, 1e-6) * 10;
            if (!ok) ++g_fail;
            std::printf("kv pack: WMMA %-24s T=%d H=%d %s finite %d max_abs %.2e rel %.2e worst/rms %.2e\n",
                        what, T, heads, ok ? "ok  " : "FAIL", (int) finite, worst, rel, worst / std::max(rms, 1e-30));
            const int worst_t = (int) (worst_i / ((size_t) heads * HD));
            const int worst_h = (int) ((worst_i / HD) % heads), worst_d = (int) (worst_i % HD);
            const float qmag = worst_h % 16 == 0 ? 0.0f : worst_h % 16 == 1 ? 1e-6f : worst_h % 16 == 2 ? 1e3f : 0.2f;
            std::printf("  WMMA worst index %zu token %d head %d dim %d query_mag %.6g ref %.9g got %.9g\n",
                        worst_i, worst_t, worst_h, worst_d, qmag, want[worst_i], got[worst_i]);
            if (!ok)
                for (int h = 0; h < heads; ++h) {
                    const double hrms =
                        sycl::sqrt(head_r2[h] / ((double)T * HD));
                    std::printf(
                        "  WMMA head %d rel %.6e max_abs %.6e worst/rms %.6e\n",
                        h, sycl::sqrt(head_e2[h] / std::max(head_r2[h], 1e-30)),
                        head_worst[h], head_worst[h] / std::max(hrms, 1e-30));
                }
        };
        dk::AttnRows edges{};
        const int nwin[] = {0, 1, 15, 16, 17, 31, 32, 33, 127, 128, 0, 1, 15, 16, 17, 128};
        const int nsel[] = {0, 0, 0, 0, 0, 1, 15, 16, 17, 31, 32, 33, 511, 512, 1, 512};
        for (int t = 0; t < 16; ++t) {
            edges.win0[t] = t + 1;
            edges.nwin[t] = nwin[t];
            edges.nsel[t] = nsel[t];
        }
        for (int heads : {16, 32, 64}) wmma_case("partial tiles / empty rows", 16, heads, edges);
        // Window-only and R=1/2 (this Maya-S pack), plus R=4/128: 256-row slabs at the causal start and
        // 8K/32K/64K/120K depth. Keep the original stress cohort's order/data for reproducibility.
        // A nonzero t0 also checks slabs taken from the middle of a chunk's extended window buffer.
        for (long long p0 : {0LL, 8192LL, 32768LL, 65536LL, 122880LL})
            for (int ratio : (extreme ? std::vector<int>{4, 128} : std::vector<int>{0, 1, 2, 4, 128})) {
                dk::AttnRows ar{};
                ar.gen = 1; ar.p0 = p0; ar.win = WIN; ar.R = ratio; ar.kcap = SEL;
                char what[64];
                std::snprintf(what, sizeof what, "position %lld ratio %d", p0, ratio);
                wmma_case(what, TM, NH, ar);
            }
        dk::AttnRows offset{};
        offset.gen = 1; offset.p0 = 7; offset.t0 = 7; offset.win = WIN; offset.R = 4; offset.kcap = SEL;
        wmma_case("offset slab / partial rows", 17, NH, offset);
        CU(DPCT_CHECK_ERROR(dpct::destroy_event(e0)));
        CU(DPCT_CHECK_ERROR(dpct::destroy_event(e1)));
        CU(DPCT_CHECK_ERROR(sycl::free(d_q, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(d_sink, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(d_xw, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(d_sel, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(ext, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(pk, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(o1, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(o2, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(scr.rows, dpct::get_in_order_queue())));
    }

    // the indexer's scores over every key (32 heads), BF16 vs packed keys
    {
        const int T = 4, NH = 32;
        std::vector<float> q((size_t) T * NH * IX), w((size_t) T * 64);
        for (float& v : q) v = frand(1.0f);
        for (float& v : w) v = frand(0.3f);
        float *d_q = dev(q), *d_w = dev(w), *o1 = nullptr, *o2 = nullptr;
        const long long ss = NC + 64;
        CU(DPCT_CHECK_ERROR(
            o1 = (float *)sycl::malloc_device((size_t)T * ss * 4,
                                              dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            o2 = (float *)sycl::malloc_device((size_t)T * ss * 4,
                                              dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memset(o1, 0, (size_t)T * ss * 4)
                                .wait()));
        CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                .memset(o2, 0, (size_t)T * ss * 4)
                                .wait()));
        dk::Rows lim;
        for (int t = 0; t < T; ++t) {
            lim.n[t] = NC - 3 * t;
            lim.k[t] = 512;
        }
        dk::index_score(d_q, d_w, i16, NH, IX, T, NC, nullptr, 0, 1, lim, o1, ss, s, dk::kKvBf16);
        dk::index_score(d_q, d_w, i4, NH, IX, T, NC, nullptr, 0, 1, lim, o2, ss, s, dk::kKvFp4p);
        CU(DPCT_CHECK_ERROR(s->wait()));
        kv_same("kv pack: index scores", host(o1, (size_t) T * ss).data(), host(o2, (size_t) T * ss).data(),
                (size_t) T * ss * 4);
        {   // (the time of each over the 16385 keys, 50 times)
            dpct::event_ptr e0, e1;
            CU(DPCT_CHECK_ERROR(e0 = new sycl::event()));
            CU(DPCT_CHECK_ERROR(e1 = new sycl::event()));
            float ms[2];
            for (int f = 0; f < 2; ++f) {
                /*
                DPCT1024: The original code returned the error code that
                was further consumed by the program logic. This original code
                was replaced with 0. You may need to rewrite the program logic
                consuming the error code.
                */
                CU(DPCT_CHECK_ERROR(dpct::sync_barrier(e0, s)));
                for (int it = 0; it < 50; ++it)
                    dk::index_score(d_q, d_w, f ? (const void*) i4 : (const void*) i16, NH, IX, T, NC, nullptr, 0, 1, lim,
                                    o1, ss, s, f ? dk::kKvFp4p : dk::kKvBf16);
                /*
                DPCT1024: The original code returned the error code that
                was further consumed by the program logic. This original code
                was replaced with 0. You may need to rewrite the program logic
                consuming the error code.
                */
                CU(DPCT_CHECK_ERROR(dpct::sync_barrier(e1, s)));
                CU(DPCT_CHECK_ERROR(e1->wait_and_throw()));
                CU(DPCT_CHECK_ERROR(
                    ms[f] =
                        (e1->get_profiling_info<
                             sycl::info::event_profiling::command_end>() -
                         e0->get_profiling_info<
                             sycl::info::event_profiling::command_start>()) /
                        1000000.0f));
            }
            std::printf("%-44s       BF16 keys %.1f us a call, packed %.1f us\n", "kv pack: index score time", ms[0] * 20.0f,
                        ms[1] * 20.0f);
            CU(DPCT_CHECK_ERROR(dpct::destroy_event(e0)));
            CU(DPCT_CHECK_ERROR(dpct::destroy_event(e1)));
        }
        CU(DPCT_CHECK_ERROR(sycl::free(d_q, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(d_w, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(o1, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(o2, dpct::get_in_order_queue())));
    }
    CU(DPCT_CHECK_ERROR(sycl::free(d_xc, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(sycl::free(d_xi, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(sycl::free(c16, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(sycl::free(i16, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(sycl::free(c4, dpct::get_in_order_queue())));
    CU(DPCT_CHECK_ERROR(sycl::free(i4, dpct::get_in_order_queue())));
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        std::printf("kv pack: %s\n", dpct::get_error_string_dummy(e));
        /*
        DPCT1001: The statement could not be removed.
        */
        ++g_fail;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace

// ---------------------------------------------------------------- the decode path's PCIe lane (ds4_pcie.cuh)
// A token's 6 experts, 3 of them streamed: off the plan at first (the CPU lane's, to the token path), their blobs in
// pinned memory (as the host's readers leave them), pulled by stream_fetch into slots elsewhere once their ready flags
// are set (after the kernel started: it waits for them) - or read where they lie (copy 0: an integrated GPU's way) -
// taken into the plan, their gate / up in a second pass: the output bit for bit the one with all 6 in the plan from the
// start (a streamed expert is a VRAM one to the sums); with none streamed, the first pass's alone
// (blobs on the device, hblobs their bytes on the host)
void test_lane(const char *name, const x3::ExpertLayout &lay,
               const uint8_t *blobs, const uint8_t *hblobs, size_t blob, int D,
               int F, dpct::queue_ptr s) try {
    namespace pc = maya::ds4::pcie;
    const int k = 6;
    const float lim = 10.0f;
    std::vector<float> x(D), sh(D), w(8, 0.0f);
    for (auto& v : x) v = frand();
    for (auto& v : sh) v = frand(0.1f);
    for (int i = 0; i < k; ++i) w[i] = 0.1f + 0.05f * (float) i;
    float *dx = dev(x), *dsh = dev(sh), *dw = dev(w);
    float* dh = dev(std::vector<float>((size_t) 8 * F));
    float *da = dev(std::vector<float>(D)), *db = dev(std::vector<float>(D));
    uint8_t *slots = nullptr, *pinned = nullptr;
    CU(DPCT_CHECK_ERROR(slots = (uint8_t *)sycl::malloc_device(
                            8 * blob, dpct::get_in_order_queue())));
    /*
    DPCT1048: The original value cudaHostAllocMapped is not meaningful in the
    migrated code and was removed or replaced with 0. You may need to check the
    migrated code.
    */
    CU(DPCT_CHECK_ERROR(pinned = (uint8_t *)sycl::malloc_host(
                            8 * blob, dpct::get_in_order_queue())));
    pc::Pull* pull = nullptr;
    /*
    DPCT1048: The original value cudaHostAllocMapped is not meaningful in the
    migrated code and was removed or replaced with 0. You may need to check the
    migrated code.
    */
    CU(DPCT_CHECK_ERROR(
        pull = sycl::malloc_host<pc::Pull>(1, dpct::get_in_order_queue())));
    std::memset(pull, 0, sizeof(pc::Pull));
    unsigned* dflag = dev(std::vector<unsigned>(pc::kPullFlags, 0u));
    std::vector<unsigned long long> pa(8, 0ull);
    for (int i = 0; i < k; ++i) pa[i] = (unsigned long long) (blobs + (size_t) i * blob);
    unsigned long long *dpa = dev(pa), *dpb = nullptr, *dp2 = dev(std::vector<unsigned long long>(8, 0ull));
    x3::MoeArgs ma;
    ma.plan_w = dw;
    ma.lay = lay;
    ma.k = k;
    ma.n_embd = D;
    ma.n_ff = F;
    ma.limit = lim;
    ma.plan_ptr = dpa;   // all six in the plan
    gg::moe_gate_up(ma, dx, dh, s);
    gg::moe_down(ma, dh, dsh, da, s);
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> ya = host(da, D);
    pc::Mats mt;   // (each matrix with the padding after it: within the blob)
    for (int r = 0; r < 3; ++r) {
        mt.off[r] = lay.trellis[r];
        mt.bytes[r] = (r < 2 ? lay.trellis[r + 1] : blob) - lay.trellis[r];
    }
    unsigned seq = 100;
    for (const int copy : {1, 0})
        for (const unsigned mask : {0x1Au, 0u}) {   // picks 1, 3, 4 streamed; none
            ++seq;
            std::vector<unsigned long long> pb = pa;
            for (int i = 0; i < 8; ++i) {
                pull->src[i] = 0ull;
                pull->bad[i] = 0u;
                for (int r = 0; r < 4; ++r) pull->ready[i][r] = 0u;
                if (i < k && ((mask >> i) & 1u)) {
                    pull->src[i] = (unsigned long long) (pinned + (size_t) i * blob);
                    pb[i] = 0ull;
                }
            }
            dpb = dev(pb);
            x3::MoeArgs mb = ma;
            mb.plan_ptr = dpb;
            gg::moe_gate_up(mb, dx, dh, s);
            pc::stream_fetch(pull, seq, dflag, slots, blob, mt, copy != 0, dpb, dp2, k, 4, s);
            x3::MoeArgs m2 = ma;
            m2.plan_ptr = dp2;
            gg::moe_gate_up(m2, dx, dh, s);
            gg::moe_down(mb, dh, dsh, db, s);
            // the host's side, after the device started waiting: the pull's seq, then each expert's matrices read and
            // flagged one by one
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            *(volatile unsigned*) &pull->seq = seq;
            for (int i = 0; i < k; ++i)
                if ((mask >> i) & 1u)
                    for (int r = 0; r < 3; ++r) {
                        std::memcpy(pinned + (size_t) i * blob + mt.off[r], hblobs + (size_t) i * blob + mt.off[r],
                                    mt.bytes[r]);
                        std::atomic_thread_fence(std::memory_order_release);
                        *(volatile unsigned*) &pull->ready[i][r] = seq;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
            CU(DPCT_CHECK_ERROR(s->wait()));
            const std::vector<float> yb = host(db, D);
            const bool same = std::memcmp(ya.data(), yb.data(), (size_t) D * 4) == 0;
            const bool done = *(volatile unsigned*) &pull->done == seq;   // (the pull's end, as the host sees it)
            if (!same || !done) ++g_fail;
            char what[96];
            std::snprintf(what, sizeof what, "lane: %s, %s streamed%s", name, mask ? "3 of 6" : "none",
                          copy ? "" : " (read in place)");
            std::printf("%-44s %s%s\n", what, same ? "ok    bit for bit all in VRAM" : "FAIL  differs from all in VRAM",
                        done ? "" : " - FAIL: the pull's end not seen");
            sycl::free(dpb, dpct::get_in_order_queue());
        }
    DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dsh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(da, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(db, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(slots, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpa, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(dp2, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dflag, dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(pinned, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(pull, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
// The low-bit experts' activations as the CPU lane rounds them (act_q8k: ggml's Q8_K, the GPU's unless DS4_IQ_Q8K=0):
// the int8 values and scales byte for byte the CPU lane's (iq_cpu_quant to Q8_K), ties and an all-zero block among
// them; then each low-bit pair's expert on the GPU (as this process's DS4_IQ_Q8K has it) against the CPU lane's
// (gg::iq_cpu_*), the largest difference of the output relative to its largest value
void test_q8k(dpct::queue_ptr s) try {
    const int k = 1024, rows = 6;
    std::vector<float> x((size_t) rows * k);
    for (auto& v : x) v = frand();
    for (int j = 0; j < 256; ++j) x[(size_t) 1 * k + j] = 0.0f;                     // (an all-zero block)
    x[(size_t) 2 * k + 3] = 2.5f, x[(size_t) 2 * k + 9] = -2.5f;                    // (a tie: the first one's sign)
    for (int j = 0; j < 256; ++j) x[(size_t) 3 * k + 256 + j] = 0.5f * (float) (j % 7) - 1.5f;   // (exact halves)
    float* dx = dev(x);
    int8_t* dq = dev(std::vector<int8_t>((size_t) rows * k));
    float* dd = dev(std::vector<float>((size_t) rows * k / 32));
    gg::act_q8k(dx, rows, k, dq, dd, s);
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<int8_t> q = host(dq, (size_t) rows * k);
    const std::vector<float> d = host(dd, (size_t) rows * k / 32);
    size_t bad = 0;
    std::vector<uint8_t> blk((size_t) (k / 256) * 292);
    for (int r = 0; r < rows; ++r) {
        gg::iq_cpu_quant(15 /* GGML_TYPE_Q8_K */, x.data() + (size_t) r * k, k, blk.data());
        for (int b = 0; b < k / 256; ++b) {
            float cd;
            std::memcpy(&cd, blk.data() + (size_t) b * 292, 4);
            const int8_t* cq = (const int8_t*) (blk.data() + (size_t) b * 292 + 4);
            for (int j = 0; j < 256; ++j) bad += cq[j] != q[(size_t) r * k + b * 256 + j];
            for (int c = 0; c < 8; ++c) bad += std::memcmp(&cd, &d[(size_t) r * (k / 32) + b * 8 + c], 4) != 0;
        }
    }
    if (bad) ++g_fail;
    std::printf("%-44s %s  %zu of %d values / scales differ\n", "q8k: the GPU's Q8_K = the CPU lane's", bad ? "FAIL" : "ok  ",
                bad, rows * k + rows * k / 32);
    DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dq, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dd, dpct::get_in_order_queue()));
    const char* on = std::getenv("DS4_IQ_Q8K");
    for (const auto& pr : kQPairs) {
        const int D = 1024, F = 512;
        const float lim = 10.0f;
        QExperts Q = make_q(D, F, 1, pr.first, pr.second);
        gg::IqCpu fm;
        std::string err;
        if (!gg::iq_cpu_fmt(pr.first, pr.second, D, F, fm, err)) continue;
        std::vector<float> xs(D);
        for (auto& v : xs) v = frand();
        std::vector<uint8_t> aq((size_t) D * 4), hq((size_t) D * 4);
        std::vector<float> hc(F), yc(D);
        gg::iq_cpu_quant(fm.gu_act, xs.data(), D, aq.data());
        const void* ap[1] = {aq.data()};
        float* hp[1] = {hc.data()};
        gg::iq_cpu_gate_up(fm, Q.mat(0, 0), Q.mat(0, 1), ap, 1, hp, 0, F, lim);
        gg::iq_cpu_quant(fm.d_act, hc.data(), F, hq.data());
        const void* hqp[1] = {hq.data()};
        float* yp[1] = {yc.data()};
        gg::iq_cpu_down(fm, Q.mat(0, 2), hqp, 1, yp, 0, D);
        std::vector<unsigned long long> pp(8, 0ull);
        pp[0] = (unsigned long long) Q.dev;
        std::vector<float> w(8, 0.0f);
        w[0] = 1.0f;
        unsigned long long* dpp = dev(pp);
        float *dw = dev(w), *dxs = dev(xs), *dh = dev(std::vector<float>((size_t) 8 * F));
        float *dsh = dev(std::vector<float>(D, 0.0f)), *dout = dev(std::vector<float>(D));
        x3::MoeArgs a;
        a.plan_ptr = dpp;
        a.plan_w = dw;
        a.lay = Q.lay;
        a.k = 1;
        a.n_embd = D;
        a.n_ff = F;
        a.limit = lim;
        gg::moe_gate_up(a, dxs, dh, s);
        gg::moe_down(a, dh, dsh, dout, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        const std::vector<float> yg = host(dout, D);
        double mx = 0, worst = 0;
        for (int i = 0; i < D; ++i) mx = std::max(mx, (double) std::fabs(yc[i]));
        for (int i = 0; i < D; ++i) worst = std::max(worst, std::fabs((double) yc[i] - (double) yg[i]) / mx);
        char what[96];
        std::snprintf(what, sizeof what, "q8k: %s/%s expert, CPU lane vs GPU (%s)", tn(pr.first), tn(pr.second),
                      on == nullptr || std::atoi(on) != 0 ? "Q8_K" : "per 32");
        std::printf("%-56s max diff %.3g of the largest output\n", what, worst);
        DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dxs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dsh, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(Q.dev, dpct::get_in_order_queue()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
void test_lanes(dpct::queue_ptr s) { // MXFP4 and every low-bit pair
    Experts M = make_experts(512, 256, 6);
    test_lane("MXFP4", M.lay, M.dev, M.host.data(), M.blob, 512, 256, s);
    sycl::free(M.dev, dpct::get_in_order_queue());
    for (const auto& pr : kQPairs) {
        QExperts Q = make_q(512, 256, 6, pr.first, pr.second);
        char nm[64];
        std::snprintf(nm, sizeof nm, "%s/%s", tn(pr.first), tn(pr.second));
        test_lane(nm, Q.lay, Q.dev, Q.host.data(), Q.blob, 512, 256, s);
        sycl::free(Q.dev, dpct::get_in_order_queue());
    }
}

// ---------------------------------------------------------------- Engram rows in Q6_K
__dpct_inline__ void
q6k_rows_kernel(const uint8_t *rows, int hd,
                float *out) { // (engram_dequant's Q6_K branch)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int r = item_ct1.get_group(2);
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < hd;
         e += item_ct1.get_local_range(2))
        out[(size_t) r * hd + e] =
            maya::ds4::q6k_value(rows + (size_t) r * hd + (size_t) (e / 256) * maya::ds4::kQ6kBytes, e % 256);
}
void test_engram_q6k(dpct::queue_ptr s) try {
    const int n = 64, hd = 512, sb = hd / 256;   // rows of two superblocks, each row hd bytes apart (as the engine keeps)
    std::vector<uint8_t> rows((size_t) n * hd, 0), packed((size_t) n * sb * 210);
    for (auto& v : packed) v = (uint8_t) (rng() & 0xff);
    for (size_t b = 0; b < (size_t) n * sb; ++b) {   // d: a small normal F16
        const sycl::half h =
            sycl::vec<float, 1>(0.0005f + 0.002f * std::fabs(frand()))
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        std::memcpy(&packed[b * 210 + 208], &h, 2);
    }
    for (int r = 0; r < n; ++r) std::memcpy(&rows[(size_t) r * hd], &packed[(size_t) r * sb * 210], (size_t) sb * 210);
    std::vector<float> want((size_t) n * hd);
    ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(packed.data(), want.data(), (int64_t) n * hd);
    uint8_t* d_rows = dev(rows);
    float* d_out = dev(std::vector<float>((size_t) n * hd));
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class q6k_rows_kernel_7912f3>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                q6k_rows_kernel(d_rows, hd, d_out);
            });
    }
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> got = host(d_out, (size_t) n * hd);
    const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
    if (!same) ++g_fail;
    std::printf("%-44s %s\n", "Engram Q6_K rows = ggml's, bit for bit", same ? "ok" : "FAIL");
    DPCT_CHECK_ERROR(sycl::free(d_rows, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(d_out, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- Engram rows in IQ4_NL, the Q5_K embedding
__dpct_inline__ void
iq4nl_rows_kernel(const uint8_t *rows, int hd,
                  float *out) { // (engram_dequant's IQ4_NL branch)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int r = item_ct1.get_group(2);
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < hd;
         e += item_ct1.get_local_range(2))
        out[(size_t) r * hd + e] = maya::ds4::eg_block_value(rows + (size_t) r * hd, e, 2);
}
void test_engram_iq4nl(dpct::queue_ptr s) try {
    const int n = 64, hd = 512, nb = hd / 32;   // rows hd bytes apart (as the engine keeps them), 16 blocks of 18 bytes
    std::vector<uint8_t> rows((size_t) n * hd, 0), packed((size_t) n * nb * 18);
    for (auto& v : packed) v = (uint8_t) (rng() & 0xff);
    for (size_t b = 0; b < (size_t) n * nb; ++b) {
        const sycl::half h =
            sycl::vec<float, 1>(0.0005f + 0.002f * std::fabs(frand()))
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        std::memcpy(&packed[b * 18], &h, 2);
    }
    for (int r = 0; r < n; ++r) std::memcpy(&rows[(size_t) r * hd], &packed[(size_t) r * nb * 18], (size_t) nb * 18);
    std::vector<float> want((size_t) n * hd);
    ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float(packed.data(), want.data(), (int64_t) n * hd);
    uint8_t* d_rows = dev(rows);
    float* d_out = dev(std::vector<float>((size_t) n * hd));
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class iq4nl_rows_kernel_67a200>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                iq4nl_rows_kernel(d_rows, hd, d_out);
            });
    }
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> got = host(d_out, (size_t) n * hd);
    const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
    if (!same) ++g_fail;
    std::printf("%-52s %s\n", "Engram IQ4_NL rows = ggml's, bit for bit", same ? "ok" : "FAIL");
    DPCT_CHECK_ERROR(sycl::free(d_rows, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(d_out, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
// ---------------------------------------------------------------- Engram rows in Q5_K (unsloth's UD-IQ2_XXS / Q2_K_XL)
__dpct_inline__ void
q5k_rows_kernel(const uint8_t *rows, int hd,
                float *out) { // (engram_dequant's Q5_K branch)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int r = item_ct1.get_group(2);
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < hd;
         e += item_ct1.get_local_range(2))
        out[(size_t) r * hd + e] = maya::ds4::eg_block_value(rows + (size_t) r * hd, e, 3);
}
void test_engram_q5k(dpct::queue_ptr s) try {
    const int n = 64, hd = 512, sb = hd / 256;   // rows hd bytes apart (as the engine keeps them), 2 superblocks of 176
    const std::vector<uint8_t> packed = q_rand(gg::iq::kQ5_K, n, hd);
    std::vector<uint8_t> rows((size_t) n * hd, 0);
    for (int r = 0; r < n; ++r)
        std::memcpy(&rows[(size_t) r * hd], &packed[(size_t) r * sb * maya::ds4::kQ5kBytes],
                    (size_t) sb * maya::ds4::kQ5kBytes);
    std::vector<float> want((size_t) n * hd);
    ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(packed.data(), want.data(), (int64_t) n * hd);
    uint8_t* d_rows = dev(rows);
    float* d_out = dev(std::vector<float>((size_t) n * hd));
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class q5k_rows_kernel_4adb43>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                q5k_rows_kernel(d_rows, hd, d_out);
            });
    }
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> got = host(d_out, (size_t) n * hd);
    size_t bad = 0, at = got.size();
    for (size_t i = 0; i < got.size(); ++i)
        if (std::memcmp(&got[i], &want[i], 4) != 0 && bad++ == 0) at = i;
    const bool same = bad == 0 && maya::ds4::eg_block_row_bytes(3, hd) == (uint32_t) sb * 176;
    if (!same) ++g_fail;
    if (same) std::printf("%-52s ok\n", "Engram Q5_K rows = ggml's, bit for bit");
    else
        std::printf("%-52s FAIL  %zu values differ (first at %zu: %.9g vs %.9g)\n", "Engram Q5_K rows = ggml's, bit for bit",
                    bad, at, at < got.size() ? got[at] : 0.0f, at < got.size() ? want[at] : 0.0f);
    DPCT_CHECK_ERROR(sycl::free(d_rows, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(d_out, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
void test_q6k_host() {
    const int nb = 512;
    std::vector<uint8_t> w = q_rand(gg::iq::kQ6_K, 1, nb * 256);
    std::vector<float> want((size_t) nb * 256), got((size_t) nb * 256);
    ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(w.data(), want.data(), (int64_t) nb * 256);
    for (int b = 0; b < nb; ++b) maya::ds4::q6k_values(w.data() + (size_t) b * 210, got.data() + (size_t) b * 256);
    const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
    if (!same) ++g_fail;
    std::printf("%-52s %s\n", "Q6_K embedding (host) = ggml's, bit for bit", same ? "ok" : "FAIL");
}
void test_q5k_host() {
    const int nb = 512;
    std::vector<uint8_t> w = q_rand(gg::iq::kQ5_K, 1, nb * 256);
    std::vector<float> want((size_t) nb * 256), got((size_t) nb * 256);
    ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(w.data(), want.data(), (int64_t) nb * 256);
    for (int b = 0; b < nb; ++b) maya::ds4::q5k_values(w.data() + (size_t) b * 176, got.data() + (size_t) b * 256);
    const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
    if (!same) ++g_fail;
    std::printf("%-52s %s\n", "Q5_K embedding (host) = ggml's, bit for bit", same ? "ok" : "FAIL");
}

// ---------------------------------------------------------------- the decode trims
// (each against the path it stands in for; test_decode_trims runs them all)

// A GEMV call's int8 inputs in its four modes (gg::q8_mode: bit 1 one launch for the call, bit 2 an input read by
// several jobs rounded once): eight jobs - Q8_0 and low-bit (Q6_K, IQ4_XS) matrices, three of them on one token's x,
// two on a window's strided rows, one on those rows' first as one row, one on the token's x with another k, a BF16 one
// beside them - every output of every mode the per-job unshared mode's bit for bit; then q8_batch_check (DS4_Q8_CHECK:
// the batched rounding with sharing against the per-job one, every byte and guard)
void test_q8_share(dpct::queue_ptr s) {
    const int k = 1280, nc = 4;
    const size_t xcs = (size_t) k + 64;
    std::vector<float> x0((size_t) k), x1(xcs * nc);
    for (auto& v : x0) v = frand();
    for (auto& v : x1) v = frand(3.0f);
    float *d0 = dev(x0), *d1 = dev(x1);
    struct Spec {
        int fmt, type, n, k, ncol;
        float* x;
    };
    const Spec sp[8] = {{gg::kFmtQ8_0, 0, 136, k, 1, d0},           {gg::kFmtQ8_0, 0, 72, k, 1, d0},
                        {gg::kFmtGG, gg::iq::kQ6_K, 40, k, 1, d0},   {gg::kFmtQ8_0, 0, 64, k, nc, d1},
                        {gg::kFmtGG, gg::iq::kIQ4_XS, 48, k, nc, d1}, {gg::kFmtQ8_0, 0, 56, k, 1, d1},
                        {gg::kFmtQ8_0, 0, 40, 256, 1, d0},            {gg::kFmtBF16, 0, 96, k, 1, d0}};
    x3::Mat m[8];
    void* dw[8];
    float* dy[8];
    x3::MvJob j[8];
    for (int i = 0; i < 8; ++i) {
        const Spec& q = sp[i];
        if (q.fmt == gg::kFmtBF16) {
            std::vector<uint16_t> w((size_t) q.n * q.k);
            for (auto& v : w) v = f2bf(frand(0.05f));
            dw[i] = dev(w);
        } else
            dw[i] = dev(q.fmt == gg::kFmtQ8_0 ? q8_rand(q.n, q.k) : q_rand(q.type, q.n, q.k));
        m[i] = x3::Mat{};
        m[i].fmt = q.fmt;
        m[i].gg_type = q.type;
        m[i].raw = dw[i];
        m[i].k = q.k;
        m[i].n = q.n;
        dy[i] = dev(std::vector<float>((size_t) q.n * q.ncol));
        j[i] = x3::MvJob{};
        j[i].m = &m[i];
        j[i].xf = q.x;
        j[i].xf_cs = q.ncol > 1 ? xcs : 0;
        j[i].ncol = q.ncol;
        j[i].y = dy[i];
        j[i].y_cs = (size_t) q.n;
        j[i].alpha = 1.0f;
    }
    std::vector<std::vector<float>> ref(8);
    const char* name[4] = {"a launch a job, each its own", "one launch, each its own", "a launch a job, shared",
                           "one launch, shared (the default)"};
    for (int mode = 0; mode < 4; ++mode) {
        gg::q8_mode(mode);
        for (int i = 0; i < 8; ++i) CU(DPCT_CHECK_ERROR(
            s->memset(dy[i], 0xA5, (size_t)sp[i].n * sp[i].ncol * 4)));
        if (!gg::mv(j, 8, s)) ++g_fail;
        CU(DPCT_CHECK_ERROR(s->wait()));
        bool same = true;
        for (int i = 0; i < 8; ++i) {
            std::vector<float> y = host(dy[i], (size_t) sp[i].n * sp[i].ncol);
            if (mode == 0) ref[(size_t) i] = y;
            else same = same && std::memcmp(y.data(), ref[(size_t) i].data(), y.size() * 4) == 0;
        }
        if (mode == 0) continue;
        if (!same) ++g_fail;
        char what[96];
        std::snprintf(what, sizeof what, "mv int8 inputs: %s = per job", name[mode]);
        std::printf("%-52s %s\n", what, same ? "ok" : "FAIL");
    }
    gg::q8_mode(-1);
    int devn = 0;
    CU(DPCT_CHECK_ERROR(devn = dpct::get_current_device_id()));
    std::string err;
    const bool ok = gg::q8_batch_check(devn, err);
    if (!ok) ++g_fail;
    std::printf("%-52s %s%s\n", "q8_batch_check (DS4_Q8_CHECK)", ok ? "ok" : "FAIL ", ok ? "" : err.c_str());
    for (int i = 0; i < 8; ++i)
        DPCT_CHECK_ERROR(sycl::free(dw[i], dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dy[i], dpct::get_in_order_queue()));
    DPCT_CHECK_ERROR(sycl::free(d0, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(d1, dpct::get_in_order_queue()));
}

// hc_mix + hc_split (two launches) against hc_mix_split (one: DS4_HC_MIX_SPLIT): 4 streams (the model's, the split's
// warp form) and 2 (its lane-0 form), 1 / 3 / 16 tokens, 1 and 20 Sinkhorn rounds, random rows and edge rows (zeros,
// huge and tiny values, mixes far past expf's range) - every mix, pre, post and comb slot (the unwritten ones too: both
// sets filled alike) bit for bit, three launches in a row on the same counters, and the counters 0 at the end
void test_hc_mix_split(dpct::queue_ptr s) {
    const int D = 4096;
    const float eps = 1e-6f, hc_eps = 1e-6f;
    for (int hc : {4, 2})
        for (int T : {1, 3, 16})
            for (int iters : {1, 20})
                for (int kind = 0; kind < 2; ++kind) {
                    const int hcdim = hc * D, n_mix = (2 + hc) * hc;
                    std::vector<float> h((size_t) T * hcdim), fn((size_t) n_mix * hcdim), base((size_t) n_mix);
                    const std::vector<float> sc = {0.7f, 1.3f, 2.1f};
                    for (int t = 0; t < T; ++t)
                        for (int e = 0; e < hcdim; ++e) {
                            float v = frand();
                            if (kind == 1) v = t % 3 == 0 ? 0.0f : t % 3 == 1 ? frand(1e4f) : frand(1e-6f);
                            h[(size_t) t * hcdim + e] = v;
                        }
                    for (auto& v : fn) v = frand(kind == 1 ? 2.0f : 0.02f);
                    for (auto& v : base) v = frand(kind == 1 ? 50.0f : 1.0f);
                    float *dh = dev(h), *dfn = dev(fn), *dsc = dev(sc), *dba = dev(base);
                    const size_t nout = (size_t) T * (32 + 8 + 8 + 64);
                    float* o[2] = {dev(std::vector<float>(nout)), dev(std::vector<float>(nout))};
                    unsigned* cnt = dev(std::vector<unsigned>((size_t) T, 0u));
                    auto part = [&](int b, int r) {   // (mixes, pre, post, comb of set b)
                        const size_t at[4] = {0, (size_t) 32 * T, (size_t) 40 * T, (size_t) 48 * T};
                        return o[b] + at[r];
                    };
                    CU(DPCT_CHECK_ERROR(s->memset(o[0], 0xA5, nout * 4)));
                    dk::hc_mix(dh, dfn, hcdim, n_mix, T, eps, part(0, 0), s);
                    dk::hc_split(part(0, 0), dsc, dba, hc, iters, hc_eps, T, part(0, 1), part(0, 2), part(0, 3), s);
                    CU(DPCT_CHECK_ERROR(s->wait()));
                    const std::vector<float> want = host(o[0], nout);
                    bool same = true;
                    for (int rep = 0; rep < 3; ++rep) {
                        CU(DPCT_CHECK_ERROR(s->memset(o[1], 0xA5, nout * 4)));
                        dk::hc_mix_split(dh, dfn, hcdim, n_mix, T, eps, part(1, 0), cnt, dsc, dba, hc, iters, hc_eps,
                                         part(1, 1), part(1, 2), part(1, 3), s);
                        CU(DPCT_CHECK_ERROR(s->wait()));
                        const std::vector<float> got = host(o[1], nout);
                        same = same && std::memcmp(got.data(), want.data(), nout * 4) == 0;
                    }
                    const std::vector<unsigned> left = host(cnt, (size_t) T);
                    const bool zero = std::all_of(left.begin(), left.end(), [](unsigned c) { return c == 0u; });
                    if (!same || !zero) ++g_fail;
                    char what[96];
                    std::snprintf(what, sizeof what, "hc_mix_split = hc_mix + hc_split: hc %d, T %d, %d rounds, %s", hc,
                                  T, iters, kind ? "edges" : "random");
                    std::printf("%-64s %s%s\n", what, same && zero ? "ok" : "FAIL", zero ? "" : " (counters left)");
                    DPCT_CHECK_ERROR(
                        sycl::free(dh, dpct::get_in_order_queue())),
                        DPCT_CHECK_ERROR(
                            sycl::free(dfn, dpct::get_in_order_queue())),
                        DPCT_CHECK_ERROR(
                            sycl::free(dsc, dpct::get_in_order_queue())),
                        DPCT_CHECK_ERROR(
                            sycl::free(dba, dpct::get_in_order_queue())),
                        DPCT_CHECK_ERROR(
                            sycl::free(o[0], dpct::get_in_order_queue())),
                        DPCT_CHECK_ERROR(
                            sycl::free(o[1], dpct::get_in_order_queue())),
                        DPCT_CHECK_ERROR(
                            sycl::free(cnt, dpct::get_in_order_queue()));
                }
}

// A GGUF head's passes (maya-ds4 head_share: DS4_HEAD_COLS activations a pass, 8 by default, 4 before): 16 rows and 5
// (a drafter's block) of logits by 8 a pass the same bits as by 4 and by 1 - a Q8_0, a BF16 and a Q6_K head (a share of
// the vocabulary's rows, the model's width)
void test_head_cols(dpct::queue_ptr s) try {
    const int k = 5120, n = 2048, rmax = 16;
    std::vector<float> x((size_t) rmax * k);
    for (auto& v : x) v = frand();
    float* dx = dev(x);
    for (int f = 0; f < 3; ++f) {
        x3::Mat m;
        m.fmt = f == 0 ? gg::kFmtQ8_0 : f == 1 ? gg::kFmtBF16 : gg::kFmtGG;
        m.gg_type = f == 2 ? gg::iq::kQ6_K : 0;
        m.k = k;
        m.n = n;
        void* dw = nullptr;
        if (f == 1) {
            std::vector<uint16_t> w((size_t) n * k);
            for (auto& v : w) v = f2bf(frand(0.02f));
            dw = dev(w);
        } else
            dw = dev(f == 0 ? q8_rand(n, k) : q_rand(gg::iq::kQ6_K, n, k));
        m.raw = dw;
        float* dy = dev(std::vector<float>((size_t) rmax * n));
        for (int rows : {16, 5}) {
            std::vector<float> ref;
            bool same = true;
            for (int per : {1, 4, 8}) {
                CU(DPCT_CHECK_ERROR(s->memset(dy, 0xA5, (size_t)rmax * n * 4)));
                for (int c = 0; c < rows; c += per) {
                    x3::MvJob j;
                    j.m = &m;
                    j.xf = dx + (size_t) c * k;
                    j.xf_cs = (size_t) k;
                    j.ncol = std::min(per, rows - c);
                    j.y = dy + (size_t) c * n;
                    j.y_cs = (size_t) n;
                    j.alpha = 1.0f;
                    if (!gg::mv(&j, 1, s)) ++g_fail;
                }
                CU(DPCT_CHECK_ERROR(s->wait()));
                const std::vector<float> y = host(dy, (size_t) rows * n);
                if (ref.empty()) ref = y;
                else same = same && std::memcmp(y.data(), ref.data(), y.size() * 4) == 0;
            }
            if (!same) ++g_fail;
            char what[96];
            std::snprintf(what, sizeof what, "head %s, %d rows: 8 a pass = 4 = 1",
                          f == 0 ? "Q8_0" : f == 1 ? "BF16" : "Q6_K", rows);
            std::printf("%-52s %s\n", what, same ? "ok" : "FAIL");
        }
        DPCT_CHECK_ERROR(sycl::free(dw, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
    }
    sycl::free(dx, dpct::get_in_order_queue());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// The markov bias from a Q8_0 head (DS4_MARKOV_Q8; the rows ds4_markov_q8.hpp makes of an F16 head): markov_add_q8
// against a double-precision sum of the same Q8_0 values, a head group's shares (markov_share_q8, uneven) the whole
// rows' bits, and its difference from the F16 head's bias (markov_add) the rounding's own
void test_markov_q8(dpct::queue_ptr s) try {
    const int V = 4099, R = 256, tok = 1717;
    std::vector<uint16_t> E((size_t) V * R), H((size_t) V * R);
    for (auto& v : E) v = f2bf(frand(0.5f));
    for (auto& v : H) {
        const sycl::half hv =
            sycl::vec<float, 1>(frand(0.08f))
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        std::memcpy(&v, &hv, 2);
    }
    const size_t rb = dk::markov_q8_row_bytes(R);
    std::vector<uint8_t> Hq((size_t) V * rb);
    dk::markov_q8_rows(H.data(), dk::kMarkovF16, (size_t) V, R, Hq.data());
    uint16_t *dE = dev(E), *dH = dev(H);
    uint8_t* dHq = dev(Hq);
    int* dtok = dev(std::vector<int>{tok});
    uint16_t* derow = dev(std::vector<uint16_t>(E.begin() + (size_t) tok * R, E.begin() + (size_t) (tok + 1) * R));
    float *dq = dev(std::vector<float>((size_t) V, 0.0f)), *df = dev(std::vector<float>((size_t) V, 0.0f));
    dk::markov_add_q8(dq, dE, dHq, dtok, V, R, s);
    dk::markov_add(df, dE, dH, dtok, V, R, s);
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> q = host(dq, (size_t) V), f16 = host(df, (size_t) V);
    std::vector<double> want((size_t) V), dwant((size_t) V);
    std::vector<float> dgot((size_t) V);
    for (int v = 0; v < V; ++v) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < R; ++i) {
            const double e = bf16f(E[(size_t) tok * R + i]);
            a += e * dk::markov_q8_value(Hq.data() + (size_t) v * rb, i);
            sycl::half hv;
            std::memcpy(&hv, &H[(size_t) v * R + i], 2);
            b += e * (double)sycl::vec<sycl::half, 1>(hv)
                         .convert<float, sycl::rounding_mode::automatic>()[0];
        }
        want[(size_t) v] = a;
        dwant[(size_t) v] = a - b;
        dgot[(size_t) v] = q[(size_t) v] - f16[(size_t) v];
    }
    expect("markov bias, Q8_0 head", q.data(), want.data(), want.size(), 2e-6);
    expect("  ... minus the F16 head's: the rounding's", dgot.data(), dwant.data(), dwant.size(), 2e-3);
    // a head group's shares: each member's rows alone, the whole rows' bits
    const int cuts[4] = {0, 1371, 1372, V};
    bool same = true;
    for (int c = 0; c < 3; ++c) {
        const int v0 = cuts[c], vn = cuts[c + 1] - cuts[c];
        float* ds = dev(std::vector<float>((size_t) vn, 0.0f));
        dk::markov_share_q8(ds, dHq + (size_t) v0 * rb, derow, vn, R, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        const std::vector<float> got = host(ds, (size_t) vn);
        same = same && std::memcmp(got.data(), q.data() + v0, (size_t) vn * 4) == 0;
        sycl::free(ds, dpct::get_in_order_queue());
    }
    if (!same) ++g_fail;
    std::printf("%-52s %s\n", "markov_share_q8's shares = markov_add_q8's rows", same ? "ok" : "FAIL");
    DPCT_CHECK_ERROR(sycl::free(dE, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dH, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dHq, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dtok, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(derow, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dq, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(df, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void test_decode_trims(dpct::queue_ptr s) {
    test_q8_share(s);
    test_hc_mix_split(s);
    test_head_cols(s);
    test_markov_q8(s);
}

// ---------------------------------------------------------------- a group of two's chunk all-reduce (ds4_kernels.cu)
// Two GPUs, a thread and a stream each, the rows and flags host-mapped as maya-ds4's hmap leaves them (mapped,
// portable, zeroed).  allreduce as before (xfer_put + ar_sum_kernel) and DS4_AR2 1 / 2 (ar2_kernel), interleaved on one
// seq count, five rounds each (both slots, each written again), at up to 2048 rows x 5120, 37 rows and one (fewer
// blocks, short pieces), a few values past FP16's range.  0 and 1 must give the host's p0 + p1 bit for bit on both
// members, 2 the host's fp16(sat(p0)) + fp16(sat(p1)) in F32 on both.  Then each one's time at rows x 5120 (30720: a
// 32K prompt's chunk): the slower member's, and GB/s a member each way
void test_ar2(int da, int db, int rows) try {
    namespace sd = maya::ds4;
    const int D = 5120, devs[2] = {da, db};
    const size_t nmax = (size_t) rows * D;
    // DS4_AR_P2P=1: the buffers in the first device's memory, the second reaching them by peer access (as the
    // engine's gmap); =2: in the second's
    const int p2p = std::getenv("DS4_AR_P2P") != nullptr ? std::atoi(std::getenv("DS4_AR_P2P")) : 0;
    auto hm = [&](size_t bytes) {
        void* v = nullptr;
        if (p2p == 0) {
            /*
            DPCT1048: The original value cudaHostAllocMapped is not
            meaningful in the migrated code and was removed or replaced with 0.
            You may need to check the migrated code.
            */
            /*
            DPCT1048: The original value cudaHostAllocPortable is not
            meaningful in the migrated code and was removed or replaced with 0.
            You may need to check the migrated code.
            */
            CU(DPCT_CHECK_ERROR(v = (void *)sycl::malloc_host(
                                    bytes + 64, dpct::get_in_order_queue())));
            std::memset(v, 0, bytes + 64);
            return v;
        }
        const int home = p2p == 2 ? db : da, peer = p2p == 2 ? da : db;
        /*
        DPCT1093: The "peer" device may be not the one intended for use.
        Adjust the selected device if needed.
        */
        CU(DPCT_CHECK_ERROR(dpct::select_device(peer)));
        const dpct::err0 pe = DPCT_CHECK_ERROR(
            dpct::get_current_device().ext_oneapi_enable_peer_access(
                dpct::get_device(home)));
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use
        the error codes. The cudaGetLastError function call was replaced with 0.
        You need to rewrite this code.
        */
        if (pe == 704)(void) 0;
        else CU(pe);
        /*
        DPCT1093: The "home" device may be not the one intended for use.
        Adjust the selected device if needed.
        */
        CU(DPCT_CHECK_ERROR(dpct::select_device(home)));
        CU(DPCT_CHECK_ERROR(v = (void *)sycl::malloc_device(
                                bytes + 64, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(v, 0, bytes + 64).wait()));
        CU(DPCT_CHECK_ERROR(
            dpct::get_current_device().queues_wait_and_throw()));
        return v;
    };
    auto hfree = [&](void* v) {
        if (p2p == 0)
            CU(DPCT_CHECK_ERROR(sycl::free(v, dpct::get_in_order_queue())));
        else CU(DPCT_CHECK_ERROR(sycl::free(v, dpct::get_in_order_queue())));
    };
    if (p2p != 0) std::printf("all-reduce buffers on CUDA%d's memory (DS4_AR_P2P=%d)\n", p2p == 2 ? db : da, p2p);
    sd::ArGroup a;
    a.nm = 2;
    a.slots = 2;
    a.stride = nmax;
    a.data = (float*) hm(2 * 2 * nmax * 4);
    a.flags = (unsigned*) hm(2 * 2 * 32 * 4);
    a.pflags = (unsigned*) hm((size_t) 2 * 2 * sd::kAr2Blocks * 16 * 4);
    float* x[2];
    unsigned* cnt[2];
    dpct::queue_ptr st[2];
    for (int m = 0; m < 2; ++m) {
        /*
        DPCT1093: The "devs[m]" device may be not the one intended for use.
        Adjust the selected device if needed.
        */
        CU(DPCT_CHECK_ERROR(dpct::select_device(devs[m])));
        CU(DPCT_CHECK_ERROR(x[m] = (float *)sycl::malloc_device(
                                nmax * 4, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(cnt[m] = (unsigned int *)sycl::malloc_device(
                                4, dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(cnt[m], 0, 4).wait()));
        CU(DPCT_CHECK_ERROR(st[m] =
                                dpct::get_current_device().create_queue(true)));
    }
    unsigned seq = 0;
    // one all-reduce of p[0] / p[1] (n values each) in mode md on both members at once: out[m] member m's result,
    // ms[m] its time from the launch
    auto run = [&](int md, size_t n, const std::vector<float>* p, std::vector<float>* out, double* ms) {
        sd::ArGroup g = a;
        g.ar2 = md;
        const unsigned sq = ++seq;
        std::thread th[2];
#pragma unroll
        for (int m = 0; m < 2; ++m)
            th[m] = std::thread([&, m] {
                /*
                DPCT1093: The "devs[m]" device may be not the one intended
                for use. Adjust the selected device if needed.
                */
                CU(DPCT_CHECK_ERROR(dpct::select_device(devs[m])));
                /*
                DPCT1124: cudaMemcpyAsync is migrated to asynchronous
                memcpy API. While the origin API might be synchronous, it
                depends on the type of operand memory, so you may need to call
                wait() on event return by memcpy API to ensure synchronization
                behavior.
                */
                CU(DPCT_CHECK_ERROR(st[m]->memcpy(x[m], p[m].data(), n * 4)));
                CU(DPCT_CHECK_ERROR(st[m]->wait()));
                const auto t0 = std::chrono::steady_clock::now();
                sd::allreduce(x[m], (int) n, g, m, sq, cnt[m], st[m]);
                CU(DPCT_CHECK_ERROR(st[m]->wait()));
                if (ms != nullptr)
                    ms[m] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (out != nullptr) {
                    out[m].resize(n);
                    CU(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                            .memcpy(out[m].data(), x[m], n * 4)
                                            .wait()));
                }
            });
        for (auto& t : th) t.join();
    };
    auto f16 = [](float v) {
                             return sycl::vec<sycl::half, 1>(
                                        sycl::vec<float, 1>(
                                            std::fmin(std::fmax(v, -65504.0f),
                                                      65504.0f))
                                            .convert<
                                                sycl::half,
                                                sycl::rounding_mode::rte>()[0])
                                 .convert<float,
                                          sycl::rounding_mode::automatic>()[0]; };
    auto same = [](float a, float b) { return std::memcmp(&a, &b, 4) == 0; };
    const char* name[3] = {"xfer_put + ar_sum_kernel", "DS4_AR2=1 (F32)", "DS4_AR2=2 (FP16 wire)"};
    int bad[3] = {0, 0, 0};
    for (size_t n : {(size_t) std::min(rows, 2048) * D, (size_t) 37 * D, (size_t) D})
        for (int round = 0; round < 5; ++round)
            for (int md = 0; md < 3; ++md) {
                std::vector<float> p[2], out[2];
                for (auto& v : p) {
                    v.resize(n);
                    for (float& e : v) e = frand(4.0f);
                }
                p[0][n / 3] = 1.0e5f;
                p[1][n / 2] = -2.0e5f;
                run(md, n, p, out, nullptr);
                for (size_t i = 0; i < n; ++i) {
                    const float want = md == 2 ? f16(p[0][i]) + f16(p[1][i]) : p[0][i] + p[1][i];
                    if (!same(out[0][i], want) || !same(out[1][i], want)) {
                        ++bad[md];
                        break;
                    }
                }
            }
    for (int md = 0; md < 3; ++md) {
        char t[96];
        std::snprintf(t, sizeof t, "all-reduce of two, %s", name[md]);
        if (bad[md] != 0) ++g_fail;
        std::printf("%-56s %s\n", t, bad[md] == 0 ? "ok" : "FAIL");
    }
    std::vector<float> p[2];
    for (auto& v : p) {
        v.resize(nmax);
        for (float& e : v) e = frand(4.0f);
    }
    for (int md = 0; md < 3; ++md) {
        double best = 1e30, ms[2];
        for (int r = 0; r < 4; ++r) {
            run(md, nmax, p, nullptr, ms);
            best = std::min(best, std::max(ms[0], ms[1]));
        }
        const double gb = (double) nmax * (md == 2 ? 2 : 4) / 1e9;
        std::printf("all-reduce of two, %-26s %d x %d: %8.1f ms, %5.2f GB/s a member each way\n", name[md], rows, D,
                    best, gb / (best / 1e3));
    }
    for (int m = 0; m < 2; ++m) {
        /*
        DPCT1093: The "devs[m]" device may be not the one intended for use.
        Adjust the selected device if needed.
        */
        CU(DPCT_CHECK_ERROR(dpct::select_device(devs[m])));
        CU(DPCT_CHECK_ERROR(dpct::get_current_device().destroy_queue(st[m])));
        CU(DPCT_CHECK_ERROR(sycl::free(x[m], dpct::get_in_order_queue())));
        CU(DPCT_CHECK_ERROR(sycl::free(cnt[m], dpct::get_in_order_queue())));
    }
    hfree(a.data);
    hfree(a.flags);
    hfree(a.pflags);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---- MXFP4: the CPU lane's rows against the device's three MXFP4 arithmetics, bit for bit (DS4_LANE_PARITY's
// question for that format).  One expert, one token: the token path (moe_gate_up / moe_down: int8 x per 32, F32 h),
// the prompt path's light kernels (<= 16 rows: int8 x per 32 from the F32 row, F16 h) and its tiles (more rows: the
// FP16 rows), and the CPU lane's own rows (gg::mx_rows: int8 x per 32, F32 h, std::exp).  Prints, for h and y, how many
// values are bit for bit equal and the largest difference.
struct MxLane {
    std::vector<float> h, y;
    const char* name = "";
};
static void mx_lane_cmp(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
    size_t same = 0;
    double worst = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        same += std::memcmp(&a[i], &b[i], 4) == 0;
        worst = std::max(worst, (double) std::fabs((double) a[i] - (double) b[i]));
        mx = std::max(mx, (double) std::fabs((double) a[i]));
    }
    std::printf("    %-34s %6zu / %-6zu bit-gleich   max |d| %-10.4g  rel %.3g\n", what, same, a.size(), worst,
                mx > 0.0 ? worst / mx : worst);
}
void test_mx_lane(dpct::queue_ptr s) try {
    namespace par = maya::ds4::par;
    const int D = 5120, F = 2304, n_exp = 9;   // (experts 0..8: the stability section uses up to 9 in one call)
    const float lim = 10.0f;
    Experts E = make_experts(D, F, n_exp);
    std::vector<float> x((size_t) D);
    for (auto& v : x) v = frand();
    float* dx = dev(x);
    // ---- the device's token path (what an expert in VRAM gives a decoded token)
    std::vector<int> pick(8, 0);
    std::vector<float> pw(8, 0.0f);
    std::vector<unsigned long long> pp(8, 0ull);
    pick[0] = 0;
    pw[0] = 1.0f;
    pp[0] = (unsigned long long) (E.dev);
    float* dpw = dev(pw);
    unsigned long long* dpp = dev(pp);
    float* dh = dev(std::vector<float>((size_t) 8 * F));
    float* dout = dev(std::vector<float>(D));
    x3::MoeArgs ma;
    ma.plan_ptr = dpp;
    ma.plan_w = dpw;
    ma.lay = E.lay;
    ma.k = 1;
    ma.n_embd = D;
    ma.n_ff = F;
    ma.limit = lim;
    gg::moe_gate_up(ma, dx, dh, s);
    gg::moe_down(ma, dh, nullptr, dout, s);
    CU(DPCT_CHECK_ERROR(s->wait()));
    const std::vector<float> h_tok = host(dh, (size_t) F), y_tok = host(dout, (size_t) D);
    // ---- the prompt path's set with 1 row (the light kernels) and with 32 rows (the tiles; the light ones take <= 16)
    auto set_path = [&](int rows) {
        std::vector<int> bounds = {0, rows};
        std::vector<int> idx((size_t) rows, 0);   // every row the same token's input
        std::vector<float> xs((size_t) rows * D, 0.0f);
#pragma unroll
        for (int r = 0; r < rows; ++r)
            std::memcpy(xs.data() + (size_t)r * D, x.data(), (size_t)D * 4);
        int* dbd = dev(bounds);
        int* didx = dev(idx);
        float* dxs = dev(xs);
        uint16_t* dh16 = dev(std::vector<uint16_t>((size_t) rows * F));
        float* dy = dev(std::vector<float>((size_t) rows * D));
        x3::SetArgs sa;
        sa.wbase = E.dev;
        sa.stride = E.blob;
        sa.lay = E.lay;
        sa.n_exp = 1;
        sa.bounds = dbd;
        sa.row0 = 0;
        sa.max_rows = rows;
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = lim;
        gg::set_gate_up(sa, dxs, D, didx, dh16, F, s);
        gg::set_down(sa, dh16, F, dy, D, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        const std::vector<uint16_t> h16 = host(dh16, (size_t) rows * F);
        const std::vector<float> y = host(dy, (size_t) rows * D);
        std::vector<float> hf((size_t) F);
#pragma unroll
        for (int f = 0; f < F; ++f) hf[(size_t)f] =
            sycl::vec<sycl::half, 1>(*(const sycl::half *)&h16[(size_t)f])
                .convert<float, sycl::rounding_mode::automatic>()[0];
        DPCT_CHECK_ERROR(sycl::free(dbd, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(didx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dxs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh16, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
        return std::make_pair(hf, std::vector<float>(y.begin(), y.begin() + D));
    };
    const auto light = set_path(1);
    const auto tile = set_path(32);
    // ---- the CPU lane's rows (gg::mx_rows, as cpu_experts_mx calls them): int8 x per 32, F32 h, std::exp
    const size_t gr = gg::mx_row_bytes(D), dr = gg::mx_row_bytes(F);
    std::vector<uint8_t> qx(gg::mx_act_bytes(D));
    gg::mx_quant(x.data(), D, qx.data());
    std::vector<float> hg((size_t) F), hu((size_t) F), yc((size_t) D);
    const void* ap[1] = {qx.data()};
    float* gp[1] = {hg.data()};
    float* up[1] = {hu.data()};
    gg::mx_rows(emat(E, 0, 0), gr, D, 0, F, ap, 1, gp);
    gg::mx_rows(emat(E, 0, 1), gr, D, 0, F, ap, 1, up);
    std::vector<float> h_cpu((size_t) F);
    for (int f = 0; f < F; ++f) {
        float gv = hg[(size_t) f], uv = hu[(size_t) f];
        if (lim > 0.0f) {
            gv = std::min(gv, lim);
            uv = std::min(std::max(uv, -lim), lim);
        }
        h_cpu[(size_t) f] = gv / (1.0f + std::exp(-gv)) * uv;
    }
    std::vector<uint8_t> qh(gg::mx_act_bytes(F));
    gg::mx_quant(h_cpu.data(), F, qh.data());
    const void* hp[1] = {qh.data()};
    float* yp[1] = {yc.data()};
    gg::mx_rows(emat(E, 0, 2), dr, F, 0, D, hp, 1, yp);
    // ---- DS4_LANE_PARITY's MXFP4 rows (par::): the same arithmetic as the device's token kernels, in their order
    auto par_rows = [&](int type, const uint8_t* gate, const uint8_t* up, int k, const float* xv, int rows,
                        std::vector<float>& out) {
        std::vector<uint8_t> a(par::act_bytes(k));
        par::quant(type, xv, k, a.data());
        const void* ap[1] = {a.data()};
        out.assign((size_t) rows, 0.0f);
        float* op[1] = {out.data()};
        if (up != nullptr) par::gate_up(type, gate, up, k, ap, 1, op, 0, rows, lim);
        else par::down(type, gate, k, ap, 1, op, 0, rows);
        return a;
    };
    std::vector<float> h_par((size_t) F), y_par((size_t) D);
    const std::vector<uint8_t> ax = par_rows(gg::kTypeMXFP4, emat(E, 0, 0), emat(E, 0, 1), D, x.data(), F, h_par);
    par_rows(gg::kTypeMXFP4, emat(E, 0, 2), nullptr, F, h_par.data(), D, y_par);
    // the two quantizations (par::'s Q8-like, gg::mx_quant's) against each other
    {
        long qs = 0, qn = 0;
        double dm = 0.0;
        for (int b = 0; b < D / 32; ++b) {
            for (int j = 0; j < 32; ++j) {
                qs += ((const int8_t*) ax.data())[b * 32 + j] == gg::mx_act_value(qx.data(), b, j);
                ++qn;
            }
            dm = std::max(dm, (double) std::fabs(((const float*) (ax.data() + D))[b] - gg::mx_act_scale(qx.data(), D, b)));
        }
        std::printf("  activation: %ld / %ld int8 gleich wie gg::mx_quant, max |dscale| %.3g\n", qs, qn, dm);
    }
    // ---- the table
    std::printf("MXFP4 expert 0, one token (D %d, F %d), limit %.0f; CPU rows %s\n", D, F, lim,
                gg::mx_tier_name(gg::mx_tier()));
    std::printf("  h (%d values):\n", F);
    mx_lane_cmp("par:: (PARITY) vs token path", h_par, h_tok);
    mx_lane_cmp("par:: vs gg::mx_rows rows", h_par, h_cpu);
    mx_lane_cmp("CPU lane (mx_rows) vs token path", h_cpu, h_tok);
    mx_lane_cmp("light (<=16 rows) vs token path", light.first, h_tok);
    mx_lane_cmp("tiles (32 rows) vs token path", tile.first, h_tok);
    mx_lane_cmp("light vs tiles", light.first, tile.first);
    mx_lane_cmp("CPU lane vs light", h_cpu, light.first);
    std::printf("  y (%d values, the token path's F32 h vs the set's F16 h):\n", D);
    mx_lane_cmp("par:: (PARITY) vs token path", y_par, y_tok);
    mx_lane_cmp("CPU lane (mx_rows) vs token path", yc, y_tok);
    mx_lane_cmp("light (<=16 rows) vs token path", light.second, y_tok);
    mx_lane_cmp("tiles (32 rows) vs token path", tile.second, y_tok);
    mx_lane_cmp("light vs tiles", light.second, tile.second);
    mx_lane_cmp("CPU lane vs light", yc, light.second);
    // ---- ein Tensor-Parallel-Paar (--tp 2): die beiden FF-Baender eines Experten, wie die Gruppe ihn teilt - Gate / Up
    // die Zeilen [ff0, ff0 + ffn), die Down in jeder Zeile nur die Bloecke des Bandes.  Das Geraet summiert je Mitglied
    // ueber sein Band und addiert dann die zwei Teil-Summen; die Lane muss je Mitglied dieselben Bits liefern, sonst
    // kippt die Platzierung das Ergebnis um 1 ulp (und spaeter das Routing).
    for (const auto& band_of : {std::make_pair(0, 1152), std::make_pair(1216, 1088)}) {   // (1152/1152 und 1216/1088:
        const int ff0 = band_of.first, fn = band_of.second;                              //  36 und 38/34 Bloecke)
        const size_t gr = gg::mx_row_bytes(D), dr = gg::mx_row_bytes(F);
        const size_t d0 = gg::type_row_bytes(gg::kTypeMXFP4, ff0), dh = gg::type_row_bytes(gg::kTypeMXFP4, fn);
        x3::ExpertLayout ml = E.lay;
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            ml.trellis[r] = off;
            off += (((r < 2 ? (size_t) fn * gr : (size_t) D * dh) + 255) >> 8) << 8;
        }
        std::vector<uint8_t> mblob(off, 0);
        for (int r = 0; r < 2; ++r)
            std::memcpy(mblob.data() + ml.trellis[r], emat(E, 0, r) + (size_t) ff0 * gr, (size_t) fn * gr);
        for (int r = 0; r < D; ++r)
            std::memcpy(mblob.data() + ml.trellis[2] + (size_t) r * dh, emat(E, 0, 2) + (size_t) r * dr + d0, dh);
        // das Gerat: der Token-Pfad mit dem Band des Mitglieds (n_ff = ffn, sein Layout, sein Blob)
        uint8_t* dmb = dev(mblob);
        float* dh_m = dev(std::vector<float>((size_t) 8 * (size_t) fn));
        float* dout_m = dev(std::vector<float>((size_t) D));
        std::vector<unsigned long long> p1(8, 0ull);
        p1[0] = (unsigned long long) dmb;
        unsigned long long* dp1 = dev(p1);
        x3::MoeArgs mb = ma;
        mb.plan_ptr = dp1;
        mb.lay = ml;
        mb.n_ff = fn;
        gg::moe_gate_up(mb, dx, dh_m, s);
        gg::moe_down(mb, dh_m, nullptr, dout_m, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        const std::vector<float> h_m = host(dh_m, (size_t) fn), y_m = host(dout_m, (size_t) D);
        // die Lane: dasselbe Band, dasselbe h (des ganzen Experten), ab dem ersten Block des Bandes
        std::vector<uint8_t> band(par::act_bytes(fn));
        par::quant(gg::kTypeMXFP4, h_par.data() + ff0, fn, band.data());
        std::vector<float> y_lane((size_t) D), y_ref((size_t) D);
        const void* bp[1] = {band.data()};
        float* yl[1] = {y_lane.data()};
        float* yr[1] = {y_ref.data()};
        par::down_band(gg::kTypeMXFP4, emat(E, 0, 2) + d0, dr, fn, bp, 1, yl, 0, D);
        par::down_band_ref(gg::kTypeMXFP4, emat(E, 0, 2) + d0, dr, fn, bp, 1, yr, 0, D);
        std::printf("  TP-Band [%4d, %4d) (%2d Bloecke):\n", ff0, ff0 + fn, fn / 32);
        mx_lane_cmp("h des Bandes: Lane vs Gerat", std::vector<float>(h_par.begin() + ff0, h_par.begin() + ff0 + fn), h_m);
        mx_lane_cmp("down des Bandes: Lane vs Gerat", y_lane, y_m);
        mx_lane_cmp("down des Bandes: AVX2 vs skalar", y_lane, y_ref);
        DPCT_CHECK_ERROR(sycl::free(dmb, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh_m, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dout_m, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dp1, dpct::get_in_order_queue()));
    }
    // ---- Stabilitaet: derselbe Experte mit denselben 8 Zeilen, aber in Aufrufen unterschiedlicher Zusammensetzung.
    // Genau das ist die Platzierungsabhaengigkeit im Prefill: welche Experten in einem Aufruf landen, entscheidet der
    // Ring, und dessen Groesse kommt aus dem freien VRAM.
    auto run_set = [&](const std::vector<int>& er) {   // er[i]: Zeilen des Experten i (alle Zeilen = derselbe Token)
        int R = 0;
        for (int r : er) R += r;
        std::vector<int> bounds(1, 0);
        for (int r : er) bounds.push_back(bounds.back() + r);
        std::vector<int> idx((size_t) R, 0);
        std::vector<float> xs((size_t) R * D, 0.0f);
#pragma unroll
        for (int r = 0; r < R; ++r)
            std::memcpy(xs.data() + (size_t)r * D, x.data(), (size_t)D * 4);
        int* dbd = dev(bounds);
        int* didx = dev(idx);
        float* dxs = dev(xs);
        uint16_t* dh16 = dev(std::vector<uint16_t>((size_t) R * F));
        float* dy = dev(std::vector<float>((size_t) R * D));
        x3::SetArgs sa;
        sa.wbase = E.dev;
        sa.stride = E.blob;
        sa.lay = E.lay;
        sa.n_exp = (int) er.size();
        sa.bounds = dbd;
        sa.row0 = 0;
        sa.max_rows = *std::max_element(er.begin(), er.end());
        sa.n_embd = D;
        sa.n_ff = F;
        sa.limit = lim;
        gg::set_gate_up(sa, dxs, D, didx, dh16, F, s);
        gg::set_down(sa, dh16, F, dy, D, s);
        CU(DPCT_CHECK_ERROR(s->wait()));
        std::vector<float> y = host(dy, (size_t) R * D);
        DPCT_CHECK_ERROR(sycl::free(dbd, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(didx, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dxs, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dh16, dpct::get_in_order_queue())),
            DPCT_CHECK_ERROR(sycl::free(dy, dpct::get_in_order_queue()));
        return y;   // rows 0..7 = expert 0
    };
    const std::vector<float> s1 = run_set({8});
    const std::vector<float> s2 = run_set({8, 2});
    const std::vector<float> s3 = run_set({8, 20});
    const std::vector<float> s4 = run_set({8, 2, 2, 2, 2, 2, 2, 2, 2});
    const size_t n8 = (size_t) 8 * D;
    std::printf("  derselbe Experte (8 Zeilen), anderer Aufruf drumherum: y der 8 Zeilen\n");
    mx_lane_cmp("[8] vs [8,2]      (light)", std::vector<float>(s1.begin(), s1.begin() + n8),
                std::vector<float>(s2.begin(), s2.begin() + n8));
    mx_lane_cmp("[8] vs [8,2]x8    (light)", std::vector<float>(s1.begin(), s1.begin() + n8),
                std::vector<float>(s4.begin(), s4.begin() + n8));
    mx_lane_cmp("[8] vs [8,20]     (light -> tiles)", std::vector<float>(s1.begin(), s1.begin() + n8),
                std::vector<float>(s3.begin(), s3.begin() + n8));
    DPCT_CHECK_ERROR(sycl::free(dx, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpw, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dpp, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dh, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(dout, dpct::get_in_order_queue())),
        DPCT_CHECK_ERROR(sycl::free(E.dev, dpct::get_in_order_queue()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int main(int argc, char **argv) try {
    dpct::queue_ptr s;
    CU(DPCT_CHECK_ERROR(s = dpct::get_current_device().create_queue(true)));
    if (!gg::prepare(s)) return 1;
    if (argc >= 2 && std::strcmp(argv[1], "--real") == 0) {   // --real <ggml type> <k> <file> <offset> <rows> [label]
        if (argc < 7) return 2;
        const int t = std::atoi(argv[2]), k = std::atoi(argv[3]), n = std::atoi(argv[6]);
        const size_t rb = t == GGML_TYPE_IQ4_NL ? (size_t) k / 32 * 18 : gg::type_row_bytes(t, k);   // (IQ4_NL: Engram only)
        std::vector<uint8_t> w(rb * (size_t) n);
        std::FILE* f = std::fopen(argv[4], "rb");
#ifdef _WIN32
        const bool seek_ok = f != nullptr && _fseeki64(f, std::atoll(argv[5]), SEEK_SET) == 0;
#else
        const bool seek_ok = f != nullptr && fseeko(f, (off_t) std::atoll(argv[5]), SEEK_SET) == 0;
#endif
        if (!seek_ok || std::fread(w.data(), 1, w.size(), f) != w.size())
            return 3;
        std::fclose(f);
        if (t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q5_K && argc >= 8 && std::strstr(argv[7], "embd")) {   // (host / Engram decoders)
            std::vector<float> want((size_t) n * k), got((size_t) n * k);
            ggml_get_type_traits((ggml_type) t)->to_float(w.data(), want.data(), (int64_t) n * k);
            if (t == GGML_TYPE_Q5_K) {
                for (size_t b = 0; b < (size_t) n * k / 256; ++b) maya::ds4::q5k_values(w.data() + b * 176, got.data() + b * 256);
            } else {
                std::vector<uint8_t> rows((size_t) n * k, 0);   // (each row k bytes apart, as the engine keeps them)
                for (int r = 0; r < n; ++r) std::memcpy(&rows[(size_t) r * k], &w[(size_t) r * k / 32 * 18], (size_t) k / 32 * 18);
                uint8_t* d_rows = dev(rows);
                float* d_out = dev(std::vector<float>((size_t) n * k));
                {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->parallel_for<
                        dpct_kernel_name<class iq4nl_rows_kernel_aa90a1>>(
                        sycl::nd_range<3>(sycl::range(1, 1, n) *
                                              sycl::range(1, 1, 256),
                                          sycl::range(1, 1, 256)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            iq4nl_rows_kernel(d_rows, k, d_out);
                        });
                }
                CU(DPCT_CHECK_ERROR(s->wait()));
                got = host(d_out, (size_t) n * k);
                DPCT_CHECK_ERROR(
                    sycl::free(d_rows, dpct::get_in_order_queue())),
                    DPCT_CHECK_ERROR(
                        sycl::free(d_out, dpct::get_in_order_queue()));
            }
            const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
            std::printf("%-52s %s  %d values\n", argc >= 8 ? argv[7] : "real rows", same ? "ok  " : "FAIL", n * k);
            return same ? 0 : 1;
        }
        return check_rows(t, w, k, n, argc >= 8 ? argv[7] : "real rows", s) ? 0 : 1;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        bench(s);
        bench_q(s);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--bench-q") == 0) {   // [a type name's part: those pairs' token experts]
        bench_q(s, argc >= 3 ? argv[2] : nullptr);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--bench-set") == 0) {   // [rows a set expert, 128]
        bench_set(s, argc >= 3 ? std::atoi(argv[2]) : 128);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--bench-cpu") == 0) {   // [threads]
        bench_cpu(argc >= 3 ? std::atoi(argv[2]) : 1);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--q8k") == 0) {   // the low-bit activations' Q8_K rounding (DS4_IQ_Q8K)
        test_q8k(s);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--mx-lane") == 0) {   // MXFP4: the CPU lane's rows vs the device's
        test_mx_lane(s);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--parity") == 0) {   // DS4_LANE_PARITY's CPU rows against the device's
        test_lane_parity_all(s);
        if (gg::launch_errors() != 0) ++g_fail;
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--lane") == 0) {   // the PCIe lane's streamed experts alone
        test_lanes(s);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 4 && std::strcmp(argv[1], "--ar") == 0) {   // <device> <device> [rows]: a group of two's all-reduce
        test_ar2(std::atoi(argv[2]), std::atoi(argv[3]), argc >= 5 ? std::atoi(argv[4]) : 30720);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--rows") == 0) {   // --parallel's multi step: each row's mv alone
        test_mv_rows(s);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--trims") == 0) {   // the decode trims alone
        test_decode_trims(s);
        if (gg::launch_errors() != 0) ++g_fail;
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--kv") == 0) {   // the caches' packing alone
        test_kv_pack(s);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--persist") == 0) {   // the persistent grids alone (and IQ1_M's decode)
        test_persist(s);
        test_decode_values(s);
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--devices") == 0) {   // every GPU, each one's default stream and its own
        // (plain launches on the legacy default stream, unless DS4_PDL says otherwise)
#ifdef _WIN32
        if (std::getenv("DS4_PDL") == nullptr) _putenv_s("DS4_PDL", "0");
#else
        setenv("DS4_PDL", "0", 0);
#endif
        test_devices();
        if (gg::launch_errors() != 0) {
            std::printf("launch errors: %d\n", gg::launch_errors());
            ++g_fail;
        }
        std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
        return g_fail ? 1 : 0;
    }
    test_kv_pack(s);
    test_router_rows(s);
    test_mv(s);
    test_engram_q6k(s);
    test_engram_iq4nl(s);
    test_engram_q5k(s);
    test_q5k_host();
    test_q6k_host();
    test_experts(512, 256, s);
    test_decode_values(s);
    test_f16_rows(s);
    for (int t : kQTypes) test_mv_q(t, s);
    test_mv_rows(s);
    test_decode_trims(s);
    for (const auto& pr : kQPairs) test_experts_q(512, 256, pr.first, pr.second, s);
    test_persist(s);
    test_lanes(s);
    test_lane_parity_all(s);
    if (argc >= 3) {
        test_experts(std::atoi(argv[1]), std::atoi(argv[2]), s);
        for (int i : {0, 4, kQPairIQ1, kQPairIQ1 + 1})
            test_experts_q(std::atoi(argv[1]), std::atoi(argv[2]), kQPairs[i].first, kQPairs[i].second, s);
    }
    if (gg::launch_errors() != 0) {
        std::printf("launch errors: %d\n", gg::launch_errors());
        ++g_fail;
    }
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
    return g_fail ? 1 : 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
