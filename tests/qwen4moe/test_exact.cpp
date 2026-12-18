// Project Maya - qwen4moe
//
// test_exact.cpp - the exact functions of src/qwen4moe/q4_exact.h (docs/qwen4moe/GPU_DESIGN.md, section 5.4) against
// a double-precision evaluation of the true functions, and the hashes of their bits that every backend reproduces.
//
//   q4_test_exact              the sample (2^22 inputs spread over all bit patterns), dense windows at every edge
//                              (overflow and underflow thresholds, subnormal results, around 0, 1, -1, the reduction
//                              boundaries, the roundf ties, 2^23), and the sample hashes against the golden values
//                              of q4_test_util.h (the emulation, SYCL and the GPUs check the same values)
//   q4_test_exact --full       every one of the 2^32 inputs (a few minutes per thread-core), and the full hashes
//   options: -j N (threads; default 1 for the sample, the hardware threads for --full), -v
//
// Bars: q4x_expf and q4x_log1pf below 1 ulp on every input; q4x_roundf equal to the C library's roundf (bits, every
// NaN equal); q4x_sigmoid, q4x_silu, q4x_softplus (compositions that round two or three times) within 3 ulp of the
// true function, except where exp(-x) overflows (sigmoid and silu below -88.7228317: the formula's 0 and x/inf).
// Errors are in ulps of the exact value (2^-149 below the normal range), 0 when the result is correctly rounded.

#include "q4_exact.h"
#include "gpu/q4_test_util.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int n_fn = q4t::exact_n_fn;

const double g_bar[n_fn] = { 1.0, 1.0, 3.0, 3.0, 3.0, 0.0 };

double reference(int j, float xf) {
    const double x = xf;
    switch (j) {
        case 0: return std::exp(x);
        case 1: return std::log1p(x);
        // where exp(-x) overflows in float (x < -88.7228317), the formula gives 0 (sigmoid) and x/inf (silu): so does
        // the reference (q4_ref.cpp op_sigmoid, op_silu) and llama.cpp; those inputs are compared with that value
        case 2: return xf < -0x1.62e42ep+6f ? 0.0 : 1.0 / (1.0 + std::exp(-x));
        case 3: return xf < -0x1.62e42ep+6f ? (double) (xf / INFINITY) : x / (1.0 + std::exp(-x));
        case 4: return x > 700.0 ? x : std::log1p(std::exp(x));
        default: return (double) std::roundf(xf);
    }
}

struct fstats {
    double   worst = 0.0;
    uint32_t arg   = 0;
    uint64_t n = 0, n_inexact = 0, n_over = 0;

    void add(double e, uint32_t bits, double bar) {
        ++n;
        if (e > 0) {
            ++n_inexact;
        }
        if (!(e <= bar) && !(bar == 0.0 && e == 0.0)) {
            ++n_over;
        }
        if (!(e <= worst)) {
            worst = e;
            arg   = bits;
        }
    }

    void merge(const fstats & o) {
        if (!(o.worst <= worst)) {
            worst = o.worst;
            arg   = o.arg;
        }
        n += o.n;
        n_inexact += o.n_inexact;
        n_over += o.n_over;
    }
};

// checks input x (bits u) on every function
inline void check_one(uint32_t u, fstats * st) {
    const float x = q4x_f32(u);
    for (int j = 0; j < n_fn; ++j) {
        const float y = q4t::exact_eval(j, x);
        double      e;
        if (j == 5) {
            e = q4t::same_bits(y, std::roundf(x)) ? 0.0 : INFINITY;
        } else {
            e = q4t::ulp_err(y, reference(j, x));
        }
        st[j].add(e, u, g_bar[j]);
    }
}

void report(const char * what, const fstats * st, bool * ok) {
    for (int j = 0; j < n_fn; ++j) {
        const fstats & s    = st[j];
        const bool     pass = s.n_over == 0;
        *ok                 = *ok && pass;
        q4t::note("  %-4s %-13s %s: %" PRIu64 " inputs, worst %.4f ulp at %.9g (0x%08x), %" PRIu64
                  " not correctly rounded (%.4f %%), %" PRIu64 " over the bar %g\n",
                  pass ? "ok" : "FAIL", q4t::exact_name(j), what, s.n, s.worst, (double) q4x_f32(s.arg),
                  (unsigned) s.arg, s.n_inexact, s.n ? 100.0 * (double) s.n_inexact / (double) s.n : 0.0, s.n_over,
                  g_bar[j]);
    }
}

// runs f(begin, end, stats) over [0, n) in chunks on `threads` threads, merging the per-chunk stats
template <class F>
void parallel(uint64_t n, uint64_t chunk, int threads, fstats * total, F f) {
    std::atomic<uint64_t> next{ 0 };
    std::mutex            m;
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            fstats local[n_fn];
            for (;;) {
                const uint64_t c = next.fetch_add(1);
                if (c * chunk >= n) {
                    break;
                }
                f(c * chunk, std::min(n, (c + 1) * chunk), local);
            }
            std::lock_guard<std::mutex> lk(m);
            for (int j = 0; j < n_fn; ++j) {
                total[j].merge(local[j]);
            }
        });
    }
    for (auto & th : pool) {
        th.join();
    }
}

// the hashes of every function over exact_input(0 .. n-1) (q4_test_util.h's definition), computed in parallel
void hashes(uint64_t n, int threads, uint64_t * out) {
    std::vector<uint64_t> parts((size_t) n_fn * q4t::exact_parts);
    std::atomic<int>      next{ 0 };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (;;) {
                const int p = next.fetch_add(1);
                if (p >= q4t::exact_parts) {
                    break;
                }
                for (int j = 0; j < n_fn; ++j) {
                    parts[(size_t) j * q4t::exact_parts + p] = q4t::exact_part_hash(j, n, p);
                }
            }
        });
    }
    for (auto & th : pool) {
        th.join();
    }
    for (int j = 0; j < n_fn; ++j) {
        out[j] = q4t::exact_combine(&parts[(size_t) j * q4t::exact_parts]);
    }
}

// the dense windows: 2^w consecutive bit patterns centred on each of these floats (both signs where it matters)
struct window {
    float x;
    int   log2n;
};

const window g_windows[] = {
    { 0.0f, 20 },           { -0.0f, 20 },           { 1.0f, 18 },              { -1.0f, 18 },
    { 0x1.62e42ep+6f, 18 }, { -0x1.9fe368p+6f, 18 }, { -0x1.5d589ep+6f, 18 },   // exp: overflow, zero, 2^-126
    { 0.34657359f, 18 },    { -0.34657359f, 18 },    { 0.69314718f, 16 },       { -0.69314718f, 16 },
    { 0x1.a8279ap-2f, 18 }, { -0x1.2bec32p-2f, 18 }, { -0.5f, 16 },             // log1p: the central range
    { 20.0f, 16 },          { -20.0f, 16 },          { 0.5f, 16 },              { 1.5f, 16 },
    { 2.5f, 16 },           { -2.5f, 16 },           { 0x1p+23f, 16 },          { -0x1p+23f, 16 },
    { 3.4028235e38f, 16 },  { 1e-30f, 16 },          { 0x1p-126f, 16 },         { 88.0f, 16 },
};

}  // namespace

int main(int argc, char ** argv) {
    bool full    = false;
    int  threads = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full") == 0) {
            full = true;
        } else if (std::strcmp(argv[i], "-j") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (std::strncmp(argv[i], "-j", 2) == 0) {
            threads = std::atoi(argv[i] + 2);
        } else if (std::strcmp(argv[i], "-v") == 0) {
            q4t::verbose() = true;
        } else {
            std::fprintf(stderr, "usage: %s [--full] [-j N] [-v]\n", argv[0]);
            return 2;
        }
    }
    if (threads <= 0) {
        threads = full ? (int) std::max(1u, std::thread::hardware_concurrency()) : 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool       ok = true;

    if (full) {
        q4t::note("test_exact: all 2^32 inputs on %d threads\n", threads);
        fstats st[n_fn];
        parallel(1ull << 32, 1ull << 22, threads, st, [](uint64_t b, uint64_t e, fstats * s) {
            for (uint64_t u = b; u < e; ++u) {
                check_one((uint32_t) u, s);
            }
        });
        report("all inputs", st, &ok);
        q4t::note("  errors: %.1f s\n", q4t::seconds_since(t0));
        const auto t1 = std::chrono::steady_clock::now();
        uint64_t   h[n_fn];
        hashes(1ull << 32, threads, h);
        bool have_golden = false;
        for (int j = 0; j < n_fn; ++j) {
            have_golden = have_golden || q4t::exact_golden_full[j] != 0;
        }
        for (int j = 0; j < n_fn; ++j) {
            const bool same = h[j] == q4t::exact_golden_full[j];
            if (have_golden && !same) {
                ok = false;
            }
            q4t::note("  %-4s hash %-13s all 2^32 inputs: 0x%016" PRIx64 " (golden 0x%016" PRIx64 ")\n",
                      !have_golden ? "--" : same ? "ok" : "FAIL", q4t::exact_name(j), h[j], q4t::exact_golden_full[j]);
        }
        q4t::note("  hashes: %.1f s\n", q4t::seconds_since(t1));
    } else {
        q4t::note("test_exact: sample of 2^22 inputs and the edge windows, %d thread(s)\n", threads);
        fstats st[n_fn];
        parallel(q4t::exact_n_small, 1 << 16, threads, st, [](uint64_t b, uint64_t e, fstats * s) {
            for (uint64_t i = b; i < e; ++i) {
                check_one(q4t::exact_input(i), s);
            }
        });
        report("sample", st, &ok);
        fstats sw[n_fn];
        for (const window & w : g_windows) {
            const uint32_t c = q4x_u32(w.x);
            const uint32_t h = 1u << (w.log2n - 1);
            const uint32_t b = c > h ? c - h : 0;
            parallel(2ull * h, 1 << 16, threads, sw, [b](uint64_t lo, uint64_t hi, fstats * s) {
                for (uint64_t i = lo; i < hi; ++i) {
                    check_one(b + (uint32_t) i, s);
                }
            });
        }
        // every float in [-104, -87]: exp results from 2^-126 down to 0, the subnormal range
        parallel(q4x_u32(-104.0f) - q4x_u32(-87.0f) + 1ull, 1 << 16, threads, sw, [](uint64_t lo, uint64_t hi, fstats * s) {
            for (uint64_t i = lo; i < hi; ++i) {
                check_one(q4x_u32(-87.0f) + (uint32_t) i, s);
            }
        });
        report("edges", sw, &ok);
        uint64_t h[n_fn];
        hashes(q4t::exact_n_small, threads, h);
        bool have_golden = false;
        for (int j = 0; j < n_fn; ++j) {
            have_golden = have_golden || q4t::exact_golden_small[j] != 0;
        }
        for (int j = 0; j < n_fn; ++j) {
            const bool same = h[j] == q4t::exact_golden_small[j];
            if (have_golden && !same) {
                ok = false;
            }
            q4t::note("  %-4s hash %-13s sample: 0x%016" PRIx64 " (golden 0x%016" PRIx64 ")\n",
                      !have_golden ? "--" : same ? "ok" : "FAIL", q4t::exact_name(j), h[j],
                      q4t::exact_golden_small[j]);
        }
        if (!have_golden) {
            q4t::note("  (no golden hashes recorded in q4_test_util.h yet)\n");
        }
    }
    q4t::note("test_exact: %s, %.1f s\n", ok ? "pass" : "FAILED", q4t::seconds_since(t0));
    return ok ? 0 : 1;
}
