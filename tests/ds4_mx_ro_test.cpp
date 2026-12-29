// tests/ds4_mx_ro_test.cpp - the AVX1 tier's fma (ds4_fma_ro.hpp: binary64 rounded to odd, then binary32) against
// std::fma(float, float, float), bit for bit: special values, the double-rounding witnesses of #931, sums placed on and
// around binary32 midpoints, and the MXFP4 rows' own operand ranges.  Counts where the twice-rounded form
// (float)((double) a * b + c) differs, so the cases that matter are shown to be in the set.  Needs AVX.
//   ds4_mx_ro_test [random count, default 20000000]
#include "../src/ds4/ds4_fma_ro.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !(defined(__x86_64__) || defined(_M_X64))
int main() {
    std::printf("SKIP: not x86-64\n");
    return 77;
}
#else
#if defined(__GNUC__) || defined(__clang__)
#define RO_TEST_AVX __attribute__((target("avx")))
#else
#define RO_TEST_AVX
#endif
#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace ro = maya::ds4::gguf::fma_ro;

namespace {
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
// eight fma's through ds4_fma_ro.hpp, on arrays (the test's own code is built for the baseline x86-64)
bool g_guarded = false;   // (fma8_guarded instead of fma8)
RO_TEST_AVX void fma8_arrays(const float* a, const float* b, const float* c, float* out) {
    const __m256 x = _mm256_loadu_ps(a), y = _mm256_loadu_ps(b), z = _mm256_loadu_ps(c);
    _mm256_storeu_ps(out, g_guarded ? ro::fma8_guarded(x, y, z) : ro::fma8(x, y, z));
}
float value(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
bool has_avx() {
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 1);
    return ((r[2] >> 27) & 1) && ((r[2] >> 28) & 1) && (_xgetbv(0) & 6) == 6;   // OSXSAVE, AVX, the OS saves YMM
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx");
#else
    return false;
#endif
}

struct Check {
    std::vector<float> a, b, c;
    uint64_t tested = 0, naive_wrong = 0, wrong = 0;
    void add(float x, float y, float z) {
        a.push_back(x); b.push_back(y); c.push_back(z);
        if (a.size() == 8) flush();
    }
    void flush() {
        while (!a.empty() && a.size() < 8) { a.push_back(0.0f); b.push_back(0.0f); c.push_back(0.0f); }
        if (a.empty()) return;
        float got[8];
        fma8_arrays(a.data(), b.data(), c.data(), got);
        for (int i = 0; i < 8; ++i) {
            const float ref = std::fma(a[i], b[i], c[i]);
            const float naive = (float) ((double) a[i] * (double) b[i] + (double) c[i]);
            const bool nan = std::isnan(ref) && std::isnan(got[i]);
            naive_wrong += !(std::isnan(ref) && std::isnan(naive)) && bits(naive) != bits(ref);
            if (!nan && bits(got[i]) != bits(ref)) {
                if (++wrong <= 10)
                    std::fprintf(stderr, "MISMATCH a=%08x b=%08x c=%08x fma=%08x ours=%08x\n", bits(a[i]), bits(b[i]),
                                 bits(c[i]), bits(ref), bits(got[i]));
            }
            ++tested;
        }
        a.clear(); b.clear(); c.clear();
    }
    void report(const char* what) {
        flush();
        std::printf("  %-34s %12llu cases, %8llu twice-rounded wrong, %llu ours wrong\n", what,
                    (unsigned long long) tested, (unsigned long long) naive_wrong, (unsigned long long) wrong);
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (!has_avx()) {
        std::printf("SKIP: no AVX\n");
        return 77;
    }
    const long n_random = argc > 1 ? std::atol(argv[1]) : 20000000L;
    uint64_t all_wrong = 0, all_naive = 0;
    for (int form = 0; form < 2; ++form) {
    g_guarded = form == 1;
    std::printf("%s:\n", g_guarded ? "fma8_guarded (midpoint and range check, else fma8)" : "fma8 (rounding to odd)");
    std::mt19937_64 rng(0x6f646421u);
    uint64_t total_wrong = 0, total_naive = 0, total = 0;
    auto done = [&](Check& k, const char* what) {
        k.report(what);
        total_wrong += k.wrong; total_naive += k.naive_wrong; total += k.tested;
    };
    {   // special values: zeros, subnormals, the normal range's ends, ones, infinities, NaNs
        Check k;
        const uint32_t sp[] = {0u, 0x80000000u, 1u, 0x80000001u, 0x007fffffu, 0x00800000u, 0x80800000u, 0x3f800000u,
                               0xbf800000u, 0x3f800001u, 0x33800000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
                               0x7fc00000u};
        for (uint32_t x : sp) for (uint32_t y : sp) for (uint32_t z : sp) k.add(value(x), value(y), value(z));
        done(k, "special values");
    }
    {   // #931's double-rounding witnesses: 4097 x 4097 2^(e-24) +- 2^(e-53)
        Check k;
        for (int e = -90; e <= 90; ++e)
            for (float s : {-1.0f, 1.0f}) {
                const float x = 4097.0f, y = std::ldexp(4097.0f, e - 24), z = s * std::ldexp(1.0f, e - 53);
                k.add(x, y, z); k.add(-x, y, -z); k.add(x, -y, -z); k.add(-x, -y, z);
            }
        done(k, "#931 witnesses");
    }
    {   // sums placed on and around a binary32 midpoint: c the float nearest (midpoint - a b), and its neighbours
        Check k;
        std::uniform_real_distribution<float> u(1.0f, 2.0f);
        std::uniform_int_distribution<int> ex(-40, 40);
        for (long j = 0; j < n_random / 8; ++j) {
            const float x = std::ldexp(u(rng), ex(rng)) * ((rng() & 1) ? -1.0f : 1.0f);
            const float y = std::ldexp(u(rng), ex(rng));
            const double p = (double) x * y;
            const float f = (float) p;
            const double m = ((double) f + (double) std::nextafter(f, p > f ? INFINITY : -INFINITY)) / 2.0;
            float z = (float) (m - p);
            for (int s = 0; s < 3; ++s) z = std::nextafter(z, -INFINITY);
            for (int s = 0; s < 7; ++s, z = std::nextafter(z, INFINITY)) k.add(x, y, z);
        }
        done(k, "sums at binary32 midpoints");
    }
    {   // the same around FLT_MIN (midpoints of the subnormal grid and the step into the normal one) and near overflow
        Check k;
        std::uniform_real_distribution<float> u(1.0f, 2.0f);
        for (int edge = 0; edge < 2; ++edge) {
            std::uniform_int_distribution<int> ex = edge == 0 ? std::uniform_int_distribution<int>(-72, -56)
                                                              : std::uniform_int_distribution<int>(62, 64);
            for (long j = 0; j < n_random / 16; ++j) {
                const float x = std::ldexp(u(rng), ex(rng)) * ((rng() & 1) ? -1.0f : 1.0f);
                const float y = std::ldexp(u(rng), ex(rng));
                const double p = (double) x * y;
                const float f = (float) p;
                const float nf = std::nextafter(f, p > f ? INFINITY : -INFINITY);
                if (std::isinf(f) || std::isinf(nf)) {   // (past the top: c pulls the sum back below FLT_MAX)
                    k.add(x, y, (float) (-p * 0.5));
                    continue;
                }
                const double m = ((double) f + (double) nf) / 2.0;
                float z = (float) (m - p);
                for (int st = 0; st < 3; ++st) z = std::nextafter(z, -INFINITY);
                for (int st = 0; st < 7; ++st, z = std::nextafter(z, INFINITY)) k.add(x, y, z);
            }
        }
        done(k, "midpoints near FLT_MIN, FLT_MAX");
    }
    {   // the MXFP4 rows' operands: an int32 block dot (as float) x a scale product, onto a running sum
        Check k;
        std::uniform_int_distribution<int> dot(-2000000, 2000000), ex(-30, 10);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        float acc = 0.0f;
        for (long j = 0; j < n_random; ++j) {
            const float x = (float) dot(rng), y = std::ldexp(u(rng), ex(rng));
            if (j % 64 == 0) acc = std::ldexp(u(rng), ex(rng) + 12);
            k.add(x, y, acc);
            acc = std::fma(x, y, acc);
        }
        done(k, "MXFP4 rows' operand ranges");
    }
    {   // any finite bit patterns
        Check k;
        for (long j = 0; j < n_random; ++j) {
            uint32_t x, y, z;
            do { x = (uint32_t) rng(); } while ((x & 0x7f800000u) == 0x7f800000u);
            do { y = (uint32_t) rng(); } while ((y & 0x7f800000u) == 0x7f800000u);
            do { z = (uint32_t) rng(); } while ((z & 0x7f800000u) == 0x7f800000u);
            k.add(value(x), value(y), value(z));
        }
        done(k, "random finite bit patterns");
    }
    std::printf("  %s: %llu cases, %llu where the twice-rounded form is wrong, %llu where ours differs from std::fma\n",
                total_wrong ? "FAIL" : (total_naive ? "PASS" : "FAIL (no double-rounding case in the set)"),
                (unsigned long long) total, (unsigned long long) total_naive, (unsigned long long) total_wrong);
    all_wrong += total_wrong;
    all_naive += total_naive;
    total_wrong = total_naive = total = 0;
    }
    return all_wrong || !all_naive ? 1 : 0;
}
#endif  // x86-64
