// expert_oracle_parts_test: src/kernels/cpu/expert_oracle_parts.hpp
//  1. half conversions: exhaustive round trip, and float -> half against the hardware conversion (F16C) on x86 for random floats
//     including ties, subnormals, overflow
//  2. quantize_oracle_q8_0 against an independent double-precision-assisted reference (codes, stored scale, sums, hx)
//  3. chunk_dot_oracle / row_dot_oracle against a straightforward reference built from the spec formulas
#include "../../src/kernels/cpu/expert_oracle_parts.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__F16C__)
#include <immintrin.h>
#endif

using namespace maya::qwen::kernels::cpu;
using namespace maya::qwen::kernels::cpu::oracle_detail;

static int g_fail = 0;
#define CHECK(cond, ...)                          \
    do {                                          \
        if (!(cond)) {                            \
            ++g_fail;                             \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);             \
            std::printf("\n");                    \
            if (g_fail > 20) return 1;            \
        }                                         \
    } while (0)

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main() {
    std::mt19937_64 rng(5150);
    // 1. halves
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = half_to_float((uint16_t)h);
        const int e = (h >> 10) & 31;
        if (e == 31 && (h & 1023)) { CHECK(f != f, "nan half %04x", h); continue; }
        const uint16_t back = float_to_half(f);
        CHECK(back == h, "round trip %04x -> %08x -> %04x", h, f2u(f), back);
    }
#if defined(__F16C__)
    long n_f16c = 0;
    for (long it = 0; it < 30000000; ++it) {
        uint32_t u = (uint32_t)rng();
        if (it & 1) u = (u & 0x80000000u) | (0x30000000u + (u & 0x0FFFFFFFu));    // near the half range
        if ((it & 7) == 2) u &= ~0x1FFFu;                                           // exact ties after the shift
        if ((it & 7) == 3) u = (u & ~0x1FFFu) | 0x1000u;
        float f;
        std::memcpy(&f, &u, 4);
        if (f != f) continue;
        const uint16_t a = float_to_half(f);
        const uint16_t b = _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        ++n_f16c;
        CHECK(a == b, "float_to_half(%08x) = %04x, hardware %04x", u, a, b);
    }
    std::printf("float_to_half vs F16C: %ld values\n", n_f16c);
#else
    std::printf("(no F16C in this build: hardware comparison skipped)\n");
#endif

    // 2. quantiser
    const int N = 2560;
    std::vector<float> x(N);
    ActQ a;
    long nq = 0;
    for (int it = 0; it < 4000; ++it) {
        std::normal_distribution<float> nd(0.f, (it % 5 == 0) ? 1e-3f : (it % 7 == 0 ? 300.f : 1.f));
        for (int i = 0; i < N; ++i) x[i] = nd(rng);
        if (it % 11 == 0) for (int c = 0; c < 80; ++c) if (c % 3 == 0) for (int i = 0; i < 32; ++i) x[c * 32 + i] = 0.f;     // all-zero chunks
        if (it % 13 == 0) for (int i = 0; i < N; ++i) x[i] = std::ldexp(x[i], -20);                                       // tiny scales
        if (it % 17 == 0) for (int i = 0; i < N; i += 5) x[i] = (float)((int)(rng() % 255) - 127) * 0.5f;                  // many exact products
        quantize_oracle_q8_0(x.data(), N, a);
        CHECK(a.nchunks == 80, "nchunks");
        for (int c = 0; c < 80; ++c) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[c * 32 + i]));
            const float d = amax / 127.0f;
            const float id = amax ? 127.0f / amax : 0.f;
            const float scale = half_to_float(float_to_half(d));
            CHECK(f2u(a.scale[c]) == f2u(scale), "scale c=%d", c);
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                const float p = x[c * 32 + i] * id;
                double dp = (double)p;
                double r = std::floor(dp + 0.5);
                if (dp + 0.5 == r && std::fmod(r, 2.0) != 0.0) r -= 1.0;   // ties to even
                CHECK((int)a.q[c * 32 + i] == (int)r, "code c=%d i=%d p=%.9g got %d want %d", c, i, p, (int)a.q[c * 32 + i], (int)r);
                sum += (int)r;
                ++nq;
            }
            CHECK(a.sum[c] == sum, "sum");
            CHECK(f2u(a.hx[c]) == f2u(a.scale[c] * (float)sum), "hx");
        }
    }
    std::printf("quantize_oracle_q8_0: %ld codes checked\n", nq);

    // 3. dots
    long nd2 = 0;
    for (int it = 0; it < 3000; ++it) {
        const int nblocks = 1 + (int)(rng() % 40);
        std::vector<float> xx(nblocks * 64);
        for (auto& v : xx) v = (float)((int)(rng() % 2001) - 1000) / 311.0f;
        ActQ q;
        quantize_oracle_q8_0(xx.data(), nblocks * 64, q);
        std::vector<uint8_t> codes(nblocks * 16), scales(nblocks * 2);
        for (auto& c : codes) c = (uint8_t)rng();
        for (int b = 0; b < nblocks; ++b) {
            const uint16_t h = float_to_half((float)((int)(rng() % 2001) - 1000) / 20000.0f);
            scales[2 * b] = h & 255;
            scales[2 * b + 1] = h >> 8;
        }
        const float got = row_dot_oracle(codes.data(), scales.data(), q, nblocks);
        // reference: the formula of the spec with explicit float32 temporaries
        float res = 0.f;
        for (int b = 0; b < nblocks; ++b) {
            int dot[2] = {0, 0};
            for (int ch = 0; ch < 2; ++ch) {
                int s = 0;
                for (int j = 0; j < 32; ++j) {
                    const int bit = (b * 64 + ch * 32 + j);
                    const int code = (codes[bit / 4] >> (2 * (bit % 4))) & 3;
                    s += (code - 1) * (int)q.q[bit];
                }
                dot[ch] = s;
                CHECK(chunk_dot_oracle(&codes[b * 16 + ch * 8], &q.q[b * 64 + ch * 32], q.sum[2 * b + ch]) == s, "chunk dot");
            }
            volatile float t0 = q.scale[2 * b] * (float)dot[0];
            volatile float blk = 0.f;
            blk = blk + t0;
            volatile float t1 = q.scale[2 * b + 1] * (float)dot[1];
            blk = blk + t1;
            volatile float t2 = half_to_float((uint16_t)(scales[2 * b] | (scales[2 * b + 1] << 8))) * blk;
            res = res + t2;
        }
        CHECK(f2u(got) == f2u(res), "row dot %.9g vs %.9g", got, res);
        ++nd2;
    }
    std::printf("row_dot_oracle: %ld rows checked\n", nd2);
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
