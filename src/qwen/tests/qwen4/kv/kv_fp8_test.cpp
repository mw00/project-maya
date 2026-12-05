// kv_fp8_test.cpp - the E4M3 conversions of kernels/kv_fp8.hpp (CPU).  g++ -std=c++17 -I engine/include kv_fp8_test.cpp && ./a.out
#include "maya/qwen/kernels/kv_fp8.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using maya::qwen::kernels::kv_fp8_from_f32;
using maya::qwen::kernels::kv_fp8_to_f32;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    CHECK(kv_fp8_to_f32(0x00) == 0.0f);
    CHECK(kv_fp8_to_f32(0x38) == 1.0f);
    CHECK(kv_fp8_to_f32(0xB8) == -1.0f);
    CHECK(kv_fp8_to_f32(0x7E) == 448.0f);
    CHECK(kv_fp8_to_f32(0x01) == std::ldexp(1.0f, -9));
    CHECK(kv_fp8_to_f32(0x08) == std::ldexp(1.0f, -6));
    CHECK(kv_fp8_to_f32(0x07) == 7.0f * std::ldexp(1.0f, -9));
    // every finite code round-trips, and decoding is strictly increasing over the positive codes
    float prev = -1.0f;
    for (int c = 0; c <= 0x7E; ++c) {
        const float f = kv_fp8_to_f32((uint8_t) c);
        CHECK(f > prev || c == 0);
        prev = f;
        CHECK(kv_fp8_from_f32(f) == c);
        CHECK(kv_fp8_from_f32(-f) == (c | 0x80) || c == 0);
    }
    // rounding: the midpoint of two codes goes to the even mantissa, saturation at 448, zero stays zero
    for (int c = 0; c < 0x7E; ++c) {
        const float a = kv_fp8_to_f32((uint8_t) c), b = kv_fp8_to_f32((uint8_t) (c + 1));
        const float mid = 0.5f * (a + b);
        const int want = (c % 2 == 0) ? c : c + 1;
        CHECK(kv_fp8_from_f32(mid) == want);
        CHECK(kv_fp8_from_f32(std::nextafter(mid, 1e9f)) == c + 1);
        CHECK(kv_fp8_from_f32(std::nextafter(mid, -1e9f)) == c);
    }
    CHECK(kv_fp8_from_f32(1000.0f) == 0x7E);
    CHECK(kv_fp8_from_f32(-1000.0f) == 0xFE);
    CHECK(kv_fp8_from_f32(0.0f) == 0);
    CHECK(kv_fp8_from_f32(1e-9f) == 0);
    // worst relative error of the normal range is 2^-4 (half a step of 3 mantissa bits)
    double worst = 0;
    for (int i = 0; i < 200000; ++i) {
        const float x = 0.02f + 447.0f * (float) i / 200000.0f;
        const float y = kv_fp8_to_f32(kv_fp8_from_f32(x));
        worst = std::fmax(worst, std::fabs((double) y - x) / x);
    }
    CHECK(worst <= 0.0625 + 1e-9);
    std::printf("kv_fp8_test: %s (worst relative error %.5f)\n", fails ? "FAIL" : "PASS", worst);
    return fails ? 1 : 0;
}
