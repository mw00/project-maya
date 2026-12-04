// q8_0_ref.hpp: half_bits against fp16.hpp's exact fp32_to_fp16 over every finite fp16 value and a sweep of floats
// between them, plus fixed Q8_0 blocks: scale amax / 127 as a half, codes rounded to nearest. No model, no GPU.
#include "maya/qwen/quant/fp16.hpp"
#include "maya/qwen/quant/q8_0_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using maya::qwen::quant::fp16_to_fp32;
    using maya::qwen::quant::fp32_to_fp16;
    using maya::qwen::quant::half_bits;
    using maya::qwen::quant::q8_0_of;

    check(half_bits(1.0f) == 0x3c00, "1.0");
    check(half_bits(-2.0f) == 0xc000, "-2.0");
    check(half_bits(65504.0f) == 0x7bff, "the largest half");
    check(half_bits(1e6f) == 0x7c00, "overflow is infinity");
    check(half_bits(std::ldexp(1.0f, -24)) == 0x0001, "the smallest subnormal");
    check(half_bits(0.0f) == 0x0000 && half_bits(-0.0f) == 0x8000, "signed zeros");
    check(half_bits(1.0f + std::ldexp(1.0f, -11)) == 0x3c00, "a tie rounds to even (down)");
    check(half_bits(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3c02, "a tie rounds to even (up)");

    // every finite half, and the midpoints and quarter points between neighbours
    int mismatches = 0;
    for (uint32_t h = 0; h < 0x10000; ++h) {
        if ((h & 0x7c00) == 0x7c00) continue;
        const float v = fp16_to_fp32((uint16_t) h);
        const float next = fp16_to_fp32((uint16_t) (h + 1));
        for (float t : {0.0f, 0.25f, 0.5f, 0.75f}) {
            if ((h & 0x7fff) == 0x7bff && t > 0.0f) continue;
            const float x = t == 0.0f ? v : v + (next - v) * t;
            if (half_bits(x) != fp32_to_fp16(x)) ++mismatches;
        }
    }
    std::mt19937 rng(20261128);
    std::uniform_real_distribution<float> wide(-65000.0f, 65000.0f), narrow(-1e-3f, 1e-3f);
    for (int i = 0; i < 1 << 20; ++i) {
        const float x = (i & 1) ? wide(rng) : narrow(rng);
        if (half_bits(x) != fp32_to_fp16(x)) ++mismatches;
    }
    check(mismatches == 0, "half_bits equals fp32_to_fp16 on every finite input tried");

    // one block: x_j = (j - 16) / 4, amax 4, scale 4 / 127, codes round(x_j * 127 / 4)
    std::vector<float> x(64, 0.0f);
    for (int j = 0; j < 32; ++j) x[j] = (float) (j - 16) / 4.0f;
    const std::vector<uint8_t> q = q8_0_of(x.data(), x.size());
    check(q.size() == 68, "two blocks of 34 bytes");
    uint16_t d = 0;
    std::memcpy(&d, q.data(), 2);
    check(d == fp32_to_fp16(4.0f / 127.0f), "the first block's scale");
    const float inverse = 1.0f / (4.0f / 127.0f);
    bool codes = true;
    for (int j = 0; j < 32; ++j) codes = codes && (int8_t) q[2 + j] == (int8_t) std::lround(x[j] * inverse);
    check(codes, "the first block's codes");
    check((int8_t) q[2] == -127, "the largest magnitude is -127");
    bool zero = true;
    for (int j = 34; j < 68; ++j) zero = zero && q[j] == 0;
    check(zero, "an all-zero block is 34 zero bytes");

    std::printf("q8_0_ref: %d mismatches against fp32_to_fp16, %s\n", mismatches, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
