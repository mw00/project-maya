// CPU-only unit test for maya::ds4 BF16 all-reduce conversion and phase-gate threshold.
#include "../src/ds4/ds4_bf16_ar.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

static int g_checks = 0;
static int g_fails = 0;

static void check(bool cond, const char* name) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL: " << name << "\n";
        ++g_fails;
    }
}

static float u32_to_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

int main() {
    using maya::ds4::ArWire;
    using maya::ds4::bf16_to_f32;
    using maya::ds4::f32_to_bf16_rn;
    using maya::ds4::kArPrefillMinElems;
    using maya::ds4::select_ar_wire;

    // Exact values and signed zero.
    check(f32_to_bf16_rn(0.0f) == 0x0000u, "+0.0f encoding");
    check(f32_to_bf16_rn(-0.0f) == 0x8000u, "-0.0f sign preservation");
    check(bf16_to_f32(f32_to_bf16_rn(0.0f)) == 0.0f, "zero roundtrip");
    check(bf16_to_f32(f32_to_bf16_rn(1.0f)) == 1.0f, "one roundtrip");
    check(bf16_to_f32(f32_to_bf16_rn(-1.5f)) == -1.5f, "neg 1.5 roundtrip");

    // Round-to-nearest-even (ties-to-even) at bit 15.
    check(f32_to_bf16_rn(u32_to_f32(0x3f808000u)) == 0x3f80u, "tie-to-even down");
    check(f32_to_bf16_rn(u32_to_f32(0x3f818000u)) == 0x3f82u, "tie-to-even up");
    check(f32_to_bf16_rn(u32_to_f32(0x3f808001u)) == 0x3f81u, "above tie rounds up");

    // NaN preservation (quiet bit set).
    const uint16_t nan_b = f32_to_bf16_rn(std::numeric_limits<float>::quiet_NaN());
    check(std::isnan(bf16_to_f32(nan_b)), "quiet NaN preserved");
    const uint16_t snan_b = f32_to_bf16_rn(std::numeric_limits<float>::signaling_NaN());
    check(std::isnan(bf16_to_f32(snan_b)) && (snan_b & 0x0040u) != 0, "signaling NaN quieted");

    // Range beyond FP16 (+/-65504): zero saturation at +/-1e10 and +/-1e20.
    for (float big : {65504.0f, -65504.0f, 1.0e10f, -1.0e10f, 1.0e20f, -1.0e20f}) {
        const float rt = bf16_to_f32(f32_to_bf16_rn(big));
        const float rel = std::fabs(rt - big) / std::fabs(big);
        check(std::isfinite(rt) && rel < 0.01f, "large magnitude finite and within BF16 precision");
    }

    // FLT_MAX overflows RNE to +inf; -FLT_MAX overflows RNE to -inf.
    check(f32_to_bf16_rn(FLT_MAX) == 0x7f80u && std::isinf(bf16_to_f32(0x7f80u)), "FLT_MAX overflows to +inf");
    check(f32_to_bf16_rn(-FLT_MAX) == 0xff80u && std::isinf(bf16_to_f32(0xff80u)), "-FLT_MAX overflows to -inf");

    // Infinities preserved.
    check(std::isinf(bf16_to_f32(f32_to_bf16_rn(std::numeric_limits<float>::infinity()))), "+inf preserved");
    check(std::isinf(bf16_to_f32(f32_to_bf16_rn(-std::numeric_limits<float>::infinity()))), "-inf preserved");

    // Phase-gate threshold (kArPrefillMinElems == 163840).
    check(kArPrefillMinElems == 163840, "prefill threshold constant");
    check(select_ar_wire(163839, true, false, false, false) == ArWire::kF32, "below threshold stays f32");
    check(select_ar_wire(163840, true, false, false, false) == ArWire::kBf16, "at threshold uses bf16");
    check(select_ar_wire(5120, false, true, false, false) == ArWire::kBf16, "bf16_decode below threshold");
    check(select_ar_wire(163840, false, true, false, false) == ArWire::kF32, "bf16_decode alone leaves prefill f32");
    check(select_ar_wire(163839, false, false, false, true) == ArWire::kF32, "f16_prefill below threshold stays f32");
    check(select_ar_wire(163840, false, false, false, true) == ArWire::kF16, "f16_prefill at threshold uses f16");
    check(select_ar_wire(5120, false, false, false, false) == ArWire::kF32, "all off stays f32");

    std::cout << "ds4_bf16_ar_test: " << (g_checks - g_fails) << "/" << g_checks << " passed\n";
    return g_fails == 0 ? 0 : 1;
}
