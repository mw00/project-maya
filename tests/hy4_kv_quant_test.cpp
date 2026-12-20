// CPU-only test for src/hy4/hy4_kv_quant.hpp: the 4-bit latent KV codec.
//
//   g++ -std=c++20 -I src tests/hy4_kv_quant_test.cpp -o /tmp/hy4_quant_test
//   /tmp/hy4_quant_test
//
// Covers: (a) row-width formulas and 16B alignment, (b) E2M1/E4M3/FP16 bit-level
// self-checks plus quant->dequant relative error for nvfp4 and rq4, (c) H256
// rotation self-inverse, (d) the Hy4 r*w prefix step modeled explicitly.
// No CUDA, no model, no SQLite: the codec is a pure host header.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/hy4/hy4_kv_quant.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace hy4::kv_quant;

static void test_row_bytes() {
    // The production geometry: kv_lora=512, rope=64.
    assert(kv_row_bytes(KvFmt::F16)   == 1152);
    assert(kv_row_bytes(KvFmt::Q8)    == 672);
    assert(kv_row_bytes(KvFmt::NVFP4) == 400);
    assert(kv_row_bytes(KvFmt::RQ4)   == 400);
    for (KvFmt f : {KvFmt::F16, KvFmt::Q8, KvFmt::NVFP4, KvFmt::RQ4}) {
        assert(kv_row_bytes(f) % 16 == 0);                  // uint4 gather/pick
        assert(kv_row_bytes(f, 512, 64) == kv_row_bytes(f));
        // A second geometry must still be 16B aligned.
        assert(kv_row_bytes(f, 256, 64) % 16 == 0);
    }
    // nvfp4 = 256 code + 16 scale + 128 k_pe; rq4 = 256 code + 2 scale + 128 k_pe.
    assert(kv_row_bytes(KvFmt::NVFP4, 512, 64) == align16(256 + 16 + 128));
    assert(kv_row_bytes(KvFmt::RQ4, 512, 64)   == align16(256 + 2 + 128));
}

static void test_bit_level() {
    // E2M1: the 8 positive magnitudes, plus sign.
    const float e2[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int k = 0; k < 8; ++k) {
        assert(e2m1_decode(uint8_t(k)) == e2[k]);
        assert(e2m1_decode(uint8_t(k | 8)) == -e2[k]);
        assert(e2m1_encode_one(e2[k] * 1.01f) == uint8_t(k));
    }
    // E4M3FN: known byte patterns (bias 7, max finite 448, NaN 0x7F).
    assert(fp8_e4m3_encode(1.0f)   == 0x38);
    assert(fp8_e4m3_encode(0.5f)   == 0x30);
    assert(fp8_e4m3_encode(2.0f)   == 0x40);
    assert(fp8_e4m3_encode(448.f)  == 0x7e);
    assert(fp8_e4m3_encode(0.0f)   == 0x00);
    assert(fp8_e4m3_encode(7.4f / 512.0f) == 0x07);
    assert(fp8_e4m3_encode(7.6f / 512.0f) == 0x08);   // rounds up into the smallest normal
    assert(fp8_e4m3_encode(-0.002f) == 0x81);
    assert(fp8_e4m3_encode(-448.f) == 0xfe);
    assert(fp8_e4m3_decode(0x38) == 1.0f);
    assert(fp8_e4m3_decode(0x30) == 0.5f);
    assert(fp8_e4m3_decode(0x40) == 2.0f);
    assert(fp8_e4m3_decode(0x7e) == 448.f);
    // Round-trip a spread of scales the quantizer actually emits.
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(0.01f, 400.0f);
    for (int i = 0; i < 2000; ++i) {
        float s = d(rng);
        uint8_t b = fp8_e4m3_encode(s);
        float r = fp8_e4m3_decode(b);
        assert(std::fabs(r - s) <= std::fabs(s) * 0.075f + 1e-6f);  // E4M3 ~2-3% step
    }
    // FP16 scale round-trip.
    assert(float_to_half_rn(1.0f) == 0x3c00u);
    assert(half_to_float(0x3c00u) == 1.0f);
    assert(half_to_float(0x0001u) > 0.0f);
}

static void test_h256_self_inverse() {
    std::mt19937 rng(13);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> x(512), r(512), back(512);
    for (auto& v : x) v = d(rng);
    h256_rotate(x.data(), r.data(), false);
    h256_rotate(r.data(), back.data(), true);
    const QuantStats s = quant_error(x.data(), back.data(), 512);
    assert(s.rel_l2 < 1e-5f);                              // H*H = I (float roundoff only)
    // The transform preserves L2 (orthonormal Hadamard /16).
    double nx = 0.0, nr = 0.0;
    for (int i = 0; i < 512; ++i) { nx += double(x[i]) * x[i]; nr += double(r[i]) * r[i]; }
    assert(std::fabs(nr - nx) / nx < 1e-4);
}

static void test_quant_roundtrip() {
    const int n = 512;
    std::mt19937 rng(31);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n), out(n);
    for (auto& x : v) x = d(rng);

    // nvfp4: 16 scales, one per 32 values.
    std::vector<uint8_t> ncode(n / 2), nscale(n / 32);
    quantize_nvfp4(v.data(), n, ncode.data(), nscale.data());
    dequantize_nvfp4(ncode.data(), nscale.data(), n, out.data());
    const QuantStats ns = quant_error(v.data(), out.data(), n);
    std::printf("nvfp4 rel_l2=%.4f max_abs=%.4f\n", ns.rel_l2, ns.max_abs);
    assert(ns.rel_l2 < 0.5f);                              // generous: feasibility, not a gate

    // rq4: one FP16 scale for the whole row.
    std::vector<uint8_t> qcode(n / 2);
    uint16_t qscale = 0;
    quantize_rq4(v.data(), n, qcode.data(), qscale);
    dequantize_rq4(qcode.data(), qscale, n, out.data());
    const QuantStats qs = quant_error(v.data(), out.data(), n);
    std::printf("rq4   rel_l2=%.4f max_abs=%.4f\n", qs.rel_l2, qs.max_abs);
    assert(qs.rel_l2 < 0.5f);
}

static void test_rw_prefix() {
    // Hy4 stores v[i] = x[i]*r*w[i] (r = 1/sqrt(mean(x^2)+eps)); the codec must
    // act AFTER r*w and the reader must invert in reverse order.
    const int n = 512;
    std::mt19937 rng(97);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> x(n), w(n), v(n), rot(n), back(n), got(n);
    for (auto& a : x) a = d(rng);
    for (auto& a : w) a = 0.5f + 0.5f * std::fabs(d(rng));  // positive per-dim weight
    rmsnorm_weighted(x.data(), w.data(), n, 1e-6f, v.data());

    // Write path: r*w -> H256 rotate -> quantize (nvfp4 here; rq4 is symmetric).
    h256_rotate(v.data(), rot.data(), false);
    std::vector<uint8_t> code(n / 2), scale(n / 32);
    quantize_nvfp4(rot.data(), n, code.data(), scale.data());
    // Read path: dequantize -> inverse rotate; compare to v (the r*w values).
    dequantize_nvfp4(code.data(), scale.data(), n, back.data());
    h256_rotate(back.data(), got.data(), true);
    const QuantStats s = quant_error(v.data(), got.data(), n);
    std::printf("r*w + rot + nvfp4 rel_l2=%.4f max_abs=%.4f\n", s.rel_l2, s.max_abs);
    assert(s.rel_l2 < 0.5f);

    // The r*w helper itself must be an exact per-element formula, not a no-op.
    float ss = 0.0f;
    for (auto a : x) ss += a * a;
    const float r = 1.0f / std::sqrt(ss / n + 1e-6f);
    for (int i = 0; i < n; ++i) assert(std::fabs(v[i] - x[i] * r * w[i]) < 1e-6f);
}

int main() {
    test_row_bytes();
    test_bit_level();
    test_h256_self_inverse();
    test_quant_roundtrip();
    test_rw_prefix();
    std::puts("hy4_kv_quant_test: PASS");
    return 0;
}
