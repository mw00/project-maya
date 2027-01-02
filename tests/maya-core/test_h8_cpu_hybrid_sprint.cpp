// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H8: CPU AVX2 / AVX-512 Hybrid-Lane Speed Sprint test suite:
//   1. iq2v / iq1v sign-bit packing & unpacking (Scalar == AVX2 == AVX-512 bit-for-bit,
//      subnormals 1e-40f / -0.0f, unaligned pointers, arbitrary odd tails).
//   2. Prefetched multi-row (T = 1, 3, 8, 11) batched CPU expert GEMV/GEMM across
//      FITQ, Q4_K, Q6_K, MXFP4, and Q8_0 (Scalar == AVX2 == AVX-512 bit-for-bit,
//      1-thread == 4-thread, subnormals, unaligned pointers, odd dimensions & strides,
//      FP32 reference cosine parity).
//   3. CpuRamExpertLane GB/s ceiling JSON microbenchmark runner validation.

#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {

namespace cpu = q4::cpu;

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("q4_h8_cpu_hybrid_sprint FAIL: " + msg);
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

void put_le16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

std::vector<uint8_t> make_quant_matrix(uint32_t type, int64_t n_in, int64_t n_out, Rng & rng, size_t misalign_bytes) {
    const size_t         rb = static_cast<size_t>(q4::row_bytes(type, n_in));
    std::vector<uint8_t> raw(misalign_bytes + rb * static_cast<size_t>(n_out) + 16u, 0xCCu);
    uint8_t *            base  = raw.data() + misalign_bytes;
    const size_t         total = rb * static_cast<size_t>(n_out);
    for (size_t i = 0; i < total; i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(base + i, &v, std::min<size_t>(8, total - i));
    }
    const q4::type_info * ti = q4::get_type_info(type);
    const uint16_t        d  = q4::fp32_to_fp16(0.005f);
    const size_t          nb = total / static_cast<size_t>(ti->bytes);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t * p = base + b * static_cast<size_t>(ti->bytes);
        if (type == q4::T_Q6_K) {
            put_le16(p + 208, d);
        } else if (type == q4::T_Q4_K) {
            put_le16(p, d);
            put_le16(p + 2, d);
        } else if (type == q4::T_Q4_0 || type == q4::T_Q8_0 || type == q4::T_IQ4_XS || type == q4::T_IQ2_XXS ||
                   type == q4::T_IQ2_XS || type == q4::T_IQ2_S || type == q4::T_IQ3_XXS || type == q4::T_IQ3_S ||
                   type == q4::T_IQ1_S) {
            put_le16(p, d);
        } else if (type == q4::T_IQ1_M) {
            // IQ1_M encodes fp16 scale d across the top 4 bits of the 4 uint16 scales at bytes [48..55].
            const uint16_t s0 = static_cast<uint16_t>((p[48] | (p[49] << 8)) & 0x0FFFu) | static_cast<uint16_t>((d & 0x000Fu) << 12);
            const uint16_t s1 = static_cast<uint16_t>((p[50] | (p[51] << 8)) & 0x0FFFu) | static_cast<uint16_t>((d & 0x00F0u) << 8);
            const uint16_t s2 = static_cast<uint16_t>((p[52] | (p[53] << 8)) & 0x0FFFu) | static_cast<uint16_t>((d & 0x0F00u) << 4);
            const uint16_t s3 = static_cast<uint16_t>((p[54] | (p[55] << 8)) & 0x0FFFu) | static_cast<uint16_t>(d & 0xF000u);
            put_le16(p + 48, s0);
            put_le16(p + 50, s1);
            put_le16(p + 52, s2);
            put_le16(p + 54, s3);
        } else if (type == q4::T_MXFP4) {
            // Mix normal E8M0 scales and subnormal E8M0 scale codes (0, 1) to test subnormal safety.
            p[0] = static_cast<uint8_t>((b % 17 == 0) ? (b % 2) : (120 + (b % 11)));
        }
    }
    return raw;
}

float ref_dot_fp32(const float * a, const float * b, int64_t n) {
    float   acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) {
        return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_iq2v_iq1v_sign_packing(Rng & rng) {
    const std::vector<cpu::SprintIsa> isas = {
        cpu::SprintIsa::Scalar,
        cpu::SprintIsa::Avx2,
        cpu::SprintIsa::Avx512,
        cpu::SprintIsa::Auto,
    };
    const size_t sizes[] = {0, 1, 2, 3, 7, 8, 9, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 257};

    // Subnormal & signed-zero stress palette.
    const float special_vals[] = {
        0.0f, -0.0f, 1e-40f, -1e-40f, 1e-42f, -1e-42f, FLT_MIN * 0.25f, -FLT_MIN * 0.125f, 1.0f, -1.0f, 3.1415926f,
        -0.000123f,
    };
    const size_t n_special = sizeof(special_vals) / sizeof(special_vals[0]);

    for (size_t n : sizes) {
        const size_t n_sign_bytes  = (n + 7u) >> 3;
        const size_t n_octet_bytes = (((n + 7u) >> 3) + 7u) >> 3;

        // Deliberately unaligned buffers (non-32/64B aligned offsets).
        const size_t off_b = 3u;
        const size_t off_f = 3u;

        std::vector<uint8_t> sign_buf(off_b + n_sign_bytes + 16u, 0xA5u);
        std::vector<uint8_t> octet_buf(off_b + n_octet_bytes + 16u, 0x5Au);
        for (size_t i = 0; i < n_sign_bytes; ++i) {
            sign_buf[off_b + i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }
        for (size_t i = 0; i < n_octet_bytes; ++i) {
            octet_buf[off_b + i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }

        std::vector<float> mag_buf(off_f + n + 16u, 0.0f);
        if (mag_buf.size() >= off_f + n) {
            const size_t n_sp = std::min(n, n_special);
            for (size_t i = 0; i < n_sp; ++i) {
                mag_buf[off_f + i] = special_vals[i];
            }
            for (size_t i = n_sp; i < n; ++i) {
                mag_buf[off_f + i] = rng.normal() * ((i & 3) == 0 ? 1e-38f : 2.0f);
            }
        }

        std::vector<uint8_t> mag_u8_buf(off_b + n + 16u, 0);
        std::vector<int8_t>  tg_buf(off_b + n + 16u, 0);
        for (size_t i = 0; i < n; ++i) {
            mag_u8_buf[off_b + i] = static_cast<uint8_t>(rng.next() % 128u);
            tg_buf[off_b + i]     = static_cast<int8_t>(static_cast<int>(rng.next() % 3u) - 1);
        }

        // Scalar references.
        std::vector<float>   ref_iq2_f(n + 8u, 77.0f), ref_iq2_unit(n + 8u, 77.0f);
        std::vector<uint8_t> ref_iq2_pk(n_sign_bytes + 8u, 0xEEu);
        std::vector<int8_t>  ref_iq2_i8(n + 8u, 42);

        std::vector<float>   ref_iq1_f(n + 8u, 77.0f), ref_iq1_unit(n + 8u, 77.0f);
        std::vector<uint8_t> ref_iq1_pk(n_octet_bytes + 8u, 0xEEu);
        std::vector<int8_t>  ref_iq1_i8(n + 8u, 42);

        cpu::iq2v_unpack_signs_scalar(sign_buf.data() + off_b, mag_buf.data() + off_f, ref_iq2_f.data(), n);
        cpu::iq2v_unpack_signs_scalar(sign_buf.data() + off_b, nullptr, ref_iq2_unit.data(), n);
        cpu::iq2v_pack_signs_scalar(mag_buf.data() + off_f, ref_iq2_pk.data(), n);
        cpu::iq2v_unpack_signs_i8_scalar(sign_buf.data() + off_b, mag_u8_buf.data() + off_b, ref_iq2_i8.data(), n);

        cpu::iq1v_unpack_signs_scalar(octet_buf.data() + off_b, mag_buf.data() + off_f, ref_iq1_f.data(), n);
        cpu::iq1v_unpack_signs_scalar(octet_buf.data() + off_b, nullptr, ref_iq1_unit.data(), n);
        cpu::iq1v_pack_signs_scalar(mag_buf.data() + off_f, ref_iq1_pk.data(), n);
        cpu::iq1v_unpack_delta_i8_scalar(octet_buf.data() + off_b, tg_buf.data() + off_b, ref_iq1_i8.data(), n);

        // Verify explicit subnormal / -0.0f sign bit behavior on n >= 4.
        if (n >= 4) {
            uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            std::memcpy(&u0, &ref_iq2_f[0], 4);  // +0.0f ^ bit0
            std::memcpy(&u1, &ref_iq2_f[1], 4);  // -0.0f ^ bit1
            std::memcpy(&u2, &ref_iq2_f[2], 4);  // +1e-40f ^ bit2
            std::memcpy(&u3, &ref_iq2_f[3], 4);  // -1e-40f ^ bit3
            const uint32_t sbyte = sign_buf[off_b];
            require((u0 & 0x7FFFFFFFu) == 0u && ((u0 >> 31) == ((sbyte >> 0) & 1u)), "iq2v +0.0f sign flip");
            require((u1 & 0x7FFFFFFFu) == 0u && ((u1 >> 31) == (1u ^ ((sbyte >> 1) & 1u))), "iq2v -0.0f sign flip");
            uint32_t sub_bits = 0;
            float    sub_v    = 1e-40f;
            std::memcpy(&sub_bits, &sub_v, 4);
            require((u2 & 0x7FFFFFFFu) == sub_bits && ((u2 >> 31) == ((sbyte >> 2) & 1u)), "iq2v +1e-40f subnormal");
            require((u3 & 0x7FFFFFFFu) == sub_bits && ((u3 >> 31) == (1u ^ ((sbyte >> 3) & 1u))),
                    "iq2v -1e-40f subnormal");
            // Packed sign bits must see -0.0f (bit 1) and -1e-40f (bit 3) as 1, +0.0f (bit 0) and +1e-40f (bit 2) as 0.
            require(((ref_iq2_pk[0] >> 0) & 1u) == 0u, "iq2v pack +0.0f");
            require(((ref_iq2_pk[0] >> 1) & 1u) == 1u, "iq2v pack -0.0f");
            require(((ref_iq2_pk[0] >> 2) & 1u) == 0u, "iq2v pack +1e-40f");
            require(((ref_iq2_pk[0] >> 3) & 1u) == 1u, "iq2v pack -1e-40f");
        }

        for (cpu::SprintIsa isa : isas) {
            const std::string tag = std::string(cpu::sprint_isa_name(isa)) + "/n=" + std::to_string(n);

            // Sentinel guards before and after unaligned output slices.
            std::vector<float>   out_f(off_f + n + 8u, -123.5f);
            std::vector<float>   out_u(off_f + n + 8u, -123.5f);
            std::vector<uint8_t> out_pk(off_b + n_sign_bytes + 8u, 0xEEu);
            std::vector<int8_t>  out_i8(off_b + n + 8u, 99);

            cpu::iq2v_unpack_signs_simd(sign_buf.data() + off_b, mag_buf.data() + off_f, out_f.data() + off_f, n, isa);
            cpu::iq2v_unpack_signs_simd(sign_buf.data() + off_b, nullptr, out_u.data() + off_f, n, isa);
            cpu::iq2v_pack_signs_simd(mag_buf.data() + off_f, out_pk.data() + off_b, n, isa);
            cpu::iq2v_unpack_signs_i8_simd(sign_buf.data() + off_b, mag_u8_buf.data() + off_b, out_i8.data() + off_b, n,
                                           isa);

            if (n > 0) {
                require(std::memcmp(out_f.data() + off_f, ref_iq2_f.data(), n * sizeof(float)) == 0,
                        "iq2v_unpack_signs_simd(mag) bit mismatch " + tag);
                require(std::memcmp(out_u.data() + off_f, ref_iq2_unit.data(), n * sizeof(float)) == 0,
                        "iq2v_unpack_signs_simd(unit) bit mismatch " + tag);
                require(std::memcmp(out_pk.data() + off_b, ref_iq2_pk.data(), n_sign_bytes) == 0,
                        "iq2v_pack_signs_simd bit mismatch " + tag);
                require(std::memcmp(out_i8.data() + off_b, ref_iq2_i8.data(), n) == 0,
                        "iq2v_unpack_signs_i8_simd bit mismatch " + tag);
            }
            // Check guards untouched (no out-of-bounds tail overwrite!).
            require(out_f[off_f + n] == -123.5f, "iq2v_unpack_signs_simd overwrote tail sentinel " + tag);
            require(out_pk[off_b + n_sign_bytes] == 0xEEu, "iq2v_pack_signs_simd overwrote tail sentinel " + tag);
            require(out_i8[off_b + n] == 99, "iq2v_unpack_signs_i8_simd overwrote tail sentinel " + tag);

            // Round-trip: pack(unpack(bits, nullptr)) == bits (masked to valid n bits).
            if (n > 0) {
                std::vector<uint8_t> rt(n_sign_bytes, 0xFFu);
                cpu::iq2v_pack_signs_simd(out_u.data() + off_f, rt.data(), n, isa);
                for (size_t bi = 0; bi < n_sign_bytes; ++bi) {
                    uint8_t exp = sign_buf[off_b + bi];
                    if (bi + 1 == n_sign_bytes && (n & 7u) != 0u) {
                        exp &= static_cast<uint8_t>((1u << (n & 7u)) - 1u);
                    }
                    require(rt[bi] == exp, "iq2v pack(unpack) round-trip mismatch " + tag);
                }
            }

            // iq1v tests.
            std::vector<float>   out1_f(off_f + n + 8u, -123.5f);
            std::vector<float>   out1_u(off_f + n + 8u, -123.5f);
            std::vector<uint8_t> out1_pk(off_b + n_octet_bytes + 8u, 0xEEu);
            std::vector<int8_t>  out1_i8(off_b + n + 8u, 99);

            cpu::iq1v_unpack_signs_simd(octet_buf.data() + off_b, mag_buf.data() + off_f, out1_f.data() + off_f, n, isa);
            cpu::iq1v_unpack_signs_simd(octet_buf.data() + off_b, nullptr, out1_u.data() + off_f, n, isa);
            cpu::iq1v_pack_signs_simd(mag_buf.data() + off_f, out1_pk.data() + off_b, n, isa);
            cpu::iq1v_unpack_delta_i8_simd(octet_buf.data() + off_b, tg_buf.data() + off_b, out1_i8.data() + off_b, n,
                                           isa);

            if (n > 0) {
                require(std::memcmp(out1_f.data() + off_f, ref_iq1_f.data(), n * sizeof(float)) == 0,
                        "iq1v_unpack_signs_simd(src) bit mismatch " + tag);
                require(std::memcmp(out1_u.data() + off_f, ref_iq1_unit.data(), n * sizeof(float)) == 0,
                        "iq1v_unpack_signs_simd(unit) bit mismatch " + tag);
                require(std::memcmp(out1_pk.data() + off_b, ref_iq1_pk.data(), n_octet_bytes) == 0,
                        "iq1v_pack_signs_simd bit mismatch " + tag);
                require(std::memcmp(out1_i8.data() + off_b, ref_iq1_i8.data(), n) == 0,
                        "iq1v_unpack_delta_i8_simd bit mismatch " + tag);
            }
            require(out1_f[off_f + n] == -123.5f, "iq1v_unpack_signs_simd overwrote tail sentinel " + tag);
            require(out1_pk[off_b + n_octet_bytes] == 0xEEu, "iq1v_pack_signs_simd overwrote tail sentinel " + tag);
            require(out1_i8[off_b + n] == 99, "iq1v_unpack_delta_i8_simd overwrote tail sentinel " + tag);
        }
    }
    std::cout << "  PASS iq2v/iq1v sign packing & unpacking (Scalar==AVX2==AVX-512 bit-exact, subnormals, unaligned, odd tails)\n";
}

void test_quant_gemm_parity(Rng & rng, q4::thread_pool & pool) {
    struct Case {
        const char * name;
        uint32_t     type;
        int64_t      n_in;   // deliberately exercises SIMD tail blocks!
        int64_t      n_out;  // deliberately odd!
    };
    const Case cases[] = {
        {"Q8_0",  q4::T_Q8_0,  288, 37},  // 9 blocks -> 8+1 (AVX2 tail) and 0+9 (AVX-512 tail)
        {"Q8_0",  q4::T_Q8_0,  544, 29},  // 17 blocks -> 16+1 (AVX-512 tail)
        {"MXFP4", q4::T_MXFP4, 288, 37},  // 9 blocks (odd block count, unaligned 17B stride)
        {"MXFP4", q4::T_MXFP4, 544, 29},  // 17 blocks (16+1 AVX-512 tail)
        {"MXFP4", q4::T_MXFP4, 768, 37},  // 24 blocks (16+8 AVX-512 NemoChonk w1 shape)
        {"Q4_K",  q4::T_Q4_K,  768, 37},  // 3 super-blocks, odd rows
        {"Q6_K",  q4::T_Q6_K,  768, 37},  // 3 super-blocks, odd rows
        {"IQ3_S", q4::T_IQ3_S, 768, 37},  // 3 super-blocks (Maya-M NemoChonk shape)
        {"IQ3_XXS", q4::T_IQ3_XXS, 768, 37},  // 3 super-blocks (Maya-S NemoChonk shape)
    };

    const int64_t                     batch_sizes[] = {1, 3, 8, 11};
    const std::vector<cpu::SprintIsa> isas          = {
        cpu::SprintIsa::Scalar,
        cpu::SprintIsa::Avx2,
        cpu::SprintIsa::Avx512,
        cpu::SprintIsa::Auto,
    };

    for (const Case & c : cases) {
        const size_t rb       = static_cast<size_t>(q4::row_bytes(c.type, c.n_in));
        const size_t misalign = 3u;  // unaligned weight pointer
        const auto   raw      = make_quant_matrix(c.type, c.n_in, c.n_out, rng, misalign);

        cpu::wmat_view w{};
        w.data  = raw.data() + misalign;
        w.type  = c.type;
        w.n_in  = c.n_in;
        w.n_out = c.n_out;
        w.rb    = rb;

        const int64_t xs = c.n_in + 5;   // odd input stride
        const int64_t ys = c.n_out + 7;  // odd output stride

        for (int64_t T : batch_sizes) {
            // Unaligned float input/output slices (+1 float offset).
            std::vector<float> X_buf(1u + static_cast<size_t>(T * xs) + 8u, 0.0f);
            float *            X = X_buf.data() + 1u;
            for (int64_t t = 0; t < T; ++t) {
                float * row = X + t * xs;
                for (int64_t i = 0; i < c.n_in; ++i) {
                    if (t == 0) {
                        // Subnormal & signed-zero stress row
                        const int m = static_cast<int>(i % 7);
                        row[i]      = (m == 0) ? 0.0f
                                    : (m == 1) ? -0.0f
                                    : (m == 2) ? 1e-40f
                                    : (m == 3) ? -1e-40f
                                    : (m == 4) ? (FLT_MIN * 0.25f)
                                    : (m == 5) ? (-FLT_MIN * 0.125f)
                                               : rng.normal() * 1e-3f;
                    } else if (t == 1 && T >= 2) {
                        // Pure subnormal row (all |x| < 1e-30f -> must quantize cleanly to 0!)
                        row[i] = (i & 1) ? 1e-40f : -0.0f;
                    } else {
                        row[i] = rng.normal() * 0.75f;
                    }
                }
            }

            // Scalar reference (1-thread).
            std::vector<float> ref_buf(1u + static_cast<size_t>(T * ys) + 8u, -777.0f);
            float *            ref = ref_buf.data() + 1u;
            cpu::hybrid_gemm(w, X, xs, T, ref, ys, nullptr, cpu::SprintIsa::Scalar);

            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < c.n_out; ++r) {
                    require(std::isfinite(ref[t * ys + r]),
                            std::string(c.name) + " scalar non-finite output at t=" + std::to_string(t));
                }
                if (t == 1 && T >= 2) {
                    for (int64_t r = 0; r < c.n_out; ++r) {
                        require(ref[t * ys + r] == 0.0f,
                                std::string(c.name) + " pure subnormal row must produce exact 0.0f");
                    }
                }
            }

            // Verify per-token T=1 bit-identity against batched T.
            std::vector<float> y1(static_cast<size_t>(c.n_out));
            for (int64_t t = 0; t < T; ++t) {
                cpu::hybrid_gemm(w, X + t * xs, xs, 1, y1.data(), c.n_out, nullptr, cpu::SprintIsa::Scalar);
                require(std::memcmp(y1.data(), ref + t * ys, static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                        std::string(c.name) + " scalar T=" + std::to_string(T) + " vs T=1 mismatch");
            }

            // Verify against existing q4::cpu::matmul (bit-exact for Q8_0, Q4_K, Q6_K) and FP32 dequant ref.
            if (c.type != q4::T_MXFP4) {
                std::vector<float> lane_y(static_cast<size_t>(T * ys), 0.0f);
                cpu::matmul(cpu::default_lane(), nullptr, w, X, xs, T, lane_y.data(), ys);
                for (int64_t t = 0; t < T; ++t) {
                    require(std::memcmp(lane_y.data() + t * ys, ref + t * ys,
                                        static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                            std::string(c.name) + " hybrid_gemm vs q4::cpu::matmul bit mismatch");
                }
            }

            // Cosine similarity vs FP32 dequantize_row on a normal row (last token when T >= 3).
            if (T >= 3) {
                const int64_t      tok = T - 1;
                std::vector<float> dq(static_cast<size_t>(c.n_in));
                std::vector<float> fp32_ref(static_cast<size_t>(c.n_out));
                for (int64_t r = 0; r < c.n_out; ++r) {
                    q4::dequantize_row(c.type, raw.data() + misalign + static_cast<size_t>(r) * rb, dq.data(), c.n_in);
                    fp32_ref[static_cast<size_t>(r)] = ref_dot_fp32(dq.data(), X + tok * xs, c.n_in);
                }
                const double cos = cosine_sim(ref + tok * ys, fp32_ref.data(), static_cast<size_t>(c.n_out));
                require(cos >= 0.999,
                        std::string(c.name) + " cosine vs FP32 dequant = " + std::to_string(cos));
            }

            // Cross-ISA (Scalar == AVX2 == AVX-512) and 1-thread == 4-thread bit-for-bit parity.
            for (cpu::SprintIsa isa : isas) {
                std::vector<float> y_1t_buf(1u + static_cast<size_t>(T * ys) + 8u, -777.0f);
                std::vector<float> y_mt_buf(1u + static_cast<size_t>(T * ys) + 8u, -777.0f);
                float *            y_1t = y_1t_buf.data() + 1u;
                float *            y_mt = y_mt_buf.data() + 1u;
                cpu::hybrid_gemm(w, X, xs, T, y_1t, ys, nullptr, isa);
                cpu::hybrid_gemm(w, X, xs, T, y_mt, ys, &pool, isa);

                for (int64_t t = 0; t < T; ++t) {
                    require(std::memcmp(y_1t + t * ys, ref + t * ys, static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                            std::string(c.name) + "/" + cpu::sprint_isa_name(isa) + " T=" + std::to_string(T) +
                                " 1t vs scalar bit mismatch");
                    require(std::memcmp(y_mt + t * ys, ref + t * ys, static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                            std::string(c.name) + "/" + cpu::sprint_isa_name(isa) + " T=" + std::to_string(T) +
                                " 4t vs scalar bit mismatch");
                    // Stride padding untouched
                    require(y_1t[t * ys + c.n_out] == -777.0f,
                            std::string(c.name) + " stride sentinel overwritten");
                }
            }
        }
    }
    std::cout << "  PASS Q8_0 / MXFP4 / Q4_K / Q6_K multi-row GEMM (T=1,3,8,11, Scalar==AVX2==AVX-512, 1t==4t, subnormals, unaligned)\n";
}

void test_fitq_gemm_parity(Rng & rng, q4::thread_pool & pool) {
    struct FitqCase {
        const char * name;
        int8_t       code;
        int64_t      K;
        int64_t      n_out;
        int64_t      raw_n_out;
        int32_t      rot_in;
        int32_t      rot_out;
    };
    const FitqCase cases[] = {
        {"FITQ_PLAIN8_odd", q4::FITQ_PLAIN8, 80,  37, 48, 1,  1},
        {"FITQ_T2_odd",     q4::FITQ_T2,     128, 37, 48, 1,  1},
        {"FITQ_T3_rot",     q4::FITQ_T3,     128, 48, 48, 64, 16},
        {"FITQ_T4_rot",     q4::FITQ_T4,     256, 64, 64, 64, 32},
        {"FITQ_T6_odd",     q4::FITQ_T6,     96,  37, 48, 1,  1},
    };
    const int64_t                     batch_sizes[] = {1, 3, 8, 11};
    const std::vector<cpu::SprintIsa> isas          = {
        cpu::SprintIsa::Scalar,
        cpu::SprintIsa::Avx2,
        cpu::SprintIsa::Avx512,
        cpu::SprintIsa::Auto,
    };

    for (const FitqCase & fc : cases) {
        const bool                 is_plain = (fc.code == q4::FITQ_PLAIN8);
        const q4::fitq_code_info * ci       = is_plain ? nullptr : q4::fitq_code_spec(fc.code);
        const int64_t              n_strips = fc.raw_n_out / 16;
        const int64_t              tiles_k  = fc.K / 16;
        const size_t               strip_b  = is_plain
                                                  ? static_cast<size_t>(fc.K) * 16u
                                                  : static_cast<size_t>(tiles_k) * static_cast<size_t>(ci->W) * 4u;
        const size_t               misalign = 3u;
        std::vector<uint8_t>       streams(misalign + static_cast<size_t>(n_strips) * strip_b + 16u, 0xAAu);
        for (size_t i = 0; i < static_cast<size_t>(n_strips) * strip_b; ++i) {
            streams[misalign + i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }
        std::vector<uint16_t> s_row(static_cast<size_t>(fc.raw_n_out));
        for (int64_t r = 0; r < fc.raw_n_out; ++r) {
            s_row[static_cast<size_t>(r)] = q4::fp32_to_fp16(0.01f + 0.001f * static_cast<float>(r % 7));
        }
        std::vector<uint32_t> in_signs(static_cast<size_t>((fc.K + 31) / 32));
        for (uint32_t & w : in_signs) {
            w = static_cast<uint32_t>(rng.next());
        }
        std::vector<uint32_t> out_signs(static_cast<size_t>((fc.raw_n_out + 31) / 32));
        for (uint32_t & w : out_signs) {
            w = static_cast<uint32_t>(rng.next());
        }

        q4::fitq_matrix_desc md{};
        md.code          = fc.code;
        md.rot_in        = fc.rot_in;
        md.rot_out       = fc.rot_out;
        md.n_in          = fc.K;
        md.n_out         = fc.n_out;
        md.raw_n_out     = fc.raw_n_out;
        md.unit          = is_plain ? 1.0f : 0.04f;
        md.centre256     = is_plain ? 32768 : ci->centre256;
        md.streams       = streams.data() + misalign;
        md.streams_bytes = static_cast<uint64_t>(n_strips) * static_cast<uint64_t>(strip_b);
        md.s_row         = s_row.data();
        md.in_signs      = fc.rot_in > 1 ? in_signs.data() : nullptr;
        md.out_signs     = fc.rot_out > 1 ? out_signs.data() : nullptr;

        cpu::wmat_view w{};
        w.type  = q4::T_FITQ;
        w.n_in  = fc.K;
        w.n_out = fc.n_out;
        w.fq    = &md;

        const int64_t xs = fc.K + 5;
        const int64_t ys = fc.n_out + 7;

        for (int64_t T : batch_sizes) {
            std::vector<float> X_buf(1u + static_cast<size_t>(T * xs) + 8u, 0.0f);
            float *            X = X_buf.data() + 1u;
            for (int64_t t = 0; t < T; ++t) {
                float * row = X + t * xs;
                for (int64_t i = 0; i < fc.K; ++i) {
                    if (t == 0) {
                        const int m = static_cast<int>(i % 6);
                        row[i]      = (m == 0) ? 0.0f
                                    : (m == 1) ? -0.0f
                                    : (m == 2) ? 1e-40f
                                    : (m == 3) ? -1e-40f
                                    : (m == 4) ? (FLT_MIN * 0.25f)
                                               : rng.normal() * 0.1f;
                    } else {
                        row[i] = rng.normal() * 0.5f;
                    }
                }
            }

            std::vector<float> ref_buf(1u + static_cast<size_t>(T * ys) + 8u, -555.0f);
            float *            ref = ref_buf.data() + 1u;
            cpu::hybrid_gemm(w, X, xs, T, ref, ys, nullptr, cpu::SprintIsa::Scalar);

            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < fc.n_out; ++r) {
                    require(std::isfinite(ref[t * ys + r]), std::string(fc.name) + " non-finite output");
                }
                require(ref[t * ys + fc.n_out] == -555.0f, std::string(fc.name) + " odd n_out overwrote sentinel");
            }

            // When rot_in > 1 and n_out == raw_n_out, match q4::cpu::fitq_matmul bit-for-bit on non-subnormal rows!
            if (fc.rot_in > 1 && fc.n_out == fc.raw_n_out && T >= 3) {
                std::vector<float> ref_lane(static_cast<size_t>(ys), 0.0f);
                cpu::fitq_matmul(cpu::default_lane(), nullptr, md, X + 2 * xs, xs, 1, ref_lane.data(), ys);
                require(std::memcmp(ref_lane.data(), ref + 2 * ys, static_cast<size_t>(fc.n_out) * sizeof(float)) == 0,
                        std::string(fc.name) + " hybrid_gemm_fitq vs q4::cpu::fitq_matmul bit mismatch");
            }

            // Cross-ISA & multi-thread bit-for-bit parity.
            for (cpu::SprintIsa isa : isas) {
                std::vector<float> y_1t_buf(1u + static_cast<size_t>(T * ys) + 8u, -555.0f);
                std::vector<float> y_mt_buf(1u + static_cast<size_t>(T * ys) + 8u, -555.0f);
                float *            y_1t = y_1t_buf.data() + 1u;
                float *            y_mt = y_mt_buf.data() + 1u;
                cpu::hybrid_gemm(w, X, xs, T, y_1t, ys, nullptr, isa);
                cpu::hybrid_gemm(w, X, xs, T, y_mt, ys, &pool, isa);
                for (int64_t t = 0; t < T; ++t) {
                    require(std::memcmp(y_1t + t * ys, ref + t * ys, static_cast<size_t>(fc.n_out) * sizeof(float)) == 0,
                            std::string(fc.name) + "/" + cpu::sprint_isa_name(isa) + " 1t vs scalar bit mismatch");
                    require(std::memcmp(y_mt + t * ys, ref + t * ys, static_cast<size_t>(fc.n_out) * sizeof(float)) == 0,
                            std::string(fc.name) + "/" + cpu::sprint_isa_name(isa) + " 4t vs scalar bit mismatch");
                    require(y_1t[t * ys + fc.n_out] == -555.0f, std::string(fc.name) + " stride sentinel overwritten");
                }
            }
        }
    }
    std::cout << "  PASS FITQ multi-row GEMM (PLAIN8/T2/T3/T4/T6, rot+unrot, T=1,3,8,11, Scalar==AVX2==AVX-512, odd n_out)\n";
}

void test_json_benchmark() {
    // 1. Realistic DRAM-ceiling benchmark (T=1 decode).
    cpu::HybridBenchConfig cfg{};
    cfg.n_in             = 4096;
    cfg.n_out            = 4096;
    cfg.batch_t          = 1;
    cfg.n_threads        = 0;  // auto (matches CpuRamExpertLane thread budget)
    cfg.warmup_iters     = 2;
    cfg.bench_iters      = 6;
    cfg.min_weight_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.memcpy_bytes     = 64ULL * 1024ULL * 1024ULL;
    cfg.isa              = cpu::SprintIsa::Auto;

    const std::string json_text = cpu::run_hybrid_lane_bench_json(cfg);
    std::cout << "\n--- H8 CpuRamExpertLane GB/s Ceiling Benchmark (T=1) ---\n" << json_text << "\n";

    // Strict RFC-8259 JSON parse + duplicate-key / NaN / Inf rejection via fitq_parse_json.
    const q4::fitq_json root = q4::fitq_parse_json(json_text.data(), json_text.size(), "h8_bench_t1");
    require(root.is_obj(), "bench JSON root must be object");

    const q4::fitq_json * j_isa      = root.get("isa");
    const q4::fitq_json * j_lane     = root.get("cpu_lane");
    const q4::fitq_json * j_threads  = root.get("n_threads");
    const q4::fitq_json * j_memcpy   = root.get("dram_memcpy_gbs");
    const q4::fitq_json * j_payload  = root.get("dram_copy_payload_gbs");
    const q4::fitq_json * j_formats  = root.get("formats");
    require(j_isa && j_isa->is_str() && !j_isa->s.empty(), "missing isa");
    require(j_lane && j_lane->is_str() && !j_lane->s.empty(), "missing cpu_lane");
    require(j_threads && j_threads->is_int() && j_threads->i >= 1, "invalid n_threads");
    require(j_memcpy && j_memcpy->is_number() && j_memcpy->as_double() > 0.0, "dram_memcpy_gbs must be > 0");
    require(j_payload && j_payload->is_number() && j_payload->as_double() > 0.0, "dram_copy_payload_gbs must be > 0");
    require(j_formats && j_formats->is_arr() && j_formats->arr.size() == 5u, "formats must have 5 entries");

    std::set<std::string> seen;
    for (const q4::fitq_json & item : j_formats->arr) {
        require(item.is_obj(), "format entry must be object");
        const q4::fitq_json * jf  = item.get("format");
        const q4::fitq_json * jwb = item.get("weight_bytes");
        const q4::fitq_json * jms = item.get("elapsed_ms");
        const q4::fitq_json * jgb = item.get("effective_gbs");
        const q4::fitq_json * jpc = item.get("pct_of_memcpy_ceiling");
        const q4::fitq_json * jcs = item.get("checksum");
        require(jf && jf->is_str(), "format name missing");
        require(jwb && jwb->is_int() && jwb->i > 0, "weight_bytes must be > 0");
        require(jms && jms->is_number() && jms->as_double() > 0.0, "elapsed_ms must be > 0");
        require(jgb && jgb->is_number() && jgb->as_double() > 0.0, "effective_gbs must be > 0");
        require(jpc && jpc->is_number() && jpc->as_double() > 0.0, "pct_of_memcpy_ceiling must be > 0");
        require(jcs && jcs->is_number(), "checksum missing");
        seen.insert(jf->s);
    }
    const std::set<std::string> expected = {"Q4_K", "Q6_K", "MXFP4", "Q8_0", "FITQ"};
    require(seen == expected, "benchmark formats must be exactly {Q4_K, Q6_K, MXFP4, Q8_0, FITQ}");

    // 2. Quick multi-row batched benchmark check (T=4).
    cpu::HybridBenchConfig cfg4{};
    cfg4.n_in             = 1024;
    cfg4.n_out            = 1024;
    cfg4.batch_t          = 4;
    cfg4.n_threads        = 0;
    cfg4.warmup_iters     = 1;
    cfg4.bench_iters      = 3;
    cfg4.min_weight_bytes = 8ULL * 1024ULL * 1024ULL;
    cfg4.memcpy_bytes     = 8ULL * 1024ULL * 1024ULL;
    cfg4.isa              = cpu::SprintIsa::Auto;
    const std::string json_t4 = cpu::run_hybrid_lane_bench_json(cfg4);
    const q4::fitq_json root4 = q4::fitq_parse_json(json_t4.data(), json_t4.size(), "h8_bench_t4");
    require(root4.get("batch_t") && root4.get("batch_t")->i == 4, "batch_t=4 mismatch in JSON");
    std::cout << "  PASS JSON microbenchmark output verification (T=1 DRAM ceiling & T=4 batched)\n";
}

void test_prepacked_zero_skip_and_iq_fast_paths(Rng & rng, q4::thread_pool & pool) {
    struct Case {
        const char * name;
        uint32_t     type;
        int64_t      n_in;
        int64_t      n_out;
        int          blk;
    };
    const Case cases[] = {
        {"Q4_0",    q4::T_Q4_0,    544, 37, 32},   // 17 blocks (16+1 tail)
        {"Q8_0",    q4::T_Q8_0,    544, 37, 32},
        {"MXFP4",   q4::T_MXFP4,   768, 37, 32},   // 24 blocks (16+8 tail)
        {"Q4_K",    q4::T_Q4_K,    1024, 37, 256}, // 4 superblocks
        {"Q6_K",    q4::T_Q6_K,    1024, 37, 256},
        {"IQ4_XS",  q4::T_IQ4_XS,  1024, 37, 256},
        {"IQ2_XXS", q4::T_IQ2_XXS, 1024, 37, 256}, // exercises 2-row unroll + odd tail
        {"IQ2_XS",  q4::T_IQ2_XS,  1024, 37, 256},
        {"IQ2_S",   q4::T_IQ2_S,   1024, 37, 256},
        {"IQ3_XXS", q4::T_IQ3_XXS, 1024, 37, 256},
        {"IQ3_S",   q4::T_IQ3_S,   1024, 37, 256},
        {"IQ1_S",   q4::T_IQ1_S,   1024, 37, 256},
        {"IQ1_M",   q4::T_IQ1_M,   1024, 37, 256},
    };
    const int64_t                     batch_sizes[] = {1, 3, 8, 11};
    const std::vector<cpu::SprintIsa> isas          = {
        cpu::SprintIsa::Scalar,
        cpu::SprintIsa::Avx2,
        cpu::SprintIsa::Avx512,
        cpu::SprintIsa::Auto,
    };

    for (const Case & c : cases) {
        require(cpu::hybrid_act_block_elems(c.type) == c.blk,
                std::string(c.name) + " hybrid_act_block_elems mismatch");
        const size_t rb       = static_cast<size_t>(q4::row_bytes(c.type, c.n_in));
        const size_t misalign = 5u;
        const auto   raw      = make_quant_matrix(c.type, c.n_in, c.n_out, rng, misalign);

        cpu::wmat_view w{};
        w.data  = raw.data() + misalign;
        w.type  = c.type;
        w.n_in  = c.n_in;
        w.n_out = c.n_out;
        w.rb    = rb;

        const int64_t xs = c.n_in + 3;
        const int64_t ys = c.n_out + 5;

        // 1. All-zero, sparse (75% zero blocks simulating squared-ReLU), and mixed batch tiles.
        for (int pattern = 0; pattern < 3; ++pattern) {
            for (int64_t T : batch_sizes) {
                std::vector<float> X(static_cast<size_t>(T * xs), 0.0f);
                const int64_t      nb = c.n_in / c.blk;
                for (int64_t t = 0; t < T; ++t) {
                    float * row = X.data() + t * xs;
                    for (int64_t b = 0; b < nb; ++b) {
                        bool is_zero_blk = false;
                        if (pattern == 0) {
                            is_zero_blk = true;  // 100% zero / subnormal
                        } else if (pattern == 1) {
                            // Sparse: ~75% of blocks exact zero across all tokens
                            is_zero_blk = ((b % 4) != 2);
                        } else {
                            // Mixed: block 0 always zero; block 1 zero on even tokens only; block 2 dense
                            is_zero_blk = (b == 0) || ((b % 3 == 1) && ((t & 1) == 0));
                        }
                        for (int64_t j = 0; j < c.blk; ++j) {
                            if (is_zero_blk) {
                                row[b * c.blk + j] = (j == 0 && (t & 1)) ? 1e-40f : 0.0f;
                            } else {
                                row[b * c.blk + j] = rng.normal() * 0.6f;
                            }
                        }
                    }
                }

                // Pack activations once and verify any_zero_block flag.
                cpu::HybridActPack ap;
                cpu::hybrid_pack_activations(c.blk, X.data(), xs, T, c.n_in, ap);
                require(ap.any_zero_block, std::string(c.name) + " expected any_zero_block=true");

                // Scalar hybrid_gemm reference.
                std::vector<float> ref(static_cast<size_t>(T * ys), -333.0f);
                cpu::hybrid_gemm(w, X.data(), xs, T, ref.data(), ys, nullptr, cpu::SprintIsa::Scalar);

                // For all-zero input (pattern == 0), every output element must be exact +0.0f.
                if (pattern == 0) {
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t r = 0; r < c.n_out; ++r) {
                            uint32_t bits = 0u;
                            std::memcpy(&bits, &ref[static_cast<size_t>(t * ys + r)], sizeof(bits));
                            require(bits == 0u, std::string(c.name) + " all-zero input must produce exact +0.0f");
                        }
                    }
                }

                // Compare against existing q4::cpu::matmul (bit-exact across all non-MXFP4 formats, incl. IQ2_XXS).
                if (c.type != q4::T_MXFP4) {
                    std::vector<float> ref_lane(static_cast<size_t>(T * ys), -333.0f);
                    cpu::matmul(cpu::default_lane(), nullptr, w, X.data(), xs, T, ref_lane.data(), ys);
                    for (int64_t t = 0; t < T; ++t) {
                        require(std::memcmp(ref_lane.data() + t * ys, ref.data() + t * ys,
                                            static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                                std::string(c.name) + " pat=" + std::to_string(pattern) + " T=" + std::to_string(T) +
                                    " vs q4::cpu::matmul bit mismatch");
                    }
                }

                // Cross-ISA parity for BOTH hybrid_gemm AND hybrid_gemm_prepacked (full + sliced rows).
                for (cpu::SprintIsa isa : isas) {
                    std::vector<float> y_direct(static_cast<size_t>(T * ys), -333.0f);
                    std::vector<float> y_pre(static_cast<size_t>(T * ys), -333.0f);
                    std::vector<float> y_sliced(static_cast<size_t>(T * ys), -333.0f);
                    cpu::hybrid_gemm(w, X.data(), xs, T, y_direct.data(), ys, &pool, isa);
                    cpu::hybrid_gemm_prepacked(w, ap, y_pre.data(), ys, &pool, isa);

                    // Simulate CpuRamExpertLane slicing rows into odd-sized tiles sharing the same read-only ap.
                    const int64_t slice_rows = 13;
                    for (int64_t r0 = 0; r0 < c.n_out; r0 += slice_rows) {
                        const int64_t r1       = std::min<int64_t>(r0 + slice_rows, c.n_out);
                        cpu::wmat_view sub     = w;
                        sub.data               = static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r0) * w.rb;
                        sub.n_out              = r1 - r0;
                        cpu::hybrid_gemm_prepacked(sub, ap, y_sliced.data() + r0, ys, nullptr, isa);
                    }

                    for (int64_t t = 0; t < T; ++t) {
                        require(std::memcmp(y_direct.data() + t * ys, ref.data() + t * ys,
                                            static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                                std::string(c.name) + "/" + cpu::sprint_isa_name(isa) + " direct sparse mismatch");
                        require(std::memcmp(y_pre.data() + t * ys, ref.data() + t * ys,
                                            static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                                std::string(c.name) + "/" + cpu::sprint_isa_name(isa) + " prepacked mismatch");
                        require(std::memcmp(y_sliced.data() + t * ys, ref.data() + t * ys,
                                            static_cast<size_t>(c.n_out) * sizeof(float)) == 0,
                                std::string(c.name) + "/" + cpu::sprint_isa_name(isa) + " prepacked-sliced mismatch");
                        require(y_sliced[static_cast<size_t>(t * ys + c.n_out)] == -333.0f,
                                std::string(c.name) + " prepacked-sliced overwrote sentinel");
                    }
                }
            }
        }
    }

    // 2. Non-finite weight scale safety: a NaN fp16 scale on a zero activation block MUST propagate NaN, not skip!
    {
        std::vector<uint8_t> raw = make_quant_matrix(q4::T_IQ2_XXS, 256, 4, rng, 0u);
        // Set row 1 block 0 fp16 scale to quiet NaN (0x7E00).
        const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_IQ2_XXS, 256));
        put_le16(raw.data() + rb, 0x7E00u);
        cpu::wmat_view w{};
        w.data  = raw.data();
        w.type  = q4::T_IQ2_XXS;
        w.n_in  = 256;
        w.n_out = 4;
        w.rb    = rb;
        std::vector<float> X(256, 0.0f);
        for (cpu::SprintIsa isa : isas) {
            std::vector<float> y(4, 0.0f);
            cpu::hybrid_gemm(w, X.data(), 256, 1, y.data(), 4, nullptr, isa);
            require(y[0] == 0.0f && std::isnan(y[1]) && y[2] == 0.0f && y[3] == 0.0f,
                    std::string("IQ2_XXS NaN weight scale safety failed on ") + cpu::sprint_isa_name(isa));
        }
    }

    // 3. Mismatched pack validation throws std::invalid_argument.
    {
        std::vector<float> X(256, 1.0f);
        cpu::HybridActPack ap32;
        cpu::hybrid_pack_activations(32, X.data(), 256, 1, 256, ap32);
        const auto raw = make_quant_matrix(q4::T_IQ2_XXS, 256, 4, rng, 0u);
        cpu::wmat_view w{};
        w.data  = raw.data();
        w.type  = q4::T_IQ2_XXS;
        w.n_in  = 256;
        w.n_out = 4;
        w.rb    = static_cast<size_t>(q4::row_bytes(q4::T_IQ2_XXS, 256));
        std::vector<float> y(4, 0.0f);
        bool threw = false;
        try {
            cpu::hybrid_gemm_prepacked(w, ap32, y.data(), 4);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, "hybrid_gemm_prepacked must reject mismatched block size pack");
    }

    std::cout << "  PASS prepacked activations, zero-block skip (all-zero/sparse/mixed/NaN-safe), and IQ2/IQ3/IQ1 fast paths\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_h8_cpu_hybrid_sprint: active_isa=" << cpu::sprint_isa_name(cpu::resolve_sprint_isa())
                  << " default_lane=" << cpu::lane_name(cpu::default_lane()) << "\n";
        q4::thread_pool pool(4, q4::numa::mode::off);
        Rng             rng(2026122608ULL);

        test_iq2v_iq1v_sign_packing(rng);
        test_quant_gemm_parity(rng, pool);
        test_fitq_gemm_parity(rng, pool);
        test_prepacked_zero_skip_and_iq_fast_paths(rng, pool);
        test_json_benchmark();

        std::cout << "q4_h8_cpu_hybrid_sprint: ALL PASS\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
