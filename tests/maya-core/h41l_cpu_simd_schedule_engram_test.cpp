// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// h41l_cpu_simd_schedule_engram_test.cpp - H41l verification suite:
//   1. #2007 hybrid_gemm IQ2/IQ1 (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M) accuracy
//      vs FP32 reference and bit-exact parity across Scalar, AVX2, AVX-512 (vpmovqd),
//      and q4::cpu::matmul (T=1, 3, 8, 11; unaligned pointers; subnormals; odd rows/strides).
//   2. #2136 AVX2 multi-row Q3_K GEMV/matvec & GEMM parity vs generic scalar reference
//      across 4-row, 2-row, and 1-row tail counts (nr = 1, 2, 3, 4, 7, 13, 37).
//   3. #1891 no-VBMI avx512bw IQ3_S parity vs generic scalar & AVX2 reference
//      (gracefully skips AVX-512BW lane assertion if host CPU lacks AVX-512BW).
//   4. #1957 <= 8-core physical worker default selection (no HT oversubscription,
//      honors explicit CLI & env overrides).
//   5. #2073 repeatable cache-off CPU bit-exact determinism across repeated runs
//      and thread counts (threads = 1 vs 4 vs 8) for matmul, moe_ffn, hybrid_gemm,
//      and deterministic_reduce_f32.
//   6. #1931 MAYA_DS4_ENGRAM_PIN_THREADS policy parsing (0/1/N/auto/invalid) bounded
//      to physical cores + parallel prefault correctness (bytes & bounded-LRU Reader).

#include "cpu/cpu_schedule_policy.h"
#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "include/maya/side_table.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"
#include "src/exec/engram_pin_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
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
namespace wt  = q4::cpu::wt;

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("q4_h41l_cpu_simd_schedule_engram_test FAIL: " + msg);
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

uint16_t get_le16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

bool same_bits(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) {
        return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

std::vector<uint8_t> make_quant_matrix(uint32_t type, int64_t n_in, int64_t n_out, Rng & rng, size_t misalign = 0) {
    const size_t         rb    = static_cast<size_t>(q4::row_bytes(type, n_in));
    const size_t         total = rb * static_cast<size_t>(n_out);
    std::vector<uint8_t> raw(misalign + total + 16u, 0xA5u);
    uint8_t *            base = raw.data() + misalign;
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
        } else if (type == q4::T_Q3_K) {
            put_le16(p + 108, d);
        } else if (type == q4::T_IQ1_M) {
            for (int i = 0; i < 4; ++i) {
                const uint16_t s = get_le16(p + 48 + 2 * i);
                put_le16(p + 48 + 2 * i, static_cast<uint16_t>((s & 0x0FFFu) | (((d >> (4 * i)) & 0xFu) << 12)));
            }
        } else {
            put_le16(p, d);
            if (type == q4::T_Q4_K || type == q4::T_Q5_K || type == q4::T_Q5_1) {
                put_le16(p + 2, d);
            }
        }
    }
    return raw;
}

// ===============================================================================================================
// 1. #2007: hybrid_gemm IQ2/IQ1 dispatch (vpmovqd AVX-512 + AVX2 + Scalar)

void test_2007_hybrid_gemm_iq2_iq1() {
    Rng            rng(20070411ULL);
    const uint32_t iq_types[] = {q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S, q4::T_IQ1_S, q4::T_IQ1_M};
    const int64_t  n_in       = 512;
    const int64_t  n_out      = 29;
    const int64_t  xs         = n_in + 5;
    const int64_t  ys         = n_out + 3;
    const auto &   gen_lane   = *cpu::lane_for(cpu::isa::generic);
    q4::thread_pool pool4(4);

    for (uint32_t ty : iq_types) {
        const size_t rb  = static_cast<size_t>(q4::row_bytes(ty, n_in));
        const auto   raw = make_quant_matrix(ty, n_in, n_out, rng, /*misalign=*/3);
        cpu::wmat_view w{};
        w.data  = raw.data() + 3;
        w.type  = ty;
        w.n_in  = n_in;
        w.n_out = n_out;
        w.rb    = rb;

        for (int64_t T : {int64_t(1), int64_t(3), int64_t(8), int64_t(11)}) {
            std::vector<float> X(static_cast<size_t>(T * xs), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < n_in; ++k) {
                    float v = rng.normal() * 0.4f;
                    if ((t + k) % 97 == 0) v = 1e-40f;   // subnormal
                    if ((t + k) % 131 == 0) v = -0.0f;   // signed zero
                    X[static_cast<size_t>(t * xs + k)] = v;
                }
            }

            std::vector<float> y_scalar(static_cast<size_t>(T * ys), -7.0f);
            std::vector<float> y_avx2(static_cast<size_t>(T * ys), -7.0f);
            std::vector<float> y_avx512(static_cast<size_t>(T * ys), -7.0f);
            std::vector<float> y_auto_p4(static_cast<size_t>(T * ys), -7.0f);
            std::vector<float> y_lane_gen(static_cast<size_t>(T * ys), -7.0f);
            std::vector<float> y_fp32_ref(static_cast<size_t>(T * n_out), 0.0f);

            cpu::hybrid_gemm(w, X.data(), xs, T, y_scalar.data(), ys, nullptr, cpu::SprintIsa::Scalar);
            cpu::hybrid_gemm(w, X.data(), xs, T, y_avx2.data(), ys, nullptr, cpu::SprintIsa::Avx2);
            cpu::hybrid_gemm(w, X.data(), xs, T, y_avx512.data(), ys, nullptr, cpu::SprintIsa::Avx512);
            cpu::hybrid_gemm(w, X.data(), xs, T, y_auto_p4.data(), ys, &pool4, cpu::SprintIsa::Auto);
            cpu::matmul(gen_lane, nullptr, w, X.data(), xs, T, y_lane_gen.data(), ys);

            std::vector<float> y_flat(static_cast<size_t>(T * n_out), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < n_out; ++r) {
                    const size_t idx = static_cast<size_t>(t * ys + r);
                    require(std::isfinite(y_scalar[idx]), std::string(q4::type_name(ty)) + " non-finite scalar");
                    require(same_bits(y_scalar[idx], y_avx2[idx]),
                            std::string(q4::type_name(ty)) + " AVX2 != Scalar");
                    require(same_bits(y_scalar[idx], y_avx512[idx]),
                            std::string(q4::type_name(ty)) + " AVX-512 vpmovqd != Scalar");
                    require(same_bits(y_scalar[idx], y_auto_p4[idx]),
                            std::string(q4::type_name(ty)) + " 4-thread Auto != Scalar");
                    require(same_bits(y_scalar[idx], y_lane_gen[idx]),
                            std::string(q4::type_name(ty)) + " hybrid_gemm != q4::cpu::matmul generic");
                    y_flat[static_cast<size_t>(t * n_out + r)] = y_scalar[idx];
                    y_fp32_ref[static_cast<size_t>(t * n_out + r)] =
                        q4::dot_row_f32(ty, static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r) * rb,
                                        X.data() + t * xs, n_in);
                }
            }
            const double cos = cosine_sim(y_flat.data(), y_fp32_ref.data(), y_flat.size());
            require(cos > 0.999, std::string(q4::type_name(ty)) + " cosine vs dot_row_f32 too low: " + std::to_string(cos));
        }
    }
    std::cout << "  PASS #2007 hybrid_gemm IQ2/IQ1 (IQ2_XXS/XS/S, IQ1_S/M) bit-exact Scalar==AVX2==AVX512(vpmovqd) & FP32 parity\n";
}

// ===============================================================================================================
// 2. #2136: AVX2 multi-row Q3_K GEMV/matvec & GEMM parity

void test_2136_avx2_multirow_q3_k() {
    Rng            rng(21360411ULL);
    const auto &   gen  = *cpu::lane_for(cpu::isa::generic);
    const auto *   avx2 = cpu::lane_for(cpu::isa::avx2);
    const auto *   a512 = cpu::lane_for(cpu::isa::avx512);
    require(cpu::has_kernels(wt::Q3_K), "Q3_K must be registered in CPU lane");
    if (avx2 != nullptr) {
        require(avx2->from_isa[wt::Q3_K], "AVX2 lane must dispatch Q3_K from ISA kernel table");
    }

    const int64_t n_in = 768;
    const size_t  rb   = static_cast<size_t>(q4::row_bytes(q4::T_Q3_K, n_in));
    for (int64_t nr : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(7), int64_t(13), int64_t(37)}) {
        const auto raw = make_quant_matrix(q4::T_Q3_K, n_in, nr, rng, /*misalign=*/5);
        cpu::wmat_view w{raw.data() + 5, q4::T_Q3_K, n_in, nr, rb, nullptr};

        for (int64_t T : {int64_t(1), int64_t(5)}) {
            std::vector<float> X(static_cast<size_t>(T * n_in));
            for (float & v : X) v = rng.normal() * 0.5f;

            std::vector<float> y_gen(static_cast<size_t>(T * nr), 0.0f);
            cpu::matmul(gen, nullptr, w, X.data(), n_in, T, y_gen.data(), nr);

            std::vector<float> y_ref(static_cast<size_t>(T * nr), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < nr; ++r) {
                    y_ref[static_cast<size_t>(t * nr + r)] = q4::dot_row_f32(
                        q4::T_Q3_K, static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r) * rb,
                        X.data() + t * n_in, n_in);
                }
            }
            const double cos = cosine_sim(y_gen.data(), y_ref.data(), y_gen.size());
            require(cos > 0.999, "Q3_K cosine vs dot_row_f32 too low: " + std::to_string(cos));

            if (avx2 != nullptr) {
                std::vector<float> y_a2(static_cast<size_t>(T * nr), 0.0f);
                cpu::matmul(*avx2, nullptr, w, X.data(), n_in, T, y_a2.data(), nr);
                // Also verify vec_dot matches multi-row GEMV bit-for-bit on every row.
                cpu::act_rows ar;
                ar.set(*avx2, cpu::act_format::q8_256, X.data(), n_in, T, n_in);
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t r = 0; r < nr; ++r) {
                        const size_t idx = static_cast<size_t>(t * nr + r);
                        require(same_bits(y_gen[idx], y_a2[idx]), "AVX2 multi-row Q3_K != generic");
                        const float vd = cpu::vec_dot(*avx2, wt::Q3_K,
                                                      static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r) * rb,
                                                      ar.row(t), n_in);
                        require(same_bits(y_a2[idx], vd), "AVX2 multi-row Q3_K GEMV != vec_dot");
                    }
                }
            }
            if (a512 != nullptr) {
                std::vector<float> y_a5(static_cast<size_t>(T * nr), 0.0f);
                cpu::matmul(*a512, nullptr, w, X.data(), n_in, T, y_a5.data(), nr);
                for (size_t i = 0; i < y_gen.size(); ++i) {
                    require(same_bits(y_gen[i], y_a5[i]), "AVX-512 Q3_K != generic");
                }
            }
        }
    }
    std::cout << "  PASS #2136 AVX2 multi-row Q3_K (nr=1,2,3,4,7,13,37; T=1,5) bit-exact vs generic & FP32 parity\n";
}

// ===============================================================================================================
// 3. #1891: no-VBMI avx512bw IQ3_S parity vs generic & AVX2 (graceful fallback if no AVX-512BW)

void test_1891_no_vbmi_avx512bw_iq3_s() {
    Rng          rng(18910411ULL);
    const auto & gen  = *cpu::lane_for(cpu::isa::generic);
    const auto * avx2 = cpu::lane_for(cpu::isa::avx2);
    const auto * a512 = cpu::lane_for(cpu::isa::avx512);

    const int64_t n_in = 1024;
    const int64_t nr   = 35;
    const size_t  rb   = static_cast<size_t>(q4::row_bytes(q4::T_IQ3_S, n_in));
    const auto    raw  = make_quant_matrix(q4::T_IQ3_S, n_in, nr, rng, /*misalign=*/1);
    cpu::wmat_view w{raw.data() + 1, q4::T_IQ3_S, n_in, nr, rb, nullptr};

    for (int64_t T : {int64_t(1), int64_t(6)}) {
        std::vector<float> X(static_cast<size_t>(T * n_in));
        for (float & v : X) v = rng.normal() * 0.45f;

        std::vector<float> y_gen(static_cast<size_t>(T * nr), 0.0f);
        cpu::matmul(gen, nullptr, w, X.data(), n_in, T, y_gen.data(), nr);

        std::vector<float> y_ref(static_cast<size_t>(T * nr), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < nr; ++r) {
                y_ref[static_cast<size_t>(t * nr + r)] = q4::dot_row_f32(
                    q4::T_IQ3_S, static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r) * rb,
                    X.data() + t * n_in, n_in);
            }
        }
        require(cosine_sim(y_gen.data(), y_ref.data(), y_gen.size()) > 0.999, "IQ3_S generic vs dot_row_f32");

        if (avx2 != nullptr) {
            std::vector<float> y_a2(static_cast<size_t>(T * nr), 0.0f);
            cpu::matmul(*avx2, nullptr, w, X.data(), n_in, T, y_a2.data(), nr);
            for (size_t i = 0; i < y_gen.size(); ++i) {
                require(same_bits(y_gen[i], y_a2[i]), "IQ3_S AVX2 != generic");
            }
        }

        if (a512 != nullptr) {
            require(a512->from_isa[wt::IQ3_S], "AVX-512BW lane must register no-VBMI IQ3_S kernel");
            std::vector<float> y_a5(static_cast<size_t>(T * nr), 0.0f);
            cpu::matmul(*a512, nullptr, w, X.data(), n_in, T, y_a5.data(), nr);
            cpu::act_rows ar;
            ar.set(*a512, cpu::act_format::q8_256, X.data(), n_in, T, n_in);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < nr; ++r) {
                    const size_t idx = static_cast<size_t>(t * nr + r);
                    require(same_bits(y_gen[idx], y_a5[idx]), "IQ3_S no-VBMI AVX-512BW != generic");
                    const float vd = cpu::vec_dot(*a512, wt::IQ3_S,
                                                  static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r) * rb,
                                                  ar.row(t), n_in);
                    require(same_bits(y_a5[idx], vd), "IQ3_S no-VBMI AVX-512BW gemm != vec_dot");
                }
            }
        }
    }
    std::cout << "  PASS #1891 no-VBMI avx512bw IQ3_S ("
              << (a512 != nullptr ? "native AVX-512BW verified bit-exact" : "host lacks AVX-512BW, fallback verified")
              << ")\n";
}

// ===============================================================================================================
// 4. #1957: <= 8-core physical worker default selection

void test_1957_physical_worker_default() {
    // 2c/4t, 4c/8t, 6c/12t, 8c/16t -> exact physical cores (no HT oversubscription!)
    for (int phys : {1, 2, 4, 6, 8}) {
        cpu::WorkerDefaultInput in{};
        in.physical_cores = phys;
        in.logical_cpus   = phys * 2;
        require(cpu::select_default_worker_threads(in) == phys,
                "<= 8-core default must equal physical core count " + std::to_string(phys));
        require(cpu::select_hybrid_worker_threads(phys, phys * 2, 0, 0, 16) == phys,
                "<= 8-core hybrid worker default must equal physical core count " + std::to_string(phys));
    }
    // > 8 physical cores (e.g. 16c/32t, 22c/44t) -> physical cores (never logical HTs), hybrid capped at max_cap
    {
        cpu::WorkerDefaultInput in{};
        in.physical_cores = 22;
        in.logical_cpus   = 44;
        require(cpu::select_default_worker_threads(in) == 22, "22c/44t default must pick 22 physical cores");
        require(cpu::select_hybrid_worker_threads(22, 44, 0, 0, 16) == 16, "22c/44t hybrid default capped to 16");
    }
    // Precedence: explicit CLI > env > calibrated > physical default
    {
        cpu::WorkerDefaultInput in{};
        in.physical_cores   = 8;
        in.logical_cpus     = 16;
        in.calibrated       = 6;
        require(cpu::select_default_worker_threads(in) == 6, "calibrated overrides physical default");
        in.env_threads = 5;
        require(cpu::select_default_worker_threads(in) == 5, "env overrides calibrated");
        in.explicit_threads = 3;
        require(cpu::select_default_worker_threads(in) == 3, "explicit CLI overrides env");
    }
    // Live host check: must be >= 1 and <= logical CPUs.
    const int live = cpu::resolve_default_worker_threads(0, 0);
    require(live >= 1 && live <= q4::physical_core_count(), "live default worker count bounded cleanly");
    std::cout << "  PASS #1957 <= 8-core physical worker default (2c/4c/6c/8c/22c + CLI/env precedence)\n";
}

// ===============================================================================================================
// 5. #2073: repeatable cache-off CPU bit-exact determinism across thread counts (1, 4, 8)

void test_2073_repeatable_cache_off_determinism() {
    cpu::ScopedCpuRepeatableMode guard(true);
    require(cpu::cpu_repeatable_mode_enabled(), "ScopedCpuRepeatableMode(true) must enable repeatable mode");

    Rng             rng(20730411ULL);
    const auto &    ln = cpu::default_lane();
    q4::thread_pool pool1(1), pool4(4), pool8(8);

    // (a) matmul determinism across threads = 1, 4, 8 and repeated calls (cache-off)
    {
        const int64_t n_in = 512, n_out = 97, T = 9;
        const size_t  rb  = static_cast<size_t>(q4::row_bytes(q4::T_Q3_K, n_in));
        const auto    raw = make_quant_matrix(q4::T_Q3_K, n_in, n_out, rng);
        cpu::wmat_view w{raw.data(), q4::T_Q3_K, n_in, n_out, rb, nullptr};
        std::vector<float> X(static_cast<size_t>(T * n_in));
        for (float & v : X) v = rng.normal() * 0.5f;

        std::vector<float> y1a(static_cast<size_t>(T * n_out)), y1b(static_cast<size_t>(T * n_out));
        std::vector<float> y4(static_cast<size_t>(T * n_out)), y8(static_cast<size_t>(T * n_out));
        cpu::matmul(ln, &pool1, w, X.data(), n_in, T, y1a.data(), n_out);
        cpu::matmul(ln, &pool1, w, X.data(), n_in, T, y1b.data(), n_out);
        cpu::matmul(ln, &pool4, w, X.data(), n_in, T, y4.data(), n_out);
        cpu::matmul(ln, &pool8, w, X.data(), n_in, T, y8.data(), n_out);
        for (size_t i = 0; i < y1a.size(); ++i) {
            require(same_bits(y1a[i], y1b[i]), "repeatable matmul repeat run differed");
            require(same_bits(y1a[i], y4[i]), "repeatable matmul threads=1 vs threads=4 differed");
            require(same_bits(y1a[i], y8[i]), "repeatable matmul threads=1 vs threads=8 differed");
        }
    }

    // (b) hybrid_gemm determinism across threads = 1, 4, 8 on IQ2_XXS
    {
        const int64_t n_in = 512, n_out = 65, T = 7;
        const size_t  rb  = static_cast<size_t>(q4::row_bytes(q4::T_IQ2_XXS, n_in));
        const auto    raw = make_quant_matrix(q4::T_IQ2_XXS, n_in, n_out, rng);
        cpu::wmat_view w{raw.data(), q4::T_IQ2_XXS, n_in, n_out, rb, nullptr};
        std::vector<float> X(static_cast<size_t>(T * n_in));
        for (float & v : X) v = rng.normal() * 0.5f;

        std::vector<float> y1(static_cast<size_t>(T * n_out)), y4(static_cast<size_t>(T * n_out)),
            y8(static_cast<size_t>(T * n_out));
        cpu::hybrid_gemm(w, X.data(), n_in, T, y1.data(), n_out, &pool1);
        cpu::hybrid_gemm(w, X.data(), n_in, T, y4.data(), n_out, &pool4);
        cpu::hybrid_gemm(w, X.data(), n_in, T, y8.data(), n_out, &pool8);
        for (size_t i = 0; i < y1.size(); ++i) {
            require(same_bits(y1[i], y4[i]) && same_bits(y1[i], y8[i]),
                    "repeatable hybrid_gemm differed across thread counts 1/4/8");
        }
    }

    // (c) moe_ffn determinism across threads = 1, 4, 8 (canonical expert order + cache-off scratch)
    {
        const int64_t D = 256, F = 256, E = 4, N = 5;
        const int     k = 2;
        const size_t  rb_gu = static_cast<size_t>(q4::row_bytes(q4::T_Q4_K, D));
        const size_t  rb_dn = static_cast<size_t>(q4::row_bytes(q4::T_IQ3_S, F));
        std::vector<std::vector<uint8_t>> gu_mem(static_cast<size_t>(E)), dn_mem(static_cast<size_t>(E));
        std::vector<cpu::wmat_view>       gu_v(static_cast<size_t>(E)), dn_v(static_cast<size_t>(E));
        for (int64_t e = 0; e < E; ++e) {
            gu_mem[static_cast<size_t>(e)] = make_quant_matrix(q4::T_Q4_K, D, 2 * F, rng);
            dn_mem[static_cast<size_t>(e)] = make_quant_matrix(q4::T_IQ3_S, F, D, rng);
            gu_v[static_cast<size_t>(e)]   = {gu_mem[static_cast<size_t>(e)].data(), q4::T_Q4_K, D, 2 * F, rb_gu, nullptr};
            dn_v[static_cast<size_t>(e)]   = {dn_mem[static_cast<size_t>(e)].data(), q4::T_IQ3_S, F, D, rb_dn, nullptr};
        }
        cpu::moe_weights mw{};
        mw.n_embd   = D;
        mw.n_ff     = F;
        mw.n_expert = E;
        mw.gate_up  = gu_v.data();
        mw.down     = dn_v.data();

        std::vector<float>   X(static_cast<size_t>(N * D));
        for (float & v : X) v = rng.normal() * 0.3f;
        std::vector<int32_t> ids = {3, 1, 0, 2, 1, 3, 2, 0, 3, 0};
        std::vector<float>   wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f, 0.55f, 0.45f};

        std::vector<float> o1(static_cast<size_t>(N * D)), o4(static_cast<size_t>(N * D)),
            o8(static_cast<size_t>(N * D));
        cpu::moe_ffn(ln, &pool1, mw, X.data(), D, N, ids.data(), wts.data(), k, k, o1.data(), D);
        cpu::moe_ffn(ln, &pool4, mw, X.data(), D, N, ids.data(), wts.data(), k, k, o4.data(), D);
        cpu::moe_ffn(ln, &pool8, mw, X.data(), D, N, ids.data(), wts.data(), k, k, o8.data(), D);
        for (size_t i = 0; i < o1.size(); ++i) {
            require(same_bits(o1[i], o4[i]) && same_bits(o1[i], o8[i]),
                    "repeatable moe_ffn differed across thread counts 1/4/8");
        }
    }

    // (d) deterministic_chunk_ranges and deterministic_reduce_f32 invariants
    {
        const auto chunks = cpu::deterministic_chunk_ranges(100, 32);
        require(chunks.size() == 4 && chunks[0].begin == 0 && chunks[0].end == 32 &&
                    chunks[3].begin == 96 && chunks[3].end == 100,
                "deterministic_chunk_ranges partitioning mismatch");
        std::vector<float> vals(137);
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = std::sin(static_cast<float>(i + 1) * 0.13f);
        const float r1 = cpu::deterministic_reduce_f32(vals.data(), static_cast<int64_t>(vals.size()));
        const float r2 = cpu::deterministic_reduce_f32(vals.data(), static_cast<int64_t>(vals.size()));
        require(same_bits(r1, r2), "deterministic_reduce_f32 not bit-identical");
    }
    std::cout << "  PASS #2073 repeatable cache-off CPU bit-exact determinism (threads=1 vs 4 vs 8)\n";
}

// ===============================================================================================================
// 6. #1931: MAYA_DS4_ENGRAM_PIN_THREADS parsing & parallel prefault correctness

void test_1931_engram_pin_threads() {
    using namespace maya::exec;

    // Parsing & clamping to physical cores
    {
        const auto p_unset = resolve_engram_pin_policy(nullptr, 8);
        require(!p_unset.enabled && p_unset.effective_threads == 0, "unset must stay disabled (0-RAM default)");

        const auto p_zero = resolve_engram_pin_policy("0", 8);
        require(!p_zero.enabled && p_zero.effective_threads == 0 && p_zero.requested_threads == 0,
                "0 must disable pinning");

        const auto p_off = resolve_engram_pin_policy("off", 8);
        require(!p_off.enabled && p_off.effective_threads == 0, "off must disable pinning");

        const auto p_bad = resolve_engram_pin_policy("not_a_number", 8);
        require(!p_bad.enabled && p_bad.effective_threads == 0, "invalid string must fail closed to 0");

        const auto p_neg = resolve_engram_pin_policy("-4", 8);
        require(!p_neg.enabled && p_neg.effective_threads == 0, "negative value must fail closed to 0");

        const auto p_one = resolve_engram_pin_policy("1", 8);
        require(p_one.enabled && p_one.effective_threads == 1, "1 must enable single-thread prefault");

        const auto p_four = resolve_engram_pin_policy("4", 8);
        require(p_four.enabled && p_four.effective_threads == 4, "4 on 8-core must pick 4");

        const auto p_over = resolve_engram_pin_policy("64", 6);
        require(p_over.enabled && p_over.effective_threads == 6, "64 on 6-core must clamp to 6 physical cores");

        const auto p_auto = resolve_engram_pin_policy("auto", 22);
        require(p_auto.enabled && p_auto.effective_threads == 8, "auto on 22-core must bound cleanly to 8");
    }

    // Parallel byte prefault: exact pages/bytes and thread-count-independent checksum (1 vs 4 vs 8 threads)
    {
        const size_t         bytes = 2u * 1024u * 1024u + 137u;
        std::vector<uint8_t> buf(bytes);
        for (size_t i = 0; i < bytes; ++i) {
            buf[i] = static_cast<uint8_t>((i * 31u + 17u) & 0xFFu);
        }
        const auto s0 = prefault_engram_bytes(buf.data(), buf.size(), 0);
        require(s0.pages_touched == 0 && s0.threads_used == 0, "0 threads must not touch pages");

        const auto s1 = prefault_engram_bytes(buf.data(), buf.size(), 1);
        const auto s4 = prefault_engram_bytes(buf.data(), buf.size(), 4);
        const auto s8 = prefault_engram_bytes(buf.data(), buf.size(), 8);
        const size_t expected_pages = (bytes + 4095u) / 4096u;
        require(s1.pages_touched == expected_pages && s4.pages_touched == expected_pages &&
                    s8.pages_touched == expected_pages,
                "prefault page count mismatch");
        require(s1.checksum == s4.checksum && s1.checksum == s8.checksum,
                "prefault checksum differed across thread counts 1/4/8");
        require(s1.threads_used == 1 && s4.threads_used == 4 && s8.threads_used == 8,
                "prefault worker count mismatch");
    }

    // Bounded-LRU Reader warming
    {
        constexpr uint64_t   n_rows = 128u;
        constexpr uint32_t   values = 64u;
        constexpr uint32_t   enc    = values;
        std::vector<uint8_t> table(static_cast<size_t>(n_rows * enc), 0x3Cu);
        maya::side::table_desc desc{};
        desc.struct_size = sizeof(desc);
        desc.kind        = 1u;
        desc.type        = static_cast<uint32_t>(maya::side::row_int8);
        desc.rows        = n_rows;
        desc.values      = values;
        desc.encoded     = enc;
        desc.scale       = 1.0f;

        maya::side::Reader reader(desc, maya::side::memory_source(table.data(), table.size()),
                                  /*cache_bytes=*/64u * enc);
        const auto st = prefault_engram_reader(reader, 4);
        require(st.rows_warmed == 64u && reader.resident_bytes() == 64u * enc,
                "prefault_engram_reader must warm up to bounded LRU capacity");
        require(reader.check().empty(), "Reader invariants failed after prefault");
    }
    std::cout << "  PASS #1931 MAYA_DS4_ENGRAM_PIN_THREADS parsing, clamping & parallel prefault correctness\n";
}

}  // namespace

int main() {
    try {
        std::cout << "=== H41l CPU SIMD, Schedule Policy & Engram Pin Verification ===\n";
        test_2007_hybrid_gemm_iq2_iq1();
        test_2136_avx2_multirow_q3_k();
        test_1891_no_vbmi_avx512bw_iq3_s();
        test_1957_physical_worker_default();
        test_2073_repeatable_cache_off_determinism();
        test_1931_engram_pin_threads();
        std::cout << "ALL H41l CPU SIMD / SCHEDULE / ENGRAM CHECKS PASSED\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
