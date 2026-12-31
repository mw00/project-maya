// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/CPU_LANE.md
//
// Standalone CPU SIMD (generic / AVX2 / AVX-512) hybrid-lane parity & edge-case
// suite (Task #10): covers all 17 quantized & floating-point weight formats used
// across the 6 in-scope models, verifying:
//   - Subnormal & extreme-value safety (zero NaNs/Infs, finite parity)
//   - Unaligned weight/activation pointers & odd-stride / odd-batch tiling
//   - Bit-identical matmul vs per-token matvec and 1-thread vs N-thread parity
//   - Cross-ISA parity (AVX2 & AVX-512 vs generic scalar lane + FP32 reference)
//   - MoE FFN parity for both split gate/up and merged gate_up layouts

#include "cpu/q4_cpu.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <cfloat>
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

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_cpu_simd_parity FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

const uint32_t kAllTypes[] = {
    wt::F32, wt::F16, wt::BF16, wt::Q8_0, wt::Q5_1, wt::IQ4_NL,
    wt::Q4_K, wt::Q5_K, wt::Q6_K, wt::IQ4_XS, wt::IQ3_XXS, wt::IQ3_S,
    wt::IQ2_XXS, wt::IQ2_XS, wt::IQ2_S, wt::IQ1_S, wt::IQ1_M,
};

void put16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

std::vector<uint8_t> make_matrix(uint32_t t, int64_t n_in, int64_t n_out, Rng &rng, size_t pad_prefix = 0) {
    const size_t rb = static_cast<size_t>(q4::row_bytes(t, n_in));
    std::vector<uint8_t> m(pad_prefix + rb * static_cast<size_t>(n_out), 0xA5);
    uint8_t *base = m.data() + pad_prefix;
    if (t == wt::F32 || t == wt::F16 || t == wt::BF16) {
        std::vector<float> v(static_cast<size_t>(n_in));
        for (int64_t r = 0; r < n_out; ++r) {
            for (float &x : v) x = rng.normal() * 0.1f;
            q4::quantize_row(t, v.data(), base + rb * static_cast<size_t>(r), n_in);
        }
        return m;
    }
    for (size_t i = 0; i < rb * static_cast<size_t>(n_out); i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(base + i, &v, std::min<size_t>(8, rb * static_cast<size_t>(n_out) - i));
    }
    const q4::type_info *ti = q4::get_type_info(t);
    const uint16_t d = q4::fp32_to_fp16(0.005f);
    for (size_t b = 0; b < (rb * static_cast<size_t>(n_out)) / static_cast<size_t>(ti->bytes); ++b) {
        uint8_t *p = base + b * static_cast<size_t>(ti->bytes);
        if (t == wt::Q6_K) {
            put16(p + 208, d);
        } else if (t == wt::IQ1_M) {
            for (int i = 0; i < 4; ++i) {
                p[48 + 2 * i + 1] = static_cast<uint8_t>((p[48 + 2 * i + 1] & 0x0F) | (((d >> (4 * i)) & 0xF) << 4));
            }
        } else {
            put16(p, d);
            if (t == wt::Q4_K || t == wt::Q5_K || t == wt::Q5_1) put16(p + 2, d);
        }
    }
    return m;
}

float ref_dot(const float *a, const float *b, int64_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return (na == 0.0 && nb == 0.0) ? 1.0 : 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void assert_all_finite(const std::vector<float> &v, const std::string &ctx) {
    for (size_t i = 0; i < v.size(); ++i) {
        require(std::isfinite(v[i]), ctx + ": non-finite output at index " + std::to_string(i));
    }
}

}  // namespace

int main() {
    try {
        const auto lanes = cpu::available_lanes();
        require(!lanes.empty(), "at least generic CPU lane must be available");
        const cpu::lane *gen = cpu::lane_for(cpu::isa::generic);
        require(gen != nullptr, "generic lane missing");

        q4::thread_pool pool(4, q4::numa::mode::off);
        std::cout << "q4_test_cpu_simd_parity: lanes =";
        for (const cpu::lane *l : lanes) std::cout << " " << cpu::lane_name(*l);
        std::cout << "\n";

        Rng rng(20261224ull);

        // 1. Subnormal, alignment, odd-stride, odd-batch, multi-thread & cross-ISA parity across all 17 types.
        const int64_t n_in  = 512;  // 2x super-block (256)
        const int64_t n_out = 37;   // deliberately odd non-multiple of 8/16
        const int64_t T     = 13;   // odd batch size
        const int64_t xs    = n_in + 5;   // odd unaligned activation stride
        const int64_t ys    = n_out + 7;  // odd output stride

        std::vector<float> X(static_cast<size_t>(T * xs), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            float *row = X.data() + t * xs;
            for (int64_t i = 0; i < n_in; ++i) {
                if (t == 0) {
                    // Subnormal & zero stress row
                    const int m = static_cast<int>(i % 7);
                    row[i] = (m == 0) ? 0.0f
                           : (m == 1) ? -0.0f
                           : (m == 2) ? (FLT_MIN * 0.25f)
                           : (m == 3) ? (-FLT_MIN * 0.125f)
                           : (m == 4) ? 1e-42f
                           : (m == 5) ? -1e-40f
                                      : rng.normal() * 1e-3f;
                } else {
                    row[i] = rng.normal() * (t == 1 ? 10.0f : 0.75f);
                }
            }
        }

        for (uint32_t t : kAllTypes) {
            const std::string tname = q4::type_name(t);
            const size_t rb = static_cast<size_t>(q4::row_bytes(t, n_in));
            // Deliberately misalign weight pointer by 3 bytes (non-32/64B aligned).
            const size_t misalign = (t == wt::F32) ? 0u : 3u;
            const auto raw = make_matrix(t, n_in, n_out, rng, misalign);
            const cpu::wmat_view w{raw.data() + misalign, t, n_in, n_out, rb};

            // Generic reference outputs (1-thread matvec per token).
            std::vector<float> gen_ref(static_cast<size_t>(T * n_out), 0.0f);
            for (int64_t tok = 0; tok < T; ++tok) {
                cpu::matvec(*gen, nullptr, w, X.data() + tok * xs, gen_ref.data() + tok * n_out);
            }
            assert_all_finite(gen_ref, tname + " generic");

            // Scalar FP32 dequantize_row + ref_dot for F32/F16/BF16 exact check and quant cosine check.
            std::vector<float> fp32_ref(static_cast<size_t>(n_out));
            std::vector<float> dq(static_cast<size_t>(n_in));
            for (int64_t r = 0; r < n_out; ++r) {
                q4::dequantize_row(t, raw.data() + misalign + r * rb, dq.data(), n_in);
                fp32_ref[static_cast<size_t>(r)] = ref_dot(dq.data(), X.data() + 2 * xs, n_in);
            }

            for (const cpu::lane *ln : lanes) {
                const std::string lname = cpu::isa_name(ln->level);
                std::vector<float> y_mm(static_cast<size_t>(T * ys), -999.0f);
                cpu::matmul(*ln, &pool, w, X.data(), xs, T, y_mm.data(), ys);

                std::vector<float> y_mv1(static_cast<size_t>(n_out));
                std::vector<float> y_mvN(static_cast<size_t>(n_out));

                for (int64_t tok = 0; tok < T; ++tok) {
                    cpu::matvec(*ln, nullptr, w, X.data() + tok * xs, y_mv1.data());
                    cpu::matvec(*ln, &pool, w, X.data() + tok * xs, y_mvN.data());
                    assert_all_finite(y_mv1, tname + "/" + lname);

                    // 1-thread vs N-thread must be bit-identical.
                    require(std::memcmp(y_mv1.data(), y_mvN.data(), static_cast<size_t>(n_out) * sizeof(float)) == 0,
                            tname + "/" + lname + ": 1t vs 4t matvec not bit-identical");

                    // matmul row must be bit-identical to per-token matvec.
                    const float *mm_row = y_mm.data() + tok * ys;
                    require(std::memcmp(y_mv1.data(), mm_row, static_cast<size_t>(n_out) * sizeof(float)) == 0,
                            tname + "/" + lname + ": matmul vs matvec not bit-identical at tok=" + std::to_string(tok));

                    // Cross-ISA parity vs generic lane.
                    const float *g_row = gen_ref.data() + tok * n_out;
                    if (t == wt::F32 || t == wt::F16 || t == wt::BF16) {
                        require(std::memcmp(y_mv1.data(), g_row, static_cast<size_t>(n_out) * sizeof(float)) == 0,
                                tname + "/" + lname + ": float type must match generic bit-for-bit");
                        if (tok == 2) {
                            require(std::memcmp(y_mv1.data(), fp32_ref.data(), static_cast<size_t>(n_out) * sizeof(float)) == 0,
                                    tname + "/" + lname + ": float type must match scalar FP32 ref bit-for-bit");
                        }
                    } else {
                        double max_diff = 0.0, max_mag = 1e-6;
                        for (int64_t r = 0; r < n_out; ++r) {
                            max_diff = std::max(max_diff, std::fabs(static_cast<double>(y_mv1[r]) - g_row[r]));
                            max_mag  = std::max(max_mag, std::fabs(static_cast<double>(g_row[r])));
                        }
                        require(max_diff <= 1e-4 * max_mag + 1e-6,
                                tname + "/" + lname + ": cross-ISA drift vs generic: max_diff=" + std::to_string(max_diff));
                    }
                }

                // Quantized token 2 cosine similarity vs scalar dequantize_row + ref_dot.
                const double cos_ref = cosine_sim(y_mm.data() + 2 * ys, fp32_ref.data(), static_cast<size_t>(n_out));
                require(cos_ref >= 0.999,
                        tname + "/" + lname + ": cosine vs scalar FP32 ref = " + std::to_string(cos_ref));
            }
        }
        std::cout << "  PASS all 17 quant/float types: subnormals, unaligned/odd-stride, 1t==4t, matmul==matvec, cross-ISA\n";

        // 2. MoE FFN parity across split gate/up and merged gate_up layouts for odd multi-token batches.
        for (bool merged_gu : {false, true}) {
            const int64_t D = 256, F = 256, E = 8, k = 3, NT = 7;
            std::vector<std::vector<uint8_t>> own;
            std::vector<cpu::wmat_view> gate, up, gate_up, down;
            auto add_mat = [&](uint32_t t, int64_t ni, int64_t no) {
                own.push_back(make_matrix(t, ni, no, rng, 0));
                return cpu::wmat_view{own.back().data(), t, ni, no, static_cast<size_t>(q4::row_bytes(t, ni))};
            };
            for (int64_t e = 0; e < E; ++e) {
                if (merged_gu) {
                    gate_up.push_back(add_mat(wt::Q4_K, D, 2 * F));
                } else {
                    gate.push_back(add_mat(wt::IQ2_XXS, D, F));
                    up.push_back(add_mat(wt::IQ2_XXS, D, F));
                }
                down.push_back(add_mat(wt::Q6_K, F, D));
            }
            cpu::moe_weights mw{};
            mw.n_embd   = D;
            mw.n_ff     = F;
            mw.n_expert = E;
            mw.gate     = merged_gu ? nullptr : gate.data();
            mw.up       = merged_gu ? nullptr : up.data();
            mw.gate_up  = merged_gu ? gate_up.data() : nullptr;
            mw.down     = down.data();
            mw.n_ff_sh  = F;
            mw.sh_gate  = add_mat(wt::Q5_K, D, F);
            mw.sh_up    = add_mat(wt::Q5_K, D, F);
            mw.sh_down  = add_mat(wt::Q5_K, F, D);
            mw.sh_gate_inp = add_mat(wt::F32, D, 1);

            std::vector<float> x_moe(static_cast<size_t>(NT * D));
            for (float &v : x_moe) v = rng.normal() * 0.5f;
            std::vector<int32_t> ids(static_cast<size_t>(NT * k));
            std::vector<float> ws(static_cast<size_t>(NT * k), 1.0f / k);
            for (int64_t tok = 0; tok < NT; ++tok) {
                for (int64_t j = 0; j < k; ++j) ids[static_cast<size_t>(tok * k + j)] = static_cast<int32_t>((tok + j * 2) % E);
            }

            std::vector<float> ref_out(static_cast<size_t>(NT * D));
            cpu::moe_ffn(*gen, nullptr, mw, x_moe.data(), D, NT, ids.data(), ws.data(), k, k, ref_out.data(), D);
            assert_all_finite(ref_out, "moe generic");

            for (const cpu::lane *ln : lanes) {
                std::vector<float> out_1t(static_cast<size_t>(NT * D));
                std::vector<float> out_4t(static_cast<size_t>(NT * D));
                cpu::moe_ffn(*ln, nullptr, mw, x_moe.data(), D, NT, ids.data(), ws.data(), k, k, out_1t.data(), D);
                cpu::moe_ffn(*ln, &pool, mw, x_moe.data(), D, NT, ids.data(), ws.data(), k, k, out_4t.data(), D);
                require(std::memcmp(out_1t.data(), out_4t.data(), out_1t.size() * sizeof(float)) == 0,
                        std::string("moe_ffn 1t vs 4t mismatch on ") + cpu::isa_name(ln->level));
                const double cos_g = cosine_sim(out_1t.data(), ref_out.data(), ref_out.size());
                require(cos_g >= 0.999999,
                        std::string("moe_ffn cross-ISA drift on ") + cpu::isa_name(ln->level) +
                            ": cos=" + std::to_string(cos_g));
            }
        }
        std::cout << "  PASS MoE FFN parity (split gate/up & merged gate_up, 1t==4t, cross-ISA cos>=0.999999)\n";
        std::cout << "q4_test_cpu_simd_parity: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
