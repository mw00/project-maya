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
#include "cpu/q4_cpu_exl3.h"
#include "q4_gguf.h"
#include "q4_os.h"
#include "q4_quant.h"
#include "q4_threads.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/runtime_policy.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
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

        // 3. Specialized EXL3 k2=6/8 mul1 AVX-512 split-K sequential kernel parity on DS4 shapes
        //    (E=5120, FF=2304, T=1, T=4, uneven slices 512/640 cols, exact r=0..15 FMA order).
        {
            auto f32_to_f16 = [](float f) -> uint16_t {
                uint32_t u = 0u;
                std::memcpy(&u, &f, 4u);
                const uint32_t s = (u >> 16) & 0x8000u;
                const uint32_t a = u & 0x7fffffffu;
                if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
                if (a < 0x38800000u) return static_cast<uint16_t>(s);
                const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
                return static_cast<uint16_t>(s | (r >> 13));
            };
            auto mul1_bsum_scalar = [](uint32_t st) -> float {
                const uint32_t x = (st & 0xffffu) * 0x83DCD12Du;
                const uint32_t s = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
                return static_cast<float>(s);
            };
            auto scalar_kslice_mul1_ref = [&](const uint8_t *tr, uint32_t N_tiles, uint32_t k2,
                                              const float *xr, uint32_t x_ld,
                                              float *y_ref, uint32_t y_ld, uint32_t T,
                                              uint32_t ks0, uint32_t ks1,
                                              uint32_t tc0, uint32_t tc1,
                                              bool raw_mul1, bool x_local) {
                constexpr float kInv  = 0.00676727294921875f;  // 0x3bddc000 (mul1 byte-sum scale)
                constexpr float kZero = -3.453125f;            // -510.268... * kInv (mul1 bias)
                const uint32_t W = 4u * k2;
                const size_t row_words = static_cast<size_t>(N_tiles) * W;
                const uint32_t *wbase  = reinterpret_cast<const uint32_t *>(tr);
                const uint32_t span    = tc1 - tc0;
                for (uint32_t m = 0u; m < T; ++m) {
                    std::memset(y_ref + static_cast<size_t>(m) * y_ld, 0,
                                static_cast<size_t>(span) * 16u * sizeof(float));
                }
                float tile_w[256];
                for (uint32_t ks = ks0; ks < ks1; ++ks) {
                    const uint32_t xks = x_local ? (ks - ks0) : ks;
                    for (uint32_t lt = 0u; lt < span; ++lt) {
                        const uint32_t *tw = wbase + static_cast<size_t>(ks) * row_words +
                                             static_cast<size_t>(tc0 + lt) * W;
                        for (uint32_t p = 0u; p < 256u; ++p) {
                            const uint32_t b1   = ((p + 1u) * k2) / 2u + 128u * k2;
                            const uint32_t raw1 = (b1 - 1u) >> 5;
                            const uint32_t raw0 = (b1 - 16u) >> 5;
                            const uint32_t i1   = (raw1 >= W) ? (raw1 - W) : raw1;
                            const uint32_t i0   = (raw0 >= W) ? (raw0 - W) : raw0;
                            const uint32_t sh   = ((raw1 + 1u) << 5) - b1;
                            const uint32_t lane = p >> 3;
                            const uint32_t j    = p & 7u;
                            const uint32_t r_in = ((lane & 3u) << 1) + (j & 1u) + (((j >> 1) & 1u) << 3);
                            const uint32_t c_in = (lane >> 2) + ((j >> 2) << 3);
                            const uint64_t m64  = (static_cast<uint64_t>(tw[i0]) << 32) | static_cast<uint64_t>(tw[i1]);
                            const uint32_t st   = static_cast<uint32_t>((m64 >> sh) & 0xffffu);
                            tile_w[r_in * 16u + c_in] = mul1_bsum_scalar(st);
                        }
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            const float *wf = tile_w + r * 16u;
                            for (uint32_t m = 0u; m < T; ++m) {
                                const float xv = xr[static_cast<size_t>(m) * x_ld + static_cast<size_t>(xks) * 16u + r];
                                float *yp = y_ref + static_cast<size_t>(m) * y_ld + static_cast<size_t>(lt) * 16u;
                                for (uint32_t c = 0u; c < 16u; ++c) yp[c] = std::fmaf(wf[c], xv, yp[c]);
                            }
                        }
                    }
                }
                if (!raw_mul1) {
                    const uint32_t xk0 = x_local ? 0u : (ks0 * 16u);
                    const uint32_t nk  = (ks1 - ks0) * 16u;
                    for (uint32_t m = 0u; m < T; ++m) {
                        float xs = 0.0f;
                        const float *xm = xr + static_cast<size_t>(m) * x_ld + xk0;
                        for (uint32_t k = 0u; k < nk; ++k) xs += xm[k];
                        const float bias = xs * kZero;
                        float *yp = y_ref + static_cast<size_t>(m) * y_ld;
                        for (uint32_t c = 0u; c < span * 16u; ++c) yp[c] = std::fmaf(yp[c], kInv, bias);
                    }
                }
            };

            struct Exl3ShapeCase {
                uint32_t K, N, k2, T, ks0, ks1, tc0, tc1;
                bool     raw_mul1, x_local;
            };
            const Exl3ShapeCase cases[] = {
                // DS4 gate/up (K=5120, N=2304) full & uneven slices (512 & 640 cols)
                {5120u, 2304u, 6u, 1u,  0u, 320u,   0u, 144u, false, false},
                {5120u, 2304u, 8u, 1u,  0u, 320u,   0u, 144u, false, false},
                {5120u, 2304u, 6u, 4u,  0u,  16u,   0u,  32u, true,  true },  // 512-col slice, 256-in split-K
                {5120u, 2304u, 8u, 4u, 16u,  32u,  32u,  72u, true,  true },  // 640-col slice, 256-in split-K
                // DS4 down (K=2304, N=5120) uneven slices & T=1, T=4
                {2304u, 5120u, 6u, 1u,  0u, 144u,   0u, 320u, false, false},
                {2304u, 5120u, 8u, 1u,  0u, 144u,  40u,  80u, false, false},  // 640-col slice
                {2304u, 5120u, 6u, 4u,  8u,  16u,   0u,  32u, true,  false},  // 512-col slice
                {2304u, 5120u, 8u, 4u,  0u,   8u,  32u,  72u, false, false},  // 640-col slice
                // Auxiliary specialized k2=5,7 coverage
                { 256u,  512u, 5u, 4u,  0u,  16u,   0u,  32u, true,  false},
                { 256u,  640u, 7u, 1u,  0u,  16u,   0u,  40u, false, false},
            };
            for (const auto &sc : cases) {
                const uint32_t K_tiles = sc.K / 16u;
                const uint32_t N_tiles = sc.N / 16u;
                const size_t   tr_b    = static_cast<size_t>(K_tiles) * N_tiles * (4u * sc.k2) * sizeof(uint32_t);
                std::vector<uint8_t> tr(tr_b);
                for (size_t i = 0u; i < tr.size(); ++i) tr[i] = static_cast<uint8_t>(rng.next() & 0xffu);
                const uint32_t x_ld = sc.x_local ? ((sc.ks1 - sc.ks0) * 16u) : sc.K;
                std::vector<float> xr(static_cast<size_t>(sc.T) * x_ld);
                for (float &v : xr) v = rng.normal() * 0.25f;
                const uint32_t span_n = (sc.tc1 - sc.tc0) * 16u;
                const uint32_t y_ld   = span_n;
                std::vector<float> y_got(static_cast<size_t>(sc.T) * y_ld, -99.0f);
                std::vector<float> y_ref(static_cast<size_t>(sc.T) * y_ld, 0.0f);

                maya::exl3::trellis_mm_rows_kslice(
                    tr.data(), sc.K, sc.N, sc.k2, /*codebook=*/2u,
                    xr.data(), x_ld, y_got.data(), y_ld, sc.T,
                    sc.ks0, sc.ks1, sc.tc0, sc.tc1, sc.raw_mul1, sc.x_local);
                scalar_kslice_mul1_ref(
                    tr.data(), N_tiles, sc.k2,
                    xr.data(), x_ld, y_ref.data(), y_ld, sc.T,
                    sc.ks0, sc.ks1, sc.tc0, sc.tc1, sc.raw_mul1, sc.x_local);

                float max_abs = 0.0f;
                for (size_t i = 0u; i < y_got.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs(y_got[i] - y_ref[i]));
                }
                const double cos_v = cosine_sim(y_got.data(), y_ref.data(), y_got.size());
                require(cos_v >= 0.9999999 && max_abs < 1e-5f,
                        "EXL3 split-K mul1 parity failed (K=" + std::to_string(sc.K) +
                            " N=" + std::to_string(sc.N) + " k2=" + std::to_string(sc.k2) +
                            " T=" + std::to_string(sc.T) + " max_abs=" + std::to_string(max_abs) +
                            " cos=" + std::to_string(cos_v) + ")");
                // Also verify trellis_mm_nslice full-K entry matches for full-K non-raw cases.
                if (!sc.raw_mul1 && !sc.x_local && sc.ks0 == 0u && sc.ks1 == K_tiles) {
                    std::vector<float> y_ns(static_cast<size_t>(sc.T) * sc.N, 0.0f);
                    maya::exl3::trellis_mm_nslice(
                        tr.data(), sc.K, sc.N, sc.k2, /*codebook=*/2u,
                        xr.data(), y_ns.data(), sc.T, sc.tc0, sc.tc1, sc.N);
                    float ns_diff = 0.0f;
                    for (uint32_t m = 0u; m < sc.T; ++m) {
                        for (uint32_t c = 0u; c < span_n; ++c) {
                            const float a = y_ns[static_cast<size_t>(m) * sc.N + static_cast<size_t>(sc.tc0) * 16u + c];
                            const float b = y_ref[static_cast<size_t>(m) * y_ld + c];
                            ns_diff = std::max(ns_diff, std::fabs(a - b));
                        }
                    }
                    require(ns_diff < 1e-5f,
                            "EXL3 trellis_mm_nslice parity failed (max_abs=" + std::to_string(ns_diff) + ")");
                }
            }
            std::cout << "  PASS EXL3 specialized k2=5,6,7,8 mul1 split-K sequential kernel parity on DS4 shapes & uneven slices (max_abs<1e-5, cos=1.0)\n";

            // 4. Single-batch lock-free Flow DAG eval_exl3_trellis_experts parity & determinism
            //    across 1..8 experts, T=1..4, k2=6 & k2=8, direct vs Exl3NumaColdStore (numa_parts=2).
            maya::exec::CpuRamExpertLane auto_lane(/*n_threads=*/0, /*numa_pin=*/true);
            auto *auto_pool = auto_lane.worker_pool();
            require(auto_pool != nullptr && auto_pool->size() >= 1, "RC1/RC2: auto NUMA ExpertWorkerPool initialized");
            if (auto_pool->numa_nodes() >= 2) {
                require(auto_pool->node_threads(0) + auto_pool->node_threads(1) == auto_pool->size(),
                        "RC1/RC2: ExpertWorkerPool node_threads sums to total pool size");
                require(auto_pool->node_threads(0) >= 1 && auto_pool->node_threads(1) >= 1,
                        "RC1/RC2: ExpertWorkerPool balances threads across both NUMA sockets");
            }
            const int phys_cores = q4::physical_core_count();
            const char *ev_lane  = std::getenv("MAYA_CPU_RAM_LANE_THREADS");
            const char *ev_cpu   = std::getenv("MAYA_CPU_THREADS");
            const bool  has_cap  = (ev_lane && ev_lane[0]) || (ev_cpu && ev_cpu[0]);
            if (!has_cap && phys_cores > 0 && phys_cores <= 64) {
                require(auto_pool->size() == phys_cores,
                        "RC1: auto NUMA ExpertWorkerPool uses all physical cores (" +
                            std::to_string(auto_pool->size()) + " vs " + std::to_string(phys_cores) + ")");
            }

            auto swiglu_ref = [](float g, float u, float lim) -> float {
                if (lim > 0.0f) {
                    if (g > lim) g = lim;
                    if (u > lim) u = lim;
                    if (u < -lim) u = -lim;
                }
                return (g / (1.0f + std::exp(-g))) * u;
            };
            const uint32_t kDagE = 512u, kDagFF = 512u;
            const uint32_t kMaxExp = 8u;
            for (uint32_t k2 : {6u, 8u}) {
                const size_t tr1_b = static_cast<size_t>(kDagE / 16u) * (kDagFF / 16u) * (4u * k2) * sizeof(uint32_t);
                const size_t tr2_b = static_cast<size_t>(kDagFF / 16u) * (kDagE / 16u) * (4u * k2) * sizeof(uint32_t);
                std::vector<std::vector<uint8_t>>  w1_tr(kMaxExp), w3_tr(kMaxExp), w2_tr(kMaxExp);
                std::vector<std::vector<uint16_t>> w1_su(kMaxExp), w1_sv(kMaxExp), w3_su(kMaxExp), w3_sv(kMaxExp),
                    w2_su(kMaxExp), w2_sv(kMaxExp);
                std::vector<maya::exec::Exl3ColdExpertSpec> specs;
                specs.reserve(kMaxExp);
                for (uint32_t e = 0u; e < kMaxExp; ++e) {
                    w1_tr[e].resize(tr1_b); w3_tr[e].resize(tr1_b); w2_tr[e].resize(tr2_b);
                    for (auto &b : w1_tr[e]) b = static_cast<uint8_t>(rng.next() & 0xffu);
                    for (auto &b : w3_tr[e]) b = static_cast<uint8_t>(rng.next() & 0xffu);
                    for (auto &b : w2_tr[e]) b = static_cast<uint8_t>(rng.next() & 0xffu);
                    w1_su[e].resize(kDagE); w1_sv[e].resize(kDagFF);
                    w3_su[e].resize(kDagE); w3_sv[e].resize(kDagFF);
                    w2_su[e].resize(kDagFF); w2_sv[e].resize(kDagE);
                    for (auto &v : w1_su[e]) v = f32_to_f16(rng.normal() * 0.15f);
                    for (auto &v : w1_sv[e]) v = f32_to_f16(rng.normal() * 0.15f);
                    for (auto &v : w3_su[e]) v = f32_to_f16(rng.normal() * 0.15f);
                    for (auto &v : w3_sv[e]) v = f32_to_f16(rng.normal() * 0.15f);
                    for (auto &v : w2_su[e]) v = f32_to_f16(rng.normal() * 0.15f);
                    for (auto &v : w2_sv[e]) v = f32_to_f16(rng.normal() * 0.15f);
                    maya::exec::Exl3ColdExpertSpec sp{};
                    sp.expert_id = e;
                    sp.w1 = {w1_tr[e].data(), w1_su[e].data(), w1_sv[e].data(), kDagE, kDagFF, k2, 2u};
                    sp.w3 = {w3_tr[e].data(), w3_su[e].data(), w3_sv[e].data(), kDagE, kDagFF, k2, 2u};
                    sp.w2 = {w2_tr[e].data(), w2_su[e].data(), w2_sv[e].data(), kDagFF, kDagE, k2, 2u};
                    specs.push_back(sp);
                }

                // Populate a 2-NUMA Exl3NumaColdStore using prepare_numa_arenas + ensure_layer_experts.
                const int n_numa = auto_pool->numa_nodes();
                maya::exec::Exl3NumaColdStore cold_store(/*n_layers=*/1u, kMaxExp, n_numa, /*budget=*/64ull << 20);
                cold_store.prepare_numa_arenas(8ull << 20, 8ull << 20, auto_pool);
                const size_t added = cold_store.ensure_layer_experts(0u, specs, auto_pool, /*release_mmap_pages=*/false);
                require(added == kMaxExp, "EXL3 Flow DAG test: Exl3NumaColdStore populated all 8 experts");

                for (uint32_t T_dag : {1u, 2u, 4u}) {
                    std::vector<float> hx(static_cast<size_t>(T_dag) * kDagE);
                    for (float &v : hx) v = rng.normal() * 0.5f;
                    for (uint32_t n_exp : {1u, 2u, 3u, 4u, 6u, 8u}) {
                        std::vector<maya::exec::Exl3CpuExpertTask> tasks_dir(n_exp), tasks_numa(n_exp);
                        for (uint32_t e = 0u; e < n_exp; ++e) {
                            tasks_dir[e].w1 = specs[e].w1;
                            tasks_dir[e].w3 = specs[e].w3;
                            tasks_dir[e].w2 = specs[e].w2;
                            require(cold_store.lookup_piece(0u, e, 0u, tasks_numa[e].w1) &&
                                        cold_store.lookup_piece(0u, e, 1u, tasks_numa[e].w3) &&
                                        cold_store.lookup_piece(0u, e, 2u, tasks_numa[e].w2),
                                    "EXL3 Flow DAG test: lookup_piece succeeded");
                            for (uint32_t t = 0u; t < T_dag; ++t) {
                                if (((e + t) & 1u) == 0u || T_dag == 1u || t == 0u) {
                                    const float wt = 0.25f + 0.1f * static_cast<float>((e + t) % 5u);
                                    tasks_dir[e].token_weights.emplace_back(t, wt);
                                    tasks_numa[e].token_weights.emplace_back(t, wt);
                                }
                            }
                        }

                        // Scalar reference via trellis_gemm_f32
                        std::vector<float> y_ref(static_cast<size_t>(T_dag) * kDagE, 0.0f);
                        for (uint32_t e = 0u; e < n_exp; ++e) {
                            const auto &tk = tasks_dir[e];
                            const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
                            std::vector<float> gx(static_cast<size_t>(M) * kDagE);
                            for (uint32_t r = 0u; r < M; ++r) {
                                std::memcpy(gx.data() + static_cast<size_t>(r) * kDagE,
                                            hx.data() + static_cast<size_t>(tk.token_weights[r].first) * kDagE,
                                            static_cast<size_t>(kDagE) * sizeof(float));
                            }
                            std::vector<float> g1(static_cast<size_t>(M) * kDagFF), g3(static_cast<size_t>(M) * kDagFF),
                                hh(static_cast<size_t>(M) * kDagFF), y2(static_cast<size_t>(M) * kDagE);
                            maya::exl3::trellis_gemm_f32(tk.w1.trellis, tk.w1.suh, tk.w1.svh, kDagE, kDagFF, k2, 2u,
                                                         gx.data(), kDagE, g1.data(), kDagFF, M);
                            maya::exl3::trellis_gemm_f32(tk.w3.trellis, tk.w3.suh, tk.w3.svh, kDagE, kDagFF, k2, 2u,
                                                         gx.data(), kDagE, g3.data(), kDagFF, M);
                            for (size_t i = 0u; i < hh.size(); ++i) hh[i] = swiglu_ref(g1[i], g3[i], 10.0f);
                            maya::exl3::trellis_gemm_f32(tk.w2.trellis, tk.w2.suh, tk.w2.svh, kDagFF, kDagE, k2, 2u,
                                                         hh.data(), kDagFF, y2.data(), kDagE, M);
                            for (uint32_t r = 0u; r < M; ++r) {
                                float *dst = y_ref.data() + static_cast<size_t>(tk.token_weights[r].first) * kDagE;
                                const float wt = tk.token_weights[r].second;
                                for (uint32_t c = 0u; c < kDagE; ++c) {
                                    dst[c] += wt * y2[static_cast<size_t>(r) * kDagE + c];
                                }
                            }
                        }

                        std::vector<float> y_dir(static_cast<size_t>(T_dag) * kDagE, 0.0f);
                        std::vector<float> y_numa(static_cast<size_t>(T_dag) * kDagE, 0.0f);
                        std::vector<float> y_rep(static_cast<size_t>(T_dag) * kDagE, 0.0f);
                        auto_lane.eval_exl3_trellis_experts(tasks_dir, hx.data(), T_dag, kDagE, kDagFF, 10.0f, y_dir.data());
                        auto_lane.eval_exl3_trellis_experts(tasks_numa, hx.data(), T_dag, kDagE, kDagFF, 10.0f, y_numa.data());
                        auto_lane.eval_exl3_trellis_experts(tasks_numa, hx.data(), T_dag, kDagE, kDagFF, 10.0f, y_rep.data());

                        // Direct vs NUMA-sharded cold store AND repeated runs must be 100% bit-identical!
                        require(std::memcmp(y_dir.data(), y_numa.data(), y_dir.size() * sizeof(float)) == 0,
                                "EXL3 Flow DAG direct vs NUMA cold-store not bit-identical");
                        require(std::memcmp(y_numa.data(), y_rep.data(), y_numa.size() * sizeof(float)) == 0,
                                "EXL3 Flow DAG repeated runs not bit-identical (--repeatable violation)");

                        const double cos_dag = cosine_sim(y_ref.data(), y_numa.data(), y_ref.size());
                        float mx_dag = 0.0f, ymag = 1e-6f;
                        for (size_t i = 0u; i < y_ref.size(); ++i) {
                            mx_dag = std::max(mx_dag, std::fabs(y_ref[i] - y_numa[i]));
                            ymag   = std::max(ymag, std::fabs(y_ref[i]));
                        }
                        require(cos_dag > 0.999999 && mx_dag < 1e-4f * ymag + 1e-5f,
                                "EXL3 Flow DAG parity drift (k2=" + std::to_string(k2) +
                                    " T=" + std::to_string(T_dag) + " n_exp=" + std::to_string(n_exp) +
                                    " cos=" + std::to_string(cos_dag) + " max_abs=" + std::to_string(mx_dag) + ")");
                    }
                }
            }
            std::cout << "  PASS EXL3 single-batch lock-free Flow DAG parity & bit-exact repeatability (1..8 experts, T=1..4, k2=6/8, "
                      << auto_pool->size() << " threads)\n";

            // 5. RC2 host RAM budget reserve tightening check (cap at 16 GiB on 247/256 GiB hosts).
            {
                constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
                auto make_mi = [](uint64_t tot_gib, uint64_t avail_gib) {
                    q4::os::memory_info mi{};
                    mi.ram_total           = tot_gib * kGiB;
                    mi.ram_available       = avail_gib * kGiB;
                    mi.ram_available_known = true;
                    mi.commit.known        = false;
                    return mi;
                };
                // 247 GiB host: reserve capped at 16 GiB (not 247/8 = 30.875 GiB).
                require(maya::policy::compute_unpinned_host_ram_budget(make_mi(247u, 240u)) == 224ull * kGiB,
                        "RC2: 247 GiB host unpinned RAM reserve capped at 16 GiB");
                // 128 GiB host: total/8 == 16 GiB unchanged.
                require(maya::policy::compute_unpinned_host_ram_budget(make_mi(128u, 120u)) == 104ull * kGiB,
                        "RC2: 128 GiB host unpinned RAM reserve stays 16 GiB");
                // 64 GiB host: total/8 == 8 GiB unchanged.
                require(maya::policy::compute_unpinned_host_ram_budget(make_mi(64u, 60u)) == 52ull * kGiB,
                        "RC2: 64 GiB host unpinned RAM reserve stays 8 GiB");
                // 16 GiB host: 4 GiB floor preserved.
                require(maya::policy::compute_unpinned_host_ram_budget(make_mi(16u, 14u)) == 10ull * kGiB,
                        "RC2: 16 GiB host unpinned RAM reserve preserves 4 GiB floor");

                // Exl3NumaColdStore tight dual-NUMA budget & remaining_capacity_bytes check:
                // small budget fitting ~3 of 8 experts must stay <= budget_bytes() without Node 0 starving Node 1.
                const uint32_t kSmallE = 256u, kSmallFF = 256u, kSmallK2 = 6u, kSmallExp = 8u;
                const size_t tr_b = static_cast<size_t>(kSmallE / 16u) * (kSmallFF / 16u) * (4u * kSmallK2) * sizeof(uint32_t);
                const uint64_t one_exp_b = 3ull * (tr_b + static_cast<uint64_t>(kSmallE + kSmallFF) * sizeof(uint16_t));
                std::vector<uint8_t>  st_tr(tr_b, 0x5Au);
                std::vector<uint16_t> st_s(kSmallE, f32_to_f16(0.1f));
                std::vector<maya::exec::Exl3ColdExpertSpec> small_specs(kSmallExp);
                for (uint32_t e = 0u; e < kSmallExp; ++e) {
                    small_specs[e].expert_id = e;
                    small_specs[e].w1 = {st_tr.data(), st_s.data(), st_s.data(), kSmallE, kSmallFF, kSmallK2, 2u};
                    small_specs[e].w3 = {st_tr.data(), st_s.data(), st_s.data(), kSmallE, kSmallFF, kSmallK2, 2u};
                    small_specs[e].w2 = {st_tr.data(), st_s.data(), st_s.data(), kSmallFF, kSmallE, kSmallK2, 2u};
                }
                const uint64_t tight_b = ((one_exp_b * 3ull + 32768ull) / 4096ull) * 4096ull;
                maya::exec::Exl3NumaColdStore tight_store(1u, kSmallExp, auto_pool->numa_nodes(), tight_b);
                require(tight_store.remaining_capacity_bytes() == tight_b,
                        "RC2: fresh Exl3NumaColdStore remaining_capacity_bytes equals budget");
                const uint64_t req_half = (one_exp_b * kSmallExp) / static_cast<uint64_t>(std::max(1, tight_store.numa_parts()));
                tight_store.prepare_numa_arenas(req_half, (tight_store.numa_parts() >= 2) ? req_half : 0ull, auto_pool);
                require(tight_store.used_bytes() <= tight_b && tight_store.remaining_capacity_bytes() > 0ull,
                        "RC2: prepare_numa_arenas clamps to tight budget while keeping pre-allocated arena room visible");
                const size_t n_tight = tight_store.ensure_layer_experts(0u, small_specs, auto_pool, false);
                require(n_tight >= 2u && n_tight < kSmallExp && tight_store.stored_experts() == n_tight &&
                            tight_store.used_bytes() <= tight_b,
                        "RC2: tight dual-NUMA budget populates strict subset cleanly (n_tight=" +
                            std::to_string(n_tight) + ")");
            }
            std::cout << "  PASS RC2 unpinned host RAM budget (16 GiB cap on 247 GiB, exact preservation on <=128 GiB) + tight dual-NUMA cold-store check\n";

            // 6. Synthetic 4-expert DS4 EXL3 (E=5120, FF=2304, k2=6 & k2=8) cold-DRAM microbenchmark.
            const auto live_mi = q4::os::query_memory();
            if (q4::os::usable_ram(live_mi) > (4ull << 30)) {
                constexpr uint32_t kDs4E = 5120u, kDs4FF = 2304u, kPoolExp = 16u;
                const int n_numa = auto_pool->numa_nodes();
                std::vector<float> hx(kDs4E), ho(kDs4E, 0.0f);
                for (float &v : hx) v = rng.normal() * 0.2f;
                for (uint32_t k2 : {6u, 8u}) {
                    const size_t tr1_b = static_cast<size_t>(kDs4E / 16u) * (kDs4FF / 16u) * (4u * k2) * sizeof(uint32_t);
                    const size_t tr2_b = static_cast<size_t>(kDs4FF / 16u) * (kDs4E / 16u) * (4u * k2) * sizeof(uint32_t);
                    const uint64_t one_exp_b = 2ull * tr1_b + tr2_b;
                    std::vector<uint8_t>  src_tr(tr1_b);
                    std::vector<uint16_t> src_su(kDs4E, f32_to_f16(0.1f)), src_sv(kDs4FF, f32_to_f16(0.1f));
                    for (size_t i = 0u; i < src_tr.size(); ++i) src_tr[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
                    maya::exec::Exl3NumaColdStore bench_store(1u, kPoolExp, n_numa, one_exp_b * kPoolExp + (64ull << 20));
                    const uint64_t half_b = (one_exp_b * kPoolExp) / static_cast<uint64_t>(std::max(1, n_numa)) + (8ull << 20);
                    bench_store.prepare_numa_arenas(half_b, (n_numa >= 2) ? half_b : 0ull, auto_pool);
                    std::vector<maya::exec::Exl3ColdExpertSpec> bspecs(kPoolExp);
                    for (uint32_t e = 0u; e < kPoolExp; ++e) {
                        bspecs[e].expert_id = e;
                        bspecs[e].w1 = {src_tr.data(), src_su.data(), src_sv.data(), kDs4E, kDs4FF, k2, 2u};
                        bspecs[e].w3 = {src_tr.data(), src_su.data(), src_sv.data(), kDs4E, kDs4FF, k2, 2u};
                        bspecs[e].w2 = {src_tr.data(), src_sv.data(), src_su.data(), kDs4FF, kDs4E, k2, 2u};
                    }
                    const size_t n_pop = bench_store.ensure_layer_experts(0u, bspecs, auto_pool, false);
                    require(n_pop == kPoolExp, "DS4 synthetic microbench: populated 16-expert cold-DRAM store");

                    std::vector<maya::exec::Exl3CpuExpertTask> btasks(4u);
                    auto fill_batch = [&](uint32_t base_e) {
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t eid = (base_e + j) % kPoolExp;
                            (void) bench_store.lookup_piece(0u, eid, 0u, btasks[j].w1);
                            (void) bench_store.lookup_piece(0u, eid, 1u, btasks[j].w3);
                            (void) bench_store.lookup_piece(0u, eid, 2u, btasks[j].w2);
                            btasks[j].token_weights.assign(1u, {0u, 0.25f});
                        }
                    };
                    // Warmup + 12 rotating cold-DRAM batches (4 distinct experts/batch rotating across 16 experts).
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        fill_batch(w * 4u);
                        std::fill(ho.begin(), ho.end(), 0.0f);
                        auto_lane.eval_exl3_trellis_experts(btasks, hx.data(), 1u, kDs4E, kDs4FF, 10.0f, ho.data());
                    }
                    constexpr uint32_t kIters = 12u;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t it = 0u; it < kIters; ++it) {
                        fill_batch(it * 4u);
                        std::fill(ho.begin(), ho.end(), 0.0f);
                        auto_lane.eval_exl3_trellis_experts(btasks, hx.data(), 1u, kDs4E, kDs4FF, 10.0f, ho.data());
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ms_batch = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
                    const double ms_exp   = ms_batch / 4.0;
                    const double gbps     = (static_cast<double>(4ull * one_exp_b) / 1e9) / (ms_batch / 1e3);
                    require(std::isfinite(ho[0]), "DS4 synthetic microbench output finite");
                    std::cout << "  INFO DS4 EXL3 synthetic 4-expert cold-DRAM microbench (E=5120 FF=2304 k2=" << k2
                              << ", " << auto_pool->size() << "t, numa=" << n_numa << "): "
                              << std::fixed << std::setprecision(3) << ms_batch << " ms/4-exp ("
                              << ms_exp << " ms/cold-exp, " << std::setprecision(1) << gbps << " GB/s)\n";
                }
            }
        }
        std::cout << "q4_test_cpu_simd_parity: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
