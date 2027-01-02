// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
//
// Deterministic CPU parity test for q4::cpu::matmul_prequant and the AVX2
// gemm256_sgn_multirow<T> kernel across all 6 signed 256-value quant types
// (Q3_K, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S) and M = 1, 2, 3, 4, 5, 8, 17.

#include "cpu/q4_cpu.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL line %d: ", __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            ++g_failures;                                                      \
            if (g_failures >= 16) return;                                      \
        }                                                                      \
    } while (0)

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

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

bool same_bits(float a, float b) {
    return f32_bits(a) == f32_bits(b) || (std::isnan(a) && std::isnan(b));
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

std::vector<uint8_t> make_signed_quant_matrix(uint32_t t, int64_t n_in, int64_t n_out, Rng & rng) {
    const size_t          rb = static_cast<size_t>(q4::row_bytes(t, n_in));
    const q4::type_info * ti = q4::get_type_info(t);
    std::vector<uint8_t>  buf(rb * static_cast<size_t>(n_out), 0u);
    for (size_t i = 0; i < buf.size(); i += 8) {
        const uint64_t v = rng.next();
        const size_t   k = (buf.size() - i < 8u) ? (buf.size() - i) : 8u;
        std::memcpy(buf.data() + i, &v, k);
    }
    const size_t bbytes = static_cast<size_t>(ti->bytes);
    const size_t nblks  = buf.size() / bbytes;
    for (size_t b = 0; b < nblks; ++b) {
        uint8_t *      p = buf.data() + b * bbytes;
        const float    s = (b % 13u == 0u) ? 0.0f : ((b % 2u == 0u ? 1.0f : -1.0f) * (0.002f + 0.01f * rng.uniform()));
        const uint16_t d = q4::fp32_to_fp16(s);
        if (t == wt::Q3_K) {
            put16(p + 108, d);
        } else {
            put16(p, d);
        }
    }
    return buf;
}

void check_type_lane(const cpu::lane & ln, const cpu::lane & ref_ln, uint32_t t, q4::thread_pool & pool) {
    constexpr int64_t kBatchM[] = {1, 2, 3, 4, 5, 8, 17};
    constexpr int64_t kRows[]   = {1, 2, 3, 4, 5, 6, 7, 15, 17, 67};
    constexpr int64_t kCols[]   = {256, 768};

    const cpu::act_format fmt = cpu::act_format_of(t);
    CHECK(fmt == cpu::act_format::q8_256, "type %s unexpected act_format", q4::type_name(t));

    Rng rng(0x24760000ull ^ (static_cast<uint64_t>(t) << 16));
    for (int64_t n_in : kCols) {
        for (int64_t n_out : kRows) {
            const std::vector<uint8_t> wbuf = make_signed_quant_matrix(t, n_in, n_out, rng);
            cpu::wmat_view             w{};
            w.data  = wbuf.data();
            w.type  = t;
            w.n_in  = n_in;
            w.n_out = n_out;
            w.rb    = static_cast<size_t>(q4::row_bytes(t, n_in));

            for (int64_t M : kBatchM) {
                const int64_t      xs = n_in + 7;  // non-contiguous input stride
                const int64_t      ys = n_out + 5; // non-contiguous output stride
                std::vector<float> x(static_cast<size_t>(M * xs), 0.0f);
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t k = 0; k < n_in; ++k) {
                        x[static_cast<size_t>(m * xs + k)] = rng.normal() * 0.5f;
                    }
                }

                cpu::act_rows acts;
                acts.set(ln, fmt, x.data(), xs, M, n_in);

                std::vector<float> y_pre(static_cast<size_t>(M * ys), -123.0f);
                std::vector<float> y_pre_mt(static_cast<size_t>(M * ys), -123.0f);
                std::vector<float> y_single(static_cast<size_t>(M * ys), -456.0f);
                std::vector<float> y_ref(static_cast<size_t>(M * ys), -789.0f);

                cpu::matmul_prequant(ln, nullptr, w, acts.rows(), M, y_pre.data(), ys);
                cpu::matmul_prequant(ln, &pool, w, acts.rows(), M, y_pre_mt.data(), ys);

                // Reference 1: single-row matmul (M=1) on the same lane
                for (int64_t m = 0; m < M; ++m) {
                    cpu::matmul(ln, nullptr, w, x.data() + m * xs, xs, 1, y_single.data() + m * ys, ys);
                }

                // Reference 2: generic lane single-row matmul (cross-ISA exact parity)
                for (int64_t m = 0; m < M; ++m) {
                    cpu::matmul(ref_ln, nullptr, w, x.data() + m * xs, xs, 1, y_ref.data() + m * ys, ys);
                }

                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t r = 0; r < n_out; ++r) {
                        const size_t idx = static_cast<size_t>(m * ys + r);
                        CHECK(same_bits(y_pre[idx], y_single[idx]),
                              "%s lane=%s n_in=%lld n_out=%lld M=%lld m=%lld r=%lld prequant=%.8g != single=%.8g",
                              q4::type_name(t), cpu::lane_name(ln).c_str(), (long long) n_in, (long long) n_out,
                              (long long) M, (long long) m, (long long) r, y_pre[idx], y_single[idx]);
                        CHECK(same_bits(y_pre_mt[idx], y_pre[idx]),
                              "%s lane=%s MT mismatch at m=%lld r=%lld", q4::type_name(t), cpu::lane_name(ln).c_str(),
                              (long long) m, (long long) r);
                        CHECK(same_bits(y_pre[idx], y_ref[idx]),
                              "%s lane=%s cross-ISA mismatch vs generic at n_in=%lld n_out=%lld M=%lld m=%lld r=%lld "
                              "(%.8g vs %.8g)",
                              q4::type_name(t), cpu::lane_name(ln).c_str(), (long long) n_in, (long long) n_out,
                              (long long) M, (long long) m, (long long) r, y_pre[idx], y_ref[idx]);
                    }
                    // Also check vec_dot parity for M=1 path directly on the first and last rows
                    if (m == 0) {
                        const float vd0 = cpu::vec_dot(ln, t, wbuf.data(), acts.row(0), n_in);
                        const float vd1 =
                            cpu::vec_dot(ln, t, wbuf.data() + static_cast<size_t>(n_out - 1) * w.rb, acts.row(0), n_in);
                        CHECK(same_bits(y_pre[0], vd0), "%s lane=%s row 0 != vec_dot", q4::type_name(t),
                              cpu::lane_name(ln).c_str());
                        CHECK(same_bits(y_pre[static_cast<size_t>(n_out - 1)], vd1),
                              "%s lane=%s last row != vec_dot", q4::type_name(t), cpu::lane_name(ln).c_str());
                    }
                }
            }
        }
    }
}

void check_error_paths(const cpu::lane & ln) {
    cpu::wmat_view w{};
    w.type  = wt::Q3_K;
    w.n_in  = 256;
    w.n_out = 4;
    w.rb    = static_cast<size_t>(q4::row_bytes(wt::Q3_K, 256));
    std::vector<uint8_t> wbuf(w.rb * 4u, 0u);
    w.data = wbuf.data();

    float y[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    // T <= 0 is a no-op even with null acts
    cpu::matmul_prequant(ln, nullptr, w, nullptr, 0, y, 4);
    CHECK(y[0] == 1.0f && y[3] == 4.0f, "T=0 modified output");

    // Null acts with T > 0 must throw
    bool threw_null = false;
    try {
        cpu::matmul_prequant(ln, nullptr, w, nullptr, 1, y, 4);
    } catch (const std::exception &) {
        threw_null = true;
    }
    CHECK(threw_null, "matmul_prequant(acts=nullptr, T=1) did not throw");

    // T_FITQ must throw
    cpu::wmat_view w_fitq = w;
    w_fitq.type           = q4::T_FITQ;
    cpu::act_row dummy{};
    bool         threw_fitq = false;
    try {
        cpu::matmul_prequant(ln, nullptr, w_fitq, &dummy, 1, y, 4);
    } catch (const std::exception &) {
        threw_fitq = true;
    }
    CHECK(threw_fitq, "matmul_prequant(T_FITQ) did not throw");
}

}  // namespace

int main() {
    const cpu::lane * generic = cpu::lane_for(cpu::isa::generic);
    if (generic == nullptr) {
        std::fprintf(stderr, "FAIL: generic CPU lane unavailable\n");
        return 1;
    }

    const uint32_t kSignedTypes[] = {
        wt::Q3_K, wt::IQ3_XXS, wt::IQ3_S, wt::IQ2_XXS, wt::IQ2_XS, wt::IQ2_S,
    };

    q4::thread_pool pool(4);
    check_error_paths(*generic);

    const std::vector<const cpu::lane *> lanes = cpu::available_lanes();
    bool                                 tested_avx2 = false;
    for (const cpu::lane * ln : lanes) {
        if (ln->level == cpu::isa::avx2) tested_avx2 = true;
        for (uint32_t t : kSignedTypes) {
            check_type_lane(*ln, *generic, t, pool);
            if (g_failures >= 16) break;
        }
        if (g_failures >= 16) break;
    }

    std::printf("test_avx2_prequant_gemm: lanes=%zu avx2_tested=%d failures=%d\n",
                lanes.size(), tested_avx2 ? 1 : 0, g_failures);
    return g_failures == 0 ? 0 : 1;
}
