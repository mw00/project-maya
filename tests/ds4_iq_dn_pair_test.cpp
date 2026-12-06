// tests/ds4_iq_dn_pair_test.cpp - CPU-only unit test for down_kernel PAIR (MAYA_IQ_DN_PAIR) dispatch policy
// and IEEE-754 bit-exact equivalence between RW=2's 16-lane tree and PAIR RW=4's two-accumulator 8-lane tree.
#include "ds4_iq_dn_pair.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

namespace iq = maya::ds4::gguf::iq;

namespace {

void test_env_opt_in() {
    CHECK(!iq::parse_dn_pair_env(nullptr));
    CHECK(!iq::parse_dn_pair_env(""));
    CHECK(!iq::parse_dn_pair_env("0"));
    CHECK(!iq::parse_dn_pair_env("01"));
    CHECK(iq::parse_dn_pair_env("1"));
    CHECK(iq::parse_dn_pair_env("2"));
    CHECK(iq::parse_dn_pair_env("yes"));
}

void test_type_and_ne_gate() {
    constexpr int kIQ2_XXS = 16;
    constexpr int kIQ3_XXS = 18;
    constexpr int kIQ1_S = 19;
    constexpr int kIQ3_S = 21;
    constexpr int kIQ4_XS = 23;
    constexpr int kIQ1_M = 29;

    // IQ3_XXS: active strictly for NE in 2..8
    CHECK(!iq::dn_pair_type_ok(kIQ3_XXS, 1, kIQ3_XXS, kIQ3_S));
    for (int ne : {2, 3, 4, 5, 6, 7, 8}) {
        CHECK(iq::dn_pair_type_ok(kIQ3_XXS, ne, kIQ3_XXS, kIQ3_S));
    }
    CHECK(!iq::dn_pair_type_ok(kIQ3_XXS, 16, kIQ3_XXS, kIQ3_S));

    // IQ3_S: active strictly for NE == 8 (avoids NE=4..6 register spill on sm_89)
    for (int ne : {1, 2, 3, 4, 5, 6, 7, 16}) {
        CHECK(!iq::dn_pair_type_ok(kIQ3_S, ne, kIQ3_XXS, kIQ3_S));
    }
    CHECK(iq::dn_pair_type_ok(kIQ3_S, 8, kIQ3_XXS, kIQ3_S));

    // Other quant types never enter PAIR
    for (int t : {kIQ2_XXS, kIQ1_S, kIQ4_XS, kIQ1_M}) {
        for (int ne : {1, 4, 5, 6, 8, 16}) {
            CHECK(!iq::dn_pair_type_ok(t, ne, kIQ3_XXS, kIQ3_S));
        }
    }
}

void test_shape_guard() {
    // DeepSeek-V4.1-Flash: n_embd=5120 -> grid.x=320, n_ff=2304 -> nsb=72 (72 % 16 == 8 != 0)
    CHECK(iq::dn_pair_shape_ok(320u, 2304));
    // Other non-multiple-of-16 sub-block widths >= 16 sub-blocks
    CHECK(iq::dn_pair_shape_ok(96u, 1280));   // nsb=40
    CHECK(iq::dn_pair_shape_ok(96u, 1792));   // nsb=56
    CHECK(iq::dn_pair_shape_ok(96u, 2816));   // nsb=88
    CHECK(iq::dn_pair_shape_ok(96u, 768));    // nsb=24

    // Hy4-Flash: n_ff=1536 -> nsb=48 (48 % 16 == 0) must skip PAIR
    CHECK(!iq::dn_pair_shape_ok(96u, 1536));
    // Exact multiples of 16 sub-blocks (512, 1024, 2048, 4096) must skip PAIR
    CHECK(!iq::dn_pair_shape_ok(96u, 512));
    CHECK(!iq::dn_pair_shape_ok(96u, 1024));
    CHECK(!iq::dn_pair_shape_ok(96u, 2048));
    CHECK(!iq::dn_pair_shape_ok(96u, 4096));

    // Small n_ff handled by dn_rw4 (nsb <= 8) or < 16 sub-blocks must skip
    CHECK(!iq::dn_pair_shape_ok(96u, 256));
    CHECK(!iq::dn_pair_shape_ok(96u, 384));
    // Odd grid.x cannot be halved cleanly
    CHECK(!iq::dn_pair_shape_ok(319u, 2304));
    // Non-multiple-of-32 or invalid n_ff
    CHECK(!iq::dn_pair_shape_ok(320u, 2300));
    CHECK(!iq::dn_pair_shape_ok(320u, 0));
    CHECK(!iq::dn_pair_shape_ok(320u, -2304));
}

float run_rw2_ref(const std::vector<float>& hd, const std::vector<float>& dots) {
    const int nsb = (int) hd.size();
    float lane_acc[16] = {};
    for (int lane = 0; lane < 16; ++lane) {
        float acc = 0.0f;
        for (int kb = lane; kb < nsb; kb += 16) {
            acc = std::fmaf(hd[kb], dots[kb], acc);
        }
        lane_acc[lane] = acc;
    }
    for (int step : {8, 4, 2, 1}) {
        float next[16];
        for (int l = 0; l < 16; ++l) {
            next[l] = lane_acc[l] + lane_acc[l ^ step];
        }
        for (int l = 0; l < 16; ++l) {
            lane_acc[l] = next[l];
        }
    }
    return lane_acc[0];
}

float run_pair_rw4(const std::vector<float>& hd, const std::vector<float>& dots) {
    const int nsb = (int) hd.size();
    float pair_acc[8] = {};
    for (int lane = 0; lane < 8; ++lane) {
        float ad = 0.0f;
        float bd = 0.0f;
        bool odd = false;
        for (int kb = lane; kb < nsb; kb += 8) {
            if (odd) {
                bd = std::fmaf(hd[kb], dots[kb], bd);
            } else {
                ad = std::fmaf(hd[kb], dots[kb], ad);
            }
            odd = !odd;
        }
        pair_acc[lane] = ad + bd;
    }
    for (int step : {4, 2, 1}) {
        float next[8];
        for (int l = 0; l < 8; ++l) {
            next[l] = pair_acc[l] + pair_acc[l ^ step];
        }
        for (int l = 0; l < 8; ++l) {
            pair_acc[l] = next[l];
        }
    }
    return pair_acc[0];
}

void test_pair_reduction_bit_exact() {
    std::mt19937 rng(20261206u);
    std::uniform_real_distribution<float> dist_scale(-0.05f, 0.05f);
    std::uniform_real_distribution<float> dist_dot(-1500.0f, 1500.0f);

    const int nsbs[] = {16, 24, 32, 40, 48, 56, 72, 88, 120, 144};
    int trials = 0;
    for (int nsb : nsbs) {
        std::vector<float> hd(nsb), dots(nsb);
        for (int t = 0; t < 200; ++t) {
            for (int kb = 0; kb < nsb; ++kb) {
                hd[kb] = (t == 0) ? 0.0f : dist_scale(rng);
                dots[kb] = (t == 0) ? 0.0f : dist_dot(rng);
            }
            const float ref = run_rw2_ref(hd, dots);
            const float got = run_pair_rw4(hd, dots);
            CHECK(std::memcmp(&ref, &got, sizeof(float)) == 0);
            ++trials;
        }
    }
    CHECK(trials == 2000);
}

}   // namespace

int main() {
    test_env_opt_in();
    test_type_and_ne_gate();
    test_shape_guard();
    test_pair_reduction_bit_exact();
    std::printf("ds4_iq_dn_pair_test: PASS (2000 bit-exact reduction trials, all guards verified)\n");
    return 0;
}
