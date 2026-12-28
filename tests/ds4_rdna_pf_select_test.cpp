#include "ds4_rdna_pf_select.hpp"

#include <cstdio>

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);        \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main() {
    using ds4::iq::rdna_pf::parse_rdna_pf_env;
    using ds4::iq::rdna_pf::rdna_pf_arch_supported;
    using ds4::iq::rdna_pf::resolve_rdna_pf_opt;

    // 1. Environment variable parsing.
    CHECK(parse_rdna_pf_env(nullptr) == 6);
    CHECK(parse_rdna_pf_env("") == 6);
    CHECK(parse_rdna_pf_env("auto") == 6);
    CHECK(parse_rdna_pf_env("0") == 0);
    CHECK(parse_rdna_pf_env("-1") == 0);
    CHECK(parse_rdna_pf_env("1") == 1);
    CHECK(parse_rdna_pf_env("2") == 2);
    CHECK(parse_rdna_pf_env("3") == 3);
    CHECK(parse_rdna_pf_env("4") == 4);
    CHECK(parse_rdna_pf_env("5") == 5);
    CHECK(parse_rdna_pf_env("6") == 6);

    // 2. Architecture support check.
    CHECK(!rdna_pf_arch_supported(nullptr));
    CHECK(!rdna_pf_arch_supported(""));
    CHECK(!rdna_pf_arch_supported("gfx1030"));
    CHECK(!rdna_pf_arch_supported("gfx90a"));
    CHECK(rdna_pf_arch_supported("gfx1100"));
    CHECK(rdna_pf_arch_supported("gfx1151"));
    CHECK(rdna_pf_arch_supported("gfx1200"));
    CHECK(rdna_pf_arch_supported("gfx1201"));
    CHECK(rdna_pf_arch_supported("gfx1201:sramecc-:xnack-"));

    // 3. Auto mode (opt_env == 6): RDNA 4 disabled (#2031), RDNA 3/3.5 preserved.
    // Radeon AI PRO R9700 (gfx1201, 64 CUs, discrete) and RX 9060/9070 (gfx1200/gfx1201):
    CHECK(resolve_rdna_pf_opt(6, "gfx1201", 0, 64) == 0);
    CHECK(resolve_rdna_pf_opt(6, "gfx1201:sramecc-:xnack-", 0, 64) == 0);
    CHECK(resolve_rdna_pf_opt(6, "gfx1200", 0, 32) == 0);
    CHECK(resolve_rdna_pf_opt(6, "gfx1201", 1, 40) == 0);

    // RDNA 3 / 3.5 unchanged:
    // Gorgon Halo / Strix Halo APU (gfx1151, integrated, 40 CUs) -> opt 5 (BM=32/64 max occupancy)
    CHECK(resolve_rdna_pf_opt(6, "gfx1151", 1, 40) == 5);
    CHECK(resolve_rdna_pf_opt(6, "gfx1151", 0, 40) == 5);
    // Mid-range RDNA 3 discrete (gfx1101, 60 CUs) -> opt 5
    CHECK(resolve_rdna_pf_opt(6, "gfx1101", 0, 60) == 5);
    // Wide RDNA 3 discrete (RX 7900 XTX, gfx1100, 96 CUs) -> opt 4 (BM=32/64/128)
    CHECK(resolve_rdna_pf_opt(6, "gfx1100", 0, 96) == 4);
    CHECK(resolve_rdna_pf_opt(6, "gfx1100:sramecc-:xnack-", 0, 96) == 4);
    CHECK(resolve_rdna_pf_opt(6, "gfx1100", 0, 0) == 4);

    // A build that asks for them on RDNA 4 (rdna4_auto, maya-hy4): the RDNA 3 rule there, nothing else changed.
    CHECK(resolve_rdna_pf_opt(6, "gfx1201", 0, 64, true) == 4);
    CHECK(resolve_rdna_pf_opt(6, "gfx1200", 0, 32, true) == 5);
    CHECK(resolve_rdna_pf_opt(6, "gfx1100", 0, 96, true) == 4);
    CHECK(resolve_rdna_pf_opt(6, "gfx1151", 1, 40, true) == 5);
    CHECK(resolve_rdna_pf_opt(6, "gfx1030", 0, 72, true) == 0);
    CHECK(resolve_rdna_pf_opt(0, "gfx1201", 0, 64, true) == 0);
    CHECK(resolve_rdna_pf_opt(5, "gfx1201", 0, 64, true) == 5);

    // Non-RDNA3/4 cards stay disabled in auto and explicit modes.
    CHECK(resolve_rdna_pf_opt(6, "gfx1030", 0, 72) == 0);
    CHECK(resolve_rdna_pf_opt(6, "", 0, 64) == 0);
    CHECK(resolve_rdna_pf_opt(6, nullptr, 0, 64) == 0);
    CHECK(resolve_rdna_pf_opt(4, "gfx1030", 0, 72) == 0);

    // 4. Explicit opt-in (1..5) stays working on both RDNA 3 and RDNA 4, and 0 disables all.
    for (int mode = 1; mode <= 5; ++mode) {
        CHECK(resolve_rdna_pf_opt(mode, "gfx1201", 0, 64) == mode);
        CHECK(resolve_rdna_pf_opt(mode, "gfx1200", 0, 32) == mode);
        CHECK(resolve_rdna_pf_opt(mode, "gfx1100", 0, 96) == mode);
        CHECK(resolve_rdna_pf_opt(mode, "gfx1151", 1, 40) == mode);
    }
    CHECK(resolve_rdna_pf_opt(0, "gfx1100", 0, 96) == 0);
    CHECK(resolve_rdna_pf_opt(0, "gfx1151", 1, 40) == 0);
    CHECK(resolve_rdna_pf_opt(0, "gfx1201", 0, 64) == 0);

    std::printf("ds4_rdna_pf_select_test: PASS\n");
    return 0;
}
