// Project Maya - nemochonk
// The AVX-512 IQ3_S CPU tiers must match the AVX2 tier bit for bit; prints the auto-selected tier.
#include "nc_cpu_iq_moe.h"

#include <cstdio>

int main() {
    const int bad = nc::iq_cpu_tier_selftest(true);
    std::printf("auto-selected IQ CPU tier: %s\n", nc::iq_cpu_tier_name());
    if (bad < 0) { std::printf("SKIP: no AVX-512 IQ tier on this CPU\n"); return 0; }
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
