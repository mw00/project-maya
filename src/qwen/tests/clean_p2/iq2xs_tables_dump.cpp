// Prints host_iq2xs_grid and host_ksigns_iq2xs of the .inc named by -DTABLES_INC="..."; two builds (old and generated .inc) must print the same text.
#include <cstdint>
#include <cstdio>
#include TABLES_INC

int main() {
    for (int i = 0; i < 512; ++i) std::printf("%016llx\n", (unsigned long long)host_iq2xs_grid[i]);
    for (int i = 0; i < 128; ++i) std::printf("%02x\n", (unsigned)host_ksigns_iq2xs[i]);
    return 0;
}
