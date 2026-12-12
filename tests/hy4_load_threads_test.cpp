// tests/hy4_load_threads_test.cpp - verify hy4::load_threads honors --cpu-threads during model load.
#include "../src/hy4/hy4_load_threads.hpp"

#include <cstdio>

static int g_fail = 0;

static void check(int got, int want, const char* label) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d, want %d\n", label, got, want);
        ++g_fail;
    }
}

int main() {
    // --cpu-threads unset (0): uses hw_threads clamped to [1, cap]
    check(hy4::load_threads(0, 32, 32), 32, "default hw=32 cap=32");
    check(hy4::load_threads(0, 80, 32), 32, "default hw=80 cap=32");
    check(hy4::load_threads(0, 80, 64), 64, "default hw=80 cap=64");
    check(hy4::load_threads(0, 80, 16), 16, "default hw=80 cap=16");
    check(hy4::load_threads(0, 8, 16), 8, "default hw=8 cap=16");
    check(hy4::load_threads(0, 0, 32), 1, "default hw=0 cap=32");

    // --cpu-threads explicitly set: never exceeds cpu_threads (or cap)
    check(hy4::load_threads(12, 32, 32), 12, "cpu=12 hw=32 cap=32");
    check(hy4::load_threads(12, 80, 64), 12, "cpu=12 hw=80 cap=64");
    check(hy4::load_threads(12, 80, 16), 12, "cpu=12 hw=80 cap=16");
    check(hy4::load_threads(4, 32, 16), 4, "cpu=4 hw=32 cap=16");
    check(hy4::load_threads(1, 32, 32), 1, "cpu=1 hw=32 cap=32");
    check(hy4::load_threads(48, 80, 32), 32, "cpu=48 hw=80 cap=32");
    check(hy4::load_threads(-5, 16, 32), 16, "cpu=-5 treated as unset");

    if (g_fail) return 1;
    std::printf("hy4_load_threads_test: PASS\n");
    return 0;
}
