// Host emulation of hip_compat/dp4a_rdna1.hpp: the device function is compiled as plain host code (the gfx1010 macro and an empty
// __device__ are defined here) and compared with the byte-wise definition on every (lane, a byte, b byte) with other lanes and c varied,
// plus a random sweep.   build: g++ -O2 -std=c++17 -Iengine/include dp4a_rdna1_host_test.cpp
#define __gfx1010__ 1
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#include "maya/qwen/hip_compat/dp4a_rdna1.hpp"

#include <cstdint>
#include <cstdio>

static int ref_dp4a(int a, int b, int c) {
    int64_t s = c;
    for (int k = 0; k < 4; ++k) s += (int64_t)(int8_t)((uint32_t)a >> (8 * k)) * (int64_t)(int8_t)((uint32_t)b >> (8 * k));
    return (int)(uint32_t)(uint64_t)s;   // wrap modulo 2^32
}

static uint64_t g_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return (uint32_t)(g_state >> 16);
}

int main() {
    const int cvals[16] = {0, 1, -1, 0x7fffffff, (int)0x80000000, 0x12345678, (int)0xdeadbeef, 127 * 127 * 4, -128 * -128 * 4, -128 * 127 * 4, 255, -255, 65536, -65536, (int)0x7ffffc00, (int)0x80000400};
    uint64_t cases = 0, bad = 0;
    for (int lane = 0; lane < 4; ++lane)
        for (uint32_t xa = 0; xa < 256; ++xa)
            for (uint32_t xb = 0; xb < 256; ++xb)
                for (int r = 0; r < 16; ++r) {
                    uint32_t a = rnd(), b = rnd();
                    a = (a & ~(0xffu << (8 * lane))) | (xa << (8 * lane));
                    b = (b & ~(0xffu << (8 * lane))) | (xb << (8 * lane));
                    for (int c : cvals) {
                        ++cases;
                        bad += maya::qwen::hip_compat::dp4a_rdna1((int)a, (int)b, c) != ref_dp4a((int)a, (int)b, c);
                    }
                }
    // a and b the same register
    for (uint32_t i = 0; i < (1u << 22); ++i) {
        const uint32_t a = rnd();
        ++cases;
        bad += maya::qwen::hip_compat::dp4a_rdna1((int)a, (int)a, (int)i) != ref_dp4a((int)a, (int)a, (int)i);
    }
    // random words
    for (uint32_t i = 0; i < (1u << 27); ++i) {
        const int a = (int)rnd(), b = (int)rnd(), c = (int)rnd();
        ++cases;
        bad += maya::qwen::hip_compat::dp4a_rdna1(a, b, c) != ref_dp4a(a, b, c);
    }
    std::printf("dp4a_rdna1 host emulation: %llu cases, %llu mismatches\n", (unsigned long long)cases, (unsigned long long)bad);
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
