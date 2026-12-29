#include "../src/hy4/hy4_lane_wave.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

#include <cstdio>
#include <cstring>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using hy4::lane_wave_chunk;
    CHECK(!hy4::lane_wave_on(nullptr) && !hy4::lane_wave_on("1x") && hy4::lane_wave_on("1"));
    CHECK(lane_wave_chunk(128, 1536, 8, 1, 63, true) == 96);
    CHECK(lane_wave_chunk(128, 1536, 5, 1, 63, true) == 128);
    CHECK(lane_wave_chunk(128, 1536, 8, 1, 78, true) == 32);
    CHECK(lane_wave_chunk(128, 1536, 8, 1, 0, true) == 128);
    CHECK(lane_wave_chunk(128, 1537, 8, 1, 63, true) == 128);
    CHECK(lane_wave_chunk(32, 1536, 3, 1, 63, true) == 32);
    CHECK(lane_wave_chunk(128, 1536, 17, 1, 63, true) == 128);
    CHECK(lane_wave_chunk(128, 0, 8, 1, 63, true) == 128);
    for (int n : {128, 256, 384, 1536, 3072}) {
        for (int g = 1; g <= 16; ++g) {
            std::vector<uint32_t> ref(n * g), got(n * g);
            for (int i = 0; i < n * g; ++i) ref[i] = 1u + unsigned(i);
            for (int nw : {1, 3, 7, 31, 39, 40, 63, 78, 79, 127}) {
                const int c = lane_wave_chunk(128, n, g, 1, nw, true);
                CHECK(lane_wave_chunk(128, n, g, 1, nw, false) == 128);
                CHECK(lane_wave_chunk(128, n, g, 4, nw, true) == 128);
                CHECK(c >= 32 && c <= 128 && c % 32 == 0 && n % c == 0);
                if (g <= 4) CHECK(c == 128);
                if (g >= 5) {
                    const auto cost = [&](int r) { return ((g * (n / r) + nw) / (nw + 1)) * r; };
                    for (int r = 32; r <= 128; r += 32)
                        if (n % r == 0) CHECK(cost(c) < cost(r) || (cost(c) == cost(r) && c >= r));
                }
                std::fill(got.begin(), got.end(), 0u);
                const int chunks = n / c;
                for (int i = g * chunks - 1; i >= 0; --i) {
                    const int base = (i / chunks) * n + (i % chunks) * c;
                    for (int j = 0; j < c; ++j) {
                        CHECK(got[base + j] == 0);
                        got[base + j] = 1u + unsigned(base + j);
                    }
                }
                CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(uint32_t)) == 0);
            }
        }
    }
    return 0;
}
