// CPU only. Exercise both ix_split pool-count gates and 16-bit pool-ID reconstruction at 256K.
#include "../src/hy4/hy4_ix_split.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using hy4::ix_split_enabled;
    using hy4::ix_split_fits;

    CHECK(!ix_split_fits(0, 4));
    CHECK(!ix_split_fits(-1, 4));
    CHECK(!ix_split_fits(262144, 0));
    CHECK(!ix_split_fits(262144, -1));
    CHECK(!ix_split_fits(std::numeric_limits<int64_t>::max(), 4));

    for (const int kp : {2, 3, 4, 8, 65536}) {
        const int64_t limit = int64_t{65536} * kp;
        CHECK(ix_split_fits(limit - kp, kp));
        CHECK(ix_split_fits(limit, kp));
        CHECK(!ix_split_fits(limit + 1, kp));
        CHECK(!ix_split_fits(limit + kp, kp));
    }

    // Opt-in strictly at exact 65,536 pools; preserve existing backend default below.
    CHECK(!ix_split_enabled(nullptr, true, 262144, 4));
    CHECK(!ix_split_enabled("0", true, 262144, 4));
    CHECK(!ix_split_enabled("2", true, 262144, 4));
    CHECK(!ix_split_enabled("1x", true, 262144, 4));
    CHECK(ix_split_enabled("1", true, 262144, 4));
    CHECK(ix_split_enabled("1", false, 262144, 4));
    CHECK(ix_split_enabled(nullptr, true, 262140, 4));
    CHECK(!ix_split_enabled("0", true, 262140, 4));
    CHECK(!ix_split_enabled(nullptr, false, 262140, 4));
    CHECK(ix_split_enabled("1", false, 262140, 4));

    constexpr int ctx = 262144, kp = 4, top = 2048 / kp - 1;
    for (int p = 0; p < ctx; ++p) {
        const int history = p / kp;
        if (history > 0) {
            const int max_id = history - 1;
            CHECK(max_id <= 65534);
            CHECK(static_cast<uint16_t>(max_id) == max_id);
        }
        CHECK(history * kp + (p % kp) == p);
    }

    // Reconstruct latest complete historical pools plus local tail at boundary positions.
    for (const int p : {0, 3, 4, 2043, 2044, 2047, 2048, ctx - 4, ctx - 2, ctx - 1}) {
        std::array<uint16_t, top + 1> wire;
        wire.fill(0xffff);
        const int nv = p / kp, nsel = std::min(nv, top), first = nv - nsel;
        for (int j = 0; j < nsel; ++j) wire[j] = static_cast<uint16_t>(first + j);
        CHECK(wire[nsel] == 0xffff);
        for (int i = 0; i < nsel * kp; ++i)
            CHECK(wire[i / kp] * kp + i % kp == first * kp + i);
        for (int k = 0; k <= p % kp; ++k)
            CHECK(nv * kp + k == first * kp + nsel * kp + k);
        if (p == ctx - 1) CHECK(wire[nsel - 1] == 65534 && nv == 65535);
    }
    return 0;
}
