#include "../src/hy4/hy4_tp_sffe.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);         \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main() {
    using hy4::TpFfeLayer;
    using hy4::tp_grow_ffe;
    using hy4::tp_layer_unit_ffe;
    using hy4::tp_unit_max_ffe;
    constexpr int ff = 1536;
    const TpFfeLayer q4{false, 32, 6}, iq4{false, 256, 2}, whole{true, 256, 2};

    // Q4_0 on four members: 12 of 48 exact blocks, or 6 of 24 paired blocks.
    CHECK(tp_unit_max_ffe(ff, {q4}, 1, 32, 12) == 384);
    CHECK(tp_unit_max_ffe(ff, {q4}, 1) == 384);
    CHECK(tp_layer_unit_ffe(ff, q4, 1, 32, 13) == 416);
    CHECK(tp_unit_max_ffe(ff, {q4}, 1, 32, 13) == 448);
    CHECK(tp_unit_max_ffe(ff, {q4}, 1, 32, 0) == 64);
    CHECK(tp_unit_max_ffe(1504, {q4}, 1, 32, 47) == 1504);

    // IQ4_XS on four units: whole experts by default, two blocks with forced slices.
    CHECK(tp_unit_max_ffe(ff, {whole}, 1) == ff);
    CHECK(tp_unit_max_ffe(ff, {iq4}, 1) == 512);
    CHECK(tp_unit_max_ffe(ff, {iq4}, 2) == 1024);   // helper's old 768 is too small
    CHECK(tp_unit_max_ffe(ff, {whole}, 2) == ff);
    CHECK(tp_unit_max_ffe(ff, {iq4}, 4) == ff);
    CHECK(tp_unit_max_ffe(ff, {q4}, 2, 32, 20) == 640);   // bn is per helper
    CHECK(tp_unit_max_ffe(ff, {q4, iq4, q4}, 1) == 512);
    CHECK(tp_unit_max_ffe(ff, {q4, whole, iq4}, 1) == ff);
    CHECK(tp_unit_max_ffe(ff, {}, 1) == 0);
    CHECK(tp_unit_max_ffe(ff, {TpFfeLayer{}}, 1) == 0);   // dense lead

    // TP2 and TP3 divide six IQ4_XS blocks evenly (c=3 -> 768, c=2 -> 512).
    CHECK(tp_unit_max_ffe(ff, {TpFfeLayer{false, 256, 3}}, 1) == 768);
    CHECK(tp_unit_max_ffe(ff, {TpFfeLayer{false, 256, 2}}, 1) == 512);

    // A CPU-lane fallback overrides an earlier exact plan, even for Q4_0.
    std::vector<TpFfeLayer> layers{TpFfeLayer{}, q4, q4};
    CHECK(tp_unit_max_ffe(ff, layers, 1, 32, 12) == 384);
    layers.back().unsplit = true;
    CHECK(tp_unit_max_ffe(ff, layers, 1, 32, 12) == ff);

    // The old sh16 ends exactly at 4 * Ts whole rows. One more row spills.
    for (std::int64_t Ts : {1, 16, 64, 468, 512, 1024, 1536, 2048, 4096}) {
        const auto old = 16 * Ts * 384;
        CHECK(4 * Ts * ff == old);
        CHECK((4 * Ts + 1) * ff > old);
        CHECK(16 * Ts * ff <= 16 * Ts * tp_unit_max_ffe(ff, {whole}, 1));
        CHECK(16 * Ts * 512 <= 16 * Ts * tp_unit_max_ffe(ff, {iq4}, 1));

        // Charge only the scratch delta; member 0's zero stays full width.
        const auto bytes = [Ts](int width) { return 4096 + Ts * (32 * width + 12 * std::max(512, width)); };
        const double initial = 1e9;
        double room = initial;
        int head = 0, member = 384, helper = 768;
        tp_grow_ffe(head, ff, room, bytes);
        tp_grow_ffe(member, tp_unit_max_ffe(ff, {q4}, 1, 32, 12), room, bytes);
        CHECK(head == 0 && member == 384 && room == initial);
        tp_grow_ffe(member, tp_unit_max_ffe(ff, {iq4}, 1), room, bytes);
        CHECK(member == 512 && room == initial - (bytes(512) - bytes(384)));
        tp_grow_ffe(member, ff, room, bytes);   // CPU lane
        tp_grow_ffe(member, ff, room, bytes);
        tp_grow_ffe(member, 384, room, bytes);
        CHECK(member == ff && room == initial - (bytes(ff) - bytes(384)));
        room = initial;
        tp_grow_ffe(helper, tp_unit_max_ffe(ff, {iq4}, 2), room, bytes);
        CHECK(helper == 1024 && room == initial - (bytes(1024) - bytes(768)));
    }

    // Count the blocks expert_slices assigns, independently of the scratch bound.
    // U consecutive experts cover every starting residue the assignment can take.
    for (int values : {32, 64, 128, 256}) {
        const int bv = std::max(values, 64), B = ff / bv;
        for (int U = 2; U <= 16; ++U) {
            const TpFfeLayer slice{false, values, (B + U - 1) / U};
            for (int w = 1; w <= U; ++w) {
                const int width = tp_unit_max_ffe(ff, {slice}, w);
                CHECK(width <= ff && width % 64 == 0);
                for (int m = 0; m + w <= U; ++m) {
                    int cmax = 1;
                    for (int e = 0; e < U; ++e) {
                        int count = 0;
                        for (int j = 0; j < B; ++j) {
                            const int u = (e * B + j) % U;
                            if (m <= u && u < m + w) ++count;
                        }
                        cmax = std::max(cmax, count);
                    }
                    constexpr std::int64_t rows = 16LL * 4096;
                    CHECK(rows * cmax * bv <= rows * width);
                }
            }
        }
    }
    return 0;
}
