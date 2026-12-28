// Host-only tests for the TP pinned expert budget. No model or GPU required.
#include "../src/hy4/hy4_pstream_cap.hpp"
#include "../src/hy4/hy4_pstream.hpp"
#include "../src/hy4/hy4_tp_hot.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

struct RankLayer {
    int il;
    std::size_t blob;
    std::vector<char> stream_e;
};
using Layers = std::vector<RankLayer*>;

int main() {
    namespace cap = hy4::pstream_cap;
    CHECK(cap::parse_bytes("32") == 32'000'000'000ULL);
    CHECK(cap::parse_bytes("00032.25") == 32'250'000'000ULL);
    CHECK(cap::parse_bytes("0.000000001") == 1);
    CHECK(cap::parse_bytes("1.000000001") == 1'000'000'001);
    CHECK(cap::parse_bytes("18446744073.709551615") == UINT64_MAX);

    // Layer 2 costs 14 + 11 bytes, layer 5 costs 40 and layer 9 costs 10.
    RankLayer a{2, 7, {1, 0, 2}}, b{2, 11, {0, 1}}, big{5, 40, {1}}, tail{9, 5, {1, 1}};
    const Layers original{&tail, &b, &big, &a};
    const char* disabled[] = {
        nullptr, "", "0", "00.000000000", "-1", "-0.1", "+1", "NaN", "inf", "1e3", "0x10",
        ".", ".5", "1.", "1..2", "3.4x", " 2", "2 ", "1,2", "1.1234567890",
        "18446744073.709551616", "18446744074", "999999999999999999999999999999999999",
    };
    for (const char* raw : disabled) {
        CHECK(cap::parse_bytes(raw) == 0);
        auto unchanged = original;
        const auto storage = unchanged.data();
        double untouched = 75.25;   // sentinel: even recomputing the uncapped sum would change this
        std::vector<std::string> log{"prior"};
        cap::apply(unchanged, raw, untouched, log);
        CHECK(unchanged == original && unchanged.data() == storage);
        CHECK(untouched == 75.25 && log.size() == 1 && log.front() == "prior");
    }

    auto layers = original;
    double need = 75;
    std::vector<std::string> info;
    cap::apply(layers, "0.000000009", need, info);
    CHECK(layers.empty() && need == 0);
    CHECK(info.size() == 1 && info.back() == "INFO HY4_TP_PSTREAM_MAX_GB: selected_bytes=0 cap_bytes=9 rank_layers=0/4");
    layers = original;
    cap::apply(layers, "0.000000035", need, info);
    CHECK((layers == Layers{&b, &a, &tail}) && need == 35);
    CHECK(info.size() == 2 && info.back() == "INFO HY4_TP_PSTREAM_MAX_GB: selected_bytes=35 cap_bytes=35 rank_layers=3/4");

    // A byte short must reject both ranks, even though either one would fit alone.
    Layers pair{&b, &a};
    CHECK(cap::select_layers(pair, 24) == 0 && pair.empty());
    pair = {&b, &a};
    CHECK(cap::select_layers(pair, 25) == 25 && (pair == Layers{&b, &a}));

    // Each rank fits in 32 bits, but the TP4 sum needs 64. No payload is allocated here.
    const RankLayer shard{3, 1'000'000'000, {1, 1}};
    std::array<RankLayer, 4> ranks{shard, shard, shard, shard};
    const Layers all{&ranks[0], &ranks[1], &ranks[2], &ranks[3]};
    auto tp4 = all;
    cap::apply(tp4, "7.999999999", need, info);
    CHECK(tp4.empty() && need == 0);
    tp4 = all;
    cap::apply(tp4, "8", need, info);
    CHECK(tp4 == all && need == 8'000'000'000.0);

    // Exhaust every input order and every byte boundary. Equal layer IDs retain their input rank order.
    std::array<int, 4> order{0, 1, 2, 3};
    do {
        Layers input;
        for (int i : order) input.push_back(original[i]);
        for (std::uint64_t budget = 1; budget <= 76; ++budget) {
            const bool first = budget >= 25;
            const bool middle = budget >= 65;
            const auto before_tail = (first ? 25u : 0u) + (middle ? 40u : 0u);
            const bool last = budget >= before_tail + 10;
            Layers expected;
            if (first)
                for (auto* rank : input)
                    if (rank->il == 2) expected.push_back(rank);
            if (middle) expected.push_back(&big);
            if (last) expected.push_back(&tail);
            auto actual = input;
            CHECK(cap::select_layers(actual, budget) == before_tail + (last ? 10u : 0u));
            CHECK(actual == expected);
        }
    } while (std::next_permutation(order.begin(), order.end()));

    // Neither a product overflow nor an overflowing rank sum may wrap into the budget.
    RankLayer product{1, SIZE_MAX, {1, 1}}, full{2, SIZE_MAX, {1}}, extra{2, 1, {1}}, small{3, 1, {1}};
    Layers huge{&extra, &small, &product, &full};
    CHECK(cap::select_layers(huge, SIZE_MAX) == 1 && huge == Layers{&small});
    huge = {&full, &small};
    CHECK(cap::select_layers(huge, SIZE_MAX) == SIZE_MAX && huge == Layers{&full});

    // A HOT swap reuses the selected rank's pinned slot without changing the layer's cost.
    std::vector<int> slot_of{0, -1}, ps_of{-1, 0}, ps_ex{1};
    std::vector<char> lane_e{0, 1};
    CHECK(hy4::apply_tp_hot_layer_swap(0, 1, slot_of, lane_e, b.stream_e) == 0);
    CHECK(hy4::ps_swap(ps_of, ps_ex, 0, 1) == 0);
    CHECK(b.stream_e == lane_e && b.stream_e[0] && !b.stream_e[1]);
    CHECK(ps_ex[0] == 0 && ps_of[0] == 0 && ps_of[1] == -1);
    auto after_swap = original;
    CHECK(cap::select_layers(after_swap, 35) == 35 && after_swap == layers);
    return 0;
}
