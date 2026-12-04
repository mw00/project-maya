// The auto layer split's stage-size rule (#1616): no GPU, no model.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "maya/qwen/program/split_rules.hpp"
#include "maya/qwen/program/stage_reserve.hpp"

using namespace maya::qwen::program::split_rules;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // the reporter's 4-GPU pick on a 48-layer model: layers 0-1, 2, 3-19, 20-47 -> cuts 2,3,20
    CHECK(smallest_stage({2, 3, 20}, 48) == 1);
    CHECK(has_tiny_stage({2, 3, 20}, 48));
    // the manual split that fixed it: 4,8,24 is not a cut list of 4 stages; as cuts 4,8,24 -> 4,4,16,24
    CHECK(smallest_stage({4, 8, 24}, 48) == 4);
    CHECK(!has_tiny_stage({4, 8, 24}, 48));
    // identical cards: the balanced split has no tiny stage, so the rule never fires and the pick stays
    CHECK(!has_tiny_stage({12, 24, 36}, 48));
    CHECK(!has_tiny_stage({24}, 48));
    CHECK(has_tiny_stage({47}, 48));
    CHECK(has_tiny_stage({2}, 48));
    CHECK(!has_tiny_stage({3}, 48));
    CHECK(smallest_stage({}, 48) == 48);
    // the restriction needs the layers for it
    CHECK(restriction_possible(48, 4));
    CHECK(restriction_possible(12, 4));
    CHECK(!restriction_possible(11, 4));
    CHECK(!restriction_possible(48, 1));

    // #1440: two equal cards, 48 layers x 512 experts of ~2 MiB (IQ3_S-like).  Card 0 has more room than card 1 (the
    // last stage also carries the drafter).  Every K whose two caches hold all their pairs predicts the same time.
    {
        const int64_t L = 48, E = 512, blob = 2 << 20, MiB = 1 << 20;
        const std::vector<int64_t> room{29000 * MiB, 26200 * MiB};
        std::vector<int64_t> need(L + 1, 0);
        for (int64_t l = 0; l < L; ++l) need[(size_t) l + 1] = need[(size_t) l] + E * blob;
        auto session = [&](int64_t lb, int64_t le) { return (le - lb) * 40 * MiB; };
        std::vector<Placement> c;
        for (int64_t k = 2; k < L; ++k) {
            Placement p;
            p.cuts = {k};
            p.min_spare = min_spare(p.cuts, L, room, need, session);
            // the miss term: the pairs a stage's cache cannot hold (each costs the same here)
            double missing = 0;
            for (int i = 0; i < 2; ++i) {
                const int64_t lb = i == 0 ? 0 : k, le = i == 0 ? k : L;
                const int64_t fit = (room[(size_t) i] - session(lb, le)) / blob;
                const int64_t want = (le - lb) * E;
                if (fit < want) missing += (double) (want - (fit > 0 ? fit : 0));
            }
            p.ms = 48 * 0.5 + 190.0 * missing / (double) (L * E);
            c.push_back(p);
        }
        const size_t plain = fastest(c), head = pick_with_headroom(c, 0.002);
        // the plain pick is the first full placement, and it leaves card 1 (almost) nothing
        CHECK(c[plain].ms == c[head].ms);
        CHECK(c[plain].cuts[0] < c[head].cuts[0]);
        CHECK(c[plain].min_spare < 1024 * MiB);
        CHECK(c[head].min_spare > 1536 * MiB);
        // the pick is the most balanced full placement: no other full one keeps more on its tightest card
        for (const Placement& p : c)
            if (p.ms == c[plain].ms) CHECK(p.min_spare <= c[head].min_spare);
        std::printf("split_rules_test: #1440 plain K=%lld (spare %lld MiB), headroom K=%lld (spare %lld MiB)\n",
                    (long long) c[plain].cuts[0], (long long) (c[plain].min_spare / MiB), (long long) c[head].cuts[0],
                    (long long) (c[head].min_spare / MiB));
        // a slower placement is never taken for its headroom beyond the tolerance
        std::vector<Placement> two{{{10}, 100.0, 0}, {{20}, 101.0, 5000 * MiB}};
        CHECK(pick_with_headroom(two, 0.002) == 0);
        CHECK(pick_with_headroom(two, 0.02) == 1);
        // exact ties with equal spare keep the first (the old pick)
        std::vector<Placement> same{{{10}, 100.0, 7}, {{20}, 100.0, 7}};
        CHECK(pick_with_headroom(same, 0.0) == 0);
        CHECK(pick_with_headroom({}, 0.1) == 0);
    }
    // #2007: the miss scale per link
    {
        // the case 0.1.41's scale was made for: CUDA1 on a physical x1 link beside an x16 one
        const std::vector<double> x1 = link_miss_scale({24.0, 1.6});
        CHECK(x1[0] == 1.0 && x1[1] > 14.9 && x1[1] < 15.1);
        // two equal cards on gen3 x16 (2x Tesla T10, P100s): the fitted formula, whatever the link speed
        const std::vector<double> eq = link_miss_scale({12.0, 12.0});
        CHECK(eq[0] == 1.0 && eq[1] == 1.0);
        // a moderate gap (x8 beside x16, or the probe's noise): no scale
        const std::vector<double> mod = link_miss_scale({11.4, 5.9});
        CHECK(mod[0] == 1.0 && mod[1] == 1.0);
        // a 4x gap and more scales by the ratio, capped at 64; unprobed stages stay 1
        const std::vector<double> big = link_miss_scale({26.0, 6.0, 0.2, -1.0});
        CHECK(big[0] == 1.0 && big[1] > 4.3 && big[1] < 4.4 && big[2] == 64.0 && big[3] == 1.0);
        CHECK(link_miss_scale({-1.0, -1.0})[1] == 1.0);
        // BW-MG: PCIe 4.0 x2 (3.6 GB/s) beside x8 (14.1 GB/s) is a gap of 3.92: unscaled by default, scaled from STRATA_SPLIT_LINK_MIN=3
        const std::vector<double> x2x8 = link_miss_scale({3.6, 14.1});
        CHECK(x2x8[0] == 1.0 && x2x8[1] == 1.0);
        const std::vector<double> x2x8s = link_miss_scale({14.1, 3.6}, 3.0);
        CHECK(x2x8s[0] == 1.0 && x2x8s[1] > 3.9 && x2x8s[1] < 3.93);
        // the variable's text: unset / empty / not a number / below 1 keep the default
        CHECK(link_scale_min_resolve(nullptr) == kLinkScaleMin && link_scale_min_resolve("") == kLinkScaleMin);
        CHECK(link_scale_min_resolve("banana") == kLinkScaleMin && link_scale_min_resolve("0.5") == kLinkScaleMin);
        CHECK(link_scale_min_resolve("3") == 3.0 && link_scale_min_resolve("2.5") == 2.5);
    }
    // #2644: RTX 4060 Ti 16 GB + RTX 3060 12 GB, 48 layers.  The reporter's numbers: CUDA1 5.50 GiB free of 11.63 (the
    // 3060 side), CUDA0 the 16 GB card with ~14.2 GiB room.  The #1616 retry alone took K=3 (3 layers on the second card)
    // although the first pick K=2 was the same problem; the share of the room gives it 13 layers of 48.
    {
        const int64_t MiB = 1 << 20, L = 48;
        const std::vector<int64_t> room{14500 * MiB, 5632 * MiB};
        const std::vector<int64_t> f = share_floors(room, L);
        CHECK(f.size() == 2 && f[0] == 34 && f[1] == 13);
        CHECK(floors_exceed_minimum(f));
        // the cut K = the second stage's first layer.  With the big card first, the old rule's edge is K=45 (the second card
        // with 3 layers): below its floor.
        CHECK(below_floors({45}, L, f));
        CHECK(below_floors({47}, L, f));
        CHECK(!below_floors({35}, L, f));   // second card: 13 layers
        CHECK(!below_floors({34}, L, f));   // 14 layers
        CHECK(below_floors({36}, L, f));    // 12 layers: under its share
        CHECK(below_floors({33}, L, f));    // the big card under its share
        // the same pair the other way round: the small card first
        const std::vector<int64_t> r = share_floors({room[1], room[0]}, L);
        CHECK(r[0] == 13 && r[1] == 34);
        CHECK(below_floors({3}, L, r));     // the old retry's K=3 starves the small card
        CHECK(!below_floors({13}, L, r));
        CHECK(!below_floors({14}, L, r));
        // a predicted-time pick under the floors sits at the edge of the floor, not at the three-layer edge
        // (layer ms 0.82 on the 4060 Ti, 1.45 on the 3060 as the engine prices them: fewer layers on the 3060 predict faster)
        auto pick = [&](const std::vector<int64_t>& fl) {
            int64_t best_k = -1;
            double best = 1e30;
            for (int64_t k = 2; k < L; ++k) {
                if (!fl.empty() && below_floors({k}, L, fl)) continue;
                if (smallest_stage({k}, L) < (fl.empty() ? kMinStageLayers : 0)) continue;
                const double ms = (double) k * 1.45 + (double) (L - k) * 0.82;   // card 0 = the 3060 here
                if (ms < best) { best = ms; best_k = k; }
            }
            return best_k;
        };
        CHECK(pick({}) == 3);              // today: the 3060 gets 3 layers
        CHECK(pick(r) == 13);              // with the floors: its share
        std::printf("split_rules_test: #2644 floors %lld,%lld; 3060 first: old retry K=%lld, share retry K=%lld\n",
                    (long long) f[0], (long long) f[1], (long long) pick({}), (long long) pick(r));
        // identical cards: the even split, and the floors never exceed the layers
        const std::vector<int64_t> eq = share_floors({10000 * MiB, 10000 * MiB}, L);
        CHECK(eq[0] == 24 && eq[1] == 24);
        const std::vector<int64_t> three = share_floors({1 * MiB, 1 * MiB, 30000 * MiB}, 12);
        CHECK(three[0] == 3 && three[1] == 3 && three[2] == 6);   // lifted to 3, the big one trimmed to fit 12
        CHECK(share_floors({0, 0}, L)[0] == kMinStageLayers && share_floors({-5, 0}, L)[1] == kMinStageLayers);
        CHECK(!floors_exceed_minimum(share_floors({0, 0}, L)));
        CHECK(!below_floors({}, 48, {}));
    }
    // PR #4522: only CUDA0 (stage 0, weights loaded in full when the search runs) is credited what the trim frees; later stages never
    {
        const int64_t MiB = 1 << 20;
        CHECK(trim_credit(0, 2169 * MiB) == 2169 * MiB);
        CHECK(trim_credit(1, 2169 * MiB) == 0);
        CHECK(trim_credit(2, 3000 * MiB) == 0);
        CHECK(trim_credit(0, 0) == 0);
        CHECK(trim_credit(0, -5) == 0);   // trim off: trim_frees is 0 (never negative); a negative figure is no credit
    }
    // The gate-off fallback keeps to placements whose later stages hold an expert slot.  2x 8 GB (RTX 3060 Ti + RTX 3070 Ti),
    // 48 layers, serve with DFlash2 on CUDA1 and --vram-reserve-later-mib 5800: no placement could start the prompt path, so
    // auto chose by decode speed alone, and the PCIe probe decided K.  CUDA0 read 10.6-12.6 GB/s and CUDA1 2.9, a gap of
    // 3.66-4.34 on both sides of kLinkScaleMin: below it K=45 (CUDA1 runs 45-47), which stopped at "CUDA1 expert cache: no
    // room"; above it K=47, which loaded with 28 slots.
    {
        const int64_t MiB = 1 << 20;
        CHECK(link_miss_scale({10.6, 2.9})[1] == 1.0);   // gap 3.66: unscaled, K=45 is the faster
        CHECK(link_miss_scale({12.6, 2.9})[1] > 4.0);    // gap 4.34: scaled, K=47 is the faster
        // CUDA1's room before its session carve, planned as the cache step will size it: 7578 MiB free, 5800 + 256 + 96
        // reserved, 1000 for the drafter and the head, DFlash2's drafter over that (112) and what it binds after the cache
        // (160 MiB in serve)
        maya::qwen::program::stage_reserve::Inputs in;
        in.base_reserve_mib = 5800 + 256;
        in.later = true;
        in.drafter = true;
        in.df2_bind_mib = maya::qwen::program::stage_reserve::df2_search_mib(true);
        const int64_t room = maya::qwen::program::stage_reserve::room_bytes(7578 * MiB, in);
        // each placement's session and weights on CUDA1: the search logged 143 MiB left at K=45 and 294 at K=47 of 426, and
        // (with the after-cache term alone booked) 57 at K=46 of 266
        const int64_t carve45 = (426 - 143) * MiB, carve46 = (266 - 57) * MiB, carve47 = (426 - 294) * MiB;
        const int64_t slot = 13 * MiB / 10;   // an expert slot, ~1.3 MiB
        auto held = [&](int64_t k) {          // CUDA0's cache held 400 slots at either K
            const int64_t left = room - (k == 45 ? carve45 : k == 46 ? carve46 : carve47);
            return std::vector<int64_t>{400, left > 0 ? left / slot : 0};
        };
        CHECK(later_stage_empty(held(45)));    // K=45: -129 MiB planned (the cache step found 0.00 GiB, 6.06 GiB free)
        CHECK(later_stage_empty(held(46)));    // K=46: -55 MiB planned (the cache step found 0.00 GiB, 6.13 GiB free)
        CHECK(!later_stage_empty(held(47)));   // K=47: 22 MiB planned (the cache step found 0.04 GiB: 28 slots)
        // the fallback's pick: the fastest whose later stages hold a slot, else the fastest
        auto pick = [&](const std::vector<int64_t>& by_speed) {
            for (const int64_t k : by_speed)
                if (!later_stage_empty(held(k))) return k;
            return by_speed.front();
        };
        CHECK(pick({45, 46, 47}) == 47);   // gap 3.66
        CHECK(pick({46, 45, 47}) == 47);   // the pick with the after-cache term alone booked (gap 4.15, STRATA_SPLIT_LINK_MIN=4.5)
        CHECK(pick({47, 46, 45}) == 47);   // gap 4.34
        std::printf("split_rules_test: DFlash2 on CUDA1, gate off: K=45 holds %lld slots, K=46 %lld, K=47 %lld; pick K=%lld at "
                    "gap 3.66, K=%lld at 4.34\n", (long long) held(45)[1], (long long) held(46)[1], (long long) held(47)[1],
                    (long long) pick({45, 46, 47}), (long long) pick({47, 46, 45}));
        // nothing with a slot: the pick is as before; the first stage and a single card are not this rule's
        CHECK(later_stage_empty({400, 0}) && later_stage_empty({400, 5, 0}));
        CHECK(!later_stage_empty({0, 5}) && !later_stage_empty({0}) && !later_stage_empty({}));
    }
    // ---- #6758: fewer cards.  The search predicts only placements of all the cards.  A much slower card can cost more time
    // per decode window than its expert cache saves.  The rule compares the predicted time of fewer cards with the time of
    // the chosen placement.  It returns the number of first stages to remove.
    {
        // These checks are for the placement without its first stages.  Each removed stage gets a cut of 0, thus its layers go
        // to the next stage.
        CHECK((without_first({10}, 1) == std::vector<int64_t>{0}));
        CHECK((without_first({11, 24, 36}, 1) == std::vector<int64_t>{0, 24, 36}));
        CHECK((without_first({11, 24, 36}, 2) == std::vector<int64_t>{0, 0, 36}));
        CHECK((without_first({11, 24, 36}, 3) == std::vector<int64_t>{0, 0, 0}));   // only the last card stays
        CHECK((without_first({11, 24, 36}, 0) == std::vector<int64_t>{11, 24, 36}));
        CHECK((without_first({11, 24, 36}, 9) == std::vector<int64_t>{0, 0, 0}));   // `drop` can be more than the number of cuts
        CHECK((without_first({11, 24, 36}, -1) == std::vector<int64_t>{11, 24, 36}));
        CHECK(without_first({}, 1).empty());                                         // one card has no stage to remove

        // The example of #6758 is an RTX 4090 (PCIe x16) with an RTX 3060 (PCIe x4), IQ3_S and 48 layers.  The search chose
        // K=10.  The engine log shows 1.43 ms per layer for the RTX 3060 and 0.22 ms for the RTX 4090.  The model predicts
        // 27.0 ms per decode window for K=10 and 17.5 ms for the RTX 4090 alone.
        CHECK(fewer_cards(27.0, {17.5}, 20.0) == 1);
        // Here the predicted time is almost equal with and without the first card.  The rule keeps the two cards.
        CHECK(fewer_cards(76.0, {78.0}, 20.0) == 0);
        CHECK(fewer_cards(27.0, {25.0}, 20.0) == 0);    // 7% less is below the threshold
        CHECK(fewer_cards(27.0, {21.6}, 20.0) == 1);    // exactly 20% less is sufficient
        CHECK(fewer_cards(27.0, {21.7}, 20.0) == 0);
        // This case has four different cards.  The rule selects the lowest time.  Here it is the time without the first two
        // stages.
        CHECK(fewer_cards(30.0, {24.0, 21.0, 26.0}, 20.0) == 2);
        CHECK(fewer_cards(30.0, {24.0, 25.0, 26.0}, 20.0) == 1);
        CHECK(fewer_cards(30.0, {29.0, 28.0, 20.0}, 20.0) == 3);   // only the last card alone is 20% faster
        // This case has ten cards (one fast, nine slow).  The time decreases while the rule removes slow cards.  It increases
        // when the caches become too small.
        CHECK(fewer_cards(45.0, {41.0, 38.0, 35.0, 33.0, 31.0, 30.0, 29.5, 31.0, 36.0}, 20.0) == 7);
        // For equal times, the rule keeps more cards.
        CHECK(fewer_cards(30.0, {20.0, 20.0, 20.0}, 20.0) == 1);
        // The result is 0 for no candidate, for a placement without a prediction, and for a disabled rule.
        CHECK(fewer_cards(27.0, {}, 20.0) == 0);
        CHECK(fewer_cards(0.0, {17.5}, 20.0) == 0);
        CHECK(fewer_cards(27.0, {0.0}, 20.0) == 0);     // a value of 0 or less has no prediction
        CHECK(fewer_cards(27.0, {17.5}, 0.0) == 0);
        CHECK(fewer_cards(27.0, {17.5}, -5.0) == 0);

        // STRATA_SPLIT_FEWER_PCT sets the threshold in percent.  0 disables the rule.  An invalid value gives the default.
        CHECK(fewer_cards_pct_resolve(nullptr) == kFewerCardsPct);
        CHECK(fewer_cards_pct_resolve("") == kFewerCardsPct);
        CHECK(fewer_cards_pct_resolve("35") == 35.0);
        CHECK(fewer_cards_pct_resolve("0") == 0.0);
        CHECK(fewer_cards_pct_resolve("x") == kFewerCardsPct);
        CHECK(fewer_cards_pct_resolve("-5") == kFewerCardsPct);
        // the line names the exact setting (#6758): one kept card -> `--gpu N` without `--layer-split`; several -> hide the others and keep `--layer-split auto`
        {
            const std::string one = fewer_cards_advice("CUDA0 (NVIDIA GeForce RTX 3060)", "CUDA1 (NVIDIA GeForce RTX 4090)", {1}, 17.5, 27.0, "10");
            CHECK(one.find("FEWER CARDS - without CUDA0 (NVIDIA GeForce RTX 3060)") != std::string::npos);
            CHECK(one.find("predicts 17.5 ms") != std::string::npos);
            CHECK(one.find("35% less than K=10 (27.0 ms)") != std::string::npos);
            CHECK(one.find("`--gpu 1` and no `--layer-split`") != std::string::npos);
            CHECK(one.find("strata launch --gpu-roles") != std::string::npos);
            CHECK(one.find("MAYA_SPLIT_FEWER_PCT=0") != std::string::npos);
            const std::string two = fewer_cards_advice("CUDA0 (A)", "CUDA1 (B), CUDA2 (C)", {1, 2}, 20.0, 30.0, "5,9");
            CHECK(two.find("CUDA_VISIBLE_DEVICES=1,2") != std::string::npos);
            CHECK(two.find("keep `--layer-split auto`") != std::string::npos);
            CHECK(two.find("`--gpu ") == std::string::npos);
        }
        std::printf("split_rules_test: fewer cards: RTX 4090 + RTX 3060 (27.0 and 17.5 ms) removes %d stage, 4 cards remove %d, "
                    "10 cards remove %d\n",
                    fewer_cards(27.0, {17.5}, kFewerCardsPct), fewer_cards(30.0, {24.0, 21.0, 26.0}, kFewerCardsPct),
                    fewer_cards(45.0, {41.0, 38.0, 35.0, 33.0, 31.0, 30.0, 29.5, 31.0, 36.0}, kFewerCardsPct));
    }
    if (failed == 0) std::printf("split_rules_test: ok\n");
    return failed ? 1 : 0;
}
