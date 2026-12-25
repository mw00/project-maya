#include "ik2_pfx_cost.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

namespace cost = ik2::pfx_cost;

struct Plan {
    std::vector<std::int8_t> owners;
    std::size_t peer_rows = 0;
};

template <std::size_t Experts>
Plan plan(std::array<int, Experts> counts, std::array<int, Experts> local,
          std::array<std::uint8_t, Experts> held, cost::ReturnTraffic traffic, bool price_subtotals,
          std::array<double, 3> links = {16, 16, 0}) {
    Plan result;
    result.peer_rows = cost::assign(counts.size(), counts.data(), local.data(), held.data(), links, 32, 8,
                                   0.01, 0.01, traffic, price_subtotals, result.owners);
    return result;
}

int main() {
    const cost::ReturnTraffic traffic{4, 16, 128, true};
    assert(traffic.bytes(0) == 0 && !traffic.subtotal(0));
    assert(traffic.bytes(7) == 112 && !traffic.subtotal(7));
    assert(traffic.bytes(8) == 64 && traffic.subtotal(8));
    assert(traffic.bytes(9) == 64 && traffic.subtotal(9));

    const std::array<int, 4> counts{4, 3, 1, 4};
    const std::array<int, 4> local{-1, -1, -1, 0};
    const std::array<std::uint8_t, 4> held{1, 1, 0, 0};
    const auto legacy = plan(counts, local, held, traffic, false);
    const auto updated = plan(counts, local, held, traffic, true);
    assert((legacy.owners == std::vector<std::int8_t>{1, 1, 0, 0}));
    assert(legacy.peer_rows == 7 && traffic.bytes(legacy.peer_rows) == 112);
    assert((updated.owners == std::vector<std::int8_t>{1, 1, 1, 0}));
    assert(updated.peer_rows == 8 && traffic.bytes(updated.peer_rows) == 64);

    const auto below = plan(std::array<int, 4>{4, 2, 1, 4}, local, held, traffic, true);
    assert(below.owners == legacy.owners && below.peer_rows == 6);
    const auto already = plan(std::array<int, 4>{4, 4, 1, 4}, local, held, traffic, true);
    assert(already.owners == updated.owners && already.peer_rows == 9);

    auto unavailable = traffic;
    unavailable.subtotal_available = false;
    assert(plan(counts, local, held, unavailable, true).owners == legacy.owners);
    assert(unavailable.bytes(8) == 128);

    const cost::ReturnTraffic short_scratch{8, 16, 7 * 16, true};
    const auto scratch = plan(std::array<int, 4>{4, 4, 4, 4}, std::array<int, 4>{-1, -1, -1, -1},
                              std::array<std::uint8_t, 4>{1, 1, 1, 1}, short_scratch, true);
    assert((scratch.owners == std::vector<std::int8_t>{1, 1, 1, 1}));
    assert(scratch.peer_rows == 16 && short_scratch.bytes(scratch.peer_rows) == 256);
    assert(!short_scratch.subtotal(scratch.peer_rows));
    assert(!short_scratch.fits(8));
    const auto no_peer = plan(counts, local, held, unavailable, true, {16, 0, 0});
    assert((no_peer.owners == std::vector<std::int8_t>{0, 0, 0, 0}) && no_peer.peer_rows == 0);

    const auto all_resident = plan(counts, std::array<int, 4>{-1, -1, 1, 0}, held, traffic, true);
    assert(all_resident.owners == legacy.owners && all_resident.peer_rows == 7);
    const auto other_peer = plan(counts, local, std::array<std::uint8_t, 4>{1, 2, 0, 0},
                                 unavailable, false, {16, 16, 16});
    assert(other_peer.owners[0] == 1 && other_peer.owners[1] == 2 && other_peer.owners[3] == 0);

    std::puts("prefill planner: subtotal threshold, exhausted scratch, disabled placement, and resident ownership passed");
}
