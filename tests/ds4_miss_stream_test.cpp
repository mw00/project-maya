#include "../src/ds4/ds4_miss_stream.inc"

#include <cstdio>
#include <vector>

using ds4_miss_stream::SplitEntry;
using ds4_miss_stream::split;

static bool check(const char* name, const std::vector<int>& got, const std::vector<int>& want) {
    if (got == want) return true;
    std::fprintf(stderr, "FAIL: %s\n", name);
    return false;
}

int main() {
    bool ok = true;
    const std::vector<SplitEntry> ten(10, {1, true});
    ok &= check("two links", split(ten, {0.42, 0.57}, 0.25, 2, false),
                {0, 1, 0, 1, 0, -1, -1, -1, -1, -1});
    ok &= check("descending rows and stable ties",
                split({{1, true}, {4, true}, {4, true}, {1, true}}, {0.4}, 0.25, 2, false),
                {-1, 0, 0, -1});
    ok &= check("minimum", split({{1, true}}, {0.1}, 0.25, 2, false), {-1});
    ok &= check("force overrides minimum", split({{1, true}}, {1.0}, 0.25, 2, true), {0});
    ok &= check("force and eligibility", split({{1, true}, {1, false}, {2, true}}, {0.4, 0.5}, 0.25, 2, true),
                {1, -1, 0});
    ok &= check("no devices", split(ten, {}, 0.25, 2, true), std::vector<int>(10, -1));
    ok &= check("invalid link", split(ten, {0.0}, 0.25, 2, true), std::vector<int>(10, -1));
    ok &= check("tie uses first link", split({{1, true}, {1, true}}, {0.1, 0.1}, 0.25, 2, true), {0, 1});
    // several links: an expert to the link that would finish it first, while that is before the CPU lane's rest
    const std::vector<SplitEntry> twelve(12, {1, true});
    ok &= check("three links, uneven costs", split(twelve, {0.42, 0.60, 1.60}, 0.25, 2, false),
                {0, 1, 0, 1, 0, 2, -1, -1, -1, -1, -1, -1});
    ok &= check("two links, rows first", split({{1, true}, {3, true}, {2, true}, {1, true}}, {0.42, 0.60}, 0.25, 2, false),
                {-1, 0, 1, -1});
    ok &= check("force balances the links", split(std::vector<SplitEntry>(5, {1, true}), {0.42, 0.60}, 0.25, 2, true),
                {0, 1, 0, 1, 0});
    ok &= check("force, three links", split(std::vector<SplitEntry>(6, {1, true}), {0.42, 0.60, 1.60}, 0.25, 2, true),
                {0, 1, 0, 1, 0, 2});
    ok &= check("minimum counts eligible experts only",
                split({{1, true}, {1, false}, {1, false}}, {0.42, 0.60}, 0.25, 2, false), {-1, -1, -1});
    ok &= check("one link is the first of several", split(ten, {0.42}, 0.25, 2, false),
                {0, 0, 0, 0, -1, -1, -1, -1, -1, -1});
    // a link's fixed cost (0.28 ms before a 0.55 ms expert, the CPU lane 0.14 ms an expert): a request of few experts
    // keeps them all - one expert on the link would finish after the CPU lane had done every one - a larger one splits
    auto n_gpu = [](int n, double fixed) {
        const std::vector<int> to = split(std::vector<SplitEntry>((size_t) n, {1, true}), {0.55}, 0.14, 1, false,
                                          fixed > 0.0 ? std::vector<double>{fixed} : std::vector<double>{});
        int g = 0;
        for (int x : to) g += x >= 0;
        return g;
    };
    for (int n = 1; n <= 5; ++n) ok &= check("fixed cost: few experts stay on the CPU lane", {n_gpu(n, 0.28)}, {0});
    ok &= check("fixed cost: 6 experts, one to the link", {n_gpu(6, 0.28)}, {1});
    ok &= check("fixed cost: 8 experts, one to the link", {n_gpu(8, 0.28)}, {1});
    ok &= check("fixed cost: 12 experts, two to the link", {n_gpu(12, 0.28)}, {2});
    ok &= check("no fixed cost: 4 experts, one to the link (as before)", {n_gpu(4, 0.0)}, {1});
    ok &= check("fixed cost: the heaviest experts first",
                split({{1, true}, {1, true}, {4, true}, {1, true}, {1, true}, {1, true}}, {0.55}, 0.14, 1, false, {0.28}),
                {-1, -1, 0, -1, -1, -1});
    ok &= check("fixed cost: once a link, the second link pays its own",
                split(std::vector<SplitEntry>(14, {1, true}), {0.55, 0.55}, 0.14, 1, false, {0.28, 0.28}),
                {0, 1, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1});
    ok &= check("fixed cost: force takes every expert all the same",
                split(std::vector<SplitEntry>(3, {1, true}), {0.55}, 0.14, 1, true, {0.28}), {0, 0, 0});
    return ok ? 0 : 1;
}
