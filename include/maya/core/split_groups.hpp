#pragma once
// The split decode's groups (MAYA_GLM_SPLIT_ROWS = k): which of the requests ready for a step go through the parts
// together.  The groups pipeline across the split - while one group's token is on the second GPU, the next one's is
// on the first - so ONE group leaves every GPU but one idle at any moment.
//
// The old rule (greedy) fills groups of k in turn: at k or fewer requests that is one group, and the GPUs take turns
// (two GPUs, k 4, 4 requests: slower than k 2).  MAYA_GLM_EVEN_GROUPS=1 instead cuts the requests running in all
// (`active`) into G = max(2, ceil(active / k)) groups of near-equal size, s = ceil(active / G) at most: k 4 is then
// two groups of 2 at 4 requests (the pipeline full) and two of 4 at 8.  The size comes from all the running requests,
// not from the ones ready now: in steady state the ready ones are the group that just came back, and cutting those
// again (4 -> 2 + 2 -> 1 + 1 ...) would leave groups of one.
//
// MAYA_GLM_EVEN_GROUPS=2 is that rule, and three requests in three groups of one row: of two groups there, one of
// two rows and one of one, the two-row group's next step can only be issued once its own token is back, and until
// then the cards, done with the one-row group's step, wait (two Arc Pro B60s with an MI50 beside each, the
// engine's bench at three requests: 43.2 against 37.6 tokens/s).
#include <algorithm>
#include <vector>

namespace maya::core {

/// The sizes of the groups `ready` requests go in, in order (each 1..k, summing to `ready`); `active` requests run in
/// all (ready and in flight), k >= 1.  even = 0: groups of k and the rest (the old rule); 1: near-equal groups,
/// two at least; 2: as 1, and three requests in three groups of one row.
inline std::vector<int> split_groups(int ready, int active, int k, int even) {
    std::vector<int> out;
    if (ready <= 0) return out;
    k = std::max(1, k);
    if (even <= 0) {
        for (int left = ready; left > 0; left -= k) out.push_back(std::min(k, left));
        return out;
    }
    active = std::max(active, ready);
    const int groups = active <= 1 ? 1 : even >= 2 && active == 3 ? 3 : std::max(2, (active + k - 1) / k);
    const int size = std::min(k, (active + groups - 1) / groups);
    // the ready ones in ceil(ready / size) groups, the sizes differing by one at most (7 at size 3: 3 2 2)
    const int n = (ready + size - 1) / size;
    for (int i = 0; i < n; ++i) out.push_back(ready / n + (i < ready % n ? 1 : 0));
    return out;
}

}  // namespace maya::core
