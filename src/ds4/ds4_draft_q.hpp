// src/ds4/ds4_draft_q.hpp - DS4_DSPARK_SAMPLE=1 with --parallel: whether a conversation's verified drafts were drawn from
// the drafter's distribution q, and through which chain.
//
// A multi draft pass (Model::draft_multi) draws the drafts of each sampled conversation from q - one kept list a draft,
// on the head device, in a block of that conversation's own - through the conversation's chain: its temperature /
// top_p / top_k / min_p / seed, a draft i at the counter its verify will use for row i.  The verify keeps a draft d with
// probability min(1, p(d) / q(d)) and draws from max(0, p - q) when it does not, so it needs the q of exactly the draft
// it judges.  Drafts of another chain or position, or ones since replaced, are judged as points instead (q 1 at the
// draft): exact for any draft, whatever picked it, only without the gain.  This is the host's record of the pass and the
// check that tells the two apart - no CUDA in it, so a CPU test can run it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

struct DraftQRec {
    bool valid = false;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 0, counter = 0;
    int64_t pos = 0;        // the conversation's position when it drafted (the verify window's p0)
    std::vector<int> ids;   // the tokens drawn, a draft each (the host copy comes with the pass's read back)

    void clear() {
        valid = false;
        ids.clear();
    }
    // the pass drew this conversation's drafts through this chain at `at` (their ids to follow)
    void arm(int64_t at, float t, float tp, int tk, float mp, uint64_t sd, uint64_t ctr) {
        valid = true;
        pos = at;
        temperature = t;
        top_p = tp;
        top_k = tk;
        min_p = mp;
        seed = sd;
        counter = ctr;
        ids.clear();
    }
    // the verify of the first n of `drafts` at p0 on chain (t, tp, tk, mp, sd, ctr): true when they are the drafts the
    // record drew through that very chain at that position - the first n of them, as a round's cut leaves a prefix.
    // Used up by the asking: only the first ask can say true
    bool take(int64_t p0, float t, float tp, int tk, float mp, uint64_t sd, uint64_t ctr, const std::vector<int>& drafts,
              int n) {
        const bool own = valid && n > 0 && (int) ids.size() >= n && (int) drafts.size() >= n && pos == p0 &&
                         temperature == t && top_p == tp && top_k == tk && min_p == mp && seed == sd && counter == ctr &&
                         std::equal(ids.begin(), ids.begin() + n, drafts.begin());
        valid = false;
        return own;
    }
};

}  // namespace maya::ds4
