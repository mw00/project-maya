// src/hy4/hy4_lookup.hpp - maya-hy4's copy drafts (--lookup), with no GPU in them: hy4_answer.hpp tells them what a step
// made, the serve loop and --gen ask them for a step's drafts, tests/hy4_answer_test.cpp runs them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "maya/spec/suffix_drafter.hpp"

namespace hy4 {

constexpr int kMaxWindow = 16;   // (hy4_kernels.cuh's kMaxWin, which a program without a GPU cannot include)

// The copy drafts (--lookup on|off, on; HY4_LOOKUP=0 off): where an answer repeats text it has seen - its prompt or
// itself: an edit, a quote, a refactor - the tokens that followed the longest earlier occurrence of its last tokens
// (maya::spec's suffix drafter: no weights, no GPU, microseconds) are drafts the model keeps many of at once, a window
// of up to 8 tokens for one pass and no draft step before it.  Every step the run is set against what the step then
// made (the drafts kept and the token after them) at no cost: a run is taken without asking the drafter once the runs
// before it foretold `hot_need` tokens in a row and its match is `match_need` long - and, before that, where the
// drafter's own drafts agree with its start as far as they go and it is longer than they are.  With no drafter loaded:
// where the match is `need` tokens long.  Verified token by token like the drafter's, so the tokens are the model's
// either way.
struct Lookup {
    static constexpr int kMaxMatch = 64;
    maya::spec::SuffixDrafter sd{3, kMaxMatch, (size_t) 1 << 19};
    bool on = false;
    // (a run of 7 drafts - a window of 8 tokens: 18 ms on eight RTX 5060 Ti, where the drafter's 5 are 13.6 - and, once
    //  such a window was kept whole, of up to cap_max: 16 tokens are 31 ms, every token past the 8th 1.5 to 1.7 ms;
    //  back to 7 after a window that was not kept whole)
    int cap_max = kMaxWindow - 1, cap0 = 7, cap = 7, need = 12, hot_need = 4, match_need = 6;
    int hot = 0;      // (the tokens in a row the runs foretold, up to now)
    int prev_n = 0, prev_match = 0, since = 0;   // (the run before: its length and match, the tokens made since)
    long long off = 0, acc = 0, rounds = 0;
    int32_t buf[kMaxWindow];
    void start(const int* ids, size_t n) {
        if (!on) return;
        sd.reset();
        sd.append(ids, n);
        hot = 0;
        cap = std::min(cap0, cap_max);
        prev_n = prev_match = since = 0;
    }
    void add(int t) {
        if (!on) return;
        sd.append(t);
        ++since;
    }
    // the run after the text's last tokens -> buf (0: none)
    // (a run that goes on where the one before it stood has its match longer by the tokens made since: one whose match
    //  is shorter is another place in the text - what the runs before it foretold says nothing of it - and a run past
    //  7 drafts is taken from a match of 16 and more)
    int propose(long long room) {
        if (!on || room <= 0 || cap_max <= 0) return 0;
        int n = sd.propose((int) std::min<long long>(room, cap), buf);
        const int m = n > 0 ? sd.last_match() : 0;
        if (n <= 0 || prev_n <= 0 || m < std::min(kMaxMatch, prev_match + since)) hot = 0;
        if (n > cap0 && m < 16) n = cap0;
        prev_n = n;
        prev_match = m;
        since = 0;
        return n;
    }
    int match() const { return sd.last_match(); }
    bool sure() const { return hot >= hot_need && match() >= match_need; }
    void seen(int k, int kept) {   // (a window of the run's drafts: counted, the next run's length by it)
        ++rounds;
        off += k;
        acc += kept;
        cap = kept == k && k >= std::min(cap0, cap_max) ? cap_max : std::min(cap0, cap_max);
    }
    // the step's run (nl tokens in buf) against what the step made: the drafts kept, then the token after them
    // (next < 0: none - the answer ended)
    void judge(int nl, const int* kept_tok, int kept, int next) {
        if (!on) return;
        int n = 0;
        bool right = nl > 0;
        for (int i = 0; right && i < kept && i < nl; ++i, ++n) right = buf[i] == kept_tok[i];
        if (right && kept < nl && next >= 0) {
            right = buf[kept] == next;
            ++n;
        }
        hot = right && n > 0 ? std::min(hot + n, 1 << 20) : 0;
    }
    // This step's drafts from a run of nl tokens (propose's) and the drafter's own (drafts, k of them above the floor;
    // none where it was not asked): true where the run is taken - drafts and k are then the run's
    bool take(int nl, bool asked, bool drafter, std::vector<int>& drafts, int& k) {
        if (nl <= 0) return false;
        if (asked) {
            if (drafts.empty()) return false;
            const size_t lim = std::min(drafts.size(), (size_t) nl);
            for (size_t i = 0; i < lim; ++i)
                if (drafts[i] != buf[i]) return false;
            if (nl <= k) return false;   // (no longer than the drafter's own)
        } else if (!sure() && (drafter || match() < need)) {
            return false;
        }
        drafts.assign(buf, buf + nl);
        k = nl;
        return true;
    }
};
struct LookupArgs {
    bool on = true;
    int cap_max = kMaxWindow - 1, need = 12, hot_need = 4;
};

}  // namespace hy4
