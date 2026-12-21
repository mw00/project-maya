// src/hy4/hy4_answer.hpp - one answer's host side, with no GPU in it: which token goes out, how many drafts the next
// window may have, which of a window's rows are kept, and when the answer ends.  Sampling, penalties, the thinking
// budget, STOP and WRAP are here and nowhere else: maya-hy4's serve loop asks it, tests/hy4_answer_test.cpp runs it
// beside the loop it was taken from.
//
// An answer stands at one of two places.  Between two windows: `tok` is drawn, neither written nor read.  After show():
// `tok` is written and not read yet - the next window begins with it.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "hy4_inside.hpp"
#include "hy4_lookup.hpp"
#include "hy4_sample.hpp"
#include "mm3_sample.hpp"

namespace hy4 {

// The drafts a step may add to its usual ones: one more for every `need` steps in a row whose drafts were all kept, up
// to n_more (need 0: n_more always) - and none for a while once the added drafts are not being kept: an added draft
// costs a draft step and a token more in the window, about half of what a kept token is worth, so while fewer than
// half of the recent ones held (the first one counts: nothing is assumed of a text) they are left out for a number of
// steps that doubles each time, until one is kept again.
struct Extra {
    int n_more = 0, need = 1;
    int streak = 0, pause = 0, wait = 16;
    double rate = 0.55;   // (the added drafts kept, lately)
    int now() {
        if (pause > 0) {
            --pause;
            return 0;
        }
        return need > 0 ? std::min(n_more, streak / need) : n_more;
    }
    // a step's k drafts in the window, `kept` of them kept; base: its usual drafts
    void seen(int k, int kept, int base) {
        streak = k > 0 && kept == k ? streak + 1 : 0;
        if (k <= base) return;
        const bool held = kept > base;
        rate = 0.875 * rate + (held ? 0.125 : 0.0);
        if (held) wait = 16;
        if (rate < 0.5) {
            pause = wait;
            wait = std::min(wait * 2, 512);
            rate = 0.55;
        }
    }
};

struct Answer {
    mm3::sample::Req r;                    // (its penalties moved to pen)
    std::vector<int>* state = nullptr;     // the conversation's tokens in the caches: the prompt's, then the answer's
    const std::vector<int>* eos = nullptr;
    const std::atomic<bool>*stop = nullptr, *wrap = nullptr;
    int64_t max_ctx = 0;
    int V = 0, n_draft = 0;                // (the vocabulary; a step's usual drafts)
    // --parallel above 1: the token an answer ends with never counts as read.  Off: it is in `state` where it was a kept
    // draft and not where it was drawn, and which of the two depends on the drafts each window had, so on the neighbours
    bool end_unread = false;
    Extra extra;
    Lookup* copy = nullptr;                // (--lookup: the text so far and its runs; none: no copy drafts)
    int run = 0;                           // (the copy's run of this step, tokens in copy->buf)
    bool run_taken = false;                // (this step's drafts are the run's)
    InsideCursor swaps{nullptr};           // (HY4_HOT_INSIDE's points)
    std::mt19937_64 rng;
    Penalties pen;
    Weights wts;                           // (plain sampling's rows)
    bool in_think = false;
    bool shown = false;                    // (tok written, not read yet)
    int tok = -1;
    long long produced = 0, offered = 0, kept = 0;
    const char* finish = "length";

    /// The prompt is read (`state` holds it), `row` are its last token's logits: the first token drawn
    template <class Top>
    void begin(uint64_t seed, float* row, Top&& row_top) {
        rng.seed(seed);
        in_think = r.think_budget > 0 && r.think_end >= 0;
        pen.take(r, V);
        tok = mm3::sample::draw(row_dist(row, V, r, *state, pen.apply(row, *state, row_top(0))), rng);
    }
    /// `tok` written (tell(token) writes its line; the budget's end or WRAP put the end of thinking in its place).  False:
    /// the answer ends with it, or before it (STOP).  Asked again before the next take(): nothing is written twice
    template <class Tell>
    bool show(Tell&& tell) {
        if (stop->load()) {
            finish = "cancel";
            return false;
        }
        if (shown) return true;
        shown = true;
        if (in_think && (produced >= r.think_budget || wrap->load()) && tok != r.think_end) tok = r.think_end;
        return out(tok, tell);
    }
    /// The most drafts that can still be answer tokens (max_new, the context, the thinking budget; no window crosses a
    /// point of HY4_HOT_INSIDE)
    long long room() const {
        const int64_t pos = (int64_t) state->size();
        long long n = std::min<long long>(r.max_new - produced, max_ctx - pos - 2);
        if (in_think) n = std::min<long long>(n, r.think_budget - produced);
        if (in_think && wrap->load()) n = 0;
        return swaps.drafts(produced, n);
    }
    /// The copy's run for this step, before the drafter is asked (room: room()'s; drafter: one is loaded and on).  True:
    /// drafts and k are the run's, the drafter is not asked
    bool copy_first(long long room, bool drafter, std::vector<int>& drafts, int& k) {
        run = copy ? copy->propose(room) : 0;
        run_taken = run > 0 && copy->take(run, false, drafter, drafts, k);
        return run_taken;
    }
    /// ... and beside the drafter's own drafts, k of them above the floor: the run where it goes on from them
    void copy_after(std::vector<int>& drafts, int& k) { run_taken = copy && copy->take(run, true, true, drafts, k); }
    /// The window of `tok` and the k drafts d is read: rows its k + 1 rows of logits, row_top(i) row i's largest value's
    /// index or -1.  The drafts kept are written, the token after them drawn.  False: the answer ended with one of them
    /// (the tokens before `tok` and up to the last one written are in `state`; end_unread: that one is not)
    template <class Top, class Tell>
    bool take(const int* d, int k, float* rows, Top&& row_top, Tell&& tell) {
        state->push_back(tok);
        shown = false;
        offered += k;
        const long long kept0 = kept;
        const bool plain = plain_sampling(r);
        bool more = true;
        for (int i = 0; more; ++i) {
            float* const row = rows + (size_t) i * (size_t) V;
            const int top = pen.apply(row, *state, row_top(i));
            bool keep = false;
            if (plain) {   // (the row's weights, no copies)
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                wts.of(row, V, r.temperature, top);
                keep = i < k && u01(rng) < wts.p(d[i]);
                if (!keep) tok = wts.draw(u01(rng), i < k ? d[i] : -1);
            } else {
                const auto q = row_dist(row, V, r, *state, top);
                if (i == k) {   // (every draft kept: the model's token after them)
                    tok = mm3::sample::draw(q, rng);
                } else if (!(r.temperature > 0.0f)) {
                    keep = q[0].first == d[i];
                    if (!keep) tok = q[0].first;
                } else {
                    double p = 0;
                    for (const auto& [t, x] : q)
                        if (t == d[i]) p = x;
                    keep = std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p;
                    if (!keep) tok = mm3::sample::draw(q, rng, d[i]);
                }
            }
            if (!keep) break;
            ++kept;
            if (stop->load()) {
                finish = "cancel";
                more = false;
                break;
            }
            more = out(d[i], tell);
            if (more || !end_unread) state->push_back(d[i]);
        }
        const int held = (int) (kept - kept0);
        if (run_taken) copy->seen(k, held);
        else extra.seen(k, held, n_draft);
        if (copy) copy->judge(run, d, held, more ? tok : -1);
        run = 0;
        run_taken = false;
        return more;
    }

  private:
    // one token out: false when the answer ends with it (an end token, max_new, the context)
    template <class Tell>
    bool out(int t, Tell&& tell) {
        ++produced;
        if (copy) copy->add(t);
        if (in_think && t == r.think_end) in_think = false;
        tell(t);
        if (std::find(eos->begin(), eos->end(), t) != eos->end()) {
            finish = "stop";
            return false;
        }
        return produced < r.max_new && (int64_t) state->size() + 2 < max_ctx;
    }
};

}  // namespace hy4
