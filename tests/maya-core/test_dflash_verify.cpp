// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_draft.h"
#include "q4_dflash_drafter.h"
#include "q4_fake_backend.h"
#include "q4_modes.h"
#include <cstdio>

namespace {
class proposals final : public q4::drafter {
public:
    int calls = 0;
    q4::draft_source source() const override { return q4::draft_source::trained; }
    const char * name() const override { return "test"; }
    bool reads_sequence() const override { return true; }
    void propose(const q4::draft_query & q, q4::draft_proposal & out) override {
        if (size_t(q.be->seq_len(q.seq) + 1) != q.n_hist) throw q4::error("stale verifier history");
        out.clear();
        const auto vocab = q.be->info().n_vocab;
        out.tokens = q4test::fake_greedy({q.hist, q.hist + q.n_hist}, vocab, q.n_max);
        if (++calls % 2) out.tokens.back() = (out.tokens.back() + 1) % int(vocab);
    }
};

// At depths zero and two the target token ranks just behind all the
// deliberately wrong choices. Other depths require the right predecessor.
class branches final : public q4::drafter {
    q4::dflash_detail::proposal_tree tree;
    std::vector<int32_t> expected;
public:
    int width = 0, resumed = 0, nested = 0, boundary = 0;
    q4::draft_source source() const override { return q4::draft_source::trained; }
    const char * name() const override { return "branches"; }
    bool reads_sequence() const override { return true; }
    void begin(const int32_t *, size_t) override {
        tree.depth = resumed = nested = boundary = 0;
    }
    void propose(const q4::draft_query & q, q4::draft_proposal & out) override {
        out.clear();
        const int pos = int(q.be->seq_len(q.seq));
        if (size_t(pos + 1) != q.n_hist) throw q4::error("stale branch history");
        const int count = tree.limit(pos, q.n_max);
        if (!count) return;
        const auto select = [&](int i, int parent) {
            return tree.expand(i, parent, [&](int prev, int id, float unary, const float *) {
                const bool right = prev == (i ? expected[i - 1] : tree.anchor);
                if (!right) return -unary;
                if ((i == 0 || i == 2) && id == expected[i]) return -float(std::max(width, 1)) - 0.5f;
                return unary;
            });
        };
        if (tree.resume(pos, q.hist, count, out.tokens, select)) {
            ++resumed;
            const int k = pos - tree.root;
            if (k == 3) ++nested;
            const auto & siblings = tree.levels[k - 1].children;
            if (siblings[0] != q.hist[pos] || siblings[width] != (q.hist[pos] + 1) % int(q.be->info().n_vocab) ||
                out.tokens.size() != expected.size() - k || out.tokens.front() != expected[k])
                throw q4::error("wrong subtree after rollback");
            return;
        }
        tree.start(pos, q.n_max, width);
        if (count < q.n_max) {
            if (tree.width || pos % 128 + count > 127) throw q4::error("unsafe boundary");
            ++boundary;
        }
        const int vocab = int(q.be->info().n_vocab);
        expected = q4test::fake_greedy({q.hist, q.hist + q.n_hist}, vocab, count);
        int parent = tree.anchor = q.hist[pos];
        for (int i = 0; i < count; ++i) {
            auto & l = tree.levels[i];
            for (int j = 0; j < q4::dflash_model::top_k; ++j) {
                l.ids[j] = (expected[i] + j) % vocab;
                l.unary[j] = -float(j);
            }
            parent = select(i, parent);
            out.tokens.push_back(parent);
        }
    }
};
}

int main() {
    q4test::fake_backend be;
    q4::ids_run_options o;
    o.ids.assign(125, 11);
    o.n_predict = 35;
    const auto want = q4::run_ids(be, o).out;
    proposals draft;
    o.trained = &draft;
    for (int window : {2, 8}) {
        o.window = window;
        draft.calls = 0;
        const auto r = q4::run_ids(be, o);
        if (r.out != want || r.ended || draft.calls < 2 || r.draft_stats.empty()) return 1;
    }
    o.end_ids = {want[3]};
    const auto stop = q4::run_ids(be, o);
    const auto end = std::find(want.begin(), want.end(), want[3]);
    if (!stop.ended || stop.out != std::vector<int32_t>(want.begin(), end + 1)) return 1;
    // Zero-token and single-token exits with a trained drafter must handle empty/short outputs safely.
    {
        q4::ids_run_options zero = o;
        zero.n_predict = 0;
        zero.end_ids.clear();
        const auto empty_res = q4::run_ids(be, zero);
        if (!empty_res.out.empty() || empty_res.ended) return 4;

        q4::ids_run_options one = o;
        one.n_predict = 1;
        one.end_ids.clear();
        const auto one_len = q4::run_ids(be, one);
        if (one_len.out.size() != 1 || one_len.out[0] != want[0] || one_len.ended) return 4;

        one.end_ids = {want[0]};
        const auto one_stop = q4::run_ids(be, one);
        if (one_stop.out.size() != 1 || one_stop.out[0] != want[0] || !one_stop.ended) return 4;
    }
    branches b;
    o.trained = &b;
    for (int width = 0; width <= 4; ++width) {
        b.width = width;
        o.end_ids.clear();
        const auto r = q4::run_ids(be, o);
        if (r.out != want || r.ended || !b.boundary || (width ? !b.nested : b.resumed != 0)) return 2;
        for (int i : {4, 5, 6, 7}) {
            o.end_ids = {want[i]};
            const auto stopped = q4::run_ids(be, o);
            const auto last = std::find(want.begin(), want.end(), want[i]);
            if (!stopped.ended || stopped.out != std::vector<int32_t>(want.begin(), last + 1)) return 3;
        }
    }
    std::puts("Trained draft verification and rejection match greedy decode");
    return 0;
}
