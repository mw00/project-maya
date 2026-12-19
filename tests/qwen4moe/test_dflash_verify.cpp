// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#include "q4_draft.h"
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
    std::puts("Trained draft verification and rejection match greedy decode");
}
