// Project Maya - nemochonk
//
// Unit tests for batched drafting (MAYA_NC_BATCH_DRAFT=mtp): several conversations' rounds, each one's pending token
// and its drafts, appended through ONE backend::step_batch() call, then kept or cut back per conversation.
//   1. bd_cost: what a conversation's round is charged of a batched step (its draft policy's verify time).
//   2. bd_fit (several rounds' drafts fitted to a step's rows by expected value) and bd_rows_ms (what a row costs,
//      from the rounds).
//   3. The decode loop's round in two halves around a batched draft (prepare_split / backend::draft_batch /
//      prepare_join) plans what prepare() plans, greedy and sampled (the same tokens and draft counts from the same
//      seed); trim_plan cuts a planned round back.
//   4. The engine's round with them (batch_draft_plan in nc_serve.cpp) on a made-up model (a hash of a sequence's
//      inputs) whose batched draft runs the chains a depth at a time, as the GPU's does, with a draft head that is
//      wrong every n-th draft: every conversation writes exactly the tokens of a plain decode without drafts, with
//      a verify window on the backend (window_keep) and without one (restore points), its sequence is cut back to
//      what was kept whatever the fit took, with conversations that join, end and are cancelled between the rounds.
//   5. MAYA_NC_BATCH_GRAPH_WIN: the bookkeeping of the batch graph's compositions (nc_backend.h): the canonical row
//      order of a step's entries, a composition's key, how many compositions conversations and rows make, and the
//      sightings before a capture.
#include "nc_draft.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fail;
    }
}

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

constexpr uint32_t V = 48;

void toy_row(uint64_t h, float * out) {
    for (uint32_t i = 0; i < V; ++i) {
        h      = mix(h + 0x9e3779b97f4a7c15ull);
        out[i] = (float) ((double) (h >> 11) / (double) (1ull << 53)) * 6.0f;
    }
    out[(size_t) (mix(h) % V)] += 2.5f;  // one likely token, a few near it
}

// A model that is a hash of a sequence's inputs, with the calls the decode loop and the batched step use.
class toy_backend final : public nc::backend {
  public:
    // tell_p: the head says its confidences (draft_p) and gives its rows (draft_nucleus); depth_major: draft_batch
    // runs the chains a depth at a time, each chain to its n_max, and cuts at p_min afterwards (as the GPU's does)
    toy_backend(int window, int wrong_every, bool tell_p = false, bool depth_major = false)
        : wrong_every_(wrong_every), tell_p_(tell_p), depth_major_(depth_major) {
        info_.name          = "toy";
        info_.n_vocab       = V;
        info_.n_embd        = 1;
        info_.n_ctx         = 1 << 20;
        info_.n_seq_max     = 16;
        info_.mtp           = true;
        info_.verify_window = window;
    }
    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory       memory() const override { return nc::backend_memory(); }
    nc::backend_counters     counters() const override { return nc::backend_counters(); }
    int32_t                  seq_new() override {
        seqs_.emplace_back();
        win_.push_back(-1);
        return (int32_t) seqs_.size() - 1;
    }
    void    seq_free(int32_t) override {}
    void    seq_clear(int32_t s) override { seqs_.at((size_t) s).clear(); }
    void    seq_copy(int32_t a, int32_t b) override { seqs_.at((size_t) b) = seqs_.at((size_t) a); }
    int64_t seq_len(int32_t s) const override { return (int64_t) seqs_.at((size_t) s).size(); }

    uint64_t state(const std::vector<int32_t> & t) const {
        uint64_t h = 0x1234567ull;
        for (int32_t x : t) {
            h = mix(h ^ (0x2545f4914f6cdd1dull * (uint64_t) (uint32_t) (x + 1)));
        }
        return h;
    }
    nc::append_result append(int32_t s, const nc::seq_input & in, const nc::append_options & opt) override {
        std::vector<int32_t> & t = seqs_.at((size_t) s);
        if (opt.verify_window && (in.n < 2 || in.n > info_.verify_window)) {
            throw nc::error("toy: a verify window of a size the backend does not take");
        }
        win_.at((size_t) s) = opt.verify_window ? (int64_t) t.size() : -1;
        std::vector<float> rows;
        for (int64_t i = 0; i < in.n; ++i) {
            t.push_back(in.tokens[i]);
            if (opt.logits == nc::logits_mode::all || (opt.logits == nc::logits_mode::last && i == in.n - 1)) {
                const size_t at = rows.size();
                rows.resize(at + V);
                toy_row(state(t), rows.data() + at);
            }
        }
        if (opt.logits_out && opt.logits != nc::logits_mode::none) {
            opt.logits_out->swap(rows);
        }
        ++appends;
        nc::append_result r;
        r.n_done = in.n;
        return r;
    }
    void step_batch(const std::vector<nc::step_input> & in) override {
        size_t rows = 0;
        for (const nc::step_input & s : in) {
            rows += (size_t) 1 + (size_t) s.n_more;
            windows += s.n_more > 0 ? 1 : 0;
        }
        max_rows = std::max(max_rows, rows);
        ++steps;
        nc::backend::step_batch(in);  // one after another: the rows append() gives
    }
    nc::restore_point rp_take(int32_t s) override {
        rps_.push_back(seqs_.at((size_t) s).size());
        return nc::restore_point{(int32_t) rps_.size() - 1, (int64_t) rps_.back(), 0};
    }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t s, int32_t rp) override { seqs_.at((size_t) s).resize(rps_.at((size_t) rp)); }
    void window_keep(int32_t s, int64_t len) override {
        const int64_t w0 = win_.at((size_t) s);
        if (w0 < 0 || len <= w0 || len > (int64_t) seqs_.at((size_t) s).size()) {
            throw nc::error("toy: window_keep outside the sequence's verify window");
        }
        win_.at((size_t) s) = -1;
        seqs_.at((size_t) s).resize((size_t) len);
        ++keeps;
    }
    // the "head": the model's most likely token of each next row, a wrong one every wrong_every-th draft
    int32_t draft(int32_t s, int32_t last, int32_t n_max, float, std::vector<int32_t> & out) override {
        ++draft_calls;
        out.clear();
        std::vector<int32_t> t = seqs_.at((size_t) s);
        std::vector<float>   row(V);
        t.push_back(last);
        for (int32_t i = 0; i < n_max; ++i) {
            toy_row(state(t), row.data());
            int32_t best = (int32_t) (std::max_element(row.begin(), row.end()) - row.begin());
            if (wrong_every_ > 0 && ++drafts_ % (uint64_t) wrong_every_ == 0) {
                best = (best + 1) % (int32_t) V;
            }
            out.push_back(best);
            t.push_back(best);
        }
        return (int32_t) out.size();
    }

    // the head's top token of a row and its probability (a wrong one every wrong_every-th draft)
    int32_t head_top(const std::vector<float> & row, float & p) {
        int32_t best = (int32_t) (std::max_element(row.begin(), row.end()) - row.begin());
        if (wrong_every_ > 0 && ++drafts_ % (uint64_t) wrong_every_ == 0) {
            best = (best + 1) % (int32_t) V;
        }
        double sum = 0.0;
        for (float v : row) {
            sum += std::exp((double) v - (double) row[(size_t) best]);
        }
        p = (float) (1.0 / sum);
        return best;
    }
    static void nucleus_of(const std::vector<float> & row, nc::top_nucleus & tn, float & p_top) {
        std::vector<nc::top_logit> all;
        for (uint32_t i = 0; i < V; ++i) {
            all.push_back(nc::top_logit{row[i], (int32_t) i});
        }
        std::sort(all.begin(), all.end(), [](const nc::top_logit & a, const nc::top_logit & b) {
            return a.v > b.v || (a.v == b.v && a.id < b.id);
        });
        tn.lmax   = all[0].v;
        tn.n      = (int32_t) V;
        tn.ok     = true;
        tn.total1 = 0;
        for (uint32_t i = 0; i < V; ++i) {
            tn.top[i] = all[i];
            tn.total1 += (uint64_t) std::llround(1099511627776.0 * std::exp((double) all[i].v - (double) all[0].v));
        }
        p_top = (float) (1099511627776.0 / (double) tn.total1);
    }
    int32_t draft_p(int32_t s, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        if (!tell_p_) {
            return nc::backend::draft_p(s, last, n_max, p_min, out, p_out);
        }
        ++draft_calls;
        out.clear();
        p_out.clear();
        std::vector<int32_t> t = seqs_.at((size_t) s);
        std::vector<float>   row(V);
        t.push_back(last);
        for (int32_t i = 0; i < n_max; ++i) {
            toy_row(state(t), row.data());
            float         p    = 0.0f;
            const int32_t best = head_top(row, p);
            if (p < p_min) {
                break;
            }
            out.push_back(best);
            p_out.push_back(p);
            t.push_back(best);
        }
        return (int32_t) out.size();
    }
    bool draft_nucleus(int32_t s, int32_t last, bool first, nc::top_nucleus & out, float & p_top) override {
        if (!tell_p_) {
            return false;
        }
        if (first) {
            chain_ = seqs_.at((size_t) s);
        }
        chain_.push_back(last);
        std::vector<float> row(V);
        toy_row(state(chain_), row.data());
        nucleus_of(row, out, p_top);
        ++nucleus_calls;
        return true;
    }
    void draft_batch(std::vector<nc::draft_chain> & cs) override {
        ++batch_calls;
        for (const nc::draft_chain & c : cs) {
            batch_chains += (c.seq >= 0 && c.n_max > 0) ? 1 : 0;
        }
        if (!depth_major_) {
            nc::backend::draft_batch(cs);
            return;
        }
        std::vector<std::vector<int32_t>> t(cs.size());
        std::vector<uint8_t>              live(cs.size(), 0);
        int32_t                           depth = 0;
        for (size_t i = 0; i < cs.size(); ++i) {
            cs[i].tokens.clear();
            cs[i].p.clear();
            cs[i].steps = 0;
            if (cs[i].seq < 0 || cs[i].n_max <= 0) {
                continue;
            }
            t[i] = seqs_.at((size_t) cs[i].seq);
            t[i].push_back(cs[i].last);
            live[i] = 1;
            depth   = std::max(depth, cs[i].n_max);
        }
        std::vector<float> row(V);
        for (int32_t d = 0; d < depth; ++d) {
            for (size_t i = 0; i < cs.size(); ++i) {
                nc::draft_chain & c = cs[i];
                if (!live[i] || d >= c.n_max) {
                    continue;
                }
                toy_row(state(t[i]), row.data());
                ++c.steps;
                if (c.pick) {
                    nc::top_nucleus tn;
                    float           p_top = 0.0f;
                    nucleus_of(row, tn, p_top);
                    const int32_t next = c.pick(d, &tn, p_top);
                    if (next < 0) {
                        live[i] = 0;
                    } else {
                        t[i].push_back(next);
                    }
                    continue;
                }
                float         p    = 0.0f;
                const int32_t best = head_top(row, p);
                c.tokens.push_back(best);  // to n_max, whatever p_min says: cut below
                c.p.push_back(p);
                t[i].push_back(best);
            }
        }
        for (nc::draft_chain & c : cs) {
            if (c.pick) {
                continue;
            }
            for (size_t j = 0; j < c.tokens.size(); ++j) {
                if (c.p[j] < c.p_min) {
                    c.tokens.resize(j);
                    c.p.resize(j);
                    break;
                }
            }
        }
    }

    uint64_t appends = 0, steps = 0, windows = 0, keeps = 0, draft_calls = 0;
    uint64_t batch_calls = 0, batch_chains = 0, nucleus_calls = 0;
    size_t   max_rows = 0;

  private:
    nc::backend_info                  info_;
    int                               wrong_every_;
    bool                              tell_p_ = false, depth_major_ = false;
    std::vector<int32_t>              chain_;  // draft_nucleus: the sequence and the drafts drawn so far
    uint64_t                          drafts_ = 0;
    std::vector<std::vector<int32_t>> seqs_;
    std::vector<int64_t>              win_;
    std::vector<size_t>               rps_;
};

// one conversation: its prompt read, its decode loop
struct conv {
    std::vector<int32_t>              prompt, live, written;
    std::vector<uint8_t>              ends;
    std::vector<float>                rows;
    std::vector<nc::top_nucleus>      nucs;
    std::unique_ptr<nc::sampler>      smp;
    std::unique_ptr<nc::spec_decoder> dec;
    int32_t                           seq = -1;
};

void test_cost() {
    nc::bd_cost c;
    // before a plain step of 4 was seen: the rows' share
    check(c.charge(4, 6, 30.0, 2) == 10.0, "bd_cost: the rows' share before the base is known");
    check(c.charge(4, 4, 20.0, 1) == 5.0, "bd_cost: a plain step is shared evenly");
    c.observe(4, 6, 30.0);  // (a step with drafts teaches nothing about the base)
    check(c.charge(4, 6, 30.0, 2) == 10.0, "bd_cost: a step with drafts is not the base");
    c.observe(4, 4, 20.0);
    // 4 conversations, 6 rows, 26 ms: the base 20 is 5 each, the 2 draft rows cost 3 each
    check(c.charge(4, 6, 26.0, 1) == 5.0, "bd_cost: a conversation without drafts pays its base share");
    check(c.charge(4, 6, 26.0, 2) == 8.0, "bd_cost: a draft row is charged what the drafts added");
    check(c.charge(4, 6, 26.0, 3) == 11.0, "bd_cost: two draft rows");
    // the charges of a step add up to its time
    const double sum = c.charge(4, 7, 29.0, 1) + c.charge(4, 7, 29.0, 3) + c.charge(4, 7, 29.0, 2) + c.charge(4, 7, 29.0, 1);
    check(sum > 28.999 && sum < 29.001, "bd_cost: the charges add up to the step");
    // a step faster than the base: no negative draft cost
    check(c.charge(4, 5, 18.0, 2) == 4.5 && c.charge(4, 5, 18.0, 1) == 4.5, "bd_cost: a step under the base");
    c.observe(4, 4, 30.0);
    check(c.base[4] == 22.0, "bd_cost: the base is a moving mean");
    check(c.charge(0, 0, 7.0, 1) == 7.0 && c.charge(40, 44, 44.0, 2) == 2.0, "bd_cost: out of range");
}

void test_fit() {
    auto fit = [](const std::vector<std::vector<float>> & p, const std::vector<int> & n_free, int cap, int base,
                  double step_ms, double row_ms, double * e_out = nullptr) {
        std::vector<nc::bd_fit_in> in;
        for (size_t i = 0; i < p.size(); ++i) {
            nc::bd_fit_in f;
            f.p      = p[i].data();
            f.n      = (int) p[i].size();
            f.n_free = i < n_free.size() ? n_free[i] : 0;
            in.push_back(f);
        }
        std::vector<int> take;
        const double     e = nc::bd_fit(in, cap, base, step_ms, row_ms, take);
        if (e_out) {
            *e_out = e;
        }
        return take;
    };
    using vi = std::vector<int>;
    // no cost known: by rank until the rows are gone; the strongest drafts ride, each round its first ones
    check(fit({{0.9f, 0.8f, 0.1f}, {0.7f, 0.6f}, {0.95f}, {}}, {}, 8, 4, 0.0, 0.0) == (vi{2, 1, 1, 0}),
          "bd_fit: 4 draft rows go to the 4 most likely drafts");
    check(fit({{0.9f, 0.8f}, {0.7f}}, {}, 16, 2, 0.0, 0.0) == (vi{2, 1}), "bd_fit: room for all");
    check(fit({{0.9f, 0.8f}, {0.7f}}, {}, 2, 2, 0.0, 0.0) == (vi{0, 0}), "bd_fit: no draft row");
    check(fit({{0.9f, 0.8f}, {0.7f}}, {}, 1, 3, 0.0, 0.0) == (vi{0, 0}), "bd_fit: more conversations than rows");
    check(fit({{0.5f, 0.5f}, {0.5f, 0.5f}}, {}, 4, 2, 0.0, 0.0) == (vi{1, 1}), "bd_fit: a tie goes round");
    // a draft pays when the step's tokens a millisecond rise: 4 conversations, 13.9 ms, 2.2 ms a row -> the first
    // draft needs p > 4 * 2.2 / 13.9 = 0.633, and a little more after every draft taken
    double e = 0.0;
    check(fit({{0.9f, 0.62f}, {0.64f, 0.63f}, {0.5f}, {}}, {}, 8, 4, 13.9, 2.2, &e) == (vi{1, 0, 0, 0}),
          "bd_fit: weak drafts do not buy a row");
    check(e > 4.89 && e < 4.91, "bd_fit: the step's expected tokens");
    check(fit({{0.99f, 0.98f, 0.97f, 0.96f, 0.95f}, {}, {}, {}}, {}, 8, 4, 13.9, 2.2) == (vi{4, 0, 0, 0}),
          "bd_fit: strong drafts take every row");
    // cheap rows: everything rides; rows that cost a whole step each: nothing does
    check(fit({{0.3f, 0.2f}, {0.25f}}, {}, 8, 2, 10.0, 0.1) == (vi{2, 1}), "bd_fit: cheap rows");
    check(fit({{0.99f}, {0.99f}}, {}, 8, 2, 10.0, 10.0) == (vi{0, 0}), "bd_fit: rows that cost a step each");
    // a request's free drafts ride whatever their confidence (while a row is left)
    check(fit({{0.2f, 0.1f}, {0.9f}}, {2, 0}, 8, 2, 10.0, 10.0) == (vi{2, 0}), "bd_fit: free drafts ride");
    check(fit({{0.2f, 0.1f}, {0.9f}}, {2, 0}, 3, 2, 0.0, 0.0) == (vi{0, 1}), "bd_fit: ... while a row is left");
    // never more rows than the cap, only prefixes, whatever the input
    uint64_t h = 7;
    for (int it = 0; it < 2000; ++it) {
        std::vector<std::vector<float>> p;
        std::vector<int>                nf;
        const int                       n = 1 + (int) ((h = mix(h)) % 6);
        for (int i = 0; i < n; ++i) {
            std::vector<float> c;
            float              x = 1.0f;
            const int          k = (int) ((h = mix(h)) % 6);
            for (int j = 0; j < k; ++j) {
                x *= (float) ((double) ((h = mix(h)) % 1000) / 1000.0);
                c.push_back(x);
            }
            p.push_back(c);
            nf.push_back((int) ((h = mix(h)) % 3));
        }
        const int    cap  = 1 + (int) ((h = mix(h)) % 12);
        const double row  = (double) ((h = mix(h)) % 5);
        const vi     take = fit(p, nf, cap, n, 12.0, row);
        int          rows = n;
        bool         ok   = take.size() == p.size();
        for (size_t i = 0; ok && i < p.size(); ++i) {
            ok = take[i] >= 0 && take[i] <= (int) p[i].size();
            rows += take[i];
        }
        check(ok && rows <= std::max(cap, n), "bd_fit: a fit over the cap or past a round's drafts");
    }
    // the cost of a row from the steps: the measured rounds of 4 conversations
    nc::bd_rows_ms r;
    double         step = 0.0, row = 0.0;
    check(!r.line(4, step, row), "bd_rows_ms: nothing seen");
    r.observe(4, 13.3);
    check(!r.line(4, step, row), "bd_rows_ms: one row count is no line");
    r.observe(5, 16.9);
    r.observe(6, 18.4);
    r.observe(7, 21.2);
    r.observe(8, 22.2);
    check(r.line(4, step, row) && row > 2.0 && row < 2.4 && step > 13.0 && step < 15.0, "bd_rows_ms: the line");
    r.observe(0, 5.0);
    r.observe(99, 5.0);
    r.observe(5, -1.0);
    check(r.ms[5] == 16.9, "bd_rows_ms: out of range is ignored");
    nc::bd_rows_ms flat;
    flat.observe(4, 10.0);
    flat.observe(6, 9.0);
    check(!flat.line(4, step, row), "bd_rows_ms: steps that do not rise with the rows give no cost");
    // by conversations (MAYA_NC_BATCH_FIT_CONVS): the measured rounds, 1 or 2 conversations beside 4. The line through
    // every row count is steep; within 4 conversations a row costs a fraction of that
    nc::bd_rows_ms gc;
    check(!gc.line_convs(4, 4, step, row), "bd_rows_ms by conversations: nothing seen");
    gc.observe(1, 1, 7.3);
    gc.observe(2, 2, 8.4);
    gc.observe(4, 4, 13.5);
    check(!gc.line_convs(4, 4, step, row), "bd_rows_ms by conversations: no count with two row counts");
    check(gc.line(4, step, row) && row > 1.5, "bd_rows_ms: the mixed line is steep");
    gc.observe(4, 5, 13.6);
    gc.observe(4, 6, 13.8);
    gc.observe(4, 7, 14.8);
    gc.observe(4, 8, 16.0);
    check(gc.line(4, step, row) && row > 1.0, "bd_rows_ms: the mixed line stays steep");
    check(gc.line_convs(4, 4, step, row) && row > 0.5 && row < 0.8 && step > 12.5 && step < 13.5,
          "bd_rows_ms by conversations: the slope within 4 conversations");
    check(!gc.line_convs(3, 3, step, row), "bd_rows_ms by conversations: a count never seen has no level");
    gc.observe(3, 3, 12.0);
    check(gc.line_convs(3, 5, step, row) && row > 0.5 && row < 0.8 && step > 13.0 && step < 13.7,
          "bd_rows_ms by conversations: a count seen once takes the pooled slope");
    gc.observe(4, 3, 9.0);   // fewer rows than conversations: ignored by the table
    check(!gc.gknown[4][3], "bd_rows_ms by conversations: rows below the conversations are ignored");
    // a round held up (200 ms) counts at 1.5 times the mean at most
    gc.observe(4, 8, 200.0);
    check(gc.gms[4][8] > 16.0 && gc.gms[4][8] < 18.0, "bd_rows_ms by conversations: a held-up round is capped");
    // a cost of a row that came out too high cuts every draft, and then only the 4-row steps are measured. The
    // probe rounds measure the others again, and the drafts come back; without them they never do
    for (const bool probes : {false, true}) {
        nc::bd_rows_ms   st;
        const auto       ms_of = [](int rows) { return 13.0 + 0.65 * (rows - 4); };
        const float      keep[2] = {0.5f, 0.3f};
        std::vector<int> take;
        st.observe(4, 4, ms_of(4));
        st.observe(4, 8, 40.0);  // the first 8-row round was held up
        int late = 0;
        for (int round = 0; round < 1200; ++round) {
            std::vector<nc::bd_fit_in> in(4);
            for (auto & f : in) {
                f.p = keep;
                f.n = 2;
            }
            if (!st.line_convs(4, 4, step, row) || (probes && st.probe_due())) {
                step = row = 0.0;
            }
            nc::bd_fit(in, 8, 4, step, row, take);
            const int n = take[0] + take[1] + take[2] + take[3];
            st.fitted(8, n);
            st.observe(4, 4 + n, ms_of(4 + n));
            late += round >= 1000 && n > 0 ? 1 : 0;
        }
        check(probes ? late == 200 : late == 0, probes ? "bd_rows_ms by conversations: the probe rounds end a stall"
                                                       : "bd_rows_ms by conversations: a stall lasts without them");
    }
}

// one conversation's request for the batched MTP tests: the prompt, the sampler (its seed from the id), the loop.
// window 1: no drafts (the plain decode). Else the head is on, sampled too (its drafts then carry their q), on a
// head that says its confidences. stop_at: the request is halted (a cancel) once it has written that many tokens.
// adaptive: the request's draft policy adapts to what the rounds cost (the default; it reads the clock, so that two
// runs need not offer the same drafts: their tokens are the same, their draft counts are compared without it).
void conv_start_mtp(conv & c, toy_backend & be, int id, const nc::sampling_params & sp, int n_new, int window,
                    bool lookup, int stop_at = 0, int n_min = 0, bool adaptive = false) {
    c.prompt = {5, 9, 2, 7, 5, 9, 2, 11, (int32_t) (id % (int) V), (int32_t) ((7 * id + 3) % (int) V)};
    c.seq    = be.seq_new();
    c.smp.reset(new nc::sampler((int32_t) V));
    c.smp->reset(sp, 2000 + (uint64_t) id);
    nc::seq_input in;
    in.n      = (int64_t) c.prompt.size();
    in.tokens = c.prompt.data();
    nc::append_options ao;
    ao.logits_out = &c.rows;
    be.append(c.seq, in, ao);
    c.live = c.prompt;
    c.smp->accept(c.prompt.data(), c.prompt.size());
    c.ends.assign(V, 0);
    nc::decode_setup ds;
    ds.be           = &be;
    ds.seq          = c.seq;
    ds.live         = &c.live;
    ds.smp          = c.smp.get();
    ds.end_mask     = c.ends.data();
    ds.prompt       = c.prompt.data();
    ds.n_prompt     = c.prompt.size();
    ds.max_new      = n_new;
    ds.stat_every   = 0;
    ds.draft.mtp    = window > 1;
    ds.draft.lookup = window > 1 && lookup;
    ds.draft.window = window;
    ds.draft.min_p  = 0.0f;
    ds.draft.cum    = 0.0f;
    ds.draft.n_min  = n_min;
    ds.draft.adaptive = adaptive;
    conv * cp       = &c;
    ds.emit         = [cp](const std::string & s) {
        if (s.size() > 2 && s[0] == 'T' && s[1] == ' ') {
            cp->written.push_back((int32_t) std::atoi(s.c_str() + 2));
        }
    };
    if (stop_at > 0) {
        ds.halted = [cp, stop_at]() { return (int) cp->written.size() >= stop_at ? 1 : 0; };
    }
    c.dec.reset(new nc::spec_decoder(ds));
    c.dec->begin(c.rows.data());
}

// prepare() against its two halves around a batched draft: one conversation, the same seed, the same head
void test_split() {
    nc::sampling_params greedy;
    nc::sampling_params sampled;
    sampled.temperature = 0.9f;
    sampled.top_k       = 20;
    const struct {
        const char *                name;
        const nc::sampling_params * sp;
    } modes[] = {{"greedy", &greedy}, {"sampled", &sampled}};
    for (const auto & m : modes) {
        for (int be_window : {8, 0}) {
            for (int wrong : {0, 3}) {
                for (bool lookup : {false, true}) {
                    for (bool depth_major : {false, true}) {
                        toy_backend a_be(be_window, wrong, /*tell_p=*/true), b_be(be_window, wrong, true, depth_major);
                        conv        a, b;
                        conv_start_mtp(a, a_be, 4, *m.sp, 120, 8, lookup);
                        conv_start_mtp(b, b_be, 4, *m.sp, 120, 8, lookup);
                        uint64_t asked = 0;
                        while (!a.dec->done()) {
                            a.dec->round();
                        }
                        while (!b.dec->done()) {
                            std::vector<nc::draft_chain> ch(1);
                            if (b.dec->prepare_split(ch[0])) {
                                ++asked;
                                b_be.draft_batch(ch);
                                b.dec->prepare_join(ch[0], 0.25);
                            }
                            b.dec->run_planned();
                        }
                        a.dec->settle();
                        b.dec->settle();
                        const std::string what = std::string("split, ") + m.name + ", backend window " +
                                                 std::to_string(be_window) + ", wrong every " + std::to_string(wrong) +
                                                 (lookup ? ", lookup" : "") + (depth_major ? ", depth-major" : "");
                        const nc::draft_stats & sa = a.dec->stats();
                        const nc::draft_stats & sb = b.dec->stats();
                        check(a.written == b.written, what + ": the tokens are not prepare()'s");
                        check(asked > 0 && b_be.batch_calls == asked, what + ": the head was not asked through the batch");
                        check(sb.offered[(int) nc::draft_source::mtp] > 0, what + ": no draft of the head was offered");
                        for (int si = 0; si < nc::DRAFT_SOURCES; ++si) {
                            check(sa.offered[si] == sb.offered[si] && sa.kept[si] == sb.kept[si] &&
                                      sa.rounds[si] == sb.rounds[si],
                                  what + ": the draft counts are not prepare()'s");
                        }
                        check(sa.rollbacks == sb.rollbacks && sa.appends == sb.appends, what + ": the appends differ");
                        check(a_be.seq_len(a.seq) == b_be.seq_len(b.seq), what + ": the sequences differ");
                        if (m.sp == &sampled && !depth_major) {
                            check(b_be.nucleus_calls > 0, what + ": the head's rows were not drawn from");
                        }
                    }
                }
            }
        }
    }
    // trim_plan: a planned round cut back to k drafts appends 1 + k inputs and writes the plain tokens
    for (int be_window : {8, 0}) {
        toy_backend         plain_be(0, 0), be(be_window, 0, true);
        conv                a, b;
        nc::sampling_params greedy2;
        conv_start_mtp(a, plain_be, 5, greedy2, 80, 1, false);
        conv_start_mtp(b, be, 5, greedy2, 80, 8, false);
        while (!a.dec->done()) {
            a.dec->round();
        }
        uint64_t round = 0;
        bool     sized = true, mono = true;
        while (!b.dec->done()) {
            b.dec->set_row_cap(6);
            const nc::spec_decoder::plan & p = b.dec->prepare();
            std::vector<float>             kp;
            b.dec->plan_keep_p(kp);
            sized = sized && kp.size() == b.dec->plan_drafts() && p.input.size() == b.dec->plan_carry() + 1 + kp.size();
            for (size_t i = 1; i < kp.size(); ++i) {
                mono = mono && kp[i] <= kp[i - 1];
            }
            const size_t k = (size_t) (round++ % 4);
            b.dec->trim_plan(k);
            sized = sized && b.dec->planned().input.size() == b.dec->plan_carry() + 1 + std::min(k, kp.size());
            if (std::min(k, kp.size()) == 0) {
                sized = sized && b.dec->planned().logits == nc::logits_mode::last && !b.dec->planned().verify_window;
            }
            b.dec->run_planned();
        }
        a.dec->settle();
        b.dec->settle();
        check(sized, "trim_plan: a plan that is not the pending token and the drafts kept");
        check(mono, "plan_keep_p: confidences that rise along a round");
        check(a.written == b.written, "trim_plan: the tokens are not the plain decode's");
        check(be.seq_len(b.seq) == (int64_t) (b.prompt.size() + b.written.size()) - 1,
              "trim_plan: the sequence does not hold what was written");
    }
}

struct mtp_stats {
    uint64_t rounds = 0, chains = 0, drafts_in = 0, drafts_cut = 0, alone = 0, windows = 0;
};

// the engine's round (nc_serve.cpp, batch_draft_plan + the step of multi_decode_phase): every loop plans up to the
// head, one batched draft for the loops that ask it, the plans, their fit to the step's rows, one batched step.
// depth_opt > 0: the chains' depth (else the engine's); costed: the fit weighs a draft against the cost of a row
// (else that cost is never measured: every draft that fits rides)
void mtp_round(std::vector<conv> & cs, toy_backend & be, int cap, int depth_opt, bool costed, nc::bd_rows_ms & rows_ms,
               uint64_t turn, mtp_stats & ms, std::string & err) {
    int n_loops = 0;
    for (conv & c : cs) {
        n_loops += (!c.dec || c.dec->done()) ? 0 : 1;
    }
    if (n_loops == 0) {
        return;
    }
    const int each  = std::max(1, cap - (n_loops - 1));
    const int spare = std::max(0, cap - n_loops);
    const int depth = depth_opt > 0 ? depth_opt : (spare + n_loops - 1) / n_loops + 1;
    struct ent {
        conv * c     = nullptr;
        int    chain = -1;
        bool   rides = false, win = false;
    };
    std::vector<ent>             ents;
    std::vector<nc::draft_chain> chains;
    chains.reserve(cs.size());
    for (size_t k = 0; k < cs.size(); ++k) {
        conv & c = cs[(turn + k) % cs.size()];
        if (!c.dec || c.dec->done()) {
            continue;
        }
        ent e;
        e.c = &c;
        nc::draft_chain ch;
        c.dec->set_no_draft(false);
        c.dec->set_row_cap(each);
        c.dec->set_mtp_ask_cap(depth);
        if (c.dec->prepare_split(ch)) {
            if (ch.n_max > depth) {
                err = "a chain deeper than the round's depth";
            }
            e.chain = (int) chains.size();
            chains.push_back(std::move(ch));
        }
        ents.push_back(e);
    }
    if (!chains.empty()) {
        be.draft_batch(chains);
        ms.chains += chains.size();
        for (ent & e : ents) {
            if (e.chain >= 0) {
                e.c->dec->prepare_join(chains[(size_t) e.chain], 0.5);
            }
        }
    }
    std::vector<std::vector<float>> keep_p(ents.size());
    std::vector<nc::bd_fit_in>      fit_in;
    std::vector<size_t>             fit_of;
    int                             base_rows = 0;
    for (size_t i = 0; i < ents.size(); ++i) {
        ent &                          e = ents[i];
        const nc::spec_decoder::plan & p = e.c->dec->planned();
        e.rides = p.input.size() == 1 && p.logits == nc::logits_mode::last && !p.verify_window;
        if (!e.rides && p.logits == nc::logits_mode::all && p.input.size() >= 2 && p.input.size() <= (size_t) each &&
            e.c->dec->plan_carry() == 0 && e.c->dec->plan_placed() &&
            (p.verify_window || be.info().verify_window < 2)) {
            e.rides = true;
            e.win   = p.verify_window;
            e.c->dec->plan_keep_p(keep_p[i]);
            nc::bd_fit_in f;
            f.p      = keep_p[i].data();
            f.n      = (int) keep_p[i].size();
            f.n_free = (int) e.c->dec->plan_free();
            fit_in.push_back(f);
            fit_of.push_back(i);
        }
        base_rows += e.rides ? 1 : 0;
    }
    if (!fit_in.empty()) {
        std::vector<int> take;
        double           step_ms = 0.0, row_ms = 0.0;
        if (!rows_ms.line(base_rows, step_ms, row_ms)) {
            step_ms = row_ms = 0.0;
        }
        nc::bd_fit(fit_in, cap, base_rows, step_ms, row_ms, take);
        for (size_t j = 0; j < fit_in.size(); ++j) {
            ms.drafts_in += (uint64_t) fit_in[j].n;
            if (take[j] < fit_in[j].n) {
                ms.drafts_cut += (uint64_t) (fit_in[j].n - take[j]);
                ents[fit_of[j]].c->dec->trim_plan((size_t) take[j]);
            }
        }
    }
    std::vector<nc::step_input> items;
    std::vector<conv *>         owners;
    size_t                      rows = 0;
    for (ent & e : ents) {
        conv & c = *e.c;
        if (!e.rides) {
            c.dec->run_planned();
            ++ms.alone;
            continue;
        }
        const nc::spec_decoder::plan & p = c.dec->planned();
        nc::step_input                 si;
        si.seq        = c.seq;
        si.token      = p.input[0];
        si.logits_out = &c.rows;
        si.mtp_later  = true;
        if (p.input.size() > 1) {
            si.more          = p.input.data() + 1;
            si.n_more        = (int32_t) p.input.size() - 1;
            si.verify_window = e.win;
            ++ms.windows;
        }
        c.nucs.clear();
        rows += p.input.size();
        items.push_back(si);
        owners.push_back(&c);
    }
    if (rows > (size_t) std::max(cap, n_loops)) {
        err = "a step of more rows than the cap";
    }
    if (!items.empty()) {
        be.step_batch(items);
        for (conv * c : owners) {
            c->dec->finish_batched(c->rows, c->nucs);
        }
        if (costed) {
            rows_ms.observe((int) rows, 5.0 + 2.2 * (double) rows);  // (a made-up clock: 2.2 ms a row)
        }
    }
    ++ms.rounds;
}

constexpr int kStopAt = 17;  // the cancelled conversation's tokens

// n_conv conversations in batched MTP rounds, conversation i joining at round gap * i and ending at a length of
// its own (`cancel`: the second one is halted after kStopAt tokens)
std::vector<std::vector<int32_t>> run_mtp(int n_conv, int be_window, int wrong, int gap, int cap, int depth,
                                          bool costed, bool lookup, bool cancel, bool depth_major, bool adaptive,
                                          const nc::sampling_params & sp, toy_backend ** be_out, mtp_stats * ms_out,
                                          nc::draft_stats * st, std::string & err) {
    static std::vector<std::unique_ptr<toy_backend>> keep;
    keep.emplace_back(new toy_backend(be_window, wrong, /*tell_p=*/true, depth_major));
    toy_backend &     be = *keep.back();
    std::vector<conv> cs((size_t) n_conv);
    nc::bd_rows_ms    rows_ms;
    mtp_stats         ms;
    uint64_t          turn = 0;
    for (uint64_t r = 0;; ++r) {
        bool any = false;
        for (int i = 0; i < n_conv; ++i) {
            conv & c = cs[(size_t) i];
            if (!c.dec && r >= (uint64_t) (gap * i)) {
                conv_start_mtp(c, be, i, sp, 50 + 23 * i, 8, lookup, (cancel && i == 1) ? kStopAt : 0, i == 2 ? 1 : 0,
                               adaptive);
            }
            any = any || !c.dec || !c.dec->done();
        }
        if (!any) {
            break;
        }
        mtp_round(cs, be, cap, depth, costed, rows_ms, turn++, ms, err);
    }
    std::vector<std::vector<int32_t>> out;
    for (conv & c : cs) {
        c.dec->settle();
        if (st) {
            st->add(c.dec->stats());
        }
        if (be.seq_len(c.seq) != (int64_t) (c.prompt.size() + c.written.size()) - 1) {
            err = "a sequence that does not hold the prompt and the written tokens but the last";
        }
        if (c.live.size() != (size_t) be.seq_len(c.seq)) {
            err = "the loop's inputs are not the sequence's";
        }
        out.push_back(c.written);
    }
    if (be_out) {
        *be_out = &be;
    }
    if (ms_out) {
        *ms_out = ms;
    }
    return out;
}

// the plain decode of the conversations run_mtp starts (no drafts, one after another: a conversation's tokens do
// not depend on the ones beside it)
std::vector<std::vector<int32_t>> plain_mtp(int n_conv, bool cancel, const nc::sampling_params & sp) {
    std::vector<std::vector<int32_t>> out;
    for (int i = 0; i < n_conv; ++i) {
        toy_backend be(0, 0);
        conv        c;
        conv_start_mtp(c, be, i, sp, 50 + 23 * i, 1, false, (cancel && i == 1) ? kStopAt : 0);
        while (!c.dec->done()) {
            c.dec->round();
        }
        c.dec->settle();
        out.push_back(c.written);
    }
    return out;
}

void test_mtp_rounds() {
    nc::sampling_params greedy;
    nc::sampling_params sampled;
    sampled.temperature = 0.9f;
    sampled.top_k       = 20;
    for (int n_conv : {1, 2, 3, 4, 6}) {
        for (bool cancel : {false, true}) {
            const std::vector<std::vector<int32_t>> plain = plain_mtp(n_conv, cancel, greedy);
            for (int be_window : {8, 0}) {
                for (int wrong : {0, 2, 5}) {
                    for (int gap : {0, 9}) {
                        for (int cfg = 0; cfg < 4; ++cfg) {
                            // cap, depth, cost: the defaults; a small cap; deep chains; every draft that fits
                            const int  cap    = cfg == 1 ? 5 : 8;
                            const int  depth  = cfg == 2 ? 6 : 0;
                            const bool costed = cfg != 3;
                            const bool adapt  = cfg != 3;  // (the request's adaptive policy, but for "every draft")
                            for (bool depth_major : {false, true}) {
                                std::string     err;
                                toy_backend *   be = nullptr;
                                mtp_stats       ms;
                                nc::draft_stats st;
                                const std::vector<std::vector<int32_t>> got =
                                    run_mtp(n_conv, be_window, wrong, gap, cap, depth, costed, cfg != 2, cancel,
                                            depth_major, adapt, greedy, &be, &ms, &st, err);
                                const std::string what =
                                    "mtp rounds, greedy, " + std::to_string(n_conv) + " conversations joining every " +
                                    std::to_string(gap) + ", backend window " + std::to_string(be_window) +
                                    ", wrong every " + std::to_string(wrong) + ", config " + std::to_string(cfg) +
                                    (cancel ? ", one cancelled" : "") + (depth_major ? ", depth-major" : "");
                                check(err.empty(), what + ": " + err);
                                check(got == plain, what + ": the tokens are not the plain decode's");
                                check(be->max_rows <= (size_t) std::max(cap, n_conv), what + ": a step over the cap");
                                check(ms.chains > 0 && be->batch_calls > 0, what + ": no batched draft");
                                check(be->draft_calls == 0 || !depth_major, what + ": a chain was drafted alone");
                                check(st.offered[(int) nc::draft_source::mtp] > 0, what + ": no head draft was offered");
                                check(st.kept_all() > 0, what + ": no draft was kept");
                                if (cancel && n_conv > 1) {
                                    check(got[1].size() == (size_t) kStopAt, what + ": the cancelled conversation went on");
                                }
                                if (wrong > 0 && cfg == 3) {  // (else a wrong draft, unlikely as it is, may never ride)
                                    check(st.rollbacks > 0, what + ": no round was cut back");
                                }
                                if (n_conv >= 3 && n_conv <= 4 && gap == 0) {
                                    check(ms.drafts_in > ms.drafts_cut, what + ": the fit cut everything");
                                }
                                if (be_window > 0 && n_conv <= 4) {
                                    check(ms.windows > 0 && be->keeps > 0, what + ": no window rode in a step");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // the fit at work: 4 conversations, deep chains, the measured cost of a row: drafts are cut, drafts ride
    {
        std::string     err;
        toy_backend *   be = nullptr;
        mtp_stats       ms;
        nc::draft_stats st;
        run_mtp(4, 8, 0, 0, 8, 6, true, false, false, true, false, greedy, &be, &ms, &st, err);
        check(err.empty(), "mtp rounds, the fit: " + err);
        check(ms.drafts_cut > 0, "mtp rounds: the fit cut no draft of 4 deep chains");
        check(ms.drafts_in > ms.drafts_cut && ms.windows > 0, "mtp rounds: the fit let no draft ride");
    }
    // sampled, the head's drafts drawn from its rows (rejection sampling): the batched draft a depth at a time
    // gives every conversation the tokens of the chains one after another (each draws from its own generator)
    for (int n_conv : {2, 4}) {
        for (int be_window : {8, 0}) {
            for (bool lookup : {false, true}) {
                std::string     e1, e2;
                toy_backend *   b1 = nullptr;
                toy_backend *   b2 = nullptr;
                mtp_stats       m1, m2;
                nc::draft_stats s1, s2;
                const auto a = run_mtp(n_conv, be_window, 0, 0, 8, 0, true, lookup, false, /*depth_major=*/false, false, sampled,
                                       &b1, &m1, &s1, e1);
                const auto b = run_mtp(n_conv, be_window, 0, 0, 8, 0, true, lookup, false, /*depth_major=*/true, false, sampled,
                                       &b2, &m2, &s2, e2);
                const std::string what = "mtp rounds, sampled, " + std::to_string(n_conv) + " conversations, backend window " +
                                         std::to_string(be_window) + (lookup ? ", lookup" : "");
                check(e1.empty() && e2.empty(), what + ": " + e1 + e2);
                check(a == b, what + ": a depth at a time is not one chain after another");
                check(b1->nucleus_calls > 0, what + ": the head's rows were not drawn from");
                check(s1.kept_all() == s2.kept_all() && s1.offered_all() == s2.offered_all(), what + ": the draft counts differ");
                check(s2.offered[(int) nc::draft_source::mtp] > 0 && s2.kept[(int) nc::draft_source::mtp] > 0,
                      what + ": no head draft was kept");
                for (const auto & w : b) {
                    check(!w.empty(), what + ": a conversation wrote nothing");
                }
            }
        }
    }
}

// batch graph compositions
std::vector<uint64_t> comp_key(const std::vector<int32_t> & seq, const std::vector<int> & rows) {
    std::vector<uint32_t> order;
    nc::bd_canon_order(seq.data(), seq.size(), order);
    std::vector<uint64_t> key;
    for (uint32_t i : order) {
        key.push_back((uint64_t) seq[i] + 1000u);
        key.push_back(nc::bd_comp_word(rows[i], rows[i] > 1));
    }
    return key;
}

void test_comp() {
    // the canonical order: ascending sequence, whatever the turn; a permutation; stable
    {
        std::vector<uint32_t> o;
        nc::bd_canon_order(nullptr, 0, o);
        check(o.empty(), "bd_canon_order: no entry");
        const int32_t one[1] = {7};
        nc::bd_canon_order(one, 1, o);
        check(o == std::vector<uint32_t>{0}, "bd_canon_order: one entry");
        const int32_t dup[5] = {3, 1, 3, 0, 1};
        nc::bd_canon_order(dup, 5, o);
        check((o == std::vector<uint32_t>{3, 1, 4, 0, 2}), "bd_canon_order: equal ids keep their order");
        for (int n = 2; n <= 8; ++n) {
            for (int turn = 0; turn < n; ++turn) {
                std::vector<int32_t> seq;
                for (int k = 0; k < n; ++k) { seq.push_back((int32_t) (((turn + k) % n) * 3 + 1)); }
                nc::bd_canon_order(seq.data(), seq.size(), o);
                bool ok = o.size() == (size_t) n;
                std::vector<int> seen((size_t) n, 0);
                for (size_t i = 0; ok && i < o.size(); ++i) {
                    ok = o[i] < (uint32_t) n && seen[o[i]]++ == 0 && (i == 0 || seq[o[i - 1]] < seq[o[i]]);
                }
                check(ok, "bd_canon_order: " + std::to_string(n) + " entries, turn " + std::to_string(turn));
            }
        }
    }
    // a composition's key: the same in every turn order, another with other rows, windows told from plain rows
    {
        const std::vector<int32_t> seq = {4, 9, 2, 6};
        const std::vector<int>     rows = {1, 3, 2, 1};
        const auto                 k0 = comp_key(seq, rows);
        for (int turn = 1; turn < 4; ++turn) {
            std::vector<int32_t> s2;
            std::vector<int>     r2;
            for (int k = 0; k < 4; ++k) {
                s2.push_back(seq[(size_t) ((turn + k) % 4)]);
                r2.push_back(rows[(size_t) ((turn + k) % 4)]);
            }
            check(comp_key(s2, r2) == k0, "composition key: turn " + std::to_string(turn));
        }
        check(comp_key(seq, {1, 2, 3, 1}) != k0, "composition key: the rows moved to another conversation");
        check(comp_key(seq, {1, 3, 2, 2}) != k0, "composition key: one more row");
        check(comp_key({4, 9, 2}, {1, 3, 2}) != k0, "composition key: a conversation less");
        check(nc::bd_comp_word(2, true) != nc::bd_comp_word(2, false) && nc::bd_comp_word(1, false) != nc::bd_comp_word(2, false),
              "bd_comp_word: rows and window");
        check(nc::bd_comp_holds(k0, 1009u) && nc::bd_comp_holds(k0, 1002u) && !nc::bd_comp_holds(k0, 1003u),
              "bd_comp_holds: the conversations of a key");
        // (a row count is never taken for a conversation)
        check(!nc::bd_comp_holds(k0, nc::bd_comp_word(1, false)), "bd_comp_holds: a row word is no conversation");
    }
    // how many compositions: counted, and enumerated through the keys
    {
        check(nc::bd_comp_sets(4, 8, 3) == 50, "bd_comp_sets: 4 conversations, 1..3 rows, 8 rows");
        check(nc::bd_comp_sets(4, 12, 3) == 81 && nc::bd_comp_sets(4, 8, 1) == 1 && nc::bd_comp_sets(2, 8, 3) == 9 &&
              nc::bd_comp_sets(4, 3, 3) == 0 && nc::bd_comp_sets(3, 8, 6) == 56,
              "bd_comp_sets: other shapes");
        std::vector<std::vector<uint64_t>> canon, turned;
        const std::vector<int32_t>         seq = {0, 1, 2, 3};
        for (int a = 1; a <= 3; ++a) {
            for (int b = 1; b <= 3; ++b) {
                for (int c = 1; c <= 3; ++c) {
                    for (int d = 1; d <= 3; ++d) {
                        if (a + b + c + d > 8) { continue; }
                        const std::vector<int> rows = {a, b, c, d};
                        for (int turn = 0; turn < 4; ++turn) {
                            std::vector<int32_t>  s2;
                            std::vector<int>      r2;
                            std::vector<uint64_t> raw;
                            for (int k = 0; k < 4; ++k) {
                                s2.push_back(seq[(size_t) ((turn + k) % 4)]);
                                r2.push_back(rows[(size_t) ((turn + k) % 4)]);
                                raw.push_back((uint64_t) s2.back() + 1000u);
                                raw.push_back(nc::bd_comp_word(r2.back(), r2.back() > 1));
                            }
                            canon.push_back(comp_key(s2, r2));
                            turned.push_back(raw);
                        }
                    }
                }
            }
        }
        std::sort(canon.begin(), canon.end());
        std::sort(turned.begin(), turned.end());
        const size_t n_canon  = (size_t) (std::unique(canon.begin(), canon.end()) - canon.begin());
        const size_t n_turned = (size_t) (std::unique(turned.begin(), turned.end()) - turned.begin());
        check(n_canon == 50, "compositions in canonical order: " + std::to_string(n_canon));
        check(n_turned == 200, "compositions in the callers' turn orders: " + std::to_string(n_turned));
    }
    // the sightings before a capture
    {
        nc::bd_comp_seen seen;
        const auto       k1 = comp_key({1, 2}, {2, 1});
        const auto       k2 = comp_key({1, 3}, {2, 1});
        check(seen.note(k1, 1) && seen.n.empty(), "bd_comp_seen: at once, nothing kept");
        check(!seen.note(k1, 2), "bd_comp_seen: the first sighting waits");
        check(!seen.note(k2, 2), "bd_comp_seen: another composition has its own count");
        check(seen.note(k1, 2) && seen.note(k1, 2), "bd_comp_seen: the second sighting captures, and stays");
        check(!seen.note(k2, 3) && seen.note(k2, 3) && seen.note(k2, 2), "bd_comp_seen: the third");
        seen.drop(1003u);   // conversation 3 is gone: k2 starts again, k1 stays
        check(!seen.note(k2, 2) && seen.note(k1, 2), "bd_comp_seen: a dropped conversation's compositions start again");
        seen.clear();
        check(!seen.note(k1, 2), "bd_comp_seen: cleared");
        for (size_t i = 0; i < 3 * nc::bd_comp_seen::kMax; ++i) {
            (void) seen.note(comp_key({(int32_t) i, (int32_t) i + 1}, {1, 2}), 2);
        }
        check(seen.n.size() <= nc::bd_comp_seen::kMax, "bd_comp_seen: bounded");
    }
}

}  // namespace

int main() {
    test_cost();
    test_fit();
    test_split();
    test_mtp_rounds();
    test_comp();
    if (g_fail == 0) {
        std::printf("test_batch_draft: PASS\n");
        return 0;
    }
    std::printf("test_batch_draft: FAIL (%d)\n", g_fail);
    return 1;
}
