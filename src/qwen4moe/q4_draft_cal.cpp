// Project Maya - qwen4moe
//
// What a start decides about drafting, and its measurement (q4_draft_cal.h).

#include "q4_draft_cal.h"

#include "q4_cal.h"
#include "q4_sampler.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <sstream>

namespace q4 {

namespace {

using clk = std::chrono::steady_clock;

double secs_since(clk::time_point a) {
    return std::chrono::duration<double>(clk::now() - a).count();
}

std::string fmt(const char * f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

bool parse_ids(const std::string & l, uint32_t n_vocab, std::vector<int32_t> & out) {
    out.clear();
    size_t p = 0;
    while (p < l.size()) {
        size_t e = l.find(',', p);
        if (e == std::string::npos) {
            e = l.size();
        }
        std::string w = l.substr(p, e - p);
        while (!w.empty() && (w.back() == ' ' || w.back() == '\r' || w.back() == '\t')) {
            w.pop_back();
        }
        while (!w.empty() && (w[0] == ' ' || w[0] == '\t')) {
            w.erase(0, 1);
        }
        if (w.empty() || w.size() > 10 || w.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        const long long v = std::stoll(w);
        if (v >= (long long) n_vocab) {
            return false;
        }
        out.push_back((int32_t) v);
        p = e + 1;
    }
    return !out.empty();
}

}  // namespace

std::vector<std::vector<int32_t>> read_ids_file(const std::string & path, uint32_t n_vocab, size_t * skipped,
                                                std::string * err) {
    std::vector<std::vector<int32_t>> out;
    if (skipped) {
        *skipped = 0;
    }
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        if (err) {
            *err = "cannot read " + path;
        }
        return out;
    }
    std::string          l;
    std::vector<int32_t> ids;
    while (std::getline(f, l)) {
        if (l.empty() || l == "\r" || l[0] == '#') {
            continue;
        }
        if (parse_ids(l, n_vocab, ids)) {
            out.push_back(ids);
        } else if (skipped) {
            ++*skipped;
        }
    }
    return out;
}

bool cal_read(const std::string & path, const std::string & model_key, const std::string & backend_name,
              const std::string & engine, drafting_choice & out, std::string * warn, const std::string & gpu,
              const std::string & driver) {
    cal_record r;
    if (!cal_get(path, "drafting", model_key, backend_name, engine, r, warn, gpu, driver)) {
        return false;  // (no record for this PC and build: nothing measured)
    }
    const std::string choice = r.str("choice");
    if (choice != "off" && choice != "mtp" && choice != "lookup" && choice != "mtp+lookup") {
        if (warn) {
            *warn = "a drafting record of " + path + " has no usable choice (" + choice + ")";
        }
        return false;
    }
    out       = drafting_choice();
    out.mtp   = choice == "mtp" || choice == "mtp+lookup";
    out.lookup = choice == "lookup" || choice == "mtp+lookup";
    double p = 0.0;
    if (r.number("spec_min_p", p) && p >= 0.0 && p <= 1.0) {
        out.min_p = (float) p;
    }
    return true;
}

bool cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
               const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
               std::string * warn, const std::string & gpu, const std::string & driver) {
    cal_record r;
    r.kind = "drafting";
    r.set("model", model_key);
    r.set("backend", backend_name);
    r.set("engine", engine);
    r.set("choice", c.name());
    r.set("spec_min_p", fmt("%.3f", c.min_p));
    r.set("tok_s", fmt("%.2f", tok_s));
    r.set("off_tok_s", fmt("%.2f", off_tok_s));
    return cal_put(path, r, warn, gpu, driver);
}

double measure_drafting(backend & be, const std::vector<std::vector<int32_t>> & requests, const draft_params & dp,
                        int64_t max_new, double budget_s, std::vector<std::vector<int32_t>> * tokens,
                        draft_stats * stats) {
    const uint32_t       V = be.info().n_vocab;
    std::vector<uint8_t> no_end(V, 0);  // runs to max_new: every choice writes as many tokens
    sampler              smp((int32_t) V);
    sampling_params      sp;
    double               dec_s   = 0.0;
    int64_t              written = 0;
    if (tokens) {
        tokens->clear();
    }
    for (const std::vector<int32_t> & ids : requests) {
        if (ids.empty() || dec_s >= budget_s) {
            break;
        }
        const int32_t seq = be.seq_new();
        try {
            std::vector<float> row;
            append_options     ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = &row;
            seq_input in;
            in.n      = (int64_t) ids.size();
            in.tokens = ids.data();
            be.append(seq, in, ao);
            smp.reset(sp, 1);
            smp.accept(ids.data(), ids.size());
            std::vector<int32_t> live = ids, out;
            decode_setup         ds;
            ds.be       = &be;
            ds.seq      = seq;
            ds.live     = &live;
            ds.smp      = &smp;
            ds.end_mask = no_end.data();
            ds.prompt   = ids.data();
            ds.n_prompt = ids.size();
            ds.max_new  = max_new;
            ds.draft    = dp;
            ds.stat_every = 0;
            ds.emit       = [&](const std::string & s) {
                if (s.size() > 2 && s[0] == 'T' && s[1] == ' ') {
                    out.push_back((int32_t) std::atoi(s.c_str() + 2));
                }
            };
            const clk::time_point t0 = clk::now();
            spec_decoder          dec(ds);
            dec.begin(row.data());
            while (!dec.done()) {
                dec.round();
            }
            dec.settle();
            dec_s += secs_since(t0);
            written += dec.generated();
            if (stats) {
                stats->add(dec.stats());
            }
            if (tokens) {
                tokens->push_back(out);
            }
        } catch (...) {
            be.seq_free(seq);
            throw;
        }
        be.seq_free(seq);
    }
    return dec_s > 0.0 ? (double) written / dec_s : 0.0;
}

drafting_choice choose_drafting(const drafting_request & rq, const backend_factory & make, std::ostream & log,
                                std::unique_ptr<backend> * reuse_out, bool * reuse_mtp_out) {
    if (reuse_out) {
        reuse_out->reset();
    }
    if (reuse_mtp_out) {
        *reuse_mtp_out = false;
    }
    drafting_choice c;
    c.min_p = rq.min_p;
    const std::string & m = rq.mode;
    if (m == "off") {
        c.why = "--drafting off";
        return c;
    }
    if (m == "on" || m == "mtp" || m == "lookup" || m == "mtp+lookup") {
        const bool want_mtp = m != "lookup";
        c.mtp               = want_mtp && rq.has_mtp;
        c.lookup            = m == "on" || m == "lookup" || m == "mtp+lookup";
        c.why               = "--drafting " + m;
        if (want_mtp && !rq.has_mtp) {
            c.why += " (the model has no usable MTP block: no MTP drafts)";
        }
        if (!c.mtp && !c.lookup) {
            c.why += "; nothing to draft with";
        }
        return c;
    }
    // auto: the cal-file's choice, or a measurement on the server's requests, or the backend's default
    std::string warn;
    if (!rq.cal_file.empty() && !rq.remeasure) {
        drafting_choice k;
        if (cal_read(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, k, &warn, rq.host_gpu, rq.host_driver)) {
            if (k.mtp && !rq.has_mtp) {
                k.mtp = false;
            }
            if (rq.min_p_given) {
                k.min_p = rq.min_p;
            }
            k.why = "--drafting auto: measured on this PC before (" + rq.cal_file + ")";
            return k;
        }
        if (!warn.empty()) {
            log << "maya-qwen4moe: WARNING - " << warn << '\n';
        }
    }
    std::vector<std::vector<int32_t>> reqs;
    for (const auto & r : rq.requests) {
        if (!r.empty() && (rq.n_ctx <= 0 || (int64_t) r.size() + rq.max_new + 8 <= rq.n_ctx)) {
            reqs.push_back(r);
        }
    }
    const bool default_on = rq.backend_name != "cpu";  // a GPU's rounds of drafts cost about one step
    if (reqs.empty() || !make) {
        c.mtp = default_on && rq.has_mtp;
        c.why = std::string("--drafting auto: not measured (no requests to measure with: MAYA_Q4_DRAFT_IDS / "
                            "--draft-ids) - the ") + rq.backend_name + " backend's default: " +
                (default_on ? (rq.has_mtp ? "the MTP block on"
                                          : "off, as the model has no usable MTP block")
                            : "off on the CPU reference until a measurement shows drafting pays (a round takes a "
                              "restore point, and the MTP block runs over every input)");
        return c;
    }
    struct cand {
        bool   mtp, lookup;
        double tok_s = 0.0;
    };
    // Group candidates by `mtp` so we build at most ONE backend without MTP and ONE backend with MTP (never holding
    // two GPU backends in VRAM at once, and letting the caller reuse the winning backend without a third load).
    std::vector<cand> cs = {{false, false}, {false, true}};
    if (rq.has_mtp) {
        cs.push_back({true, false});
        cs.push_back({true, true});
    }
    log << "maya-qwen4moe: measuring this PC once, before the first answer: drafting (" << cs.size()
        << " choices, " << reqs.size() << " requests, " << rq.max_new << " tokens each)\n";
    log.flush();
    const clk::time_point             t0 = clk::now();
    std::vector<std::vector<int32_t>> ref_tokens;
    size_t                            n_diff    = 0;
    bool                              empty_out = false;
    std::unique_ptr<backend>          live_be;
    bool                              live_mtp  = false;
    // Brief untimed warmup on a fresh backend so first-step JIT / lazy page faults do not skew the first choice
    auto warmup = [&](backend & be) {
        if (reqs.empty() || reqs[0].empty()) {
            return;
        }
        const int32_t seq = be.seq_new();
        try {
            const size_t       n_pre = std::min<size_t>(reqs[0].size(), 8);
            std::vector<float> row;
            append_options     ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = &row;
            seq_input in;
            in.n      = (int64_t) n_pre;
            in.tokens = reqs[0].data();
            be.append(seq, in, ao);
            for (int step = 0; step < 2 && !row.empty(); ++step) {
                int32_t tok = 0;
                float   hi  = row[0];
                for (size_t v = 1; v < row.size(); ++v) {
                    if (row[v] > hi) {
                        hi  = row[v];
                        tok = (int32_t) v;
                    }
                }
                seq_input one;
                one.n      = 1;
                one.tokens = &tok;
                be.append(seq, one, ao);
            }
        } catch (...) {
            be.seq_free(seq);
            throw;
        }
        be.seq_free(seq);
    };
    try {
        for (size_t i = 0; i < cs.size(); ++i) {
            if (!live_be || live_mtp != cs[i].mtp) {
                live_be.reset();  // release VRAM before creating the next backend
                live_be  = make(cs[i].mtp);
                live_mtp = cs[i].mtp;
                warmup(*live_be);
            }
            draft_params dp;
            dp.mtp    = cs[i].mtp;
            dp.lookup = cs[i].lookup;
            dp.min_p  = rq.min_p;
            dp.window = (cs[i].mtp || cs[i].lookup) ? 8 : 1;
            std::vector<std::vector<int32_t>> toks;
            // "off" runs first and its share of the budget fixes the requests: every other choice decodes exactly
            // those, so the tok/s compared come from the same prompts
            const double budget = i == 0 ? rq.budget_s / (double) cs.size() : std::numeric_limits<double>::infinity();
            cs[i].tok_s         = measure_drafting(*live_be, reqs, dp, rq.max_new, budget, &toks, nullptr);
            if (i == 0) {
                ref_tokens = toks;
                reqs.resize(toks.size());
            } else {
                if (toks.size() != ref_tokens.size()) {
                    empty_out = true;
                }
                const size_t n = std::min(toks.size(), ref_tokens.size());
                for (size_t j = 0; j < n; ++j) {
                    if (toks[j].empty()) {
                        empty_out = true;
                    }
                    if (toks[j] != ref_tokens[j]) {
                        ++n_diff;
                    }
                }
            }
            const double s = secs_since(t0);
            log << "maya-qwen4moe: measuring this PC: " << (i + 1) << " of " << cs.size() << " choices done in "
                << fmt("%.0f", s) << " s - about " << fmt("%.0f", s / (double) (i + 1) * (double) (cs.size() - i - 1))
                << " s more\n";
            log.flush();
        }
    } catch (const std::exception & e) {
        live_be.reset();
        log << "maya-qwen4moe: WARNING - the drafting measurement failed: " << e.what() << '\n';
        c.why = "--drafting auto: the measurement failed - off";
        return c;
    }
    if (empty_out || (rq.strict_match && n_diff > 0)) {
        live_be.reset();
        log << "maya-qwen4moe: WARNING - drafting changed a greedy answer in the measurement (a backend whose rows "
               "depend on the batch): drafting off\n";
        c.why = "--drafting auto: a drafted answer differed from the plain one - off";
        return c;
    }
    if (n_diff > 0) {
        log << "maya-qwen4moe: note - drafting calibration saw " << n_diff
            << " greedy tiebreak difference(s) in fast GPU mode (keeping measured winner)\n";
    }
    size_t best = 0;
    for (size_t i = 1; i < cs.size(); ++i) {
        if (cs[i].tok_s > cs[best].tok_s) {
            best = i;
        }
    }
    if (best != 0 && cs[best].tok_s < cs[0].tok_s * 1.05) {
        best = 0;  // within the noise: no drafting
    }
    c.mtp    = cs[best].mtp;
    c.lookup = cs[best].lookup;
    if (reuse_out && live_be && live_mtp == c.mtp) {
        *reuse_out = std::move(live_be);
        if (reuse_mtp_out) {
            *reuse_mtp_out = live_mtp;
        }
    } else {
        live_be.reset();
    }
    std::string all;
    for (const cand & k : cs) {
        all += std::string(all.empty() ? "" : ", ") + draft_choice_name(k.mtp, k.lookup) + " " +
               fmt("%.2f", k.tok_s) + " tok/s";
    }
    c.why = "--drafting auto: measured " + all;
    log << "maya-qwen4moe: measured this PC once in " << fmt("%.0f", secs_since(t0)) << " s: drafting - " << c.name()
        << " (" << all << ")\n";
    log.flush();
    if (!rq.cal_file.empty()) {
        if (!cal_write(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, c, cs[best].tok_s, cs[0].tok_s, &warn,
                       rq.host_gpu, rq.host_driver)) {
            log << "maya-qwen4moe: WARNING - " << warn << '\n';
        }
    }
    return c;
}

}  // namespace q4
