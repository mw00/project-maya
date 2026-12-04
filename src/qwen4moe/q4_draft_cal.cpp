// Project Maya - qwen4moe
//
// What a start decides about drafting, and its measurement (q4_draft_cal.h).

#include "q4_draft_cal.h"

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

// a record line's key=value fields (after the word "drafting")
bool record_of(const std::string & line, std::string & model, std::string & be, std::string & engine,
               drafting_choice & c) {
    std::istringstream is(line);
    std::string        w;
    if (!(is >> w) || w != "drafting") {
        return false;
    }
    std::string choice;
    bool        have_p = false;
    while (is >> w) {
        const size_t e = w.find('=');
        if (e == std::string::npos) {
            continue;
        }
        const std::string field = w.substr(0, e), v = w.substr(e + 1);
        if (field == "model") {
            model = v;
        } else if (field == "backend") {
            be = v;
        } else if (field == "engine") {
            engine = v;
        } else if (field == "choice") {
            choice = v;
        } else if (field == "spec_min_p") {
            char *       end = nullptr;
            const double p   = std::strtod(v.c_str(), &end);
            if (end && *end == 0 && p >= 0.0 && p <= 1.0) {
                c.min_p = (float) p;
                have_p  = true;
            }
        }
    }
    if (choice == "off" || choice == "mtp" || choice == "lookup" || choice == "mtp+lookup") {
        c.mtp    = choice == "mtp" || choice == "mtp+lookup";
        c.lookup = choice == "lookup" || choice == "mtp+lookup";
        (void) have_p;
        return !model.empty() && !be.empty() && !engine.empty();
    }
    return false;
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
              const std::string & engine, drafting_choice & out, std::string * warn) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        return false;  // (no file yet: nothing measured)
    }
    std::string l;
    bool        found = false;
    while (std::getline(f, l)) {
        std::string     m, b, e;
        drafting_choice c;
        if (l.rfind("drafting ", 0) != 0) {
            continue;
        }
        if (!record_of(l, m, b, e, c)) {
            if (warn) {
                *warn = "a drafting record of " + path + " is not usable: " + l.substr(0, 80);
            }
            continue;
        }
        if (m == model_key && b == backend_name && e == engine) {
            out   = c;
            found = true;  // (the last one wins)
        }
    }
    return found;
}

bool cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
               const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
               std::string * warn) {
    std::vector<std::string> keep;
    {
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        std::string   l;
        while (f && std::getline(f, l)) {
            std::string     m, b, e;
            drafting_choice o;
            if (record_of(l, m, b, e, o) && m == model_key && b == backend_name && e == engine) {
                continue;  // replaced
            }
            keep.push_back(l);
        }
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(std::filesystem::u8path(tmp), std::ios::binary | std::ios::trunc);
        for (const std::string & l : keep) {
            f << l << '\n';
        }
        f << "drafting model=" << model_key << " backend=" << backend_name << " engine=" << engine
          << " choice=" << c.name() << " spec_min_p=" << fmt("%.3f", c.min_p) << " tok_s=" << fmt("%.2f", tok_s)
          << " off_tok_s=" << fmt("%.2f", off_tok_s) << '\n';
        f.flush();
        if (!f) {
            if (warn) {
                *warn = "cannot write " + tmp;
            }
            std::error_code rc;
            std::filesystem::remove(std::filesystem::u8path(tmp), rc);
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(path), ec);  // (replaces path)
    if (ec) {
        if (warn) {
            *warn = "cannot rename " + tmp + " to " + path + ": " + ec.message();
        }
        std::error_code rc;
        std::filesystem::remove(std::filesystem::u8path(tmp), rc);
        return false;
    }
    return true;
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

drafting_choice choose_drafting(const drafting_request & rq, const backend_factory & make, std::ostream & log) {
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
        if (cal_read(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, k, &warn)) {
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
                            "--draft-ids) - the ") + rq.backend_name + " backend's default" +
                (default_on ? (rq.has_mtp ? "" : "; the model has no usable MTP block")
                            : ": off on the CPU reference until a measurement shows drafting pays (a round takes a "
                              "restore point, and the MTP block runs over every input)");
        return c;
    }
    struct cand {
        bool   mtp, lookup;
        double tok_s = 0.0;
    };
    std::vector<cand> cs = {{false, false}};
    if (rq.has_mtp) {
        cs.push_back({true, false});
    }
    cs.push_back({false, true});
    if (rq.has_mtp) {
        cs.push_back({true, true});
    }
    log << "maya-qwen4moe: measuring this PC once, before the first answer: drafting (" << cs.size()
        << " choices, " << reqs.size() << " requests, " << rq.max_new << " tokens each)\n";
    log.flush();
    const clk::time_point             t0 = clk::now();
    std::vector<std::vector<int32_t>> ref_tokens;
    bool                              mismatch = false;
    try {
        for (size_t i = 0; i < cs.size(); ++i) {
            std::unique_ptr<backend> be = make(cs[i].mtp);
            draft_params             dp;
            dp.mtp    = cs[i].mtp;
            dp.lookup = cs[i].lookup;
            dp.min_p  = rq.min_p;
            dp.window = (cs[i].mtp || cs[i].lookup) ? 8 : 1;
            std::vector<std::vector<int32_t>> toks;
            // "off" runs first and its share of the budget fixes the requests: every other choice decodes exactly
            // those, so the tok/s compared come from the same prompts
            const double budget = i == 0 ? rq.budget_s / (double) cs.size() : std::numeric_limits<double>::infinity();
            cs[i].tok_s         = measure_drafting(*be, reqs, dp, rq.max_new, budget, &toks, nullptr);
            if (i == 0) {
                ref_tokens = toks;
                reqs.resize(toks.size());
            } else {
                const size_t n = std::min(toks.size(), ref_tokens.size());
                for (size_t j = 0; j < n; ++j) {
                    mismatch = mismatch || toks[j] != ref_tokens[j];
                }
            }
            const double s = secs_since(t0);
            log << "maya-qwen4moe: measuring this PC: " << (i + 1) << " of " << cs.size() << " choices done in "
                << fmt("%.0f", s) << " s - about " << fmt("%.0f", s / (double) (i + 1) * (double) (cs.size() - i - 1))
                << " s more\n";
            log.flush();
        }
    } catch (const std::exception & e) {
        log << "maya-qwen4moe: WARNING - the drafting measurement failed: " << e.what() << '\n';
        c.why = "--drafting auto: the measurement failed - off";
        return c;
    }
    if (mismatch) {
        log << "maya-qwen4moe: WARNING - drafting changed a greedy answer in the measurement (a backend whose rows "
               "depend on the batch): drafting off\n";
        c.why = "--drafting auto: a drafted answer differed from the plain one - off";
        return c;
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
        if (!cal_write(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, c, cs[best].tok_s, cs[0].tok_s,
                       &warn)) {
            log << "maya-qwen4moe: WARNING - " << warn << '\n';
        }
    }
    return c;
}

}  // namespace q4
