// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// The engine's small modes besides --serve: see q4_modes.h.

#include "q4_modes.h"
#include "q4_draft.h"

#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "q4_model.h"
#include "cpu/q4_cpu.h"  // [cpu lane] --bench-lane times its kernels
#include "q4_threads.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <thread>

namespace q4 {

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

void put_u32(std::string & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        b.push_back((char) (uint8_t) (v >> (8 * i)));
    }
}

}  // namespace

std::string parse_id_text(const std::string & text, std::vector<int32_t> & out) {
    out.clear();
    size_t i = 0;
    for (;;) {
        while (i < text.size() && (text[i] == ',' || text[i] == ' ' || text[i] == '\t' || text[i] == '\n' ||
                                   text[i] == '\r')) {
            ++i;
        }
        if (i == text.size()) {
            break;
        }
        size_t j = i;
        while (j < text.size() && text[j] >= '0' && text[j] <= '9') {
            ++j;
        }
        const bool sep = j == text.size() || text[j] == ',' || text[j] == ' ' || text[j] == '\t' || text[j] == '\n' ||
                         text[j] == '\r';
        if (j == i || !sep || j - i > 10 || std::stoll(text.substr(i, j - i)) > INT32_MAX) {
            size_t k = j;
            while (k < text.size() && k - i < 40 && text[k] != ',' && text[k] != ' ' && text[k] != '\n') {
                ++k;
            }
            return "'" + text.substr(i, std::max(k, i + 1) - i) + "' (number " + std::to_string(out.size() + 1) +
                   ") is not a token id";
        }
        out.push_back((int32_t) std::stoll(text.substr(i, j - i)));
        i = j;
    }
    return out.empty() ? std::string("no token ids") : std::string();
}

int32_t greedy_pick(const float * logits, uint32_t n_vocab) {
    int32_t best = -1;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const float x = logits[i];
        if (std::isnan(x) || x == -std::numeric_limits<float>::infinity()) {
            continue;
        }
        if (best < 0 || x > logits[(size_t) best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

ids_run_result run_ids(backend & be, const ids_run_options & o) {
    if (o.trained && (!o.dump_logits.empty() || o.window < 2 || o.window > 8)) {
        throw error("--ids: trained proposals require window 2..8 and no logits dump");
    }
    const backend_info & bi = be.info();
    if (o.ids.empty()) {
        throw error("--ids: no prompt ids");
    }
    for (size_t i = 0; i < o.ids.size(); ++i) {
        if (o.ids[i] < 0 || (uint32_t) o.ids[i] >= bi.n_vocab) {
            throw error("--ids: the id " + std::to_string(o.ids[i]) + " (number " + std::to_string(i + 1) +
                        ") is outside the vocabulary (0.." + std::to_string(bi.n_vocab - 1) + ")");
        }
    }
    if (o.n_predict < 0 || o.chunk < 1) {
        throw error("--ids: -n must be 0 or more and the prompt step 1 or more");
    }
    if ((int64_t) o.ids.size() > bi.n_ctx || o.n_predict > bi.n_ctx - (int64_t) o.ids.size()) {
        throw error("--ids: the prompt's " + std::to_string(o.ids.size()) + " tokens and -n " +
                    std::to_string(o.n_predict) + " do not fit the context of " + std::to_string(bi.n_ctx) +
                    " positions");
    }
    std::vector<uint8_t> is_end(bi.n_vocab, 0);
    for (int32_t id : o.end_ids) {
        if (id >= 0 && (uint32_t) id < bi.n_vocab) {
            is_end[(size_t) id] = 1;
        }
    }

    std::ofstream dump;
    if (!o.dump_logits.empty()) {
        dump.open(o.dump_logits, std::ios::binary | std::ios::trunc);
        std::string head;
        put_u32(head, bi.n_vocab);
        put_u32(head, 0);
        dump.write(head.data(), (std::streamsize) head.size());
        if (!dump) {
            throw error("--dump-logits: " + o.dump_logits + " cannot be written");
        }
    }
    ids_run_result      r;
    std::vector<float>  logits;
    std::string         row;
    // the sampler of a sampled run: reset on the prompt, then one draw a token (q4_sampler.h); greedy runs never
    // build one, so their bits are the ones they always were
    std::unique_ptr<sampler> smp;
    if (o.sampled) {
        if (!(o.sp.temperature > 0.0f) || !std::isfinite(o.sp.temperature)) {
            throw error("--temperature: a number above 0 is needed for a sampled run (0 or less is greedy)");
        }
        smp.reset(new sampler((int32_t) bi.n_vocab));
        smp->reset(o.sp, o.seed);  // throws, naming the setting it cannot use
        r.seed = o.seed;
    }
    auto                check_and_dump = [&](int64_t at) {
        if (logits.size() != bi.n_vocab) {
            throw error("the backend gave " + std::to_string(logits.size()) + " logits for a vocabulary of " +
                        std::to_string(bi.n_vocab));
        }
        for (float x : logits) {
            if (!std::isfinite(x)) {
                throw error("non-finite logits (NaN or infinity) at position " + std::to_string(at));
            }
        }
        if (dump.is_open()) {
            row.clear();
            for (float x : logits) {
                uint32_t u = 0;
                std::memcpy(&u, &x, sizeof u);
                put_u32(row, u);
            }
            dump.write(row.data(), (std::streamsize) row.size());
            if (!dump) {
                throw error("--dump-logits: " + o.dump_logits + " cannot be written");
            }
            ++r.rows;
        }
    };

    const int32_t seq = be.seq_new();
    try {
        const clk::time_point t0 = clk::now();
        seq_input             in;
        in.n      = (int64_t) o.ids.size();
        in.tokens = o.ids.data();
        append_options ao;
        ao.logits     = logits_mode::last;
        ao.logits_out = &logits;
        ao.chunk      = o.chunk;
        ao.cvec       = o.cvec;
        ao.ablate     = o.ablate;
        std::vector<int32_t> argmax_ids;
        const bool           use_spec =
            (o.trained != nullptr) || (o.draft.on() && !o.sampled && !dump.is_open());
        const bool           want_argmax = !use_spec && !smp && !dump.is_open() && bi.fast_greedy_argmax;
        if (want_argmax) {
            ao.logits_out = nullptr;
            ao.argmax_out = &argmax_ids;
        }
        be.append(seq, in, ao);
        if (!argmax_ids.empty()) {
            if (argmax_ids[0] < 0) {
                throw error("non-finite logits (NaN or infinity) at position " + std::to_string((int64_t) o.ids.size()));
            }
        } else {
            check_and_dump((int64_t) o.ids.size());
        }
        r.prompt_ms = ms_since(t0);
        if (smp) {
            smp->accept(o.ids.data(), o.ids.size());  // the prompt counts for the penalties, as in --serve
        }

        const clk::time_point t1 = clk::now();
        bool used_native_spec = false;
        if (!use_spec && !smp && !dump.is_open() && o.n_predict > 0) {
            const int32_t first_tok =
                !argmax_ids.empty() ? argmax_ids[0] : greedy_pick(logits.data(), bi.n_vocab);
            if (first_tok >= 0 &&
                be.run_native_spec_greedy(seq, first_tok, o.n_predict, is_end.data(), r.out, r.draft_stats)) {
                used_native_spec = true;
                r.draft_source   = oneshot_draft_source::dspark;
                r.ended = !r.out.empty() && r.out.back() >= 0 && (size_t) r.out.back() < is_end.size() &&
                          is_end[(size_t) r.out.back()] != 0;
            }
        }
        if (use_spec && o.n_predict > 0) {
            sampler greedy((int32_t) bi.n_vocab);
            greedy.reset(sampling_params{}, 0);
            greedy.accept(o.ids.data(), o.ids.size());
            auto live = o.ids;
            decode_setup ds;
            ds.be = &be;
            ds.seq = seq;
            ds.live = &live;
            ds.smp = smp ? smp.get() : &greedy;
            ds.end_mask = is_end.data();
            ds.prompt = o.ids.data();
            ds.n_prompt = o.ids.size();
            ds.max_new = o.n_predict;
            ds.cvec = o.cvec;
            ds.ablate = o.ablate;
            ds.stat_every = 0;
            if (o.trained != nullptr) {
                ds.draft = o.draft;
                ds.draft.window = o.window;
                ds.draft.n_min = o.sampled ? 0 : (o.window - 1);
                ds.more.push_back(o.trained);
            } else {
                ds.draft = o.draft;
            }
            ds.emit = [](const std::string &) {};
            ds.wrote = [&](int32_t id) { r.out.push_back(id); };
            spec_decoder decoder(ds);
            decoder.begin(logits.data());
            while (!decoder.done()) decoder.round();
            decoder.settle();
            r.ended = !r.out.empty() && r.out.back() >= 0 && (size_t) r.out.back() < is_end.size() &&
                      is_end[(size_t) r.out.back()] != 0;
            r.draft_stats = decoder.stats().dp_line("");
            if (o.trained != nullptr) {
                r.draft_source = o.draft.lookup ? oneshot_draft_source::dflash2_lookup
                                                : oneshot_draft_source::dflash2;
            } else if (o.draft.mtp && o.draft.lookup) {
                r.draft_source = oneshot_draft_source::mtp_lookup;
            } else if (o.draft.mtp) {
                r.draft_source = oneshot_draft_source::mtp;
            } else if (o.draft.lookup) {
                r.draft_source = oneshot_draft_source::lookup;
            }
        }
        logprob_out lp;  // (its vectors keep their capacity: one sample a token allocates nothing)
        for (int64_t k = 0; !use_spec && !used_native_spec && k < o.n_predict; ++k) {
            const int32_t tok = !argmax_ids.empty()
                                    ? argmax_ids[0]
                                    : (smp ? smp->sample(logits.data(), &lp) : greedy_pick(logits.data(), bi.n_vocab));
            if (tok < 0) {
                throw error("no finite logit to pick from");
            }
            r.out.push_back(tok);
            if (smp) {
                r.logprob.push_back(lp.logprob);
                smp->accept(tok);
            }
            if (is_end[(size_t) tok]) {
                r.ended = true;
                break;
            }
            if (k + 1 == o.n_predict) {
                break;  // the last token is written, not read
            }
            seq_input one;
            one.n      = 1;
            one.tokens = &tok;
            append_options ad;
            ad.logits     = logits_mode::last;
            ad.logits_out = &logits;
            ad.cvec       = o.cvec;
            ad.ablate     = o.ablate;
            argmax_ids.clear();
            if (want_argmax) {
                ad.logits_out = nullptr;
                ad.argmax_out = &argmax_ids;
            }
            be.append(seq, one, ad);
            if (!argmax_ids.empty()) {
                if (argmax_ids[0] < 0) {
                    throw error("non-finite logits (NaN or infinity) at position " +
                                std::to_string((int64_t) o.ids.size() + k + 1));
                }
            } else {
                check_and_dump((int64_t) o.ids.size() + k + 1);
            }
        }
        r.decode_ms = ms_since(t1);
    } catch (...) {
        be.seq_free(seq);
        throw;
    }
    be.seq_free(seq);
    return r;
}

parts_check_result run_parts_check(backend & be, const parts_check_options & o) {
    const backend_info & bi = be.info();
    const int64_t        n  = (int64_t) o.ids.size();
    if (n < 2) {
        throw error("--parts-check: --ids / --tokens needs two prompt ids at least");
    }
    if (o.n_predict < 0) {
        throw error("--parts-check: -n must be 0 or more");
    }
    if (n > bi.n_ctx || o.n_predict > bi.n_ctx - n) {
        throw error("--parts-check: the prompt's " + std::to_string(n) + " tokens and -n " +
                    std::to_string(o.n_predict) + " do not fit the context of " + std::to_string(bi.n_ctx) +
                    " positions");
    }
    for (size_t i = 0; i < o.ids.size(); ++i) {
        if (o.ids[i] < 0 || (uint32_t) o.ids[i] >= bi.n_vocab) {
            throw error("--parts-check: the id " + std::to_string(o.ids[i]) + " (number " + std::to_string(i + 1) +
                        ") is outside the vocabulary (0.." + std::to_string(bi.n_vocab - 1) + ")");
        }
    }
    parts_check_result r;
    r.part = o.parts > 0 ? o.parts : std::max<int64_t>(1, n / 8);
    if (r.part < 1 || r.part > n - 1) {
        throw error("--parts-check: --parts " + std::to_string(r.part) + " is outside 1.." +
                    std::to_string(n - 1) + " (a part of the prompt, and two parts at least)");
    }

    // one read: the prompt in one step (the backend's chunk is the whole prompt), then the greedy tokens after it
    auto read = [&](int64_t chunk, int64_t & steps, std::vector<int32_t> & tokens, std::vector<float> & last) {
        const int32_t seq = be.seq_new();
        try {
            std::vector<float> logits;
            seq_input          in;
            in.n      = n;
            in.tokens = o.ids.data();
            append_options ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = &logits;
            ao.chunk      = chunk;
            be.append(seq, in, ao);
            steps = (n + chunk - 1) / chunk;
            if (logits.size() != bi.n_vocab) {
                throw error("the backend gave " + std::to_string(logits.size()) + " logits for a vocabulary of " +
                            std::to_string(bi.n_vocab));
            }
            // the row is compared bit for bit below: a NaN's bits compare equal to their own, so a non-finite row
            // would pass the check as "the same" (run_ids refuses the same rows, and this is its error)
            for (size_t i = 0; i < logits.size(); ++i) {
                if (!std::isfinite(logits[i])) {
                    throw error("non-finite logits (NaN or infinity) at position " + std::to_string(i));
                }
            }
            last = logits;
            for (int64_t k = 0; k < o.n_predict; ++k) {
                const int32_t tok = greedy_pick(logits.data(), bi.n_vocab);
                if (tok < 0) {
                    throw error("--parts-check: no finite logit to pick from");
                }
                tokens.push_back(tok);
                if (k + 1 == o.n_predict) {
                    break;  // the last token is written, not read
                }
                seq_input one;
                one.n      = 1;
                one.tokens = &tok;
                append_options ad;
                ad.logits     = logits_mode::last;
                ad.logits_out = &logits;
                be.append(seq, one, ad);
            }
        } catch (...) {
            be.seq_free(seq);
            throw;
        }
        be.seq_free(seq);
    };
    std::vector<float>    whole_row, parts_row;
    std::vector<int32_t>  whole_tokens, parts_tokens;
    read(n, r.steps_whole, whole_tokens, whole_row);
    read(r.part, r.steps_parts, parts_tokens, parts_row);
    r.tokens       = whole_tokens;
    r.same_tokens  = whole_tokens == parts_tokens;
    r.same_row     = whole_row.size() == parts_row.size() &&
                 std::memcmp(whole_row.data(), parts_row.data(), whole_row.size() * sizeof(float)) == 0;
    for (size_t i = 0; i < whole_row.size() && i < parts_row.size(); ++i) {
        const double d = (double) whole_row[i] - (double) parts_row[i];
        r.max_diff     = std::max(r.max_diff, std::fabs(d));
    }
    return r;
}

// --- --ppl and --kld: the row's log-softmax in double ---------------------------------------------------------------

namespace {

// The row's log-softmax in double (q4_modes.h): mx = the largest logit, z = sum exp(x - mx), l = mx + log z, and
// lp[i] = x[i] - l. `l` is what a perplexity scores with: -log p(target) = l - x[target].
void row_log_softmax(const float * x, uint32_t n, std::vector<double> & lp, double & l) {
    double mx = (double) x[0];
    for (uint32_t i = 1; i < n; ++i) {
        mx = std::max(mx, (double) x[i]);
    }
    double z = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        z += std::exp((double) x[i] - mx);
    }
    l = mx + std::log(z);
    lp.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        lp[(size_t) i] = (double) x[i] - l;
    }
}

bool finite_row(const float * x, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) {
            return false;
        }
    }
    return true;
}

std::vector<uint8_t> read_whole_file(const std::string & path, const std::string & what) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f.is_open()) {
        throw error(what + ": " + path + " cannot be opened");
    }
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) {
        throw error(what + ": " + path + " cannot be read");
    }
    return b;
}

int32_t get_i32(const uint8_t * p) {
    const uint32_t u = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    int32_t        v = 0;
    std::memcpy(&v, &u, 4);
    return v;
}

void put_i32(std::string & b, int32_t v) {
    put_u32(b, (uint32_t) v);
}

}  // namespace

ppl_result run_ppl(backend & be, const ppl_options & o) {
    const backend_info & bi = be.info();
    if (o.chunk < 1) {
        throw error("--ppl: the prompt step must be 1 or more");
    }
    std::ifstream in(std::filesystem::u8path(o.path), std::ios::binary);
    if (!in.is_open()) {
        throw error("--ppl: " + o.path + " cannot be opened");
    }
    ppl_result          r;
    const clk::time_point t0 = clk::now();
    std::vector<double> lp;
    std::vector<float>  rows;
    std::string         line;
    int64_t             no = 0;
    while (std::getline(in, line)) {
        ++no;
        if (line.find_first_not_of(" \t\r\n,") == std::string::npos) {
            continue;  // a blank line is no sequence
        }
        std::vector<int32_t> ids;
        const std::string    why = parse_id_text(line, ids);
        if (!why.empty()) {
            throw error("--ppl: line " + std::to_string(no) + ": " + why);
        }
        if (ids.size() < 2) {
            ++r.skipped;
            continue;
        }
        if ((int64_t) ids.size() > bi.n_ctx) {
            throw error("--ppl: line " + std::to_string(no) + ": " + std::to_string(ids.size()) +
                        " ids do not fit the context of " + std::to_string(bi.n_ctx) + " positions");
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || (uint32_t) ids[i] >= bi.n_vocab) {
                throw error("--ppl: line " + std::to_string(no) + ": the id " + std::to_string(ids[i]) + " (number " +
                            std::to_string(i + 1) + ") is outside the vocabulary (0.." +
                            std::to_string(bi.n_vocab - 1) + ")");
            }
        }
        ppl_sequence sq;
        sq.ids    = ids;
        sq.scored = (int64_t) ids.size() - 1;
        const int32_t seq = be.seq_new();
        try {
            // the first token's row scores the second token, then windows of o.chunk rows each (a row per input), so a
            // long sequence costs the rows of one window, not the whole prompt's
            seq_input first;
            first.n      = 1;
            first.tokens = ids.data();
            append_options ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = &rows;
            ao.chunk      = o.chunk;
            be.append(seq, first, ao);
            if (rows.size() != bi.n_vocab) {
                throw error("the backend gave " + std::to_string(rows.size()) + " logits for a vocabulary of " +
                            std::to_string(bi.n_vocab));
            }
            if (!finite_row(rows.data(), bi.n_vocab)) {
                throw error("non-finite logits (NaN or infinity) at position 0");
            }
            double l = 0.0;
            row_log_softmax(rows.data(), bi.n_vocab, lp, l);
            sq.nll += l - (double) rows[(size_t) ids[1]];
            for (int64_t p = 1; p < (int64_t) ids.size(); p += o.chunk) {
                const int64_t win = std::min<int64_t>(o.chunk, (int64_t) ids.size() - p);
                seq_input     in2;
                in2.n      = win;
                in2.tokens = ids.data() + p;
                append_options aw;
                aw.logits     = logits_mode::all;
                aw.logits_out = &rows;
                aw.chunk      = o.chunk;
                be.append(seq, in2, aw);
                if (rows.size() != (size_t) win * bi.n_vocab) {
                    throw error("the backend gave " + std::to_string(rows.size()) + " logits for " +
                                std::to_string(win) + " rows of " + std::to_string(bi.n_vocab));
                }
                for (int64_t t = 0; t < win; ++t) {
                    const int64_t pos = p + t;
                    const float * x   = rows.data() + (size_t) t * bi.n_vocab;
                    if (!finite_row(x, bi.n_vocab)) {
                        throw error("non-finite logits (NaN or infinity) at position " + std::to_string(pos));
                    }
                    row_log_softmax(x, bi.n_vocab, lp, l);
                    if (pos + 1 < (int64_t) ids.size()) {
                        sq.nll += l - (double) x[(size_t) ids[(size_t) pos + 1]];
                    }
                }
            }
        } catch (...) {
            be.seq_free(seq);
            throw;
        }
        be.seq_free(seq);
        sq.ppl = std::exp(sq.nll / (double) sq.scored);
        r.nll += sq.nll;
        r.scored += sq.scored;
        r.seq.push_back(std::move(sq));
    }
    r.ms  = ms_since(t0);
    r.ppl = r.scored > 0 ? std::exp(r.nll / (double) r.scored) : 0.0;
    return r;
}

// --- --kld --------------------------------------------------------------------------------------------------------

namespace {

// A reference logits file's header, the whole thing checked as it is read, and one row of the current chunk at a
// time (a chunk of the real model is ~5 GB of rows; the mode scores one row before it reads the next).
struct kld_file {
    std::ifstream        f;
    int64_t              n_ctx = 0, n_vocab = 0, n_chunk = 0;
    std::vector<int32_t> tokens;
    std::vector<uint16_t> buf;   // the row read last: nv uint16
    int64_t              nrow = 0, nv = 0;
    int64_t              at   = 0;  // rows of the current chunk read so far (none before the first chunk)

    void open(const std::string & path, bool tokens_only) {
        f.open(std::filesystem::u8path(path), std::ios::binary);
        if (!f.is_open()) {
            throw error("--kld: " + path + " cannot be opened");
        }
        uint8_t hd[8 + 12];
        if (tokens_only) {
            if (!f.read((char *) hd, sizeof hd) || std::memcmp(hd, "_tokens_", 8) != 0) {
                throw error("--kld-tokens: " + path + " has no _tokens_ header");
            }
        } else if (!f.read((char *) hd, sizeof hd) || std::memcmp(hd, "_logits_", 8) != 0) {
            throw error("--kld: " + path + " is not a reference logits file (no \"_logits_\" header)");
        }
        int32_t v[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            v[i] = get_i32(hd + 8 + 4 * i);
        }
        n_ctx   = v[0];
        n_vocab = v[1];
        n_chunk = v[2];
        if (n_ctx < 4 || n_vocab < 1 || n_chunk < 1 || n_vocab > ((int64_t) 1 << 24)) {
            throw error("--kld: " + path + ": its header says " + std::to_string(n_ctx) + " positions, " +
                        std::to_string(n_vocab) + " logits and " + std::to_string(n_chunk) + " chunks");
        }
        if ((int64_t) n_chunk * n_ctx > (int64_t) 1 << 26) {
            throw error("--kld: " + path + ": " + std::to_string(n_chunk) + " chunks of " + std::to_string(n_ctx) +
                        " positions is not a reference logits file");
        }
        tokens.resize((size_t) (n_chunk * n_ctx));
        if (!f.read((char *) tokens.data(), (std::streamsize) (tokens.size() * 4))) {
            throw error("--kld: " + path + " is cut short in its tokens");
        }
        if (tokens_only && (f.peek() != std::ifstream::traits_type::eof() || f.bad())) {
            throw error("--kld-tokens: expected the file to end after the tokens");
        }
        nrow = n_ctx - 1 - n_ctx / 2;
        nv   = 2 * ((n_vocab + 1) / 2) + 4;
        buf.assign((size_t) nv, 0);
        at = nrow;  // no chunk is open yet: the first next_chunk() has nothing to skip
    }
    // the next chunk: a chunk the caller stopped scoring is skipped to its end, then the rows are read a row at a time
    void next_chunk() {
        if (at < nrow) {
            f.seekg((std::streamoff) ((nrow - at) * nv * 2), std::ios::cur);
        }
        at = 0;
        if (!f) {
            throw error("--kld: the file is cut short in a chunk's rows");
        }
    }
    // row `r` of the current chunk into `buf`, its scale and min, and its quantised log-probabilities
    const uint16_t * row(int64_t r, float & scale, float & minlp) {
        if (r != at) {
            throw error("--kld: row " + std::to_string(r) + " asked for with the file at row " + std::to_string(at));
        }
        if (!f.read((char *) buf.data(), (std::streamsize) (buf.size() * 2))) {
            throw error("--kld: the file is cut short in a chunk's rows");
        }
        ++at;
        const uint16_t * p = buf.data();
        uint32_t         us = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
        uint32_t         um = (uint32_t) p[2] | ((uint32_t) p[3] << 16);
        std::memcpy(&scale, &us, 4);
        std::memcpy(&minlp, &um, 4);
        return p + 4;
    }
};

// A row written in the file's layout: min, scale and one uint16 per logit (round half away from zero, clamped).
void quantize_row_in_file(const std::vector<double> & lp, int64_t n_vocab, std::vector<uint16_t> & out) {
    double lo = lp[0], hi = lp[0];
    for (int64_t i = 1; i < n_vocab; ++i) {
        lo = std::min(lo, lp[(size_t) i]);
        hi = std::max(hi, lp[(size_t) i]);
    }
    const float mn = (float) lo;
    const float sc = hi > lo ? (float) ((hi - lo) / 65535.0) : 0.0f;
    uint32_t    us = 0, um = 0;
    std::memcpy(&us, &sc, 4);
    std::memcpy(&um, &mn, 4);
    out[0] = (uint16_t) (us & 0xffff);
    out[1] = (uint16_t) (us >> 16);
    out[2] = (uint16_t) (um & 0xffff);
    out[3] = (uint16_t) (um >> 16);
    for (int64_t i = 0; i < n_vocab; ++i) {
        const double t = sc > 0.0f ? (lp[(size_t) i] - (double) mn) / (double) sc : 0.0;
        out[(size_t) (4 + i)] = (uint16_t) std::llround(std::min(65535.0, std::max(0.0, t)));
    }
    for (size_t i = (size_t) (4 + n_vocab); i < out.size(); ++i) {
        out[i] = 0;
    }
}

}  // namespace

kld_result run_kld(backend & be, const kld_options & o) {
    const backend_info & bi = be.info();
    if (o.chunk < 1) {
        throw error("--kld: the prompt step must be 1 or more");
    }
    kld_file ref;
    ref.open(o.path, o.tokens_only);
    if (ref.n_vocab != (int64_t) bi.n_vocab) {
        throw error("--kld: " + o.path + " holds " + std::to_string(ref.n_vocab) + " logits a row, the model's " +
                    std::to_string(bi.n_vocab));
    }
    if (ref.n_ctx > bi.n_ctx) {
        throw error("--kld: " + o.path + " scores " + std::to_string(ref.n_ctx) + " positions, past the context of " +
                    std::to_string(bi.n_ctx));
    }
    for (int32_t id : ref.tokens) {
        if (id < 0 || (uint32_t) id >= bi.n_vocab) {
            throw error("--kld: " + o.path + " holds the token " + std::to_string(id) +
                        ", outside the vocabulary (0.." + std::to_string(bi.n_vocab - 1) + ")");
        }
    }
    const int64_t want = o.chunks > 0 ? std::min<int64_t>(o.chunks, ref.n_chunk) : ref.n_chunk;

    // A new reference may be many GiB. Only publish a complete file, without replacing an existing one.
    struct pending_reference {
        std::filesystem::path dir;
        ~pending_reference() {
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::remove(dir / "rows", ec);
                std::filesystem::remove(dir, ec);
            }
        }
    } pending;
    const auto dest = std::filesystem::u8path(o.save);
    if (o.tokens_only) {
        if (o.save.empty() || std::filesystem::exists(dest)) {
            throw error("--kld-tokens requires a new --kld-save file");
        }
        auto dir = dest;
        dir += ".partial";
        if (!std::filesystem::create_directory(dir)) {
            throw error("--kld-save: output already in progress: " + o.save);
        }
        pending.dir = std::move(dir);
    }
    std::ofstream save;
    std::vector<uint16_t> mine;
    if (!o.save.empty()) {
        save.open(o.tokens_only ? pending.dir / "rows" : dest, std::ios::binary | std::ios::trunc);
        if (!save.is_open()) {
            throw error("--kld-save: " + o.save + " cannot be written");
        }
        std::string hd = "_logits_";
        put_i32(hd, (int32_t) ref.n_ctx);
        put_i32(hd, (int32_t) ref.n_vocab);
        put_i32(hd, (int32_t) want);
        save.write(hd.data(), (std::streamsize) hd.size());
        save.write((const char *) ref.tokens.data(), (std::streamsize) (want * ref.n_ctx * 4));
        if (!save) {
            throw error("--kld-save: " + o.save + " cannot be written");
        }
        mine.assign((size_t) ref.nv, 0);
    }

    kld_result          r;
    r.n_ctx   = ref.n_ctx;
    r.n_vocab = ref.n_vocab;
    r.n_chunk = ref.n_chunk;
    r.chunks  = want;
    const clk::time_point t0 = clk::now();
    std::vector<double> lp;
    std::vector<double> kls;
    std::vector<float>  rows;
    kls.reserve((size_t) (want * ref.nrow));
    double nll_me = 0.0, nll_ref = 0.0;
    for (int64_t c = 0; c < want; ++c) {
        if (!o.tokens_only) {
            ref.next_chunk();
        }
        const int32_t * ids   = ref.tokens.data() + (size_t) (c * ref.n_ctx);
        const int64_t   first = ref.n_ctx / 2;
        const int32_t   seq   = be.seq_new();
        try {
            if (first > 0) {
                seq_input     in;
                in.n       = first;
                in.tokens  = ids;
                append_options ao;
                ao.logits = logits_mode::none;
                ao.chunk  = o.chunk;
                be.append(seq, in, ao);
            }
            for (int64_t p = first; p < ref.n_ctx - 1; p += o.chunk) {
                const int64_t win = std::min<int64_t>(o.chunk, ref.n_ctx - 1 - p);
                seq_input     in;
                in.n      = win;
                in.tokens = ids + p;
                append_options ao;
                ao.logits     = logits_mode::all;
                ao.logits_out = &rows;
                ao.chunk      = o.chunk;
                be.append(seq, in, ao);
                if (rows.size() != (size_t) win * bi.n_vocab) {
                    throw error("the backend gave " + std::to_string(rows.size()) + " logits for " +
                                std::to_string(win) + " rows of " + std::to_string(bi.n_vocab));
                }
                for (int64_t t = 0; t < win; ++t) {
                    const int64_t pos = p + t;
                    const int64_t row = pos - first;
                    const float * x   = rows.data() + (size_t) t * bi.n_vocab;
                    if (!finite_row(x, bi.n_vocab)) {
                        throw error("non-finite logits (NaN or infinity) at position " + std::to_string(pos));
                    }
                    double l = 0.0;
                    row_log_softmax(x, bi.n_vocab, lp, l);
                    if (save.is_open()) {
                        quantize_row_in_file(lp, ref.n_vocab, mine);
                        save.write((const char *) mine.data(), (std::streamsize) (mine.size() * 2));
                        if (!save) {
                            throw error("--kld-save: " + o.save + " cannot be written");
                        }
                    }
                    if (o.tokens_only) {
                        ++r.scored;
                        continue;
                    }
                    float    scale = 0.0f, minlp = 0.0f;
                    const uint16_t * q = ref.row(row, scale, minlp);
                    double k = 0.0;
                    int    best = 0;
                    for (int64_t i = 0; i < ref.n_vocab; ++i) {
                        const double lr = (double) minlp + (double) scale * (double) q[(size_t) i];
                        k += std::exp(lr) * (lr - lp[(size_t) i]);
                        if (q[(size_t) i] > q[(size_t) best]) {
                            best = (int) i;
                        }
                    }
                    const int32_t tok = ids[pos + 1];
                    nll_me -= lp[(size_t) tok];
                    nll_ref -= (double) minlp + (double) scale * (double) q[(size_t) tok];
                    r.kl += k;
                    kls.push_back(k);
                    r.same += greedy_pick(x, bi.n_vocab) == best ? 1 : 0;
                    ++r.scored;
                }
            }
        } catch (...) {
            be.seq_free(seq);
            throw;
        }
        be.seq_free(seq);
        if (save.is_open() && !save) {
            throw error("--kld-save: " + o.save + " cannot be written");
        }
    }
    r.ms = ms_since(t0);
    if (save.is_open()) {
        save.flush();
        if (!save) {
            throw error("--kld-save: " + o.save + " cannot be written");
        }
        save.close();
        if (!save) {
            throw error("--kld-save: " + o.save + " cannot be closed");
        }
    }
    if (o.tokens_only) {
        std::filesystem::create_hard_link(pending.dir / "rows", dest);
        return r;
    }
    if (r.scored > 0) {
        r.kl /= (double) r.scored;
        r.ppl     = std::exp(nll_me / (double) r.scored);
        r.ppl_ref = std::exp(nll_ref / (double) r.scored);
        std::sort(kls.begin(), kls.end());
        r.median = kls[kls.size() / 2];
        r.p99    = kls[(size_t) ((double) kls.size() * 0.99)];
        r.max    = kls.back();
    }
    return r;
}

// --- --bench-lane -------------------------------------------------------------------------------------------------

bench_lane_result run_bench_lane(const model & m, const bench_lane_options & o) {
    const hparams &       hp = m.hp();
    const cpu::lane *     ln = cpu::lane_for_reference(true);
    if (ln == nullptr) {
        throw error("--bench-lane: the CPU lane is off (MAYA_Q4_CPU_LANE=off): there is no lane to time");
    }
    int il = o.layer;
    auto has_experts = [&](int l) {
        const layer_tensors & L = m.w().layers[(size_t) l];
        return L.ffn_down_exps != nullptr && (L.ffn_gate_up_exps != nullptr || (L.ffn_gate_exps && L.ffn_up_exps));
    };
    if (il < 0) {
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            if (has_experts((int) l)) {
                il = (int) l;
                break;
            }
        }
    }
    if (il < 0 || il >= (int) hp.n_layer || !has_experts(il)) {
        throw error("--bench-lane: layer " + std::to_string(o.layer) + " has no routed experts");
    }
    const layer_tensors & L      = m.w().layers[(size_t) il];
    const int64_t         n_embd = hp.n_embd;
    const int64_t         n_ff   = hp.n_ff_exp[(size_t) il];
    const int64_t         ne     = hp.n_expert;

    std::vector<cpu::wmat_view> vgu, vg, vu, vd;
    auto exps = [](const gguf_tensor * t, std::vector<cpu::wmat_view> & out) {
        if (t == nullptr) {
            return false;
        }
        const size_t rb = (size_t) row_bytes(t->type, t->ne[0]);
        out.clear();
        for (int64_t e = 0; e < t->ne[2]; ++e) {
            out.push_back(cpu::wmat_view{t->data + (uint64_t) e * (uint64_t) t->ne[1] * rb, t->type, t->ne[0], t->ne[1],
                                         rb});
        }
        return true;
    };
    const bool merged = exps(L.ffn_gate_up_exps, vgu);
    if (!merged && !(exps(L.ffn_gate_exps, vg) && exps(L.ffn_up_exps, vu))) {
        throw error("--bench-lane: layer " + std::to_string(il) + " has no gate and up experts");
    }
    exps(L.ffn_down_exps, vd);
    auto single = [](const gguf_tensor * t) {
        return t == nullptr ? cpu::wmat_view{}
                            : cpu::wmat_view{t->data, t->type, t->ne[0], t->ne[1], (size_t) row_bytes(t->type, t->ne[0])};
    };

    cpu::moe_weights mw;
    mw.n_embd   = n_embd;
    mw.n_ff     = n_ff;
    mw.n_expert = ne;
    mw.gate_up  = merged ? vgu.data() : nullptr;
    mw.gate     = merged ? nullptr : vg.data();
    mw.up       = merged ? nullptr : vu.data();
    mw.down     = vd.data();
    if (L.ffn_down_shexp && L.ffn_up_shexp && L.ffn_gate_shexp) {
        mw.n_ff_sh     = L.ffn_up_shexp->ne[1];
        mw.sh_gate     = single(L.ffn_gate_shexp);
        mw.sh_up       = single(L.ffn_up_shexp);
        mw.sh_down     = single(L.ffn_down_shexp);
        mw.sh_gate_inp = single(L.ffn_gate_inp_shexp);
    }

    bench_lane_result r;
    r.lane     = cpu::describe(*ln, &m);
    r.layer    = il;
    r.n_expert = (uint32_t) ne;
    r.n_used   = hp.n_expert_used[(size_t) il];
    r.n_embd   = n_embd;
    r.n_ff     = n_ff;
    r.n_tokens = std::max<int64_t>(1, o.n_tokens);
    const int k = (int) std::min<uint32_t>(r.n_used < 1 ? 1u : r.n_used, (uint32_t) ne);
    // the expert weights one token reads: the k experts' gate and up matrices, then their down matrices
    const uint64_t rb_gu = (uint64_t) row_bytes(merged ? vgu[0].type : vg[0].type, n_embd);
    const uint64_t rb_d  = (uint64_t) row_bytes(vd[0].type, n_ff);
    r.bytes              = (uint64_t) k * (2 * (uint64_t) n_ff * rb_gu + (uint64_t) n_embd * rb_d);

    const int64_t n_tok = std::max<int64_t>(1, o.n_tokens);
    const int     calls = std::max(1, o.n_calls);
    std::vector<float>   x((size_t) (n_tok * n_embd)), y((size_t) (n_tok * n_embd));
    std::vector<int32_t> ids((size_t) (n_tok * k));
    std::vector<float>   wts((size_t) (n_tok * k), 0.0f);
    // the sample: values and expert choices fixed by the seed, so two builds read the same weights
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto     next = [&s]() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dull;
    };
    for (float & v : x) {
        v = (float) ((double) (next() >> 40) / 8388608.0 - 1.0);
    }
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int j = 0; j < k; ++j) {
            bool dup = true;
            int  e   = 0;
            while (dup) {  // k different experts, as a router's top-k are
                e   = (int) (next() % (uint64_t) ne);
                dup = false;
                for (int q = 0; q < j; ++q) {
                    dup = dup || ids[(size_t) (t * k + q)] == e;
                }
            }
            ids[(size_t) (t * k + j)] = e;
            wts[(size_t) (t * k + j)] = 1.0f / (float) k;
        }
    }

    std::vector<int> counts;
    counts.push_back(1);
    const int threads = o.threads > 0 ? o.threads : (int) std::max(1u, std::thread::hardware_concurrency());
    if (threads > 1) {
        counts.push_back(threads);
    }
    for (int c : counts) {
        std::unique_ptr<thread_pool> pool;
        if (c > 1) {
            pool.reset(new thread_pool(c));
        }
        // the timed calls: one token (a decoded token's cost), then n_tok tokens (a prefill step)
        bench_lane_measure bm;
        bm.threads = c;
        double best1 = 1e300, bestN = 1e300;
        for (int call = 0; call <= calls; ++call) {
            const clk::time_point t0 = clk::now();
            cpu::moe_ffn(*ln, pool.get(), mw, x.data(), n_embd, 1, ids.data(), wts.data(), k, k, y.data(), n_embd);
            const double dt = ms_since(t0);
            if (call > 0) {
                best1 = std::min(best1, dt);
            }
        }
        for (int call = 0; call <= calls; ++call) {
            const clk::time_point t0 = clk::now();
            cpu::moe_ffn(*ln, pool.get(), mw, x.data(), n_embd, n_tok, ids.data(), wts.data(), k, k, y.data(), n_embd);
            const double dt = ms_since(t0);
            if (call > 0) {
                bestN = std::min(bestN, dt);
            }
        }
        bm.decode_us  = best1 * 1000.0;
        bm.prefill_ms = bestN;
        bm.tokens_s   = bestN > 0.0 ? 1000.0 * (double) n_tok / bestN : 0.0;
        r.at.push_back(bm);
    }
    return r;
}

// --- --encode-image -----------------------------------------------------------------------------------------------

encode_image_result run_encode_image(const encode_image_options & o) {
    if (o.dump_image.empty()) {
        throw error("--encode-image needs --dump-image OUT");
    }
    if (o.mmproj.empty()) {
        throw error("--encode-image needs --mmproj <file.gguf> (the model's vision projector)");
    }
    std::unique_ptr<mmproj> mp = mmproj::load(o.mmproj);
    vision_options          vo;
    vo.n_threads = o.n_threads;
    vision_tower tw(*mp, vo);

    const std::vector<uint8_t> bytes = read_whole_file(o.image, "--encode-image");
    encode_image_result        r;
    rgb_image                  pic;
    int64_t                    p0 = 0;   // (an MMI1 picture is placed where its prompt has it; a raw file at 0)
    if (bytes.size() >= 4 && std::memcmp(bytes.data(), "MMI1", 4) == 0) {
        std::vector<mmi1_picture> pics = vision_parse_mmi1(bytes.data(), bytes.size());
        if (pics.empty()) {
            throw error("--encode-image: " + o.image + " holds no picture");
        }
        pic = pics[0].image;  // (a GENI file's first picture: the tower sees one at a time)
        p0  = pics[0].start;
        if (p0 > INT32_MAX) {
            throw error("--encode-image: " + o.image + " places its picture at " + std::to_string(p0) +
                        ", beyond the positions an answer has");
        }
    } else {
        if (o.width <= 0 || o.height <= 0) {
            throw error("--encode-image: " + o.image + " is not an MMI1 file: give the raw RGB file's size with --size "
                        "WxH");
        }
        const size_t need = (size_t) o.width * (size_t) o.height * 3;
        if (bytes.size() < need) {
            throw error("--encode-image: " + o.image + " holds " + std::to_string(bytes.size()) +
                        " bytes; " + std::to_string(o.width) + " x " + std::to_string(o.height) + " RGB needs " +
                        std::to_string(need));
        }
        pic.width  = o.width;
        pic.height = o.height;
        pic.rgb.assign(bytes.begin(), bytes.begin() + (std::ptrdiff_t) need);
    }
    r.source = image_size{pic.width, pic.height};
    const rgb_image prepared = tw.prepare(pic);  // (the pixel budget's size, bicubic: a copy when it already is)
    r.prepared = image_size{prepared.width, prepared.height};

    const clk::time_point t0 = clk::now();
    const vision_output   cold = tw.encode(prepared, (int32_t) p0);
    r.ms = ms_since(t0);
    const clk::time_point t1 = clk::now();
    const vision_output   warm = tw.encode(prepared, (int32_t) p0);
    r.ms_warm = ms_since(t1);

    r.nx     = warm.nx;
    r.ny     = warm.ny;
    r.n_embd = warm.n_embd;
    r.p0     = warm.p0;
    r.n_pos  = warm.n_pos;
    r.n_rows = warm.n_rows();
    r.pos    = warm.pos;
    if (cold.embd.size() != warm.embd.size() || r.n_rows * r.n_embd != (int64_t) warm.embd.size()) {
        throw error("--encode-image: the tower gave " + std::to_string(warm.embd.size()) + " values for " +
                    std::to_string(r.n_rows) + " rows of " + std::to_string(r.n_embd));
    }
    if (r.n_rows <= 0 || (int64_t) r.pos.size() != r.n_rows * 4) {
        throw error("--encode-image: the tower gave " + std::to_string(r.pos.size()) + " position values for " +
                    std::to_string(r.n_rows) + " rows (four each)");
    }

    std::ofstream of(std::filesystem::u8path(o.dump_image), std::ios::binary | std::ios::trunc);
    if (!of.is_open()) {
        throw error("--dump-image: " + o.dump_image + " cannot be written");
    }
    std::string row;
    row.reserve((size_t) r.n_embd * 4);
    for (int64_t i = 0; i < r.n_rows; ++i) {
        row.clear();
        for (int32_t d = 0; d < r.n_embd; ++d) {
            uint32_t u = 0;
            std::memcpy(&u, &warm.embd[(size_t) (i * r.n_embd + d)], sizeof u);
            put_u32(row, u);
        }
        of.write(row.data(), (std::streamsize) row.size());
        if (!of) {
            throw error("--dump-image: " + o.dump_image + " cannot be written");
        }
    }
    of.close();
    if (of.fail()) {
        throw error("--dump-image: " + o.dump_image + " cannot be written");
    }
    return r;
}

}  // namespace q4
