// Project Maya - qwen4moe
//
// The engine's small modes besides --serve: see q4_modes.h.

#include "q4_modes.h"

#include "q4_gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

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
        be.append(seq, in, ao);
        check_and_dump((int64_t) o.ids.size());
        r.prompt_ms = ms_since(t0);

        const clk::time_point t1 = clk::now();
        for (int64_t k = 0; k < o.n_predict; ++k) {
            const int32_t tok = greedy_pick(logits.data(), bi.n_vocab);
            if (tok < 0) {
                throw error("no finite logit to pick from");
            }
            r.out.push_back(tok);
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
            be.append(seq, one, ad);
            check_and_dump((int64_t) o.ids.size() + k + 1);
        }
        r.decode_ms = ms_since(t1);
    } catch (...) {
        be.seq_free(seq);
        throw;
    }
    be.seq_free(seq);
    return r;
}

}  // namespace q4
