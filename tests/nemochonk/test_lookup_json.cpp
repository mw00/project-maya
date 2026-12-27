// Project Maya - nemochonk
//
// Unit tests for the lookup through JSON escaping (MAYA_NC_LOOKUP_JSON=1; nc_draft.h: draft_vocab, json_lookup).
//   1. draft_vocab: a GGUF's byte-level token texts as bytes, control tokens left out, the longest-match cut.
//   2. json_lookup next to the token lookup: a file that stands in the prompt as plain text is written into a tool
//      call's string argument, escaped. Every draft it proposes is the text's own continuation, it covers most of
//      the string, it stops at the string's end, it leaves a source that is escaped text itself to the token
//      lookup, and it goes on in a request whose prompt ends inside the arguments.
//   3. The decode loop on a model that writes a given answer: with the vocabulary the tokens are the same tokens,
//      in fewer appends.
#include "nc_draft.h"

#include <cstdio>
#include <cstdlib>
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

// a vocabulary: 0 a control token, 1 [ARGS], 2 another control token, then every byte, then some longer tokens
struct toy_vocab {
    nc::draft_vocab v;
    toy_vocab() {
        v.bytes = {"", "", ""};
        for (int b = 1; b < 256; ++b) {
            v.bytes.push_back(std::string(1, (char) b));
        }
        for (const char * t : {"    ", "def", " return", "\\n", "\\\"", "):", " value", "import", " if", "  ", "self", "\\n    "}) {
            v.bytes.push_back(t);
        }
        v.args_id = 1;
        v.index();
    }
    std::vector<int32_t> enc(const std::string & s) const {
        std::vector<int32_t> out;
        v.encode(s.data(), s.size(), 1 << 30, out);
        return out;
    }
};

std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            default:   o.push_back(c);
        }
    }
    return o;
}

const char * const FILE_TEXT =
    "import os\n\n\ndef load(path):\n    \"\"\"Read a file.\"\"\"\n    if not path:\n        return value\n"
    "    with open(path) as f:\n\treturn f.read()  # a tab, a \\ and a \"quote\"\n\n\ndef save(path, text):\n"
    "    self.count = self.count + 1\n    return value\n";

void test_vocab() {
    // GPT-2's alphabet: U+0120 is the space, U+010A the line feed
    const std::vector<std::string> toks  = {"<s>", "[ARGS]", "\xc4\xa0return", "\xc4\x8a", "a\"b", "[THINK]", "\xc3\xa9"};
    const std::vector<int32_t>     types = {3, 3, 1, 1, 1, 4, 1};
    nc::draft_vocab                v;
    check(v.from_gguf(toks, types, "[ARGS]"), "draft_vocab: a vocabulary with [ARGS] is taken");
    check(v.args_id == 1, "draft_vocab: the arguments token");
    check(v.bytes.size() == toks.size() && v.bytes[0].empty() && v.bytes[1].empty() && v.bytes[5].empty(),
          "draft_vocab: control and user-defined tokens are no text");
    check(v.bytes[2] == " return" && v.bytes[3] == "\n" && v.bytes[4] == "a\"b" && v.bytes[6] == "\xe9",
          "draft_vocab: the byte alphabet");
    nc::draft_vocab none;
    check(!none.from_gguf(toks, types, "[CALL]") && none.bytes.empty(), "draft_vocab: no arguments token, nothing kept");
    check(!none.from_gguf(toks, {1, 1}, "[ARGS]"), "draft_vocab: types that do not fit the tokens");
    toy_vocab            t;
    std::vector<int32_t> out;
    const std::string    s = "     return value";
    t.v.encode(s.data(), s.size(), 2, out);
    check(out.size() == 2 && t.v.bytes[(size_t) out[0]] == "    " && t.v.bytes[(size_t) out[1]] == " return",
          "draft_vocab: the longest token first, at most n_max");
}

// what following a string gave: tokens of the string that came as drafts, wrong drafts, rounds
struct followed {
    size_t in_string = 0, drafted = 0, wrong = 0, rounds = 0, after_end = 0;
};

// the conversation `prompt` + `gen`: the loop's rounds with the token lookup and json_lookup, k drafts a round
followed follow(const toy_vocab & tv, const std::vector<int32_t> & prompt, const std::vector<int32_t> & gen, int k,
                size_t n_in_prompt = 0) {
    followed             f;
    std::vector<int32_t> hist(prompt.begin(), prompt.end());
    hist.insert(hist.end(), gen.begin(), gen.begin() + (ptrdiff_t) n_in_prompt);  // (a request that goes on)
    nc::lookup_drafter lk(3);
    lk.begin(hist.data(), hist.size());
    nc::json_lookup jl(&tv.v, &hist);
    jl.begin();
    size_t e = n_in_prompt;  // gen[e] is the next token to write
    auto   write = [&](size_t i) {
        hist.push_back(gen[i]);
        lk.wrote(gen[i]);
        jl.wrote();
    };
    if (n_in_prompt == 0) {
        write(e++);
    }
    bool seen_string = false;
    while (e < gen.size()) {
        nc::draft_query q;
        q.hist   = hist.data();
        q.n_hist = hist.size();
        q.n_max  = k;
        q.n_free = k;
        nc::draft_proposal p;
        lk.propose(q, p);
        std::vector<int32_t> d;
        int32_t              m = 0;
        const bool           s = jl.in_string();
        seen_string            = seen_string || s;
        f.in_string += s ? 1 : 0;
        size_t kept = 0;
        if (jl.propose(lk.last_pos(), lk.last_match(), k, d, m)) {
            ++f.rounds;
            if (!s) {
                ++f.after_end;
            }
            while (kept < d.size() && e + kept < gen.size() && d[kept] == gen[e + kept]) {
                ++kept;
            }
            f.drafted += kept;
            f.wrong += kept < d.size() && e + kept < gen.size() ? 1 : 0;
            check(m >= 1 && d.size() <= (size_t) k, "json_lookup: a proposal of at most n_max tokens with a match length");
        } else if (seen_string && !s && !d.empty()) {
            ++f.after_end;
        }
        for (size_t i = 0; i <= kept && e < gen.size(); ++i) {
            write(e++);
        }
        if (s) {
            f.in_string += kept;
        }
    }
    return f;
}

void test_follow() {
    toy_vocab         tv;
    const std::string file = FILE_TEXT;
    const std::string call = "{\"path\": \"/work/a.py\", \"content\": \"" + json_escape(file) + "\"}";
    // the prompt: a control token, the file as plain text, a control token; the answer: some text, [ARGS], the call
    std::vector<int32_t> prompt = {0};
    for (int32_t t : tv.enc("The file:\n" + file + "Write it back.")) {
        prompt.push_back(t);
    }
    prompt.push_back(2);
    std::vector<int32_t> gen = tv.enc("ok ");
    gen.push_back(1);
    const size_t n_before = gen.size();
    for (int32_t t : tv.enc(call)) {
        gen.push_back(t);
    }
    gen.push_back(2);
    const size_t n_content = tv.enc(json_escape(file)).size();
    for (int k : {1, 3, 7, 15}) {
        const followed f = follow(tv, prompt, gen, k);
        const std::string w = "json_lookup, " + std::to_string(k) + " drafts a round: ";
        check(f.rounds > 0, w + "no proposal");
        check(f.wrong <= 3, w + std::to_string(f.wrong) + " proposals left the text (the string's end and its start may)");
        check(f.drafted * 10 >= n_content * (k == 1 ? 4 : 6),
              w + "only " + std::to_string(f.drafted) + " of the string's " + std::to_string(n_content) + " tokens were drafts");
        check(f.after_end == 0, w + "a proposal outside a string");
    }
    // a request that goes on from a cut answer: its prompt ends inside the string
    {
        const size_t   cut = n_before + (gen.size() - n_before) / 3;
        const followed f   = follow(tv, prompt, gen, 7, cut);
        check(f.rounds > 0 && f.drafted * 10 >= (gen.size() - cut) * 5 && f.wrong <= 3,
              "json_lookup: a prompt that ends inside the arguments is followed (" + std::to_string(f.drafted) + " of " +
                  std::to_string(gen.size() - cut) + ")");
    }
    // the source is escaped text itself (an earlier call of the same file): the string's escapes are the source's
    // own two characters, so the unescaped text leaves it at every one - the token lookup's work, not this one's
    {
        std::vector<int32_t> p2 = {0};
        for (int32_t t : tv.enc("earlier: " + call)) {
            p2.push_back(t);
        }
        p2.push_back(2);
        const followed f = follow(tv, p2, gen, 7);
        check(f.drafted * 4 < n_content, "json_lookup: an escaped source is left alone (" + std::to_string(f.drafted) + ")");
        check(f.rounds <= 6, "json_lookup: an escaped source is given up after two escapes (" + std::to_string(f.rounds) + " rounds)");
    }
    // no tool call: nothing is followed, nothing is built
    {
        std::vector<int32_t> g2       = tv.enc("```\n" + file + "```");
        const followed       f        = follow(tv, prompt, g2, 7);
        check(f.rounds == 0 && f.in_string == 0, "json_lookup: text outside a tool call is not followed");
    }
}

// A model that writes a given answer: the row after n inputs has the answer's token at that place on top.
class script_backend final : public nc::backend {
  public:
    script_backend(uint32_t n_vocab, std::vector<int32_t> all, int window) : all_(std::move(all)) {
        info_.name          = "script";
        info_.n_vocab       = n_vocab;
        info_.n_embd        = 1;
        info_.n_ctx         = 1 << 20;
        info_.n_seq_max     = 4;
        info_.verify_window = window;
    }
    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory       memory() const override { return nc::backend_memory(); }
    nc::backend_counters     counters() const override { return nc::backend_counters(); }
    int32_t                  seq_new() override { return 0; }
    void                     seq_free(int32_t) override {}
    void                     seq_clear(int32_t) override { len_ = 0; }
    void                     seq_copy(int32_t, int32_t) override {}
    int64_t                  seq_len(int32_t) const override { return (int64_t) len_; }
    nc::append_result append(int32_t, const nc::seq_input & in, const nc::append_options & opt) override {
        win_ = opt.verify_window ? (int64_t) len_ : -1;
        std::vector<float> rows;
        for (int64_t i = 0; i < in.n; ++i) {
            // a draft that is not the answer's token leaves the answer: its row says so by a token of its own
            const bool right = len_ < all_.size() && in.tokens[i] == all_[len_] && !off_;
            off_             = off_ || !right;
            ++len_;
            if (opt.logits == nc::logits_mode::all || (opt.logits == nc::logits_mode::last && i == in.n - 1)) {
                const size_t at = rows.size();
                rows.resize(at + info_.n_vocab, 0.0f);
                const int32_t next = (!off_ && len_ < all_.size()) ? all_[len_] : 0;
                rows[at + (size_t) next] = 9.0f;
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
    nc::restore_point rp_take(int32_t) override { return nc::restore_point{0, (int64_t) (rp_ = len_), 0}; }
    void              rp_free(int32_t) override {}
    void              seq_restore(int32_t, int32_t) override {
        len_ = rp_;
        off_ = false;
    }
    void window_keep(int32_t, int64_t len) override {
        if (win_ < 0 || len <= win_ || len > (int64_t) len_) {
            throw nc::error("script: window_keep outside the verify window");
        }
        len_ = (size_t) len;
        off_ = false;
        win_ = -1;
    }
    uint64_t appends = 0;

  private:
    nc::backend_info     info_;
    std::vector<int32_t> all_;
    size_t               len_ = 0, rp_ = 0;
    int64_t              win_ = -1;
    bool                 off_ = false;
};

void test_decode() {
    toy_vocab         tv;
    const std::string file = FILE_TEXT;
    const std::string call = "{\"path\": \"/work/a.py\", \"content\": \"" + json_escape(file) + "\"}";
    std::vector<int32_t> prompt = {0};
    for (int32_t t : tv.enc("The file:\n" + file + "Write it back.")) {
        prompt.push_back(t);
    }
    prompt.push_back(2);
    std::vector<int32_t> gen = tv.enc("ok ");
    gen.push_back(1);
    for (int32_t t : tv.enc(call)) {
        gen.push_back(t);
    }
    gen.push_back(2);
    std::vector<int32_t> all = prompt;
    all.insert(all.end(), gen.begin(), gen.end());
    const uint32_t V = (uint32_t) tv.v.bytes.size();
    for (int be_window : {8, 0}) {
        uint64_t appends[2] = {0, 0};
        for (int with = 0; with < 2; ++with) {
            script_backend       be(V, all, be_window);
            std::vector<int32_t> live = prompt, written;
            std::vector<float>   rows;
            std::vector<uint8_t> ends(V, 0);
            ends[2] = 1;
            nc::sampler smp((int32_t) V);
            smp.reset(nc::sampling_params(), 1);
            nc::seq_input in;
            in.n      = (int64_t) prompt.size();
            in.tokens = prompt.data();
            nc::append_options ao;
            ao.logits_out = &rows;
            be.append(0, in, ao);
            be.appends = 0;
            smp.accept(prompt.data(), prompt.size());
            nc::decode_setup ds;
            ds.be                 = &be;
            ds.seq                = 0;
            ds.live               = &live;
            ds.smp                = &smp;
            ds.end_mask           = ends.data();
            ds.prompt             = prompt.data();
            ds.n_prompt           = prompt.size();
            ds.max_new            = (int64_t) gen.size() + 8;
            ds.stat_every         = 0;
            ds.draft.lookup       = true;
            ds.draft.window       = 8;
            ds.draft.lookup_trust = true;
            ds.vocab              = with ? &tv.v : nullptr;
            ds.emit               = [&](const std::string & s) {
                if (s.size() > 2 && s[0] == 'T' && s[1] == ' ') {
                    written.push_back((int32_t) std::atoi(s.c_str() + 2));
                }
            };
            nc::spec_decoder dec(ds);
            dec.begin(rows.data());
            while (!dec.done()) {
                dec.round();
            }
            dec.settle();
            const std::string w = std::string("decode loop, backend window ") + std::to_string(be_window) +
                                  (with ? ", with the vocabulary: " : ", without: ");
            check(written == gen, w + "the tokens are not the answer's");
            uint64_t jr = 0, jo = 0, jk = 0;
            dec.json_stats(jr, jo, jk);
            check(with ? (jr > 0 && jk > 0 && jk <= jo) : (jr == 0 && jo == 0), w + "the JSON rounds' count");
            appends[with] = dec.stats().appends;
        }
        check(appends[1] * 10 < appends[0] * 7, "decode loop, backend window " + std::to_string(be_window) + ": " +
                                                    std::to_string(appends[1]) + " appends with the vocabulary, " +
                                                    std::to_string(appends[0]) + " without");
    }
}

}  // namespace

int main() {
    test_vocab();
    test_follow();
    test_decode();
    if (g_fail == 0) {
        std::printf("test_lookup_json: PASS\n");
        return 0;
    }
    std::printf("test_lookup_json: FAIL (%d)\n", g_fail);
    return 1;
}
