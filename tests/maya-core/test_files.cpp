// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the file set rules of src/llama-model-loader.cpp
// (numbered parts, extra shards, the PLE table file), nextn_flags in src/llama-model.cpp (MTP-only and trunk-only
// files) and the separate MTP draft model of common/speculative.cpp; docs/maya-core/SPEC.md 1.6.
//
// Tests for a model given as several files (docs/QWEN4MOE_PLAN.md, 2.1b), on the layouts that
// tools/qwen4/make_tiny_gguf.py writes into bench/qwen4moe/layouts (tests/maya-core/tiny_manifest.json, "layouts"),
// each made from the single file q4tiny-full.gguf:
//   good   every good layout loads, and the CPU reference gives the logits of q4tiny-full.gguf on the same prompt bit
//          for bit (max_abs 0) and the same MTP draft (tokens, probabilities and the logits of every step)
//   find   the MTP and PLE table files found beside the model: by name, by content, none, several (the closest in
//          quantization), the wrong one; a plain list told apart by content
//   bad    every bad layout is refused, with the expected message
// llama.cpp at c1ba741d loads the good layouts with the activations of q4tiny-full.gguf and refuses the bad ones (the
// manifest's llama_cpp field says how).
// Usage: test_files (from the repository root, as ctest runs it); skips, with a note, when the files are absent.

#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail   = 0;
int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);            \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

using vecf = std::vector<float>;
using veci = std::vector<int32_t>;

const std::string k_dir = "bench/qwen4moe/";
const std::string k_lay = "bench/qwen4moe/layouts/";

const std::string k_full    = k_dir + "q4tiny-full.gguf";
const std::string k_trunk   = k_lay + "q4tiny-trunk.gguf";
const std::string k_mtp     = k_lay + "mtp-q4tiny-trunk.gguf";
const std::string k_nople   = k_lay + "no-ple-q4tiny-full.gguf";
const std::string k_ple     = k_lay + "ple-q4tiny-full.gguf";
const std::string k_split1  = k_lay + "q4tiny-full-00001-of-00002.gguf";
const std::string k_split2  = k_lay + "q4tiny-full-00002-of-00002.gguf";
const std::string k_tbl1    = k_lay + "q4tiny-tbl-00001-of-00002.gguf";
const std::string k_tbl2    = k_lay + "q4tiny-tbl-00002-of-00002.gguf";
const std::string k_bad_ple = k_lay + "bad/no-ple-q4tiny-full.gguf";
const std::string k_bad_mtp = k_lay + "bad/mtp-q4tiny-hc2.gguf";
const std::string k_bare    = k_lay + "ple-q4tiny-full-bare.gguf";
const std::string k_bad_tok = k_lay + "bad/mtp-q4tiny-tok.gguf";
const std::string k_bad_voc = k_lay + "bad/mtp-q4tiny-vocab.gguf";
const std::string k_bad_eps = k_lay + "bad/mtp-q4tiny-eps.gguf";
const std::string k_bad_off = k_lay + "bad/ple-q4tiny-offsets.gguf";
const std::string k_bad_row = k_lay + "bad/ple-q4tiny-short.gguf";

// UTF-8 on every OS, as the loader takes paths
std::string u8(const fs::path & p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

// a UTF-8 path as std::filesystem takes it
fs::path from_u8(const std::string & s) {
#if defined(__cpp_char8_t)
    return fs::path(std::u8string(s.begin(), s.end()));
#else
    return fs::u8path(s);
#endif
}

bool exists(const std::string & p) {
    std::error_code ec;
    return fs::exists(from_u8(p), ec);
}

bool contains(const std::string & s, const std::string & t) {
    return s.find(t) != std::string::npos;
}

bool any_note(const q4::model & m, const std::string & t) {
    for (const std::string & n : m.notes()) {
        if (contains(n, t)) {
            return true;
        }
    }
    return false;
}

void print_notes(const q4::model & m) {
    for (const std::string & n : m.notes()) {
        std::printf("      note: %s\n", n.c_str());
    }
}

// the file that holds a tensor of the model
std::string part_of(const q4::model & m, const q4::gguf_tensor * t) {
    if (!t) {
        return "(none)";
    }
    if (m.mtp_file()) {
        for (const q4::gguf_tensor & x : m.mtp_file()->tensors()) {
            if (&x == t) {
                return m.mtp_file()->part_path(t->part);
            }
        }
    }
    return m.file().part_path(t->part);
}

// A directory of its own under the system's temporary directory, removed at the end.
struct scratch {
    fs::path root;

    scratch() {
        std::random_device rd;
        const auto         now = std::chrono::steady_clock::now().time_since_epoch().count();
        root = fs::temp_directory_path() / ("q4_test_files_" + std::to_string(rd()) + "_" + std::to_string(now));
        fs::create_directories(root);
    }
    ~scratch() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    scratch(const scratch &) = delete;
    scratch & operator=(const scratch &) = delete;

    // a new, empty directory (name in UTF-8)
    std::string dir(const std::string & name) {
        const fs::path d = root / from_u8(name);
        fs::create_directories(d);
        return u8(d);
    }
    // copies src into dir under name (its own name when empty); returns the new path
    static std::string copy(const std::string & src, const std::string & dir, const std::string & name = "") {
        const fs::path from = from_u8(src);
        const fs::path to   = from_u8(dir) / (name.empty() ? from.filename() : from_u8(name));
        fs::copy_file(from, to, fs::copy_options::overwrite_existing);
        return u8(to);
    }
};

// ---------------------------------------------------------------------------------------------------------------
// the CPU reference on one prompt

struct result {
    vecf          logits;  // every row of the prompt
    q4::ref_draft draft;   // 4 greedy MTP tokens after the prompt's top token, with their logits
    bool          has_draft = false;
};

veci make_prompt(uint32_t n_vocab) {
    veci t;
    for (int i = 0; i < 12; ++i) {
        t.push_back((int32_t) ((i * 97 + 13) % (int) n_vocab));
    }
    return t;
}

result run(const q4::model & m, bool mtp) {
    q4::ref_options o;
    o.n_threads = 2;
    o.mtp       = mtp;
    q4::ref_engine e(m, o);
    const int32_t  s = e.seq_new();
    result         r;
    r.logits = e.forward_tokens(s, make_prompt(e.n_vocab()), q4::ref_logits::all);
    if (mtp) {
        const int64_t V    = e.n_vocab();
        const float * last = r.logits.data() + (r.logits.size() - (size_t) V);
        const auto    id   = (int32_t) (std::max_element(last, last + V) - last);
        r.draft     = e.mtp_draft(s, id, 4, 0.0f, true);
        r.has_draft = true;
    }
    return r;
}

// max |a - b|; infinity when the sizes differ, NaN when a value is NaN
double max_abs(const vecf & a, const vecf & b) {
    if (a.size() != b.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - (double) b[i]);
        if (std::isnan(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        d = std::max(d, e);
    }
    return d;
}

std::string tokens_str(const veci & t) {
    std::string s;
    for (int32_t x : t) {
        s += (s.empty() ? "" : " ") + std::to_string(x);
    }
    return s;
}

int g_same = 0;  // layouts that matched the single file

void expect_same(const std::string & what, const result & ref, const result & got) {
    const double dl = max_abs(ref.logits, got.logits);
    CHECKF(dl == 0.0, "%s: the logits differ from q4tiny-full.gguf's (max_abs %g)", what.c_str(), dl);
    std::string draft = "drafting off";
    double      dd    = 0.0;
    if (got.has_draft) {
        CHECKF(got.draft.tokens == ref.draft.tokens, "%s: draft [%s], q4tiny-full.gguf drafts [%s]", what.c_str(),
               tokens_str(got.draft.tokens).c_str(), tokens_str(ref.draft.tokens).c_str());
        dd = max_abs(ref.draft.p_top, got.draft.p_top);
        CHECKF(got.draft.logits.size() == ref.draft.logits.size(), "%s: %zu draft steps with logits, expected %zu",
               what.c_str(), got.draft.logits.size(), ref.draft.logits.size());
        for (size_t i = 0; i < std::min(got.draft.logits.size(), ref.draft.logits.size()); ++i) {
            dd = std::max(dd, max_abs(ref.draft.logits[i], got.draft.logits[i]));
        }
        CHECKF(dd == 0.0, "%s: the MTP draft differs from q4tiny-full.gguf's (max_abs %g)", what.c_str(), dd);
        draft = "draft [" + tokens_str(got.draft.tokens) + "]";
    }
    if (dl == 0.0 && dd == 0.0) {
        ++g_same;
    }
    std::printf("  %-44s logits %zu, max_abs %g; %s, max_abs %g\n", what.c_str(), got.logits.size(), dl, draft.c_str(),
                dd);
}

// runs one case; an exception is a failure of that case
void step(const std::string & what, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL %s: %s\n", what.c_str(), e.what());
        ++g_fail;
    }
}

int g_refused = 0;

// load must throw q4::error with a message that contains every part of want
void expect_refused(const std::string & what, const std::function<void()> & load, const std::vector<std::string> & want) {
    ++g_checks;
    try {
        load();
        std::fprintf(stderr, "FAIL %s: loaded, expected a refusal\n", what.c_str());
        ++g_fail;
    } catch (const q4::error & e) {
        const std::string msg = e.what();
        bool              ok  = true;
        for (const std::string & w : want) {
            if (!contains(msg, w)) {
                std::fprintf(stderr, "FAIL %s: the message lacks \"%s\"\n", what.c_str(), w.c_str());
                ok = false;
            }
        }
        if (ok) {
            ++g_refused;
        } else {
            ++g_fail;
        }
        std::printf("  %-44s refused: %s\n", what.c_str(), msg.c_str());
    }
}

q4::model_files files(std::vector<std::string> model, std::string mtp = "", std::string ple = "", bool discover = true) {
    q4::model_files f;
    f.model    = std::move(model);
    f.mtp      = std::move(mtp);
    f.ple      = std::move(ple);
    f.discover = discover;
    return f;
}

// ---------------------------------------------------------------------------------------------------------------
// good layouts

void part_good(scratch & S, const result & ref) {
    std::printf("good layouts (against %s)\n", k_full.c_str());

    step("trunk + mtp found", [&] {
        // a trunk-only file (--no-mtp) with its MTP-only file (--mtp) beside it, under the name made for it
        auto m = q4::model::load(k_trunk);
        print_notes(*m);
        CHECK(m->has_mtp() && m->mtp_file() != nullptr);
        CHECK(m->mtp_note() == "MTP block from " + k_mtp + " (found beside the model)");
        CHECK(m->files() == (std::vector<std::string>{k_trunk, k_mtp}));
        CHECK(m->hp().n_layer == 8 && m->hp().n_nextn == 1 && m->hp().n_layer_all == 9);
        CHECK(m->w().layers.size() == 9 && m->w().layers[8].nextn_eh_proj != nullptr);
        CHECK(part_of(*m, m->w().layers[8].nextn_eh_proj) == k_mtp);
        CHECK(part_of(*m, m->w().layers[7].ffn_down_exps) == k_trunk);
        // the MTP block drafts with its own file's embedding and output (llama.cpp's draft model)
        CHECK(m->w().mtp_tok_embd == m->mtp_file()->tensor("token_embd.weight"));
        CHECK(m->w().mtp_output == m->mtp_file()->tensor("output.weight"));
        CHECK(m->w().tok_embd == m->file().tensor("token_embd.weight"));
        CHECK(m->data_bytes() == m->file().data_bytes() + m->mtp_file()->data_bytes());
        expect_same("trunk + mtp- (found by name)", ref, run(*m, true));
    });

    step("trunk + mtp given", [&] {
        auto m = q4::model::load(files({k_trunk}, k_mtp, "", false));
        CHECK(m->has_mtp() && m->mtp_note() == "MTP block from " + k_mtp);
        expect_same("trunk + mtp- (given)", ref, run(*m, true));
        // a plain list, in either order: "mtp-*" is the MTP file
        auto m2 = q4::model::load(std::vector<std::string>{k_mtp, k_trunk});
        CHECK(m2->has_mtp() && m2->mtp_file() != nullptr && m2->file().path() == k_trunk);
        expect_same("[mtp-, trunk] list", ref, run(*m2, true));
    });

    step("list by content", [&] {
        // a plain list is told apart by content, not names: an MTP-only file and a table file under other names,
        // and a model file whose name starts with mtp-
        const std::string d   = S.dir("list_content");
        const std::string t   = scratch::copy(k_trunk, d, "mtp-looking-model.gguf");
        const std::string mtp = scratch::copy(k_mtp, d, "draft.gguf");
        auto m = q4::model::load(std::vector<std::string>{mtp, t});
        CHECK(m->has_mtp() && m->mtp_file() != nullptr && m->file().path() == t);
        CHECK(m->mtp_note() == "MTP block from " + mtp);
        expect_same("[draft.gguf (MTP), mtp-looking model] list", ref, run(*m, true));
        const std::string n   = scratch::copy(k_nople, d, "model.gguf");
        const std::string tab = scratch::copy(k_ple, d, "table.gguf");
        auto m2 = q4::model::load(std::vector<std::string>{tab, n});
        CHECK(part_of(*m2, m2->w().ple_tok_embd) == tab);
        expect_same("[table.gguf (PLE), model.gguf] list", ref, run(*m2, true));
    });

    step("trunk alone", [&] {
        // nothing beside it is looked at: drafting off, one log line
        std::vector<std::string> logged;
        q4::load_options         o;
        o.log  = [&](const std::string & line) { logged.push_back(line); };
        auto m = q4::model::load(files({k_trunk}, "", "", false), o);
        CHECK(!m->has_mtp() && m->mtp_file() == nullptr);
        CHECKF(logged.size() == 1 && logged[0] == "drafting off: the model has no MTP block",
               "trunk alone logged %zu line(s), the first \"%s\"", logged.size(), logged.empty() ? "" : logged[0].c_str());
        expect_same("trunk alone (drafting off)", ref, run(*m, false));
        bool refused = false;
        try {
            q4::ref_options ro;
            ro.mtp = true;
            q4::ref_engine e(*m, ro);
        } catch (const q4::error & e) {
            refused = std::string(e.what()) == "ref_engine: MTP was requested, but the model has no MTP block";
        }
        CHECK(refused);
    });

    step("no-ple + ple found", [&] {
        // a --no-ple model with its --ple-only table file beside it (llama.cpp: --ple)
        auto m = q4::model::load(k_nople);
        print_notes(*m);
        CHECK(any_note(*m, "PLE table file " + k_ple + " found beside the model"));
        CHECK(m->file().n_parts() == 2 && m->file().n_skipped() == 0);
        CHECK(part_of(*m, m->w().ple_tok_embd) == k_ple);
        CHECK(m->has_mtp() && m->mtp_file() == nullptr);
        expect_same("no-ple + ple- (found by name)", ref, run(*m, true));
    });

    step("no-ple + ple given", [&] {
        auto m = q4::model::load(files({k_nople}, "", k_ple, false));
        CHECK(part_of(*m, m->w().ple_tok_embd) == k_ple && !any_note(*m, "found beside"));
        expect_same("no-ple + ple- (given)", ref, run(*m, true));
        auto m2 = q4::model::load(std::vector<std::string>{k_ple, k_nople});
        CHECK(part_of(*m2, m2->w().ple_tok_embd) == k_ple);
        expect_same("[ple-, no-ple] list", ref, run(*m2, true));
    });

    step("full + mtp given", [&] {
        // a given MTP file drafts in place of the model's own block, as llama.cpp's draft-mtp takes the -md model
        auto m = q4::model::load(files({k_full}, k_mtp, "", false));
        CHECK(m->has_mtp() && m->mtp_file() != nullptr);
        CHECKF(m->mtp_note() == "MTP block from " + k_mtp + ", in place of the model's own", "note: %s",
               m->mtp_note().c_str());
        CHECK(part_of(*m, m->w().layers[8].nextn_eh_proj) == k_mtp);
        CHECK(part_of(*m, m->w().layers[7].ffn_down_exps) == k_full);
        CHECK(m->w().mtp_tok_embd == m->mtp_file()->tensor("token_embd.weight"));
        CHECK(m->w().tok_embd == m->file().tensor("token_embd.weight"));
        expect_same("single file + mtp- given (in place of its own)", ref, run(*m, true));
    });

    step("no-ple + bare table", [&] {
        // a table file of one tensor and no key: llama.cpp reads no key of a table file, and there is none to check
        auto m = q4::model::load(files({k_nople}, "", k_bare, false));
        CHECK(part_of(*m, m->w().ple_tok_embd) == k_bare);
        expect_same("no-ple + bare table (given)", ref, run(*m, true));
        auto m2 = q4::model::load(std::vector<std::string>{k_bare, k_nople});
        CHECK(part_of(*m2, m2->w().ple_tok_embd) == k_bare);
        expect_same("[bare table, no-ple] list", ref, run(*m2, true));
    });

    step("split", [&] {
        auto m = q4::model::load(k_split1);
        print_notes(*m);
        CHECK(m->file().n_parts() == 2 && m->file().n_skipped() == 0);
        CHECK(m->file().part_path(1) == k_split2);
        CHECK(any_note(*m, "model file " + k_split2));
        CHECK(m->file().tensors().size() == 207);
        expect_same("2-way split", ref, run(*m, true));
    });

    step("split in two directories", [&] {
        // a part given with the same name as one beside part 1 replaces it (llama.cpp: --shard)
        const std::string a  = S.dir("split_a");
        const std::string b  = S.dir("split_b");
        const std::string p1 = scratch::copy(k_split1, a);
        const std::string p2 = scratch::copy(k_split2, b);
        auto              m  = q4::model::load(files({p1, p2}));
        CHECK(m->file().part_path(1) == p2);
        expect_same("2-way split, parts in two directories", ref, run(*m, true));
    });

    step("split renamed", [&] {
        // part 1 under another name: every part given, in order
        const std::string d  = S.dir("split_renamed");
        const std::string p1 = scratch::copy(k_split1, d, "model.gguf");
        const std::string p2 = scratch::copy(k_split2, d, "model-part2.gguf");
        auto              m  = q4::model::load(files({p1, p2}));
        CHECK(m->file().n_parts() == 2 && m->file().part_path(1) == p2);
        expect_same("2-way split, renamed parts given in order", ref, run(*m, true));
    });

    step("tbl split", [&] {
        // a split whose part 2 holds only the PLE table
        auto m = q4::model::load(k_tbl1);
        CHECK(m->file().n_parts() == 2 && part_of(*m, m->w().ple_tok_embd) == k_tbl2);
        expect_same("split, part 2 only the table", ref, run(*m, true));
        // in a plain list part 2 looks like a table file; it is still part 2 (llama.cpp: a path given with a part's
        // name is that part, and a table part is skipped only for a table file given besides)
        auto m2 = q4::model::load(std::vector<std::string>{k_tbl1, k_tbl2});
        CHECK(m2->file().n_parts() == 2 && m2->file().n_skipped() == 0 && part_of(*m2, m2->w().ple_tok_embd) == k_tbl2);
        expect_same("[tbl part 1, tbl part 2] list", ref, run(*m2, true));
    });

    step("tbl split + ple", [&] {
        // with the table file given, the part that holds only the table is skipped
        auto m = q4::model::load(files({k_tbl1}, "", k_ple));
        print_notes(*m);
        CHECK(m->file().n_skipped() == 1 && m->file().n_parts() == 2);
        CHECK(any_note(*m, "part " + k_tbl2 + " skipped: it holds only the PLE table, which is given separately"));
        CHECK(part_of(*m, m->w().ple_tok_embd) == k_ple);
        expect_same("split, table part skipped for ple-", ref, run(*m, true));
    });

    step("tbl split + ple, plain lists", [&] {
        // in a plain list the table part is told from the table file by its split keys, in any order: the part is
        // skipped for the table file, as with -m part 1 --ple table
        for (const std::vector<std::string> & l : {std::vector<std::string>{k_tbl1, k_tbl2, k_ple},
                                                    std::vector<std::string>{k_ple, k_tbl2, k_tbl1}}) {
            auto m = q4::model::load(l);
            CHECK(m->file().path() == k_tbl1 && m->file().n_parts() == 2 && m->file().n_skipped() == 1);
            CHECK(part_of(*m, m->w().ple_tok_embd) == k_ple);
            expect_same(l[0] == k_ple ? "[ple-, tbl part 2, tbl part 1] list" : "[tbl part 1, tbl part 2, ple-] list",
                        ref, run(*m, true));
        }
        auto m = q4::model::load(std::vector<std::string>{k_tbl2, k_tbl1});
        CHECK(m->file().path() == k_tbl1 && m->file().n_skipped() == 0 && part_of(*m, m->w().ple_tok_embd) == k_tbl2);
        expect_same("[tbl part 2, tbl part 1] list", ref, run(*m, true));
    });

    step("tbl split, part 2 missing + ple", [&] {
        // and it may be missing
        const std::string d  = S.dir("tbl_missing");
        const std::string p1 = scratch::copy(k_tbl1, d);
        auto              m  = q4::model::load(files({p1}, "", k_ple));
        print_notes(*m);
        CHECK(m->file().n_skipped() == 1);
        CHECK(any_note(*m, "cannot be opened: taken to have held only the PLE table, which is given separately"));
        expect_same("split, table part missing, ple- given", ref, run(*m, true));
    });

    step("full + ple", [&] {
        // a table file given with a model that has its table: the file's table replaces it
        auto m = q4::model::load(files({k_full}, "", k_ple));
        CHECK(any_note(*m, "tensor per_layer_token_embd.weight of " + k_full + " replaced by the one in " + k_ple));
        CHECK(part_of(*m, m->w().ple_tok_embd) == k_ple);
        expect_same("single file + ple- (table replaced)", ref, run(*m, true));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// the files found beside the model

void part_find(scratch & S, const result & ref) {
    std::printf("files found beside the model\n");

    step("mtp by content", [&] {
        // the converter names the MTP file mtp-<name>-<type>.gguf, without the model's size label: the one beside
        // the model that matches it (name, geometry, vocabulary) is taken; another model's is passed over
        const std::string d = S.dir("find_content");
        const std::string t = scratch::copy(k_trunk, d);
        scratch::copy(k_mtp, d, "mtp-Q4Tiny-F32.gguf");
        scratch::copy(k_bad_mtp, d, "mtp-Other-F32.gguf");
        auto m = q4::model::load(t);
        CHECK(m->has_mtp() && contains(m->mtp_note(), "mtp-Q4Tiny-F32.gguf (found beside the model)"));
        expect_same("trunk + mtp- (found by content)", ref, run(*m, true));
    });

    step("mtp several match", [&] {
        // one MTP file per quantization, as a repository holds them: the closest to the model's quantization
        // (find_best_sibling in common/download.cpp: the number in the tag, Q8_0 8, F32 32, Q4_0 4)
        const std::string d = S.dir("find_quant");
        const std::string t = scratch::copy(k_trunk, d, "Q4Tiny-Trunk-Q8_0.gguf");
        scratch::copy(k_mtp, d, "mtp-Q4Tiny-F32.gguf");
        scratch::copy(k_mtp, d, "mtp-Q4Tiny-Q4_0.gguf");
        const std::string q8 = scratch::copy(k_mtp, d, "mtp-Q4Tiny-Q8_0.gguf");
        auto m = q4::model::load(t);
        CHECKF(m->has_mtp() && m->mtp_note() == "MTP block from " + q8 + " (found beside the model, the closest in "
                                                "quantization of the 3 that fit it)",
               "note: %s", m->mtp_note().c_str());
        expect_same("trunk-Q8_0 + mtp- F32, Q4_0, Q8_0: Q8_0", ref, run(*m, true));
        // the same distance: the first by name
        const std::string d2 = S.dir("find_two");
        const std::string t2 = scratch::copy(k_trunk, d2);
        const std::string a  = scratch::copy(k_mtp, d2, "mtp-a.gguf");
        scratch::copy(k_mtp, d2, "mtp-b.gguf");
        auto m2 = q4::model::load(t2);
        CHECKF(m2->has_mtp() && m2->mtp_note() == "MTP block from " + a + " (found beside the model, the first by "
                                                  "name of the 2 that fit it, 2 as close in quantization)",
               "note: %s", m2->mtp_note().c_str());
        std::printf("  %-44s %s\n", "trunk + mtp-a, mtp-b (no tag)", m2->mtp_note().c_str());
    });

    step("mtp none matches", [&] {
        const std::string d = S.dir("find_none");
        const std::string t = scratch::copy(k_trunk, d);
        scratch::copy(k_bad_mtp, d, "mtp-x.gguf");
        auto m = q4::model::load(t);
        CHECK(!m->has_mtp());
        CHECKF(m->mtp_note() == "the model has no MTP block; none of the 1 mtp-*.gguf beside it is its MTP file",
               "note: %s", m->mtp_note().c_str());
        CHECK(any_note(*m, "drafting off: " + m->mtp_note()));
        std::printf("  %-44s %s\n", "trunk + another model's mtp-", m->mtp_note().c_str());
    });

    step("own block", [&] {
        // a model with its own MTP block does not look beside it
        const std::string d = S.dir("find_own");
        const std::string f = scratch::copy(k_full, d);
        scratch::copy(k_bad_mtp, d, "mtp-q4tiny-full.gguf");
        auto m = q4::model::load(f);
        CHECK(m->has_mtp() && m->mtp_file() == nullptr && m->notes().empty());
        expect_same("single file, an mtp- beside it unused", ref, run(*m, true));
    });

    step("mtp exact name, wrong file", [&] {
        // the file named for the model is taken at its word: refused when it does not match, not passed over
        const std::string d = S.dir("find_exact");
        const std::string t = scratch::copy(k_trunk, d);
        scratch::copy(k_bad_mtp, d, "mtp-q4tiny-trunk.gguf");
        expect_refused("trunk + a wrong mtp-<name>.gguf beside it", [&] { q4::model::load(t); },
                       {"mtp-q4tiny-trunk.gguf: the MTP file does not match the model: its "
                        "qwen4exp.hyper_connection.count is 2, the model's is 4"});
    });

    step("utf-8 paths", [&] {
        // a directory and file names outside ASCII: paths are UTF-8 on every OS (wide file APIs on Windows)
        const std::string d   = S.dir("D\xc3\xa9j\xc3\xa0 \xe6\xa8\xa1\xe5\x9e\x8b");
        const std::string t   = scratch::copy(k_trunk, d, "q4tiny-trunk-\xc3\xbc.gguf");
        const std::string mtp = scratch::copy(k_mtp, d, "mtp-q4tiny-\xc3\xbc-F32.gguf");
        auto m = q4::model::load(t);
        CHECKF(m->has_mtp() && m->mtp_note() == "MTP block from " + mtp + " (found beside the model)", "note: %s",
               m->mtp_note().c_str());
        expect_same("UTF-8 directory and names: mtp- by content", ref, run(*m, true));
        const std::string n = scratch::copy(k_nople, d, "no-ple-\xc3\xbc.gguf");
        const std::string p = scratch::copy(k_ple, d, "ple-\xc3\xbc.gguf");
        auto m2 = q4::model::load(n);
        CHECK(part_of(*m2, m2->w().ple_tok_embd) == p);
        expect_same("UTF-8 directory and names: ple- by name", ref, run(*m2, true));
    });

    step("ple by content", [&] {
        // the converter's size label counts the tensors in the file, so the table file's name can differ from the
        // model's: the ple-*.gguf beside a model without its table that fits it (architecture, name, PLE metadata)
        const std::string d = S.dir("find_ple");
        const std::string f = scratch::copy(k_nople, d, "no-ple-Q4Tiny-8M-F32.gguf");
        const std::string p = scratch::copy(k_ple, d, "ple-Q4Tiny-1M-F32.gguf");
        scratch::copy(k_mtp, d, "ple-not-a-table.gguf");
        auto m = q4::model::load(f);
        CHECK(any_note(*m, "PLE table file " + p + " found beside the model"));
        CHECK(part_of(*m, m->w().ple_tok_embd) == p);
        expect_same("no-ple + ple- of another name (content)", ref, run(*m, true));
    });

    step("bare table by content", [&] {
        // a table file without any key fits any model by its shape; one of other PLE metadata beside it does not
        const std::string d = S.dir("find_bare");
        const std::string f = scratch::copy(k_nople, d, "no-ple-Q4Tiny-8M-F32.gguf");
        const std::string p = scratch::copy(k_bare, d, "ple-Q4Tiny-1M-F32.gguf");
        scratch::copy(k_bad_off, d, "ple-Q4Tiny-1M-Q8_0.gguf");
        auto m = q4::model::load(f);
        CHECKF(any_note(*m, "PLE table file " + p + " found beside the model") && !any_note(*m, "closest"),
               "the bare table was not found alone");
        CHECK(part_of(*m, m->w().ple_tok_embd) == p);
        expect_same("no-ple + bare table (found by content)", ref, run(*m, true));
    });

    step("ple none fits", [&] {
        const std::string d = S.dir("find_ple_none");
        const std::string f = scratch::copy(k_nople, d);
        scratch::copy(k_mtp, d, "ple-other.gguf");
        expect_refused("no-ple + no table beside it", [&] { q4::model::load(f); },
                       {"none of its files holds the table, per_layer_token_embd.weight",
                        "there is no " + u8(from_u8(d) / "ple-q4tiny-full.gguf") +
                            " beside it; none of the 1 ple-*.gguf beside it is its table."});
    });
}

// ---------------------------------------------------------------------------------------------------------------
// bad layouts

void part_bad(scratch & S) {
    std::printf("bad layouts\n");

    expect_refused("PLE model without its table", [&] { q4::model::load(k_bad_ple); },
                   {k_bad_ple + ": the model has a PLE layer (qwen4exp.ple.layers) but none of its files holds the "
                                "table, per_layer_token_embd.weight.",
                    "converted with --no-ple: give its table file (ple-q4tiny-full.gguf",
                    "; there is no " + k_lay + "bad/ple-q4tiny-full.gguf beside it; none of the 2 ple-*.gguf beside it "
                    "is its table."});
    expect_refused("the same, nothing looked for", [&] { q4::model::load(files({k_nople}, "", "", false)); },
                   {"none of its files holds the table, per_layer_token_embd.weight"});
    expect_refused("MTP file of another geometry", [&] { q4::model::load(files({k_trunk}, k_bad_mtp)); },
                   {k_bad_mtp + ": the MTP file does not match the model: its qwen4exp.hyper_connection.count is 2, "
                                "the model's is 4"});
    expect_refused("MTP file of another geometry (list)",
                   [&] { q4::model::load(std::vector<std::string>{k_trunk, k_bad_mtp}); },
                   {"its qwen4exp.hyper_connection.count is 2, the model's is 4"});
    // an MTP file of the model but for one thing: llama.cpp's draft-mtp runs each (it checks only the row width)
    struct mtp_case {
        std::string path, what, want;
    };
    for (const mtp_case & c :
         {mtp_case{k_bad_tok, "MTP file, token 600 renamed",
                   "its token list differs (640 and 640 tokens, first difference at id 600)"},
          mtp_case{k_bad_voc, "MTP file, one more token", "its vocabulary has 641 tokens, the model's 640"},
          mtp_case{k_bad_eps, "MTP file, rms epsilon 1e-5",
                   "its qwen4exp.attention.layer_norm_rms_epsilon is 1e-05, the model's is 1e-06"}}) {
        const std::string msg = c.path + ": the MTP file does not match the model: " + c.want;
        expect_refused(c.what + " (given)", [&] { q4::model::load(files({k_trunk}, c.path)); }, {msg});
        expect_refused(c.what + " (list)", [&] { q4::model::load(std::vector<std::string>{k_trunk, c.path}); },
                       {msg});
    }
    // a table file of the model but for one thing: llama.cpp reads the PLE metadata of the model file only, and
    // checks the table's rows against its head ranges
    const std::string offs = k_bad_off + ": the PLE table file's qwen4exp.ple.head_offsets differs from the model's";
    expect_refused("table file, other head offsets (given)", [&] { q4::model::load(files({k_nople}, "", k_bad_off)); },
                   {offs});
    expect_refused("table file, other head offsets (list)",
                   [&] { q4::model::load(std::vector<std::string>{k_nople, k_bad_off}); }, {offs});
    const std::string rows = k_nople + ": per_layer_token_embd.weight (in " + k_bad_row +
                             ") has shape [16, 400], expected [16, >= 408] for the PLE head ranges";
    expect_refused("table file, 400 rows (given)", [&] { q4::model::load(files({k_nople}, "", k_bad_row)); }, {rows});
    expect_refused("table file, 400 rows (list)",
                   [&] { q4::model::load(std::vector<std::string>{k_bad_row, k_nople}); }, {rows});
    expect_refused("MTP-only file as the model", [&] { q4::model::load(k_mtp); },
                   {k_mtp + ": the file holds only the MTP block (an MTP-only file"});
    expect_refused("model file as the MTP file", [&] { q4::model::load(files({k_trunk}, k_full)); },
                   {k_full + ": not an MTP-only file: it has trunk layers (blk.0.hc_attn_norm.weight)"});
    expect_refused("trunk-only file as the MTP file", [&] { q4::model::load(files({k_trunk}, k_trunk)); },
                   {"not an MTP-only file: it declares no MTP block"});
    expect_refused("no model file in the list", [&] { q4::model::load(std::vector<std::string>{k_mtp, k_ple}); },
                   {"no model file was given: " + k_mtp + " is an MTP-only file, " + k_ple + " a PLE table file"});
    expect_refused("two MTP files", [&] {
        const std::string d = S.dir("two_mtp");
        q4::model::load(std::vector<std::string>{k_trunk, k_mtp, scratch::copy(k_mtp, d, "mtp-b.gguf")});
    }, {"two MTP files were given"});
    expect_refused("not a PLE table file", [&] { q4::model::load(files({k_nople}, "", k_mtp)); },
                   {k_mtp + ": not a PLE table file: it holds 31 tensor(s)"});
    expect_refused("PLE table file, model without PLE",
                   [&] { q4::model::load(files({k_dir + "q4tiny-split.gguf"}, "", k_ple)); },
                   {"the model has no PLE layer (no qwen4exp.ple.layers), so it takes no PLE table file"});
    expect_refused("part 2 alone", [&] { q4::model::load(k_split2); },
                   {k_split2 + " is part 2 of 2 of a split model: load the model from part 1"});
    expect_refused("part 2 missing, no table file", [&] {
        const std::string d = S.dir("tbl_alone");
        q4::model::load(scratch::copy(k_tbl1, d));
    }, {"cannot open", "q4tiny-tbl-00002-of-00002.gguf"});
    expect_refused("missing part held more than the table", [&] {
        // part 1 holds the table, so the missing part 2 cannot have held only the table
        const std::string d = S.dir("split_alone");
        q4::model::load(files({scratch::copy(k_split1, d)}, "", k_ple));
    }, {"cannot open", "q4tiny-full-00002-of-00002.gguf"});
    expect_refused("renamed part 1 alone", [&] {
        const std::string d = S.dir("renamed_alone");
        q4::model::load(scratch::copy(k_split1, d, "model.gguf"));
    }, {"is part 1 of 2, but its name does not end in -00001-of-00002.gguf", "give all 2 parts, in order (1 given)"});
    expect_refused("parts out of order", [&] {
        const std::string d = S.dir("renamed_order");
        q4::model::load(files({scratch::copy(k_split2, d, "b.gguf"), scratch::copy(k_split1, d, "a.gguf")}));
    }, {"b.gguf is part 2 of 2 of a split model: load the model from part 1"});
    expect_refused("a tensor in two files", [&] { q4::model::load(files({k_full, k_split2})); },
                   {"invalid model: tensor ", " is in both " + k_full + " and " + k_split2});
    expect_refused("a directory as the model file", [&] { q4::model::load(S.dir("a_directory.gguf")); },
                   {u8(S.root / "a_directory.gguf") + " is a directory, not a GGUF file"});
    expect_refused("a missing model file", [&] { q4::model::load(u8(S.root / "missing.gguf")); },
                   {"cannot open " + u8(S.root / "missing.gguf") + ": ", "o such file or directory"});
    expect_refused("drafting required, trunk alone", [&] {
        q4::load_options o;
        o.require_mtp = true;
        q4::model::load(files({k_trunk}, "", "", false), o);
    }, {k_trunk + ": MTP drafting was requested, but the model has no MTP block"});
}

}  // namespace

int main() {
    for (const std::string & p : {k_full, k_trunk, k_mtp, k_nople, k_ple, k_split1, k_split2, k_tbl1, k_tbl2,
                                  k_bad_ple, k_bad_mtp, k_bare, k_bad_tok, k_bad_voc, k_bad_eps, k_bad_off,
                                  k_bad_row}) {
        if (!exists(p)) {
            std::printf("test_files: skipped (%s is absent: run python3 tools/qwen4/make_tiny_gguf.py --out "
                        "bench/qwen4moe --variant all)\n", p.c_str());
            return 0;
        }
    }
    try {
        scratch S;
        auto    full = q4::model::load(k_full);
        CHECK(full->has_mtp() && full->notes().empty());
        const result ref = run(*full, true);
        CHECK(ref.has_draft && ref.draft.tokens.size() == 4);
        std::printf("reference %s: %zu logits, draft [%s]\n", k_full.c_str(), ref.logits.size(),
                    tokens_str(ref.draft.tokens).c_str());
        part_good(S, ref);
        part_find(S, ref);
        part_bad(S);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_fail;
    }
    std::printf("test_files: %d layouts as q4tiny-full.gguf, %d refused as expected, %d checks\n", g_same, g_refused,
                g_checks);
    if (g_fail) {
        std::fprintf(stderr, "test_files: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_files: all checks passed\n");
    return 0;
}
