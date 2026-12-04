// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - load_arch_hparams / load_arch_tensors of
// src/models/qwen4exp.cpp, create_tensor_qkv / create_tensor_gate_up_exps and the generic keys of src/llama-model.cpp,
// get_key_or_arr and done_getting_tensors of src/llama-model-loader.cpp, and the graph's use of the stored tensors
// (build_hc_mix, build_qkvz, the gated DeltaNet, build_norm_gated, build_moe_ffn).
//
// Tests for the layout rules and defaults of docs/QWEN4MOE_PLAN.md, 2.2b: each rule is shown on a twin of a tiny
// model (bench/qwen4moe, tools/qwen4/make_tiny_gguf.py), a copy of the file with one thing changed, written to a
// scratch directory and run through the loader (src/qwen4moe/q4_model.cpp) and the CPU reference (q4_ref.cpp):
//   writer   the twin writer gives back the tiny files byte for byte
//   layers   trunk layers = block_count - nextn_predict_layers; per-layer arrays keep block_count entries
//   vheads   gated DeltaNet value head j pairs with q/k head j % n_k (the converter tiles the value heads)
//   ssm_a    ssm_a is used as stored (-exp(A_log)): the decay is softplus(alpha + dt_bias) * ssm_a
//   norms    every norm gamma is used as stored (the converter folded 1 + w into all but ssm_norm, which is w)
//   merged   [down | inject] (1/hc before the split), [qkv | z], [beta | alpha], [gate | up] equal the separate forms
//   tied     no output.weight: the output is token_embd
//   absent   the defaults of absent keys
//   shexp    the shared expert is required on every MoE layer, the MTP block included
//   other    a tensor the model does not use is refused; a weight scale (which llama.cpp applies) is refused with
//            its own message, naming the type when the type needs one (NVFP4, F8_E4M3; without the scale, as
//            llama.cpp refuses it); an F8_E4M3 PLE table takes its scale from the --no-ple backbone; a token list
//            longer or shorter than the embedding is refused; a per-layer key read at layer 0 is noted
//   mtpfile  the MTP block of an MTP file of its own gathers from that file's token_embd and projects with its output
//            (graph_mtp uses the draft model's model.tok_embd and model.output); the trunk keeps its own
//   nextn    a model or MTP file of two MTP blocks loads with drafting off (graph_mtp asserts n_layer_nextn == 1);
//            a trunk-only file (no blk.{n_layer}.nextn.eh_proj, nextn_flags) loads with or without the rest of its
//            block, and drafts with an MTP file given
//   split    llama-gguf-split's parts: three parts with the table alone in part 2 (present, skipped or missing for a
//            table file given; the last part missing), two parts with the table in part 1 and part 2 missing
//            (refused), a part's split.no of another type, another number or part 1's, part 1's split.no or
//            split.count of another type, and split.count 1 under a numbered name
//   checks   an MTP file without nextn_predict_layers or with its block missing a tensor is refused; so is a PLE table
//            file of another architecture, PLE width, layer_multipliers or head_vocab_sizes
// Usage:
//   test_layout             everything (from the repository root, as ctest runs it); skips when the files are absent
//   test_layout --keep DIR  also leaves the twins in DIR (to run them through llama.cpp)

#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail   = 0;
int g_checks = 0;
int g_rules  = 0;  // rule checks that passed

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

const std::string k_full  = "bench/qwen4moe/q4tiny-full.gguf";
const std::string k_split = "bench/qwen4moe/q4tiny-split.gguf";

std::string u8(const fs::path & p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

fs::path from_u8(const std::string & s) {
#if defined(__cpp_char8_t)
    return fs::path(std::u8string(s.begin(), s.end()));
#else
    return fs::u8path(s);
#endif
}

bool contains(const std::string & s, const std::string & t) {
    return s.find(t) != std::string::npos;
}

std::vector<uint8_t> read_bytes(const std::string & path) {
    std::ifstream f(from_u8(path), std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------------------------------------------------------
// a GGUF file in memory, to change and write back

size_t gv_size(q4::gv t) {
    switch (t) {
        case q4::gv::u8: case q4::gv::i8: case q4::gv::boolean: return 1;
        case q4::gv::u16: case q4::gv::i16: return 2;
        case q4::gv::u32: case q4::gv::i32: case q4::gv::f32: return 4;
        case q4::gv::u64: case q4::gv::i64: case q4::gv::f64: return 8;
        default: return 0;
    }
}

struct doc {
    struct tensor {
        std::string          name;
        uint32_t             type = q4::T_F32;
        std::vector<int64_t> ne;  // n_dims entries, ggml order
        std::vector<uint8_t> data;

        int64_t n() const {
            int64_t k = 1;
            for (int64_t d : ne) {
                k *= d;
            }
            return k;
        }
        vecf get() const {
            vecf v((size_t) n());
            std::memcpy(v.data(), data.data(), v.size() * sizeof(float));
            return v;
        }
        void set(const vecf & v) {
            data.resize(v.size() * sizeof(float));
            std::memcpy(data.data(), v.data(), data.size());
        }
    };

    std::vector<q4::gguf_kv> kvs;
    std::vector<tensor>      tensors;
    uint32_t                 alignment = 32;

    static doc load(const std::string & path) {
        auto f = q4::gguf_model_file::open_file(path);
        doc  d;
        d.kvs = f->kvs();
        uint32_t al = 0;
        if (f->get("general.alignment", al) && al > 0) {
            d.alignment = al;
        }
        for (const q4::gguf_tensor & t : f->tensors()) {
            tensor x;
            x.name = t.name;
            x.type = t.type;
            x.ne.assign(t.ne, t.ne + t.n_dims);
            x.data.assign(t.data, t.data + t.nbytes);
            d.tensors.push_back(std::move(x));
        }
        return d;
    }

    q4::gguf_kv * kv(const std::string & key) {
        for (q4::gguf_kv & k : kvs) {
            if (k.key == key) {
                return &k;
            }
        }
        return nullptr;
    }
    bool erase_kv(const std::string & key) {
        const auto n = kvs.size();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const q4::gguf_kv & k) { return k.key == key; }),
                  kvs.end());
        return kvs.size() != n;
    }
    // removes every key that starts with prefix; returns how many
    size_t erase_kv_prefix(const std::string & prefix) {
        const auto n = kvs.size();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(),
                                 [&](const q4::gguf_kv & k) { return k.key.compare(0, prefix.size(), prefix) == 0; }),
                  kvs.end());
        return n - kvs.size();
    }
    q4::gguf_kv & put_kv(const std::string & key) {
        if (q4::gguf_kv * k = kv(key)) {
            *k     = q4::gguf_kv();
            k->key = key;
            return *k;
        }
        kvs.emplace_back();
        kvs.back().key = key;
        return kvs.back();
    }
    void set_u32(const std::string & key, uint32_t v) {
        q4::gguf_kv & k = put_kv(key);
        k.type          = q4::gv::u32;
        k.u             = v;
    }
    void set_arr_u32(const std::string & key, const std::vector<uint32_t> & v) {
        q4::gguf_kv & k = put_kv(key);
        k.type          = q4::gv::arr;
        k.arr_type      = q4::gv::u32;
        k.n             = v.size();
        k.raw.resize(v.size() * 4);
        std::memcpy(k.raw.data(), v.data(), k.raw.size());
    }
    // an integer key of the given type (u8 to i64), as split.no is u16 and split.tensors.count i32
    void set_int(const std::string & key, q4::gv type, int64_t v) {
        q4::gguf_kv & k = put_kv(key);
        k.type          = type;
        if (type == q4::gv::i8 || type == q4::gv::i16 || type == q4::gv::i32 || type == q4::gv::i64) {
            k.i = v;
        } else {
            k.u = (uint64_t) v;
        }
    }
    // appends a copy of the last element of a numeric array key
    void dup_last(const std::string & key) {
        q4::gguf_kv * k = kv(key);
        const size_t  w = k && k->type == q4::gv::arr ? gv_size(k->arr_type) : 0;
        if (w == 0 || k->n == 0 || k->raw.size() < w) {
            throw std::runtime_error("dup_last: " + key);
        }
        const std::vector<uint8_t> last(k->raw.end() - (std::ptrdiff_t) w, k->raw.end());
        k->raw.insert(k->raw.end(), last.begin(), last.end());
        ++k->n;
    }
    // keeps the first n elements of an array key
    void truncate_arr(const std::string & key, uint64_t n) {
        q4::gguf_kv * k = kv(key);
        if (!k || k->type != q4::gv::arr || n > k->n) {
            throw std::runtime_error("truncate_arr: " + key);
        }
        k->n = n;
        if (k->arr_type == q4::gv::str) {
            k->strs.resize(n);
        } else {
            k->raw.resize(n * gv_size(k->arr_type));
        }
    }

    tensor * find(const std::string & name) {
        for (tensor & t : tensors) {
            if (t.name == name) {
                return &t;
            }
        }
        return nullptr;
    }
    tensor & at(const std::string & name) {
        tensor * t = find(name);
        if (!t) {
            throw std::runtime_error("no tensor " + name);
        }
        return *t;
    }
    bool erase(const std::string & name) {
        const auto n = tensors.size();
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [&](const tensor & t) { return t.name == name; }),
                      tensors.end());
        return tensors.size() != n;
    }
    size_t erase_prefix(const std::string & prefix) {
        const auto n = tensors.size();
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                     [&](const tensor & t) { return t.name.compare(0, prefix.size(), prefix) == 0; }),
                      tensors.end());
        return n - tensors.size();
    }
    // puts the tensors in place of the one named (or at the end)
    void replace(const std::string & name, std::vector<tensor> with) {
        auto it = std::find_if(tensors.begin(), tensors.end(), [&](const tensor & t) { return t.name == name; });
        if (it == tensors.end()) {
            throw std::runtime_error("no tensor " + name);
        }
        it = tensors.erase(it);
        tensors.insert(it, with.begin(), with.end());
    }
    void scale(const std::string & name, float s) {
        tensor & t = at(name);
        vecf     v = t.get();
        for (float & x : v) {
            x = x * s;
        }
        t.set(v);
    }

    // stores an F32 tensor as `type`, rounded as ggml's reference quantizer rounds (q4_quant.h)
    void to_type(const std::string & name, uint32_t type) {
        tensor &             t   = at(name);
        const vecf           v   = t.get();
        const int64_t        n0  = t.ne[0];
        const uint64_t       row = q4::row_bytes(type, n0);
        const int64_t        n_r = t.n() / n0;
        std::vector<uint8_t> out((size_t) (row * (uint64_t) n_r));
        for (int64_t r = 0; r < n_r; ++r) {
            q4::quantize_row(type, v.data() + r * n0, out.data() + (size_t) ((uint64_t) r * row), n0);
        }
        t.type = type;
        t.data = std::move(out);
    }

    // GGUF v3, little-endian (the host order of every machine maya-qwen4moe runs on)
    std::vector<uint8_t> bytes() const {
        std::vector<uint8_t> out;
        auto put = [&](const void * p, size_t n) {
            const auto * b = static_cast<const uint8_t *>(p);
            out.insert(out.end(), b, b + n);
        };
        auto u32 = [&](uint32_t v) { put(&v, 4); };
        auto u64 = [&](uint64_t v) { put(&v, 8); };
        auto str = [&](const std::string & s) {
            u64(s.size());
            put(s.data(), s.size());
        };
        auto pad = [&](std::vector<uint8_t> & b) {
            while (b.size() % alignment != 0) {
                b.push_back(0);
            }
        };
        put("GGUF", 4);
        u32(3);
        u64(tensors.size());
        u64(kvs.size());
        for (const q4::gguf_kv & k : kvs) {
            str(k.key);
            u32((uint32_t) k.type);
            switch (k.type) {
                case q4::gv::u8: case q4::gv::boolean: { const uint8_t v = (uint8_t) k.u; put(&v, 1); break; }
                case q4::gv::i8:  { const int8_t v = (int8_t) k.i; put(&v, 1); break; }
                case q4::gv::u16: { const uint16_t v = (uint16_t) k.u; put(&v, 2); break; }
                case q4::gv::i16: { const int16_t v = (int16_t) k.i; put(&v, 2); break; }
                case q4::gv::u32: { const uint32_t v = (uint32_t) k.u; put(&v, 4); break; }
                case q4::gv::i32: { const int32_t v = (int32_t) k.i; put(&v, 4); break; }
                case q4::gv::f32: { const float v = (float) k.f; put(&v, 4); break; }
                case q4::gv::u64: u64(k.u); break;
                case q4::gv::i64: { const int64_t v = k.i; put(&v, 8); break; }
                case q4::gv::f64: { const double v = k.f; put(&v, 8); break; }
                case q4::gv::str: str(k.s); break;
                case q4::gv::arr:
                    u32((uint32_t) k.arr_type);
                    u64(k.n);
                    if (k.arr_type == q4::gv::str) {
                        for (const std::string & s : k.strs) {
                            str(s);
                        }
                    } else {
                        put(k.raw.data(), k.raw.size());
                    }
                    break;
                default: throw std::runtime_error("bytes: key " + k.key + " has an unknown type");
            }
        }
        uint64_t off = 0;
        for (const tensor & t : tensors) {
            str(t.name);
            u32((uint32_t) t.ne.size());
            for (int64_t d : t.ne) {
                u64((uint64_t) d);
            }
            u32(t.type);
            u64(off);
            off += (t.data.size() + alignment - 1) / alignment * alignment;
        }
        pad(out);
        for (const tensor & t : tensors) {
            put(t.data.data(), t.data.size());
            pad(out);
        }
        return out;
    }
    void save(const std::string & path) const {
        const std::vector<uint8_t> b = bytes();
        std::ofstream              f(from_u8(path), std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
        if (!f) {
            throw std::runtime_error("cannot write " + path);
        }
    }
};

doc::tensor make_tensor(const std::string & name, std::vector<int64_t> ne, const vecf & v) {
    doc::tensor t;
    t.name = name;
    t.ne   = std::move(ne);
    t.set(v);
    return t;
}

// ---------------------------------------------------------------------------------------------------------------
// twins and runs

fs::path S_root;  // the scratch directory, left out of the printed messages

struct scratch {
    fs::path root;
    bool     keep = false;
    int      n    = 0;

    explicit scratch(const std::string & keep_dir) {
        if (!keep_dir.empty()) {
            root = from_u8(keep_dir);
            keep = true;
        } else {
            std::random_device rd;
            const auto         now = std::chrono::steady_clock::now().time_since_epoch().count();
            root = fs::temp_directory_path() / ("q4_test_layout_" + std::to_string(rd()) + "_" + std::to_string(now));
        }
        fs::create_directories(root);
        S_root = root;
    }
    ~scratch() {
        if (!keep) {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    }
    scratch(const scratch &) = delete;
    scratch & operator=(const scratch &) = delete;

    // name may hold '/': the twin goes into that subdirectory (one per case that looks beside its model). The path is
    // spelt with the platform's separator, as the engine joins a file found beside the model with the directory's own
    // (Windows: '\' throughout, not root\sub/name)
    std::string write(const doc & d, const std::string & name) {
        fs::path p = root / from_u8(name + ".gguf");
        p.make_preferred();
        fs::create_directories(p.parent_path());
        d.save(u8(p));
        ++n;
        return u8(p);
    }
};

using dump_map = std::map<std::string, std::vector<vecf>>;  // name -> every report of it, in order

struct result {
    vecf          logits;  // every row of the prompt
    q4::ref_draft draft;
    bool          has_draft = false;
    dump_map      dumps;
};

veci make_prompt(uint32_t n_vocab) {
    veci t;
    for (int i = 0; i < 12; ++i) {
        t.push_back((int32_t) ((i * 97 + 13) % (int) n_vocab));
    }
    return t;
}

result run(const q4::model & m, bool dumps = false) {
    q4::ref_options o;
    o.n_threads = 2;
    o.mtp       = m.has_mtp();
    q4::ref_engine e(m, o);
    const int32_t  s = e.seq_new();
    result         r;
    if (dumps) {
        e.set_dump([&r](const q4::ref_tensor & t) {
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            r.dumps[t.name].emplace_back(t.data, t.data + n);
        });
    }
    r.logits = e.forward_tokens(s, make_prompt(e.n_vocab()), q4::ref_logits::all);
    if (dumps) {
        // the MTP head runs in the draft steps only: their reports are "draft:<name>"
        e.set_dump([&r](const q4::ref_tensor & t) {
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            r.dumps[std::string("draft:") + t.name].emplace_back(t.data, t.data + n);
        });
    }
    if (o.mtp) {
        const int64_t V    = e.n_vocab();
        const float * last = r.logits.data() + (r.logits.size() - (size_t) V);
        r.draft            = e.mtp_draft(s, (int32_t) (std::max_element(last, last + V) - last), 4, 0.0f, true);
        r.has_draft        = true;
    }
    e.set_dump(nullptr);
    return r;
}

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

double max_rel(const vecf & a, const vecf & b) {
    double amax = 0.0;
    for (float x : a) {
        amax = std::max(amax, (double) std::fabs(x));
    }
    return amax > 0.0 ? max_abs(a, b) / amax : max_abs(a, b);
}

// the logits and the MTP draft of two runs, bit for bit; returns the largest difference
double same_run(const std::string & what, const result & a, const result & b) {
    double d = max_abs(a.logits, b.logits);
    CHECKF(a.has_draft == b.has_draft, "%s: one run drafts, the other does not", what.c_str());
    if (a.has_draft && b.has_draft) {
        CHECKF(a.draft.tokens == b.draft.tokens, "%s: the drafts differ", what.c_str());
        d = std::max(d, max_abs(a.draft.p_top, b.draft.p_top));
        for (size_t i = 0; i < std::min(a.draft.logits.size(), b.draft.logits.size()); ++i) {
            d = std::max(d, max_abs(a.draft.logits[i], b.draft.logits[i]));
        }
    }
    CHECKF(d == 0.0, "%s: max_abs %g, expected 0", what.c_str(), d);
    if (d == 0.0) {
        ++g_rules;
    }
    std::printf("  %-64s max_abs %g (logits%s)\n", what.c_str(), d, a.has_draft ? " and MTP draft" : "");
    return d;
}

const vecf & dump_of(const result & r, const std::string & name, int occurrence) {
    static const vecf none;
    auto              it = r.dumps.find(name);
    if (it == r.dumps.end() || it->second.empty()) {
        return none;
    }
    const auto & v = it->second;
    if (occurrence < 0) {
        return v.back();
    }
    return (size_t) occurrence < v.size() ? v[(size_t) occurrence] : none;
}

// load must throw q4::error with a message that contains every part of want
void refused(const std::string & what, const std::function<void()> & load, const std::vector<std::string> & want) {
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
            ++g_rules;
        } else {
            ++g_fail;
        }
        // the message without the scratch directory
        std::string shown = msg;
        for (size_t at; (at = shown.find(u8(S_root) + "/")) != std::string::npos;) {
            shown.erase(at, u8(S_root).size() + 1);
        }
        std::printf("  %-64s refused: %s\n", what.c_str(), shown.c_str());
    }
}

void refused(const std::string & what, const std::string & path, const std::vector<std::string> & want) {
    refused(what, [&path] { q4::model::load(path); }, want);
}

q4::model_files files_of(std::vector<std::string> model, std::string mtp = "", std::string ple = "", bool discover = true) {
    q4::model_files f;
    f.model    = std::move(model);
    f.mtp      = std::move(mtp);
    f.ple      = std::move(ple);
    f.discover = discover;
    return f;
}

// the model loaded with its log lines
std::unique_ptr<q4::model> load_logged(const q4::model_files & f, std::vector<std::string> & logged) {
    q4::load_options o;
    o.log = [&logged](const std::string & line) { logged.push_back(line); };
    return q4::model::load(f, o);
}

void step(const std::string & what, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL %s: %s\n", what.c_str(), e.what());
        ++g_fail;
    }
}

std::string blk(uint32_t il, const std::string & s) {
    return "blk." + std::to_string(il) + "." + s;
}

// ---------------------------------------------------------------------------------------------------------------
// writer: the twin writer reproduces the tiny files, so a twin differs from its file only by its change

void part_writer() {
    std::printf("writer\n");
    for (const std::string & p : {k_full, k_split}) {
        const bool same = doc::load(p).bytes() == read_bytes(p);
        CHECKF(same, "%s: written back with other bytes", p.c_str());
        std::printf("  %-64s %s\n", p.c_str(), same ? "written back byte for byte" : "DIFFERS");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// layers: trunk layers = block_count - nextn_predict_layers; per-layer arrays have block_count entries

void part_layers(scratch & S, const doc & full) {
    std::printf("layers\n");
    auto m = q4::model::load(k_full);
    CHECK(m->hp().n_layer_all == 9 && m->hp().n_nextn == 1 && m->hp().n_layer == 8);
    CHECK(m->hp().is_recr.size() == 9 && m->hp().compress_ratios.size() == 9);
    std::printf("  %-64s n_layer %u = block_count %u - nextn_predict_layers %u\n", "q4tiny-full", m->hp().n_layer,
                m->hp().n_layer_all, m->hp().n_nextn);
    for (const char * k : {"attention.recurrent_layers", "attention.compress_ratios"}) {
        doc d = full;
        d.truncate_arr(std::string("qwen4exp.") + k, 8);
        refused(std::string(k) + " with n_layer (8) entries", S.write(d, std::string("arr8-") + k),
                {std::string("GGUF key qwen4exp.") + k + " has 8 entries, expected 9"});
    }
}

// ---------------------------------------------------------------------------------------------------------------
// vheads: value head j reads q/k head j % n_k

// new value head p[j] := old value head j, in every tensor indexed by value head
void permute_vheads(doc & d, const q4::hparams & hp, uint32_t il, const std::vector<int> & p) {
    const int64_t E = hp.n_embd, S = hp.ssm_d_state, Hv = hp.ssm_dt_rank;
    const int64_t key_dim = (int64_t) hp.ssm_n_group * S, vd = Hv * S, conv = 2 * key_dim + vd;
    // permutes Hv blocks of `block` rows of `row_len` values, from row `first`
    auto rows = [&](const std::string & name, int64_t row_len, int64_t first, int64_t block) {
        doc::tensor & t = d.at(name);
        const vecf    x = t.get();
        vecf          y = x;
        for (int64_t j = 0; j < Hv; ++j) {
            for (int64_t r = 0; r < block; ++r) {
                std::copy_n(x.begin() + (first + j * block + r) * row_len, row_len,
                            y.begin() + (first + p[(size_t) j] * block + r) * row_len);
            }
        }
        t.set(y);
    };
    if (d.find(blk(il, "attn_qkv_gate.weight"))) {
        rows(blk(il, "attn_qkv_gate.weight"), E, 2 * key_dim, S);  // v
        rows(blk(il, "attn_qkv_gate.weight"), E, conv, S);         // z
    } else {
        rows(blk(il, "attn_qkv.weight"), E, 2 * key_dim, S);
        rows(blk(il, "attn_gate.weight"), E, 0, S);
    }
    rows(blk(il, "ssm_conv1d.weight"), hp.ssm_d_conv, 2 * key_dim, S);
    rows(blk(il, "ssm_dt.bias"), 1, 0, 1);
    rows(blk(il, "ssm_a"), 1, 0, 1);
    if (d.find(blk(il, "ssm_beta_alpha.weight"))) {
        rows(blk(il, "ssm_beta_alpha.weight"), E, 0, 1);   // beta
        rows(blk(il, "ssm_beta_alpha.weight"), E, Hv, 1);  // alpha
    } else {
        rows(blk(il, "ssm_beta.weight"), E, 0, 1);
        rows(blk(il, "ssm_alpha.weight"), E, 0, 1);
    }
    // ssm_out reads the value heads along its rows
    doc::tensor & t = d.at(blk(il, "ssm_out.weight"));
    const vecf    x = t.get();
    vecf          y = x;
    for (int64_t o = 0; o < E; ++o) {
        for (int64_t j = 0; j < Hv; ++j) {
            std::copy_n(x.begin() + o * vd + j * S, S, y.begin() + o * vd + p[(size_t) j] * S);
        }
    }
    t.set(y);
}

void part_vheads(scratch & S, const doc & full, const result & base) {
    std::printf("vheads\n");
    auto              m  = q4::model::load(k_full);
    const q4::hparams hp = m->hp();
    const int         Hk = (int) hp.ssm_n_group, Hv = (int) hp.ssm_dt_rank, Sd = (int) hp.ssm_d_state;
    CHECK(Hk == 2 && Hv == 4);
    // tiled: value head j reads q/k head j % Hk; grouped (the Hugging Face order): j / (Hv / Hk)
    const std::vector<int> keeps_tiled   = {2, 3, 0, 1};  // j -> j + 2: j % 2 kept, j / 2 changed
    const std::vector<int> keeps_grouped = {1, 0, 2, 3};  // swaps heads 0 and 1: j / 2 kept, j % 2 changed
    const vecf &           o0            = dump_of(base, "attn_output-0", 0);
    CHECK(!o0.empty());
    struct twin {
        const char *             name;
        const std::vector<int> & p;
        bool                     tiled_kept;
    };
    for (const twin & tw : {twin{"value heads permuted j -> j+2 (j % n_k kept)", keeps_tiled, true},
                            twin{"value heads 0 and 1 swapped (j / (n_v/n_k) kept)", keeps_grouped, false}}) {
        doc d = full;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                permute_vheads(d, hp, il, tw.p);
            }
        }
        auto         tm = q4::model::load(S.write(d, tw.tiled_kept ? "vheads-tiled" : "vheads-grouped"));
        const result r  = run(*tm, true);
        // layer 0 reads the same input in both: its value head p[j] must be the old head j, bit for bit
        const vecf & o1  = dump_of(r, "attn_output-0", 0);
        double       d0  = o1.size() == o0.size() ? 0.0 : std::numeric_limits<double>::infinity();
        const size_t T   = o0.size() / (size_t) (Hv * Sd);
        for (size_t t = 0; t < T && o1.size() == o0.size(); ++t) {
            for (int j = 0; j < Hv; ++j) {
                for (int s = 0; s < Sd; ++s) {
                    const size_t a = (t * (size_t) Hv + (size_t) j) * (size_t) Sd + (size_t) s;
                    const size_t b = (t * (size_t) Hv + (size_t) tw.p[(size_t) j]) * (size_t) Sd + (size_t) s;
                    d0             = std::max(d0, (double) std::fabs(o0[a] - o1[b]));
                }
            }
        }
        const double rel = max_rel(base.logits, r.logits);
        if (tw.tiled_kept) {
            CHECKF(d0 == 0.0, "%s: layer 0's delta-rule output moved with its heads by %g, expected 0", tw.name, d0);
            CHECKF(rel < 1e-4, "%s: the logits moved by %g (relative), expected rounding only", tw.name, rel);
        } else {
            CHECKF(d0 > 1e-3, "%s: layer 0's delta-rule output did not change (%g)", tw.name, d0);
            CHECKF(rel > 1e-3, "%s: the logits did not change (%g relative)", tw.name, rel);
        }
        if ((d0 == 0.0 && rel < 1e-4) == tw.tiled_kept) {
            ++g_rules;
        }
        std::printf("  %-64s layer 0 heads max_abs %g, logits rel %.3g\n", tw.name, d0, rel);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ssm_a: used as stored; the decay is softplus(alpha + dt_bias) * ssm_a

float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

void part_ssm_a(scratch & S, const doc & full, const result & base) {
    std::printf("ssm_a\n");
    auto              m  = q4::model::load(k_full);
    const q4::hparams hp = m->hp();
    const int64_t     Hv = hp.ssm_dt_rank;
    double            d_gate = 0.0, d_sp = 0.0;
    bool              negative = true;
    int               n_layers = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_recr[il]) {
            continue;
        }
        ++n_layers;
        const vecf   a     = const_cast<doc &>(full).at(blk(il, "ssm_a")).get();
        const vecf   dt    = const_cast<doc &>(full).at(blk(il, "ssm_dt.bias")).get();
        const vecf & alpha = dump_of(base, "alpha-" + std::to_string(il), 0);
        const vecf & sp    = dump_of(base, "a_softplus-" + std::to_string(il), 0);
        const vecf & gate  = dump_of(base, "gate-" + std::to_string(il), 0);
        CHECK(!alpha.empty() && sp.size() == alpha.size() && gate.size() == alpha.size());
        for (size_t i = 0; i < gate.size(); ++i) {
            const size_t h = i % (size_t) Hv;
            negative       = negative && a[h] < 0.0f;
            d_gate         = std::max(d_gate, (double) std::fabs(gate[i] - sp[i] * a[h]));
            d_sp           = std::max(d_sp, (double) std::fabs(sp[i] - softplus(alpha[i] + dt[h])) /
                                                std::max(1.0f, std::fabs(sp[i])));
        }
    }
    CHECKF(negative, "the stored ssm_a are not all negative (-exp(A_log))");
    CHECKF(d_gate == 0.0, "gate != a_softplus * ssm_a as stored (max_abs %g)", d_gate);
    CHECKF(d_sp < 1e-6, "a_softplus != softplus(alpha + dt_bias) (max rel %g)", d_sp);
    if (negative && d_gate == 0.0 && d_sp < 1e-6) {
        ++g_rules;
    }
    std::printf("  %-64s %d layers: gate - a_softplus*ssm_a max_abs %g, softplus rel %.3g\n",
                "gate = softplus(alpha + dt_bias) * ssm_a (stored, all < 0)", n_layers, d_gate, d_sp);

    // linear in the stored value: twice ssm_a, twice the decay; the softplus does not move
    doc d = full;
    d.scale(blk(0, "ssm_a"), 2.0f);
    auto         tm   = q4::model::load(S.write(d, "ssm_a-x2"));
    const result r    = run(*tm, true);
    vecf         want = dump_of(base, "gate-0", 0);
    for (float & x : want) {
        x = x * 2.0f;
    }
    const double dg = max_abs(want, dump_of(r, "gate-0", 0));
    const double ds = max_abs(dump_of(base, "a_softplus-0", 0), dump_of(r, "a_softplus-0", 0));
    CHECKF(dg == 0.0 && ds == 0.0, "ssm_a x2: gate off by %g, a_softplus moved by %g", dg, ds);
    if (dg == 0.0 && ds == 0.0) {
        ++g_rules;
    }
    std::printf("  %-64s gate-0 = 2 x gate-0 max_abs %g, a_softplus-0 max_abs %g\n", "twin: blk.0.ssm_a x 2", dg, ds);
}

// ---------------------------------------------------------------------------------------------------------------
// norms: every gamma is used as stored

void part_norms(scratch & S, const doc & full, const result & base) {
    std::printf("norms\n");
    enum mode { twice, zero_gate_half, zero_out_zero };
    struct site {
        const char * tensor;
        const char * dump;
        int          occurrence;  // -1: the last
        mode         how;
    };
    const site sites[] = {
        {"blk.0.hc_attn_norm.weight", "hc_norm-0", 0, twice},
        {"blk.0.hc_ffn_norm.weight", "hc_norm-0", 1, twice},
        {"output_hc_norm.weight", "hc_norm", 0, twice},
        {"blk.3.attn_q_norm.weight", "Qcur_normed-3", 0, twice},
        {"blk.3.attn_k_norm.weight", "Kcur_normed-3", 0, twice},
        {"blk.3.indexer.q_norm.weight", "indexer_q-3", 0, twice},
        {"blk.3.indexer.k_norm.weight", "indexer_pool_k_new-3", 0, twice},
        {"blk.0.ssm_norm.weight", "final_output-0", 0, twice},
        {"blk.0.ple_norm_key.weight", "ple_gate-0", 0, zero_gate_half},
        {"blk.0.ple_norm_query.weight", "ple_gate-0", 0, zero_gate_half},
        {"blk.0.ple_norm_conv.weight", "ple_conv_out-0", 0, zero_out_zero},
        {"blk.8.hc_attn_norm.weight", "hc_norm-8", 0, twice},
        {"blk.8.attn_q_norm.weight", "Qcur_normed-8", 0, twice},
        {"blk.8.nextn.enorm.weight", "mtp_enorm-8", 0, twice},
        {"blk.8.nextn.hnorm.weight", "mtp_hnorm-8", 0, twice},
        {"blk.8.nextn.hc_head_norm.weight", "draft:hc_norm-8", 2, twice},  // step 0: attn, ffn, head
    };
    for (const site & s : sites) {
        step(s.tensor, [&] {
            doc d = full;
            d.scale(s.tensor, s.how == twice ? 2.0f : 0.0f);
            auto         tm  = q4::model::load(S.write(d, std::string("norm-") + s.tensor));
            const result r   = run(*tm, true);
            const vecf & got = dump_of(r, s.dump, s.occurrence);
            vecf         want = dump_of(base, s.dump, s.occurrence);
            CHECKF(!want.empty() && !got.empty(), "%s: no %s dump", s.tensor, s.dump);
            std::string what;
            for (float & x : want) {
                x = s.how == twice ? x * 2.0f : s.how == zero_gate_half ? 0.5f : 0.0f;
            }
            const char * expect = s.how == twice ? "2 x the original" : s.how == zero_gate_half ? "0.5 (sigmoid 0)" : "0";
            const double dd     = max_abs(want, got);
            CHECKF(dd == 0.0 && !got.empty(), "%s %s: %s is off %s by %g", s.tensor,
                   s.how == twice ? "x 2" : "= 0", s.dump, expect, dd);
            if (dd == 0.0 && !got.empty()) {
                ++g_rules;
            }
            std::printf("  %-36s %-4s %-22s = %-16s max_abs %g\n", s.tensor, s.how == twice ? "x 2" : "= 0", s.dump,
                        expect, dd);
        });
    }
}

// ---------------------------------------------------------------------------------------------------------------
// merged: the merged tensors are [a | b] by rows, and equal the separate ones

// [n_in, n_a + n_b (, n_x)] -> [n_in, n_a (, n_x)] and [n_in, n_b (, n_x)]
std::vector<doc::tensor> split_rows(const doc::tensor & t, const std::string & a, const std::string & b, int64_t n_a) {
    const int64_t n_in = t.ne[0], n_rows = t.ne[1], n_x = t.ne.size() > 2 ? t.ne[2] : 1, n_b = n_rows - n_a;
    const vecf    x    = t.get();
    vecf          va, vb;
    for (int64_t e = 0; e < n_x; ++e) {
        const auto base = x.begin() + e * n_rows * n_in;
        va.insert(va.end(), base, base + n_a * n_in);
        vb.insert(vb.end(), base + n_a * n_in, base + n_rows * n_in);
    }
    std::vector<int64_t> ne_a = t.ne, ne_b = t.ne;
    ne_a[1] = n_a;
    ne_b[1] = n_b;
    return {make_tensor(a, ne_a, va), make_tensor(b, ne_b, vb)};
}

doc::tensor merge_rows(const doc::tensor & a, const doc::tensor & b, const std::string & name) {
    const int64_t n_in = a.ne[0], n_x = a.ne.size() > 2 ? a.ne[2] : 1;
    const vecf    xa = a.get(), xb = b.get();
    vecf          v;
    for (int64_t e = 0; e < n_x; ++e) {
        v.insert(v.end(), xa.begin() + e * a.ne[1] * n_in, xa.begin() + (e + 1) * a.ne[1] * n_in);
        v.insert(v.end(), xb.begin() + e * b.ne[1] * n_in, xb.begin() + (e + 1) * b.ne[1] * n_in);
    }
    std::vector<int64_t> ne = a.ne;
    ne[1]                   = a.ne[1] + b.ne[1];
    return make_tensor(name, ne, v);
}

struct pair_names {
    const char * merged;
    const char * a;
    const char * b;
};
const pair_names k_pairs[] = {
    {"hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"},
    {"hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"},
    {"attn_qkv_gate", "attn_qkv", "attn_gate"},
    {"ssm_beta_alpha", "ssm_beta", "ssm_alpha"},
    {"ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps"},
};

void part_merged(scratch & S, const doc & full, const doc & split, const result & base_full) {
    std::printf("merged\n");
    step("unmerge", [&] {
        auto              m  = q4::model::load(k_full);
        const q4::hparams hp = m->hp();
        doc               d  = full;
        int               n  = 0;
        for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
            for (const pair_names & p : k_pairs) {
                const std::string mn = blk(il, std::string(p.merged) + ".weight");
                if (doc::tensor * t = d.find(mn)) {
                    // the first part's rows: hc_lr of [down | inject], conv_dim of [qkv | z], n_v of [beta | alpha],
                    // n_ff_exp of [gate | up]
                    const int64_t n_a = std::string(p.merged).find("down_inject") != std::string::npos
                                            ? (int64_t) hp.hc_low_rank
                                            : std::string(p.merged) == "attn_qkv_gate" ? (int64_t) hp.gdn_conv_dim()
                                            : std::string(p.merged) == "ssm_beta_alpha" ? (int64_t) hp.ssm_dt_rank
                                                                                        : (int64_t) hp.n_ff_exp[0];
                    d.replace(mn, split_rows(*t, blk(il, std::string(p.a) + ".weight"),
                                             blk(il, std::string(p.b) + ".weight"), n_a));
                    ++n;
                }
            }
        }
        CHECK(n == 9 * 3 + 6 * 2);  // HC x2 and gate_up on 9 blocks, qkv_gate and beta_alpha on 6 linear layers
        auto tm = q4::model::load(S.write(d, "unmerged-full"));
        const q4::layer_tensors & l0 = tm->w().layers[0];
        CHECK(!l0.hc_attn_down_inject && l0.hc_attn_down && l0.hc_attn_inject && !l0.wqkv_gate && l0.wqkv_lin &&
              !l0.ssm_beta_alpha && l0.ssm_beta && !l0.ffn_gate_up_exps && l0.ffn_gate_exps);
        same_run("q4tiny-full, " + std::to_string(n) + " merged tensors written as their two parts", base_full,
                 run(*tm));
    });
    step("merge", [&] {
        auto              m    = q4::model::load(k_split);
        const result      base = run(*m);
        const q4::hparams hp   = m->hp();
        doc               d    = split;
        int               n    = 0;
        for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
            for (const pair_names & p : k_pairs) {
                doc::tensor * a = d.find(blk(il, std::string(p.a) + ".weight"));
                doc::tensor * b = d.find(blk(il, std::string(p.b) + ".weight"));
                if (a && b) {
                    const doc::tensor mt = merge_rows(*a, *b, blk(il, std::string(p.merged) + ".weight"));
                    const std::string bn = b->name;
                    d.replace(a->name, {mt});
                    d.erase(bn);
                    ++n;
                }
            }
        }
        auto tm = q4::model::load(S.write(d, "merged-split"));
        const q4::layer_tensors & l0 = tm->w().layers[0];
        CHECK(l0.hc_attn_down_inject && !l0.hc_attn_down && l0.wqkv_gate && l0.ssm_beta_alpha && l0.ffn_gate_up_exps);
        same_run("q4tiny-split, " + std::to_string(n) + " separate pairs written merged", base, run(*tm));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// tied: without output.weight the output is token_embd

void part_tied(scratch & S, const doc & full) {
    std::printf("tied\n");
    doc with = full;
    with.at("output.weight").data = with.at("token_embd.weight").data;
    doc without = full;
    CHECK(without.erase("output.weight"));
    auto mw = q4::model::load(S.write(with, "output-is-embd"));
    auto mo = q4::model::load(S.write(without, "no-output"));
    CHECK(!mw->w().output_tied && mo->w().output_tied && mo->w().output == mo->w().tok_embd);
    same_run("no output.weight = output.weight holding token_embd", run(*mw), run(*mo));
}

// ---------------------------------------------------------------------------------------------------------------
// absent: the defaults of absent keys

void part_absent(scratch & S, const doc & full, const doc & split, const result & base_full) {
    std::printf("absent keys\n");
    const std::string a = "qwen4exp.";

    step("compress_ratios", [&] {
        // absent: dense attention everywhere, as all zeros
        doc zeros = full;
        zeros.set_arr_u32(a + "attention.compress_ratios", std::vector<uint32_t>(9, 0));
        doc absent = full;
        CHECK(absent.erase_kv(a + "attention.compress_ratios"));
        auto mz = q4::model::load(S.write(zeros, "compress-zeros"));
        auto ma = q4::model::load(S.write(absent, "compress-absent"));
        CHECK(ma->hp().kpool == 0 && !ma->hp().is_qsa(3) && ma->hp().compress_ratios == std::vector<uint32_t>(9, 0));
        same_run("compress_ratios absent = all 0 (dense attention)", run(*mz), run(*ma));
        // the indexer keys and tensors are still required on every full-attention layer
        doc no_t = absent;
        CHECK(no_t.erase(blk(3, "indexer.k_norm.weight")));
        refused("compress_ratios absent, blk.3.indexer.k_norm missing", S.write(no_t, "compress-absent-no-idx"),
                {"missing tensor blk.3.indexer.k_norm.weight"});
        doc no_k = absent;
        CHECK(no_k.erase_kv(a + "attention.indexer.top_k"));
        refused("compress_ratios absent, indexer.top_k missing", S.write(no_k, "compress-absent-no-topk"),
                {"missing key qwen4exp.attention.indexer.top_k"});
    });

    step("ple", [&] {
        // no ple.* keys: no PLE layer, and then its tensors are not part of the model
        doc d = full;
        const size_t nk = d.erase_kv_prefix(a + "ple.") + (d.erase_kv(a + "embedding_length_per_layer_input") ? 1 : 0);
        CHECK(nk == 10);
        doc keys_only = d;
        CHECK(d.erase("per_layer_token_embd.weight"));
        CHECK(d.erase_prefix(blk(0, "ple_")) == 6);
        auto m = q4::model::load(S.write(d, "ple-absent"));
        CHECK(!m->hp().has_ple() && m->w().ple_tok_embd == nullptr);
        const result r = run(*m);
        const double rel = max_rel(base_full.logits, r.logits);
        CHECKF(rel > 0.0, "no PLE: the logits did not change");
        if (!m->hp().has_ple() && rel > 0.0) {
            ++g_rules;
        }
        std::printf("  %-64s loads without PLE (logits rel %.3g from the PLE model)\n", "ple.* absent, PLE tensors gone",
                    rel);
        refused("ple.* absent, PLE tensors kept", S.write(keys_only, "ple-keys-absent"),
                {"tensor per_layer_token_embd.weight", "is not used"});
    });

    step("image_token_id", [&] {
        // absent: a picture hashes as EOS
        doc eos = full;
        eos.set_u32(a + "ple.image_token_id", 558);
        doc absent = full;
        CHECK(absent.erase_kv(a + "ple.image_token_id"));
        auto me = q4::model::load(S.write(eos, "image-eos"));
        auto ma = q4::model::load(S.write(absent, "image-absent"));
        auto mo = q4::model::load(k_full);
        CHECK(mo->hp().ple_image_token_id == 568 && mo->hp().ple_eos_token_id == 558);
        auto picture = [](const q4::model & mm) {
            q4::ref_options o;
            o.n_threads = 2;
            q4::ref_engine e(mm, o);
            const int64_t  E    = e.n_embd();
            const veci     toks = make_prompt(e.n_vocab());
            vecf           pic((size_t) (6 * E));
            for (size_t i = 0; i < pic.size(); ++i) {
                pic[i] = (float) std::sin(0.37 * (double) i) * 0.5f;
            }
            veci ppos;
            for (int32_t r = 0; r < 6; ++r) {
                for (int32_t v : {5, 5 + r / 3, 5 + r % 3, 0}) {
                    ppos.push_back(v);
                }
            }
            const veci                tpos = {8, 9, 10, 11, 12};
            const int32_t             s    = e.seq_new();
            std::vector<q4::ref_span> spans(3);
            spans[0].seq    = s;
            spans[0].n      = 5;
            spans[0].tokens = toks.data();
            spans[0].logits = q4::ref_logits::none;
            spans[1].seq    = s;
            spans[1].n      = 6;
            spans[1].embd   = pic.data();
            spans[1].pos    = ppos.data();
            spans[1].logits = q4::ref_logits::all;
            spans[2].seq    = s;
            spans[2].n      = 5;
            spans[2].tokens = toks.data() + 5;
            spans[2].pos    = tpos.data();
            spans[2].logits = q4::ref_logits::all;
            q4::ref_output out;
            e.forward(spans, &out);
            result r;
            r.logits = out.logits[1];
            r.logits.insert(r.logits.end(), out.logits[2].begin(), out.logits[2].end());
            return r;
        };
        const result re = picture(*me), ra = picture(*ma), ro = picture(*mo);
        same_run("ple.image_token_id absent = EOS (a picture after 5 tokens)", re, ra);
        const double rel = max_rel(ro.logits, ra.logits);
        CHECKF(rel > 0.0, "the image token id is not used");
        std::printf("  %-64s logits rel %.3g\n", "(with its own image_token_id 568 the picture differs)", rel);
    });

    step("expert_feed_forward_length", [&] {
        // absent: feed_forward_length / expert_used_count
        doc d = full;
        CHECK(d.erase_kv(a + "expert_feed_forward_length"));
        d.set_u32(a + "feed_forward_length", 64);  // 64 / 2 used = 32, the stored width
        auto m = q4::model::load(S.write(d, "ffexp-absent"));
        CHECK(m->hp().n_ff_exp[0] == 32);
        same_run("expert_feed_forward_length absent, feed_forward_length 64 / 2 used", base_full, run(*m));
        doc d2 = full;
        CHECK(d2.erase_kv(a + "expert_feed_forward_length"));
        refused("expert_feed_forward_length absent, feed_forward_length 96", S.write(d2, "ffexp-absent-96"),
                {"ffn_down_exps.weight has shape", "expected [48, 64, 8]"});
    });

    step("expert_shared_feed_forward_length", [&] {
        // absent: feed_forward_length
        doc d = full;
        CHECK(d.erase_kv(a + "expert_shared_feed_forward_length"));
        d.set_u32(a + "feed_forward_length", 48);
        auto m = q4::model::load(S.write(d, "ffshexp-absent"));
        CHECK(m->hp().n_ff_shexp == 48);
        same_run("expert_shared_feed_forward_length absent, feed_forward_length 48", base_full, run(*m));
        doc d2 = full;
        CHECK(d2.erase_kv(a + "expert_shared_feed_forward_length"));
        refused("expert_shared_feed_forward_length absent, feed_forward_length 96", S.write(d2, "ffshexp-absent-96"),
                {"ffn_gate_shexp.weight has shape", "expected [64, 96]"});
    });

    step("recurrent_layers", [&] {
        // absent: every full_attention_interval-th trunk layer is full attention (default 4); the MTP block is
        doc d = full;
        CHECK(d.erase_kv(a + "attention.recurrent_layers"));
        auto m = q4::model::load(S.write(d, "recurrent-absent"));
        CHECK(m->hp().is_recr == (std::vector<uint8_t>{1, 1, 1, 0, 1, 1, 1, 0, 0}));
        same_run("attention.recurrent_layers absent, full_attention_interval 4", base_full, run(*m));
        doc d4 = d;
        CHECK(d4.erase_kv(a + "full_attention_interval"));
        auto m4 = q4::model::load(S.write(d4, "recurrent-interval-absent"));
        same_run("attention.recurrent_layers and full_attention_interval absent (4)", base_full, run(*m4));
        doc d2 = d;
        d2.set_u32(a + "full_attention_interval", 2);
        refused("attention.recurrent_layers absent, full_attention_interval 2", S.write(d2, "recurrent-interval-2"),
                {"missing tensor blk.1.attn_q.weight"});
        doc d0 = d;
        d0.set_u32(a + "full_attention_interval", 0);
        refused("attention.recurrent_layers absent, full_attention_interval 0", S.write(d0, "recurrent-interval-0"),
                {"full_attention_interval must be greater than zero"});
    });

    step("head_count_kv", [&] {
        // absent: head_count (4 heads of 32: attn_k would be [64, 128])
        doc d = full;
        CHECK(d.erase_kv(a + "attention.head_count_kv"));
        refused("attention.head_count_kv absent (= head_count 4)", S.write(d, "headkv-absent"),
                {"attn_k.weight has shape", "expected [64, 128]"});
    });

    step("key_length", [&] {
        // absent: n_embd / head_count each, key and value apart
        auto         ms   = q4::model::load(k_split);
        const result base = run(*ms);
        doc          d    = split;
        CHECK(d.erase_kv(a + "attention.key_length") && d.erase_kv(a + "attention.value_length"));
        auto m = q4::model::load(S.write(d, "split-kv-length-absent"));
        CHECK(m->hp().head_dim == 16);
        same_run("q4tiny-split, key_length and value_length absent (96 / 6 heads)", base, run(*m));
        doc d2 = full;
        CHECK(d2.erase_kv(a + "attention.value_length"));
        refused("value_length absent: n_embd / head_count (16), not key_length", S.write(d2, "value-length-absent"),
                {"key_length 32 and value_length 16 differ"});
    });
}

// ---------------------------------------------------------------------------------------------------------------
// shexp: the shared expert is required on every MoE layer

void part_shexp(scratch & S, const doc & full) {
    std::printf("shexp\n");
    for (const std::string & t : {blk(2, "ffn_gate_inp_shexp.weight"), blk(5, "ffn_down_shexp.weight"),
                                  blk(8, "ffn_up_shexp.weight")}) {
        doc d = full;
        CHECK(d.erase(t));
        refused(t + " missing", S.write(d, "no-" + t), {"missing tensor " + t});
    }
}

// ---------------------------------------------------------------------------------------------------------------
// other: what llama.cpp's loader does with the rest

void part_other(scratch & S, const doc & full, const result & base_full) {
    std::printf("other\n");
    {
        // a tensor the model does not ask for (done_getting_tensors: "wrong number of tensors")
        doc d = full;
        d.tensors.push_back(make_tensor(blk(0, "attn_q_norm.weight"), {32}, vecf(32, 1.0f)));
        refused("an extra tensor, blk.0.attn_q_norm on a linear layer", S.write(d, "extra-tensor"),
                {"tensor blk.0.attn_q_norm.weight", "is not used"});
    }
    {
        // a weight scale: llama.cpp multiplies the matmul by it (create_tensor takes "<w>.scale" and
        // "<w>.input_scale" beside every matmul weight); maya-qwen4moe does not apply one yet
        doc d = full;
        d.tensors.push_back(make_tensor(blk(0, "ssm_out.scale"), {1}, vecf(1, 1.0f)));
        refused("a weight scale, blk.0.ssm_out.scale", S.write(d, "weight-scale"),
                {"tensor blk.0.ssm_out.scale", "is a weight scale: llama.cpp multiplies the matmul of "
                                               "blk.0.ssm_out.weight by it", "does not apply weight scales yet"});
        doc d2 = full;
        d2.tensors.push_back(make_tensor(blk(0, "ssm_out.scale"), {1}, vecf(1, 2.0f)));
        refused("a weight scale of 2, blk.0.ssm_out.scale", S.write(d2, "weight-scale-x2"),
                {"tensor blk.0.ssm_out.scale", "is a weight scale", "does not apply weight scales yet"});
        doc d3 = full;
        d3.tensors.push_back(make_tensor(blk(2, "ffn_gate_up_exps.input_scale"), {1}, vecf(1, 1.0f)));
        refused("an input scale, blk.2.ffn_gate_up_exps.input_scale", S.write(d3, "input-scale"),
                {"tensor blk.2.ffn_gate_up_exps.input_scale", "is a weight scale", "does not apply weight scales yet"});
        // a scale beside a tensor llama.cpp does not multiply with a matmul is not loaded: the file is refused
        for (const std::string & base : {std::string("token_embd"), blk(0, "hc_attn_norm"), blk(0, "ssm_conv1d")}) {
            doc d4 = full;
            d4.tensors.push_back(make_tensor(base + ".scale", {1}, vecf(1, 1.0f)));
            refused("a scale beside " + base + ".weight, no matmul weight", S.write(d4, "scale-" + base),
                    {"tensor " + base + ".scale", "is not used"});
        }
    }
    step("scaled types", [&] {
        // a weight of a type whose values need a scale (ggml_needs_scale: NVFP4, F8_E4M3): llama.cpp refuses it
        // without its "<base>.scale" (create_tensor, done_getting_tensors) and multiplies the matmul by it;
        // maya-qwen4moe refuses it either way, and with the scale names the type
        for (const uint32_t type : {(uint32_t) q4::T_F8_E4M3, (uint32_t) q4::T_NVFP4}) {
            const std::string lower = q4::type_name(type);
            const std::string upper = type == q4::T_F8_E4M3 ? "F8_E4M3" : "NVFP4";
            doc               d     = full;
            d.to_type(blk(0, "ssm_out.weight"), type);
            refused("blk.0.ssm_out.weight " + upper + ", no scale", S.write(d, "type-" + lower + "-noscale"),
                    {"tensor blk.0.ssm_out.weight of type " + lower +
                     " requires a weight scale, but blk.0.ssm_out.scale is missing"});
            d.tensors.push_back(make_tensor(blk(0, "ssm_out.scale"), {1}, vecf(1, 1.0f)));
            refused("blk.0.ssm_out.weight " + upper + " with its scale", S.write(d, "type-" + lower + "-scale"),
                    {"tensor blk.0.ssm_out.weight (in ",
                     ") is " + upper + " with a weight scale (blk.0.ssm_out.scale); maya-qwen4moe does not apply "
                                       "weight scales yet"});
        }
    });
    step("fp8 table", [&] {
        // an F8_E4M3 PLE table with its scale, per_layer_token_embd.scale (a qwen4exp tensor, applied after the
        // gather): in one file, and as the converter writes it with --no-ple and --ple-only, where the table file
        // holds the table alone and the scale stays in the backbone
        // the stored table is 2 x the F32 one, so that the scale 0.5 gives back the F32 table up to the rounding
        doc one = full;
        one.scale("per_layer_token_embd.weight", 2.0f);
        one.to_type("per_layer_token_embd.weight", q4::T_F8_E4M3);
        one.tensors.push_back(make_tensor("per_layer_token_embd.scale", {1}, vecf(1, 0.5f)));
        auto m1 = q4::model::load(S.write(one, "fp8ple/q4tiny-fp8"));
        CHECK(m1->w().ple_tok_embd && m1->w().ple_tok_embd->type == q4::T_F8_E4M3 && m1->w().ple_scale == 0.5f);
        const result r1  = run(*m1);
        const double rel = max_rel(base_full.logits, r1.logits);
        CHECKF(rel > 0.0, "the F8_E4M3 table did not move the logits");
        {
            // the scale is applied: an F32 twin that stores 0.5 x the dequantised F8_E4M3 table (exact, a power of
            // two) gives the same logits bit for bit
            doc                 f32 = full;
            doc::tensor &       t   = f32.at("per_layer_token_embd.weight");
            const doc::tensor & q   = one.at("per_layer_token_embd.weight");
            vecf                v((size_t) t.n());
            const uint64_t      row = q4::row_bytes(q4::T_F8_E4M3, t.ne[0]);
            for (int64_t r = 0; r < t.n() / t.ne[0]; ++r) {
                q4::dequantize_row(q4::T_F8_E4M3, q.data.data() + (size_t) ((uint64_t) r * row), v.data() + r * t.ne[0],
                                   t.ne[0]);
            }
            for (float & x : v) {
                x = x * 0.5f;
            }
            t.set(v);
            auto mf = q4::model::load(S.write(f32, "fp8ple-f32"));
            same_run("F8_E4M3 table x scale 0.5 = F32 table of its values x 0.5", run(*mf), r1);
        }
        doc back = one;
        CHECK(back.erase("per_layer_token_embd.weight"));
        doc table;
        table.kvs = full.kvs;
        table.erase_kv_prefix("tokenizer.");
        table.tensors.push_back(one.at("per_layer_token_embd.weight"));
        const std::string bp = S.write(back, "fp8ple/no-ple-q4tiny-fp8");
        const std::string tp = S.write(table, "fp8ple/ple-q4tiny-fp8");
        auto m2 = q4::model::load(bp);  // the table file found beside it by name
        CHECK(m2->w().ple_tok_embd && m2->file().part_path(m2->w().ple_tok_embd->part) == tp);
        CHECK(m2->w().ple_tok_embd_scale && m2->file().part_path(m2->w().ple_tok_embd_scale->part) == bp);
        same_run("F8_E4M3 table: --no-ple backbone with the scale + table file = one file", r1, run(*m2));
        // without the scale anywhere: refused, as llama.cpp refuses it (done_getting_tensors)
        doc back2 = back;
        CHECK(back2.erase("per_layer_token_embd.scale"));
        const std::string bp2 = S.write(back2, "fp8ple2/no-ple-q4tiny-fp8");
        refused("F8_E4M3 table file, no scale in the backbone", [&] { q4::model::load(files_of({bp2}, "", tp)); },
                {"tensor per_layer_token_embd.weight of type f8_e4m3 requires a weight scale, but "
                 "per_layer_token_embd.scale is missing"});
        std::printf("  %-64s logits rel %.3g from the F32 table\n", "(the F8_E4M3 table in one file)", rel);
    });
    step("vocab", [&] {
        // one token more than token_embd has rows: llama.cpp sizes the embedding by the token list (n_vocab =
        // vocab.n_tokens()) and refuses the file (create_tensor, "wrong shape")
        doc            d   = full;
        q4::gguf_kv *  tok = d.kv("tokenizer.ggml.tokens");
        q4::gguf_kv *  typ = d.kv("tokenizer.ggml.token_type");
        CHECK(tok && typ && tok->arr_type == q4::gv::str && typ->arr_type == q4::gv::i32);
        const uint64_t n   = tok->n;
        tok->strs.push_back("<q4-extra>");
        tok->n = n + 1;
        const int32_t normal = 1;
        typ->raw.insert(typ->raw.end(), reinterpret_cast<const uint8_t *>(&normal),
                        reinterpret_cast<const uint8_t *>(&normal) + 4);
        typ->n = n + 1;
        refused("tokenizer.ggml.tokens one longer than token_embd", S.write(d, "vocab-plus-one"),
                {"token_embd.weight has " + std::to_string(n) + " rows, but the tokenizer has " +
                 std::to_string(n + 1) + " tokens"});
    });
    step("layer0", [&] {
        // expert_used_count per layer: the graph routes every layer with layer 0's count
        doc d = full;
        d.set_arr_u32("qwen4exp.expert_used_count", {2, 2, 2, 2, 2, 2, 2, 2, 3});
        auto m = q4::model::load(S.write(d, "expert-used-per-layer"));
        bool noted = false;
        for (const std::string & n : m->notes()) {
            noted = noted || contains(n, "qwen4exp.expert_used_count varies by layer; the specification uses layer 0's "
                                         "value (2) on every layer");
        }
        CHECK(noted && m->hp().n_expert_used[8] == 2);
        same_run("expert_used_count [2 x 8, 3]: layer 0's 2 on every layer (noted)", base_full, run(*m));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// mtpfile: an MTP file is a model of its own to llama.cpp (-md): graph_mtp gathers the drafted token from that
// model's token_embd and projects with its output (src/models/qwen4exp.cpp:616, 676), not the trunk's

const std::string k_trunk = "bench/qwen4moe/layouts/q4tiny-trunk.gguf";
const std::string k_mtp   = "bench/qwen4moe/layouts/mtp-q4tiny-trunk.gguf";
const std::string k_ple   = "bench/qwen4moe/layouts/ple-q4tiny-full.gguf";

bool have_layouts() {
    std::error_code ec;
    for (const std::string & p : {k_trunk, k_mtp, k_ple}) {
        if (!fs::exists(from_u8(p), ec)) {
            std::printf("  skipped (no layout files: run make_tiny_gguf.py --variant all)\n");
            return false;
        }
    }
    return true;
}

void part_mtpfile(scratch & S, const result & base_full) {
    std::printf("mtpfile\n");
    std::error_code ec;
    if (!fs::exists(from_u8(k_trunk), ec) || !fs::exists(from_u8(k_mtp), ec)) {
        std::printf("  skipped (no layout files: run make_tiny_gguf.py --variant all)\n");
        return;
    }
    auto load_with = [&](const std::string & mtp) {
        q4::model_files f;
        f.model = {k_trunk};
        f.mtp   = mtp;
        return q4::model::load(f);
    };
    {
        // the MTP file as written: the single file's logits and draft
        auto m = load_with(k_mtp);
        CHECK(m->mtp_file() != nullptr);
        same_run("trunk + its MTP file = the single file", base_full, run(*m));
    }
    {
        // output.weight x 2 in the MTP file: the trunk's logits stay, every draft step's logits double exactly
        // (a power of two), so the drafted tokens stay
        doc d = doc::load(k_mtp);
        d.scale("output.weight", 2.0f);
        auto         m = load_with(S.write(d, "mtp-output-x2"));
        const result r = run(*m);
        CHECKF(max_abs(r.logits, base_full.logits) == 0.0, "mtp output x2: the trunk's logits changed");
        CHECK(r.has_draft && r.draft.tokens == base_full.draft.tokens);
        double d2 = r.draft.logits.size() == base_full.draft.logits.size() && !r.draft.logits.empty() ? 0.0 : 1.0;
        for (size_t i = 0; i < std::min(r.draft.logits.size(), base_full.draft.logits.size()); ++i) {
            vecf twice = base_full.draft.logits[i];
            for (float & x : twice) {
                x *= 2.0f;
            }
            d2 = std::max(d2, max_abs(r.draft.logits[i], twice));
        }
        CHECKF(d2 == 0.0, "mtp output x2: the draft logits are not twice the single file's (max_abs %g)", d2);
        g_rules += d2 == 0.0;
        std::printf("  %-64s trunk max_abs 0, draft logits = 2 x the single file's (max_abs %g over %zu steps), "
                    "p_top %.6f -> %.6f\n",
                    "MTP file output.weight x 2", d2, r.draft.logits.size(),
                    base_full.draft.p_top.empty() ? 0.0 : (double) base_full.draft.p_top[0],
                    r.draft.p_top.empty() ? 0.0 : (double) r.draft.p_top[0]);
    }
    {
        // token_embd.weight x -1 in the MTP file: the trunk's logits stay, the MTP block reads the negated row
        doc d = doc::load(k_mtp);
        d.scale("token_embd.weight", -1.0f);
        auto         m = load_with(S.write(d, "mtp-embd-neg"));
        const result r = run(*m, true);
        CHECKF(max_abs(r.logits, base_full.logits) == 0.0, "mtp token_embd x -1: the trunk's logits changed");
        const std::string name = "draft:mtp_tok_embd-" + std::to_string(m->hp().n_layer);
        const vecf &      e0   = dump_of(base_full, name, 0);
        const vecf &      e1   = dump_of(r, name, 0);
        vecf         neg = e0;
        for (float & x : neg) {
            x = -x;
        }
        const bool negated = !e0.empty() && max_abs(e1, neg) == 0.0;
        CHECKF(negated, "mtp token_embd x -1: the MTP block did not read the MTP file's (negated) embedding row");
        const double dd = r.draft.logits.empty() || base_full.draft.logits.empty()
                              ? 0.0
                              : max_abs(r.draft.logits[0], base_full.draft.logits[0]);
        CHECKF(dd > 0.0, "mtp token_embd x -1: the first draft step did not change");
        g_rules += negated && dd > 0.0;
        std::printf("  %-64s trunk max_abs 0, mtp_tok_embd = -(single file's), first draft step's logits move by "
                    "%.4g\n", "MTP file token_embd.weight x -1", dd);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// nextn: drafting needs exactly one MTP block (graph_mtp asserts n_layer_nextn == 1, src/models/qwen4exp.cpp:592);
// a file without blk.{n_layer}.nextn.eh_proj is trunk-only (nextn_flags, src/models/qwen4exp.cpp)

// the trunk's logits of a run equal the single file's; the run does not draft
void same_trunk(const std::string & what, const result & base, const result & r) {
    const double d = max_abs(base.logits, r.logits);
    CHECKF(!r.has_draft, "%s: the run drafts", what.c_str());
    CHECKF(d == 0.0, "%s: max_abs %g, expected 0", what.c_str(), d);
    g_rules += d == 0.0 && !r.has_draft;
    std::printf("  %-64s max_abs %g (logits; drafting off)\n", what.c_str(), d);
}

// the logged lines are exactly want
void logged_as(const std::string & what, const std::vector<std::string> & logged, const std::vector<std::string> & want) {
    const bool same = logged == want;
    CHECKF(same, "%s: %zu log line(s), expected %zu as given", what.c_str(), logged.size(), want.size());
    if (!same) {
        for (const std::string & l : logged) {
            std::fprintf(stderr, "  logged: %s\n", l.c_str());
        }
    }
}

// a file of two MTP blocks: block_count + 1, nextn_predict_layers 2, every per-layer array one entry longer (the
// last repeated) and blk.{last} a copy of the MTP block
doc two_blocks(const doc & d0) {
    doc            d  = d0;
    const auto *   bc = d.kv("qwen4exp.block_count");
    const uint32_t L  = bc ? (uint32_t) bc->u : 0;
    if (L == 0) {
        throw std::runtime_error("two_blocks: no qwen4exp.block_count");
    }
    std::vector<std::string> per_layer;
    for (const q4::gguf_kv & k : d.kvs) {
        if (k.type == q4::gv::arr && k.n == L && k.key.compare(0, 9, "qwen4exp.") == 0 &&
            k.key.compare(0, 13, "qwen4exp.ple.") != 0) {
            per_layer.push_back(k.key);
        }
    }
    for (const std::string & k : per_layer) {
        d.dup_last(k);
    }
    d.set_u32("qwen4exp.block_count", L + 1);
    d.set_u32("qwen4exp.nextn_predict_layers", 2);
    const std::string from = "blk." + std::to_string(L - 1) + ".", to = "blk." + std::to_string(L) + ".";
    std::vector<doc::tensor> extra;
    for (const doc::tensor & t : d.tensors) {
        if (t.name.compare(0, from.size(), from) == 0) {
            extra.push_back(t);
            extra.back().name = to + t.name.substr(from.size());
        }
    }
    d.tensors.insert(d.tensors.end(), extra.begin(), extra.end());
    return d;
}

void part_nextn(scratch & S, const doc & full, const result & base_full) {
    std::printf("nextn\n");
    if (!have_layouts()) {
        return;
    }
    const std::string two = "has 2 MTP blocks; qwen4exp drafts with one (llama.cpp asserts n_layer_nextn == 1)";
    step("two blocks in the model", [&] {
        const std::string p = S.write(two_blocks(full), "nextn2/q4tiny-two");
        std::vector<std::string> logged;
        auto m = load_logged(files_of({p}), logged);
        CHECK(!m->has_mtp() && m->hp().n_nextn == 2 && m->hp().n_layer_all == 10 && m->hp().n_layer == 8);
        CHECK(m->mtp_note() == "the model " + two);
        logged_as("two MTP blocks in the model", logged, {"drafting off: the model " + two});
        same_trunk("block_count 10, nextn_predict_layers 2: the trunk, drafting off", base_full, run(*m));
        q4::load_options o;
        o.require_mtp = true;
        refused("two MTP blocks in the model, MTP required", [&] { q4::model::load(p, o); },
                {"MTP drafting was requested, but the model " + two});
    });
    step("two blocks in the MTP file", [&] {
        const std::string mp = S.write(two_blocks(doc::load(k_mtp)), "nextn2f/mtp-q4tiny-two");
        std::vector<std::string> logged;
        auto m = load_logged(files_of({k_trunk}, mp, "", false), logged);
        CHECK(!m->has_mtp() && m->mtp_file() == nullptr && m->hp().n_layer_all == 8);
        CHECK(m->mtp_note() == "the MTP file " + mp + " " + two);
        logged_as("an MTP file of two blocks", logged, {"drafting off: the MTP file " + mp + " " + two});
        same_trunk("trunk + an MTP file of 2 blocks: the trunk, drafting off", base_full, run(*m));
    });
    step("trunk-only", [&] {
        // nextn_predict_layers 1 and block_count 9, without blk.8.nextn.eh_proj: the rest of the block, when there,
        // is optional (and unused); with an MTP file, given or beside it, the drafts are the single file's
        const std::string probe = blk(8, "nextn.eh_proj.weight");
        doc               left  = full;
        CHECK(left.erase(probe));
        size_t n_left = 0;
        for (const doc::tensor & t : left.tensors) {
            n_left += t.name.compare(0, 6, "blk.8.") == 0 ? 1 : 0;
        }
        doc none = full;
        CHECK(none.erase_prefix("blk.8.") > 0);
        struct twin {
            std::string name;
            const doc * d;
            std::string why;
        };
        const std::string decl = "the model declares an MTP block (nextn_predict_layers) but ";
        for (const twin & t : {twin{"left", &left,
                                    decl + "not its " + probe + " (" + std::to_string(n_left) +
                                        " of its tensors are present)"},
                               twin{"none", &none, decl + "carries none of it"}}) {
            const std::string p = S.write(*t.d, "nextn-" + t.name + "/q4tiny-" + t.name);
            {
                std::vector<std::string> logged;
                auto m = load_logged(files_of({p}), logged);
                CHECK(!m->has_mtp() && m->mtp_note() == t.why && m->hp().n_layer == 8);
                logged_as("trunk-only " + t.name, logged, {"drafting off: " + t.why});
                same_trunk("trunk-only, " + t.name + " of blk.8: the trunk, drafting off", base_full, run(*m));
            }
            {
                std::vector<std::string> logged;
                auto m = load_logged(files_of({p}, k_mtp), logged);
                CHECK(m->has_mtp() && m->mtp_file() != nullptr);
                logged_as("trunk-only " + t.name + " + MTP file", logged, {"MTP block from " + k_mtp});
                same_run("trunk-only, " + t.name + " of blk.8, + MTP file given = the single file", base_full,
                         run(*m));
            }
            {
                // an MTP file beside it, named for it
                const std::string pb = S.write(*t.d, "nextn-" + t.name + "-beside/q4tiny-" + t.name);
                const std::string mb = S.write(doc::load(k_mtp), "nextn-" + t.name + "-beside/mtp-q4tiny-" + t.name);
                std::vector<std::string> logged;
                auto m = load_logged(files_of({pb}), logged);
                CHECK(m->has_mtp() && m->mtp_file() != nullptr);
                logged_as("trunk-only " + t.name + " + MTP file beside it", logged,
                          {"MTP block from " + mb + " (found beside the model)"});
                same_run("trunk-only, " + t.name + " of blk.8, + mtp-<name>.gguf beside it = the single file",
                         base_full, run(*m));
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------
// split: the parts llama-gguf-split writes (part 1 has the model's keys, then split.no u16, split.tensors.count i32
// and split.count u16; the later parts only those three), and how llama.cpp's loader takes them
// (src/llama-model-loader.cpp: the parts by name from part 1, split.no checked, a table-only part skipped for --ple)

std::vector<doc> split_parts(const doc & full, const std::vector<std::vector<std::string>> & names) {
    size_t total = 0;
    for (const auto & n : names) {
        total += n.size();
    }
    std::map<std::string, const doc::tensor *> by_name;
    for (const doc::tensor & t : full.tensors) {
        by_name[t.name] = &t;
    }
    std::vector<doc> parts;
    for (size_t i = 0; i < names.size(); ++i) {
        doc p;
        if (i == 0) {
            p.kvs = full.kvs;
        }
        p.alignment = full.alignment;
        p.set_int("split.no", q4::gv::u16, (int64_t) i);
        p.set_int("split.tensors.count", q4::gv::i32, (int64_t) total);
        p.set_int("split.count", q4::gv::u16, (int64_t) names.size());
        for (const std::string & n : names[i]) {
            p.tensors.push_back(*by_name.at(n));
        }
        parts.push_back(std::move(p));
    }
    return parts;
}

std::vector<std::string> write_parts(scratch & S, const std::vector<doc> & parts, const std::string & dir,
                                     const std::string & stem, const std::vector<bool> & keep = {}) {
    std::vector<std::string> paths;
    const size_t             n = parts.size();
    for (size_t i = 0; i < n; ++i) {
        char tail[32];
        std::snprintf(tail, sizeof(tail), "-%05zu-of-%05zu", i + 1, n);
        const std::string name = dir + "/" + stem + tail;
        if (keep.empty() || keep[i]) {
            paths.push_back(S.write(parts[i], name));
        } else {
            paths.push_back(u8((S.root / from_u8(name + ".gguf")).make_preferred()));  // spelt as S.write spells it
        }
    }
    return paths;
}

bool has_note(const q4::model & m, const std::string & n) {
    for (const std::string & x : m.file().notes()) {
        if (x == n) {
            return true;
        }
    }
    return false;
}

void part_split(scratch & S, const doc & full, const result & base_full) {
    std::printf("split\n");
    if (!have_layouts()) {
        return;
    }
    // three parts: the first half of the tensors, the PLE table alone, the rest
    const std::string        table = "per_layer_token_embd.weight";
    std::vector<std::string> rest;
    for (const doc::tensor & t : full.tensors) {
        if (t.name != table) {
            rest.push_back(t.name);
        }
    }
    const size_t                         h = rest.size() / 2;
    const std::vector<std::vector<std::string>> names = {
        std::vector<std::string>(rest.begin(), rest.begin() + (std::ptrdiff_t) h), {table},
        std::vector<std::string>(rest.begin() + (std::ptrdiff_t) h, rest.end())};
    const std::vector<doc> parts = split_parts(full, names);

    step("three parts", [&] {
        const auto p = write_parts(S, parts, "split3", "q4tiny-s3");
        auto       m = q4::model::load(p[0]);
        CHECK(m->file().n_parts() == 3 && m->file().n_skipped() == 0);
        CHECK(m->w().ple_tok_embd && m->file().part_path(m->w().ple_tok_embd->part) == p[1]);
        same_run("3 parts, the table alone in part 2", base_full, run(*m));
        auto m2 = q4::model::load(files_of({p[0]}, "", k_ple));
        CHECK(m2->file().n_parts() == 3 && m2->file().n_skipped() == 1);
        CHECK(has_note(*m2, "part " + p[1] + " skipped: it holds only the PLE table, which is given separately"));
        CHECK(m2->w().ple_tok_embd && m2->file().part_path(m2->w().ple_tok_embd->part) == k_ple);
        same_run("3 parts + table file: part 2 skipped", base_full, run(*m2));
    });
    step("three parts, part 2 missing", [&] {
        const auto p = write_parts(S, parts, "split3-no2", "q4tiny-s3", {true, false, true});
        auto       m = q4::model::load(files_of({p[0]}, "", k_ple));
        CHECK(m->file().n_parts() == 3 && m->file().n_skipped() == 1);
        CHECK(has_note(*m, "part " + p[1] + " cannot be opened: taken to have held only the PLE table, which is "
                                            "given separately"));
        same_run("3 parts, part 2 missing, + table file", base_full, run(*m));
        refused("3 parts, part 2 missing, no table file", p[0], {"cannot open " + p[1]});
    });
    step("three parts, part 3 missing", [&] {
        const auto p = write_parts(S, parts, "split3-no3", "q4tiny-s3", {true, true, false});
        // part 2 is skipped for the table file and part 3 taken for a table-only part: two parts for one table
        refused("3 parts, part 3 missing, + table file", [&] { q4::model::load(files_of({p[0]}, "", k_ple)); },
                {"incomplete model: 2 part(s) of " + p[0] + " skipped",
                 std::to_string(names[0].size()) + " of its " + std::to_string(rest.size() + 1) + " tensors"});
        refused("3 parts, part 3 missing", p[0], {"cannot open " + p[2]});
    });
    step("two parts, the table in part 1, part 2 missing", [&] {
        // part 1 already holds the table, so the missing part held something else (here output.weight alone)
        std::vector<std::string> first;
        for (const doc::tensor & t : full.tensors) {
            if (t.name != "output.weight") {
                first.push_back(t.name);
            }
        }
        CHECK(first.size() + 1 == full.tensors.size());
        const auto p = write_parts(S, split_parts(full, {first, {"output.weight"}}), "split2-no2", "q4tiny-s2",
                                   {true, false});
        refused("2 parts, the table in part 1, part 2 missing, + table file",
                [&] { q4::model::load(files_of({p[0]}, "", k_ple)); }, {"cannot open " + p[1]});
        refused("2 parts, the table in part 1, part 2 missing", p[0], {"cannot open " + p[1]});
    });
    step("split.no", [&] {
        struct bad {
            std::string name;
            std::function<void(std::vector<doc> &)> change;
            std::string want;
        };
        const std::vector<bad> cases = {
            {"u32", [](std::vector<doc> & v) { v[1].set_int("split.no", q4::gv::u32, 1); },
             ": split.no has type u32, expected u16"},
            {"another", [](std::vector<doc> & v) { v[1].set_int("split.no", q4::gv::u16, 2); },
             " says it is part 3, expected part 2"},
            {"part1", [](std::vector<doc> & v) { v[1] = v[0]; }, " says it is part 1, expected part 2"},
        };
        for (const bad & c : cases) {
            std::vector<doc> v = parts;
            c.change(v);
            const auto p = write_parts(S, v, "split3-" + c.name, "q4tiny-s3");
            refused("part 2's split.no: " + c.name, p[0], {p[1] + c.want});
            refused("part 2's split.no: " + c.name + ", + table file",
                    [&] { q4::model::load(files_of({p[0]}, "", k_ple)); }, {p[1] + c.want});
        }
        // part 1's split.no and split.count must be u16 as well
        const std::vector<bad> first_cases = {
            {"first-no-u32", [](std::vector<doc> & v) { v[0].set_int("split.no", q4::gv::u32, 0); },
             ": split.no has type u32, expected u16"},
            {"count-u32", [](std::vector<doc> & v) { v[0].set_int("split.count", q4::gv::u32, 3); },
             ": split.count has type u32, expected u16"},
        };
        for (const bad & c : first_cases) {
            std::vector<doc> v = parts;
            c.change(v);
            const auto p = write_parts(S, v, "split3-" + c.name, "q4tiny-s3");
            refused("part 1's " + c.name, p[0], {p[0] + c.want});
        }
    });
    step("split.count 1", [&] {
        // one part under a numbered name: a model of one file (llama.cpp loads further parts for split.count > 1)
        std::vector<std::string> all;
        for (const doc::tensor & t : full.tensors) {
            all.push_back(t.name);
        }
        const auto p = write_parts(S, split_parts(full, {all}), "split1", "q4tiny-one");
        auto       m = q4::model::load(p[0]);
        CHECK(m->file().n_parts() == 1 && m->file().n_skipped() == 0);
        same_run("split.count 1 in q4tiny-one-00001-of-00001.gguf", base_full, run(*m));
    });
}

// ---------------------------------------------------------------------------------------------------------------
// checks: what the loader checks of an MTP file and of a PLE table file against the model (plan 2.1b)

const std::string k_nople = "bench/qwen4moe/layouts/no-ple-q4tiny-full.gguf";

// flips the lowest bit of the first element of an integer array key
void flip_first(doc & d, const std::string & key) {
    q4::gguf_kv * k = d.kv(key);
    if (!k || k->type != q4::gv::arr || k->raw.empty()) {
        throw std::runtime_error("flip_first: " + key);
    }
    k->raw[0] = (uint8_t) (k->raw[0] ^ 1u);
}

void part_checks(scratch & S) {
    std::printf("checks\n");
    std::error_code ec;
    if (!have_layouts() || !fs::exists(from_u8(k_nople), ec)) {
        return;
    }
    auto with_mtp = [](const std::string & mp) { return [mp] { q4::model::load(files_of({k_trunk}, mp, "", false)); }; };
    step("MTP file", [&] {
        doc d = doc::load(k_mtp);
        CHECK(d.erase_kv("qwen4exp.nextn_predict_layers"));
        const std::string p = S.write(d, "chk/mtp-no-nextn");
        refused("MTP file without nextn_predict_layers", with_mtp(p),
                {p + ": not an MTP-only file: it declares no MTP block (no nextn_predict_layers)"});
        doc d2 = doc::load(k_mtp);
        CHECK(d2.erase(blk(8, "nextn.enorm.weight")));
        const std::string p2 = S.write(d2, "chk/mtp-no-enorm");
        refused("MTP file, its block without nextn.enorm", with_mtp(p2),
                {p2 + ": missing tensor " + blk(8, "nextn.enorm.weight")});
    });
    step("PLE table file", [&] {
        const doc table = doc::load(k_ple);
        auto with_ple = [](const std::string & tp) {
            return [tp] { q4::model::load(files_of({k_nople}, "", tp, false)); };
        };
        {
            doc d = table;
            d.put_kv("general.architecture").type = q4::gv::str;
            d.kv("general.architecture")->s = "qwen4x";
            const std::string p = S.write(d, "chk/ple-arch");
            refused("PLE table file of another architecture", with_ple(p),
                    {p + ": the PLE table file is for architecture \"qwen4x\", the model is \"qwen4exp\""});
        }
        {
            doc            d = table;
            q4::gguf_kv *  k = d.kv("qwen4exp.embedding_length_per_layer_input");
            CHECK(k != nullptr);
            const uint32_t w = k ? (uint32_t) k->u : 0;
            d.set_u32("qwen4exp.embedding_length_per_layer_input", w * 2);
            const std::string p = S.write(d, "chk/ple-width");
            refused("PLE table file of another PLE width", with_ple(p),
                    {p + ": the PLE table file's embedding_length_per_layer_input is " + std::to_string(w * 2) +
                     ", the model's " + std::to_string(w)});
        }
        for (const char * key : {"ple.layer_multipliers", "ple.head_vocab_sizes"}) {
            doc d = table;
            flip_first(d, std::string("qwen4exp.") + key);
            const std::string p = S.write(d, std::string("chk/ple-") + key);
            refused(std::string("PLE table file, another ") + key, with_ple(p),
                    {p + ": the PLE table file's qwen4exp." + key + " differs from the model's"});
        }
    });
}

}  // namespace

int main(int argc, char ** argv) {
    std::string keep;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--keep" && i + 1 < argc) {
            keep = argv[++i];
        } else {
            std::fprintf(stderr, "usage: test_layout [--keep DIR]\n");
            return 2;
        }
    }
    std::error_code ec;
    if (!fs::exists(from_u8(k_full), ec) || !fs::exists(from_u8(k_split), ec)) {
        std::printf("test_layout: skipped (no tiny models: run python3 tools/qwen4/make_tiny_gguf.py)\n");
        return 0;
    }
    try {
        scratch      S(keep);
        const doc    full  = doc::load(k_full);
        const doc    split = doc::load(k_split);
        auto         m     = q4::model::load(k_full);
        const result base  = run(*m, true);
        CHECK(base.has_draft);
        part_writer();
        step("layers", [&] { part_layers(S, full); });
        step("vheads", [&] { part_vheads(S, full, base); });
        step("ssm_a", [&] { part_ssm_a(S, full, base); });
        step("norms", [&] { part_norms(S, full, base); });
        step("merged", [&] { part_merged(S, full, split, base); });
        step("tied", [&] { part_tied(S, full); });
        step("absent", [&] { part_absent(S, full, split, base); });
        step("shexp", [&] { part_shexp(S, full); });
        step("other", [&] { part_other(S, full, base); });
        step("mtpfile", [&] { part_mtpfile(S, base); });
        step("nextn", [&] { part_nextn(S, full, base); });
        step("split", [&] { part_split(S, full, base); });
        step("checks", [&] { part_checks(S); });
        std::printf("test_layout: %d twins, %d rule checks passed, %d checks\n", S.n, g_rules, g_checks);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        ++g_fail;
    }
    if (g_fail) {
        std::fprintf(stderr, "test_layout: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_layout: all checks passed\n");
    return 0;
}
