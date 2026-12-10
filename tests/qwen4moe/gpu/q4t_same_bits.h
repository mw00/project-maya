// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// q4t_same_bits.h - what the GPU backend may do to be faster without changing an answer, each held to "same bytes
// in, same bits out" by a test:
//
//   twice         the same inputs twice on one backend, and on a new one, give the same rows (what every case below
//                 rests on), also for FITQ models whose widths are smaller than the kernels' tiles
//   counts        the routing counts built from a pick log (filler rows, ids out of range, counts by expert) are
//                 the picks; the profile written at close holds them, read back it gives the hot order, and a start
//                 that goes on from it adds them at half weight
//   swap          a RAM-held expert made hot trades places with a VRAM-held one: both tiers, the device tables and
//                 the bytes behind every table entry are right afterwards (an entry's bytes are the file's bytes
//                 for that expert, so a kernel reads the same weights wherever they live); a time budget of nothing
//                 moves nothing, a tiny one stops after one swap, and a long random run of picks, swaps, judging and
//                 cooling keeps every entry right and every pick counted
//   capped        a device that holds about half of the routed experts (a cap in bytes): without a profile they
//                 are placed by position; with one whose use runs against the file order the most used are in VRAM
//                 and no expert left in RAM is more used than one of its sizes in VRAM; a swap works there
//   exact_cap     exact mode (--repeatable) with experts and KV pages in RAM and a multi-chunk prompt
//                 (logits_mode::last, four chunks of eight inputs): the rows, tokens and state record match the
//                 uncapped single-chunk whole card bit for bit; under emulation an async pinned-copy wrapper also
//                 fails if a chunk overwrites the pinned step-record buffer before its upload event completes
//   cards         two devices, a first start: an expert held in RAM that becomes hot finds a partner in any layer of
//                 its device, also a layer that is wholly in VRAM
//   answers       trades: the model with half of its routed experts in RAM, swapping as it runs (lending off, so
//                 that a hot expert is traded and not staged), gives the rows and tokens of the same model with
//                 the swapping off, bit for bit, and at least one swap did happen; the counts the device log gave
//                 are the counts the host takes inside the step
//   lend          staging: idle prompt scratch and unused attention-cache pages lent to RAM-held experts. With the
//                 lending on (the engine comparing every staged expert with its RAM copy after each step) and
//                 off: the same rows and tokens over two conversations, the same state record and drafts, at
//                 least one expert staged, and the start line says it lends only when it does
//   profile       a first start says it places by position and writes a profile; the next start says it places by
//                 use and its profile is the first one's at half weight plus its own picks; the same through a
//                 folder whose name is not ASCII; a start with the other drafting mode still uses the profile and
//                 leaves it usable; exact mode keeps the placement by position, says so and never writes a profile
//   kv_only       after trunk steps the drafter block's K/V pages, pools and indexer keys (the whole state record)
//                 are byte-equal whether the block ran in full or wrote K and V only, on the fast and on the exact
//                 path, and the drafts that follow are the same
//   prefix        with the draft head reading a short prefix of the vocabulary the drafts stay inside it, and the
//                 text written with drafting on is the text written with drafting off
//   cpu_side      a FITQ model whose RAM-held experts are computed by the host gives the rows of the same model
//                 with the device reading them, bit for bit; the routed experts of a GGUF model computed by the
//                 host routine give the device's canonical rows for the same slots
//
// The body uses the backend contract (q4_backend.h), the device operations (q4_dev.h) and host code only, so the
// same cases run on the CPU emulation (tests/qwen4moe/gpu/test_same_bits.cpp), on a SYCL device
// (tests/qwen4moe/sycl/test_same_bits_sycl.cpp) and on a CUDA or HIP device (tests/qwen4moe/gpu_real/q4_real_tiers.cpp
// --same-bits). Models: FITQ checkpoints written by the test itself (q4t_tiny_fitq.h) and the tiny GGUF models of
// bench/qwen4moe (tools/qwen4/make_tiny_gguf.py); without the latter the GGUF half of a case prints
// "skipped: <file> not found" and the run ends with exit code 77: what could run passed, the run is not complete.
//
// How much runs (run_all's level): 0 the cases whose result depends on the kernels; 1 every case; 2 also the
// settings that are not a default, the FITQ shapes below the kernels' tiles, and the long-step probe of `twice` at
// several sizes. The emulation runs level 1 at width 32 and level 0 at the other widths (it is slow, and the host's
// code does not depend on the width); a device runs level 2.
//
// The cases compare runs bit for bit, which says nothing where a device does not give the same rows twice. So on a
// device every model is probed first (the case `twice`): where a model's rows are not reproducible, every case that
// runs that model FAILS with the reason, without being run.
//
// What a run did not test is never counted as passed: a case this platform or this model cannot run is printed and
// counted as skipped with its reason, and a run that tested nothing ends with exit code 77.
#pragma once

#include "gpu/q4a_moe.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_dev_lane.h"
#include "q4_dev_tiers.h"
#include "q4_dev_weights.h"
#include "q4_draft.h"
#include "q4_model.h"
#include "q4_sampler.h"
#include "q4t_tiny_fitq.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#if defined(_WIN32)
#    include <io.h>
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace q4sb {

namespace fs = std::filesystem;

inline int g_fail = 0, g_ok = 0;
inline int g_skip = 0;  // halves of cases left out for want of a model file
inline int g_na   = 0;  // cases this platform or this model cannot run
inline int g_out  = 0;  // cases left out of this run by its level
inline std::vector<std::string> g_na_why;  // the cases not possible here, each with its reason

// thrown by a case that cannot run here (one device where two are needed, a model with no drafter block, ...): the
// case is printed and counted as skipped, never as passed
struct not_possible {
    std::string why;
};
// what the device layer has to add to an error (the emulation keeps the reason of a refused launch); set by the driver
inline std::function<std::string()> g_more;

// a path from UTF-8 text and back (the engine takes its paths as UTF-8)
inline fs::path from_u8(const std::string & s) {
#if defined(__cpp_char8_t)
    return fs::path(std::u8string(s.begin(), s.end()));
#else
    return fs::u8path(s);
#endif
}
inline std::string to_u8(const fs::path & p) {
    const auto s = p.u8string();
    return std::string(s.begin(), s.end());
}

#define SB_CHECK(c, ...)                                               \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fputc('\n', stderr);                                  \
            ++q4sb::g_fail;                                            \
        }                                                              \
    } while (0)

// ---- the environment's switches -------------------------------------------------------------------------------
inline void env_set(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v != nullptr ? v : "");
#else
    if (v != nullptr) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

inline const char * const k_env[] = {
    "MAYA_Q4_GPU_VRAM_MIB",       "MAYA_Q4_GPU_EXPERTS_VRAM",   "MAYA_Q4_GPU_EXPERTS_RAM",       "MAYA_Q4_GPU_KV_RAM",
    "MAYA_Q4_EXPERT_PROFILE",     "MAYA_Q4_EXPERT_PROFILE_OUT", "MAYA_Q4_GPU_EXPERT_TABLES",     "MAYA_Q4_GPU_EXPERT_SWAP",
    "MAYA_Q4_GPU_RAM_EXPERTS",    "MAYA_Q4_GPU_DRAFT_VOCAB",    "MAYA_Q4_GPU_RAM_EXPERTS_STATS", "MAYA_Q4_GPU_KERNELS2",
    "MAYA_Q4_GPU_FITQ_FAST",      "MAYA_Q4_GPU_EXPERT_LEND",    "MAYA_Q4_GPU_EXPERT_LEND_CHECK", "MAYA_Q4_GPU_UBATCH",
};

inline void env_clear() {
    for (const char * e : k_env) {
        env_set(e, nullptr);
    }
}

// the switches of one start: set for the scope, everything cleared after it
struct env_scope {
    env_scope(std::initializer_list<std::pair<const char *, const char *>> kv) {
        env_clear();
        for (const auto & p : kv) {
            env_set(p.first, p.second);
        }
    }
    ~env_scope() { env_clear(); }
    env_scope(const env_scope &)             = delete;
    env_scope & operator=(const env_scope &) = delete;
};

// What the engine writes to stderr while the scope lives (its end-of-run line is the only place the number of
// swaps is told); the text is passed on to stderr when the capture ends.
struct stderr_capture {
    fs::path file;
    int      saved = -1;
    explicit stderr_capture(const fs::path & f) : file(f) {
        std::fflush(stderr);
#if defined(_WIN32)
        saved        = _dup(2);
        const int fd = _open(file.string().c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC, 0600);
        if (fd >= 0) {
            _dup2(fd, 2);
            _close(fd);
        }
#else
        saved        = dup(2);
        const int fd = open(file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) {
            dup2(fd, 2);
            close(fd);
        }
#endif
    }
    std::string end() {
        if (saved < 0) {
            return std::string();
        }
        std::fflush(stderr);
#if defined(_WIN32)
        _dup2(saved, 2);
        _close(saved);
#else
        dup2(saved, 2);
        close(saved);
#endif
        saved = -1;
        std::ifstream     f(file, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::fputs(text.c_str(), stderr);
        return text;
    }
    ~stderr_capture() { end(); }
};

// the number before " swaps" in the engine's end-of-run line; -1 when the line is not there
inline long long swaps_in(const std::string & text) {
    const size_t at = text.rfind(" swaps");
    if (at == std::string::npos) {
        return -1;
    }
    size_t b = at;
    while (b > 0 && text[b - 1] >= '0' && text[b - 1] <= '9') {
        --b;
    }
    return b == at ? -1 : std::atoll(text.substr(b, at - b).c_str());
}

// the number before " stagings" in the same line (experts staged in lent VRAM since the start); -1: no line
inline long long stagings_in(const std::string & text) {
    const size_t at = text.rfind(" stagings");
    if (at == std::string::npos) {
        return -1;
    }
    size_t b = at;
    while (b > 0 && text[b - 1] >= '0' && text[b - 1] <= '9') {
        --b;
    }
    return b == at ? -1 : std::atoll(text.substr(b, at - b).c_str());
}

// ---- the models -----------------------------------------------------------------------------------------------
struct setup {
    fs::path    tmp;                           // the run's scratch folder (removed at the end)
    std::string gguf_dir  = "bench/qwen4moe";  // the tiny GGUF models
    std::string gguf_unit = "q4tiny-full";     // for the cases on the tiers alone (eight layers, F32)
    std::string gguf_run  = "q4tiny-fp8";      // for the cases that run the model (four layers, BF16)
    std::string only;                          // run this case only (empty: all)
    int         n_dev = 1;                     // devices the linked backend has
    int         level = 1;                     // 0: the cases whose result depends on the kernels; 1: every case;
                                               // 2: also the settings that are not a default (slow when emulated)
};

struct tiny {
    std::string                name;
    std::unique_ptr<q4::model> m;
    bool                       fitq = false;
    // whether this device gives the same rows twice for a step of more than eight inputs of this model
    // (chunk_rows_stable): 0 not looked at, 1 yes, 2 no (and where)
    mutable int                probed = 0;
    mutable std::string        unstable_at;
};



inline tiny load_fitq(const setup & s, int64_t n_layers = 4, int64_t n_embd = 64, int64_t n_ff = 64,
                      int64_t idx_dim = 16) {
    tiny t;
    t.name = "tiny FITQ (" + std::to_string(n_layers) + " layers, width " + std::to_string(n_embd) + ", experts " +
             std::to_string(n_ff) + (idx_dim != 16 ? ", indexer " + std::to_string(idx_dim) : std::string()) + ")";
    t.fitq = true;
    q4t::tiny_fitq_opts o;
    o.n_layers = n_layers;
    o.n_embd   = n_embd;
    o.n_ff     = n_ff;
    o.idx_dim  = idx_dim;
    t.m        = q4::model::load(q4t::make_tiny_fitq(s.tmp / ("fitq" + std::to_string(n_layers) + "-" +
                                                              std::to_string(n_embd) + "-" + std::to_string(n_ff) + "-" +
                                                              std::to_string(idx_dim)), o));
    return t;
}

// the tiny GGUF model, or nothing with the line that says why (counted as skipped)
inline tiny load_gguf(const setup & s, const std::string & name, const char * what) {
    tiny              t;
    const std::string path = s.gguf_dir + "/" + name + ".gguf";
    if (!fs::exists(from_u8(path))) {
        std::printf("  %s, GGUF: skipped: %s not found\n", what, path.c_str());
        ++g_skip;
        return t;
    }
    t.name = name;
    t.m    = q4::model::load(path);
    return t;
}

inline std::vector<int32_t> tokens(int n, uint32_t vocab, uint32_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             x = seed * 2654435761ull + 12345;
    for (int i = 0; i < n; ++i) {
        x             = x * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) ((x >> 33) % vocab);
    }
    return t;
}

inline int32_t argmax(const float * r, int64_t V) {
    int32_t a = 0;
    for (int64_t i = 1; i < V; ++i) {
        a = r[i] > r[a] ? (int32_t) i : a;
    }
    return a;
}

inline bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// How many different tokens the rows of a run point at. A run whose rows all point at one or two tokens (a model
// answering with a loop) agrees with any other run of the same loop and proves nothing, so such a run is a failure
// wherever runs are compared (not_a_loop).
inline int distinct_top(const std::vector<float> & rows, int64_t V) {
    std::vector<int32_t> top;
    for (size_t r = 0; (r + 1) * (size_t) V <= rows.size(); ++r) {
        top.push_back(argmax(rows.data() + r * (size_t) V, V));
    }
    std::sort(top.begin(), top.end());
    return (int) (std::unique(top.begin(), top.end()) - top.begin());
}

inline int distinct(std::vector<int32_t> t) {
    std::sort(t.begin(), t.end());
    return (int) (std::unique(t.begin(), t.end()) - t.begin());
}

inline void not_a_loop(const char * what, const std::vector<float> & rows, int64_t V) {
    const size_t n = rows.size() / (size_t) V;
    const int    d = distinct_top(rows, V);
    SB_CHECK(n < 4 || d >= 3, "%s: the %zu rows of the run point at %d different tokens: a run that repeats one or two "
             "tokens proves nothing", what, n, d);
}

// the first row (of V floats) where two runs differ; -1: none
inline long long first_diff(const std::vector<float> & a, const std::vector<float> & b, int64_t V) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            return (long long) (i / (size_t) V);
        }
    }
    return a.size() == b.size() ? -1 : (long long) (n / (size_t) V);
}

struct start {
    bool        repeatable = false;
    bool        mtp        = false;
    std::string cal_file;
    int64_t     n_ctx    = 256;
    uint32_t    n_ubatch = 64;
};

inline std::unique_ptr<q4::backend> make(const q4::model & m, const start & st) {
    q4::gpu_backend_options go;
    go.n_ctx        = st.n_ctx;
    go.n_seq_max    = 2;
    go.n_ubatch     = st.n_ubatch;
    go.kv_type      = "f16";
    go.repeatable   = st.repeatable;
    go.mtp          = st.mtp;
    go.lane_threads = 2;
    go.devices      = {0};
    go.cal_file     = st.cal_file;
    go.cal_model    = "tiny";
    go.cal_engine   = "test";
    return q4::make_gpu_backend(m, go);
}

inline std::vector<float> append(q4::backend & b, int32_t s, const std::vector<int32_t> & tok, q4::logits_mode mode) {
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    std::vector<float> out;
    o.logits     = mode;
    o.logits_out = &out;
    b.append(s, in, o);
    return out;
}

// One run: the prompt in one step of more than eight inputs (a row for each), greedy decode steps, then one step of
// four inputs (a verify window's size).
struct run_out {
    std::vector<float>   rows;
    std::vector<int32_t> toks;
    std::vector<uint8_t> state;   // the sequence's state record after the run
    std::vector<int32_t> drafts;  // with the drafter block: what it drafts after the run
    std::vector<float>   draft_p;
    std::string          desc;
};

inline run_out run(q4::backend & b, const std::vector<int32_t> & p, int n_dec, int64_t V, bool with_state = false,
                   bool window = true) {
    run_out       o;
    const int32_t s = b.seq_new();
    o.rows          = append(b, s, p, q4::logits_mode::all);
    int32_t t       = argmax(o.rows.data() + o.rows.size() - (size_t) V, V);
    for (int k = 0; k < n_dec; ++k) {
        o.toks.push_back(t);
        const std::vector<float> r = append(b, s, {t}, q4::logits_mode::last);
        o.rows.insert(o.rows.end(), r.begin(), r.end());
        t = argmax(r.data(), V);
    }
    if (window) {
        std::vector<int32_t> four = {t, p[0], p[1], p[2]};
        const std::vector<float> r = append(b, s, four, q4::logits_mode::all);
        o.rows.insert(o.rows.end(), r.begin(), r.end());
        t = argmax(r.data() + r.size() - (size_t) V, V);
        o.toks.push_back(t);
    }
    if (with_state) {
        if (b.info().mtp) {
            b.draft_p(s, t, 4, 0.0f, o.drafts, o.draft_p);
        }
        b.seq_write(s, o.state);
    }
    o.desc = b.info().description;
    b.seq_free(s);
    not_a_loop("a run", o.rows, V);
    return o;
}

// a profile file as a map (layer, expert) -> count, and its header; false when it is not a profile
struct profile {
    uint64_t                                         layers = 0, experts = 0;
    std::map<std::pair<uint64_t, uint64_t>, uint64_t> c;
    uint64_t total() const {
        uint64_t n = 0;
        for (const auto & kv : c) {
            n += kv.second;
        }
        return n;
    }
};

inline bool read_profile(const fs::path & path, profile & out) {
    out = profile();
    std::ifstream f(path, std::ios::binary);
    std::string   tag;
    if (!f || !(f >> tag >> out.layers >> out.experts) || tag != "q4-expert-profile") {
        return false;
    }
    uint64_t il = 0, e = 0, c = 0;
    while (f >> il >> e >> c) {
        out.c[{il, e}] = c;
    }
    return true;
}

inline std::vector<uint8_t> file_bytes(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---- the tiers alone: a plan with part of the routed experts in VRAM, uploaded, and its tiers -----------------
struct rig {
    std::unique_ptr<q4_dev_ops>      ops;
    q4w_plan                         plan;
    std::unique_ptr<q4_expert_tiers> tiers;
    const q4::model &                m;
    uint32_t                         ne = 0, np = 0;
    int64_t                          k0 = 1;

    // vram_pct of the routed experts' bytes in VRAM, the others in RAM (below zero: what a device of cap_bytes
    // holds); n_dev devices with `counts` layers each
    rig(const q4::model & model, int vram_pct, bool mtp, const std::string & prof = std::string(),
        const std::vector<int> & counts = {}, uint64_t cap_bytes = 0) : m(model) {
        q4::gpu_backend_options go;
        if (counts.empty()) {
            go.devices = {0};
        }
        ops = q4::make_gpu_dev_ops(go);
        q4w_options wo;
        wo.embd    = 0;
        wo.mtp     = mtp;
        wo.backend = ops->info(0).backend;
        q4_mem_need need;
        need.fixed = 1 << 20;
        need.n_ctx = 512;
        need.t_cap = 8;
        q4_mem_knobs kn;
        kn.experts_vram_pct = vram_pct;
        kn.experts_ram_pct  = 100;
        kn.profile          = prof;
        kn.vram_cap         = cap_bytes;
        std::vector<uint32_t> hot;
        if (counts.empty()) {
            hot = q4_mem_plan(m, wo, ops->info(0), 0, 0, need, kn, plan).hot;
        } else {
            wo.layer_counts = counts;
            std::vector<q4_dev_info> dis;
            for (size_t d = 0; d < counts.size(); ++d) {
                dis.push_back(ops->info((int) d));
            }
            hot = q4_mem_plan_multi(m, wo, dis, 0, 0, std::vector<q4_mem_need>(counts.size(), need), kn, plan).hot;
        }
        q4w_upload(*ops, plan);
        tiers.reset(new q4_expert_tiers(*ops, plan, 8, hot, 1));
        ne = m.hp().n_expert;
        np = plan.n_planned;
        k0 = m.hp().n_expert_used.empty() ? 1 : (int64_t) m.hp().n_expert_used[0];
    }
    ~rig() {
        tiers.reset();
        try {
            q4w_release(*ops, plan);
        } catch (...) {
        }
    }
    q4_launch L(int il) const { return q4_launch{plan.layer_dev[(size_t) il], q4_queue_compute}; }
    q4w_tier  tier(int il, uint32_t e) const { return tiers->tier(il, (int64_t) e); }
    std::vector<q4w_tier> all_tiers() const {
        std::vector<q4w_tier> t;
        for (uint32_t il = 0; il < np; ++il) {
            for (uint32_t e = 0; e < ne; ++e) {
                t.push_back(tier((int) il, e));
            }
        }
        return t;
    }
    // the expert tensors of layer il that are read through a table
    std::vector<const q4w_tensor *> tabs(int il) const {
        std::vector<const q4w_tensor *> v;
        for (const q4w_tensor & x : plan.tensors) {
            if (x.experts && x.slots && x.layer == il && x.dtable != nullptr) {
                v.push_back(&x);
            }
        }
        return v;
    }
    bool same_sizes(int ia, uint32_t a, int ib, uint32_t b) const {
        const auto ta = tabs(ia), tb = tabs(ib);
        if (ta.size() != tb.size() || ta.empty()) {
            return false;
        }
        for (size_t k = 0; k < ta.size(); ++k) {
            if (ta[k]->dev != tb[k]->dev || ta[k]->expert_size(a) != tb[k]->expert_size(b)) {
                return false;
            }
        }
        return true;
    }
};

// Every table entry is where the tiers say the expert is, and the bytes there are the file's bytes of that expert;
// the second table of a FITQ tensor is the first with the RAM-held experts' entries empty. Returns the faults found.
inline int check_tables(rig & r, const char * what) {
    int                  bad = 0;
    std::vector<uint8_t> buf;
    for (const q4w_tensor & x : r.plan.tensors) {
        if (!x.experts || !x.slots || x.layer < 0 || x.dtable == nullptr) {
            continue;
        }
        const q4_launch              l{x.dev, q4_queue_compute};
        std::vector<const uint8_t *> tab(r.ne, nullptr), lane(r.ne, nullptr);
        r.ops->copy(l, tab.data(), x.dtable, r.ne * sizeof(const uint8_t *));
        if (x.lane_dtable != nullptr) {
            r.ops->copy(l, lane.data(), x.lane_dtable, r.ne * sizeof(const uint8_t *));
        }
        for (uint32_t e = 0; e < r.ne; ++e) {
            const q4w_tier t = r.tier(x.layer, e);
            if (t == q4w_tier::file) {
                continue;
            }
            const uint8_t * a       = r.tiers->expert(x.dtable, e);
            const uint64_t  sz      = x.expert_size(e);
            const bool      unp_ram = t == q4w_tier::ram && r.tiers->has_unpinned();
            int             f       = tab[e] != (unp_ram ? nullptr : a) ? 1 : 0;
            if (x.lane_dtable != nullptr) {
                f += lane[e] != (t == q4w_tier::ram ? nullptr : a) ? 1 : 0;
            }
            if (t == q4w_tier::ram) {  // pinned host memory: read in place
                f += std::memcmp(a, x.expert_host_src(e), (size_t) sz) != 0 ? 1 : 0;
            } else {
                buf.resize((size_t) sz);
                r.ops->copy(l, buf.data(), a, (size_t) sz);
                f += std::memcmp(buf.data(), x.expert_host_src(e), (size_t) sz) != 0 ? 1 : 0;
            }
            if (f != 0 && bad < 4) {
                std::fprintf(stderr, "  %s: layer %d expert %u (%s) of %s: table entry or bytes are wrong\n", what,
                             x.layer, e, q4w_tier_name(t), x.t != nullptr ? x.t->name.c_str() : "?");
            }
            bad += f;
        }
    }
    r.ops->sync(q4_launch{0, q4_queue_compute});
    return bad;
}

// ---- twice ----------------------------------------------------------------------------------------------------
// A step of more than eight inputs, the same inputs again on the same backend and on a new one: the same rows?
// On a device: steps of 12, 24, 33 and 60 inputs, three times each, with every expert in VRAM and with half of them
// in RAM. Under the emulation one step of 12 (it is slow, and has no timing to depend on).
inline bool chunk_rows_stable(const setup & s, const tiny & t, std::string & where) {
    const int64_t          V    = t.m->hp().n_vocab;
    const std::vector<int> lens = s.level >= 2 ? std::vector<int>{12, 24, 33, 60} : std::vector<int>{12};
    const int              reps = s.level >= 2 ? 3 : 1;
    bool ok = true;
    for (int half = 0; half < (s.level >= 2 ? 2 : 1) && ok; ++half) {
        for (size_t li = 0; li < lens.size() && ok; ++li) {
            const std::vector<int32_t> p = tokens(lens[li], (uint32_t) V, 71 + (uint32_t) lens[li]);
            for (int r = 0; r < reps && ok; ++r) {
                std::vector<float> a1, a2, b1;
                for (int k = 0; k < 2; ++k) {
                    env_scope e({{"MAYA_Q4_GPU_RAM_EXPERTS", t.fitq ? "gpu" : nullptr},
                                 {"MAYA_Q4_GPU_EXPERTS_VRAM", half ? "50" : nullptr},
                                 {"MAYA_Q4_GPU_EXPERT_SWAP", "off"}});
                    auto          b  = make(*t.m, start());
                    const int32_t sq = b->seq_new();
                    (k == 0 ? a1 : b1) = append(*b, sq, p, q4::logits_mode::all);
                    if (k == 0) {
                        b->seq_clear(sq);
                        a2 = append(*b, sq, p, q4::logits_mode::all);
                    }
                    b->seq_free(sq);
                }
                not_a_loop("a step of the probe", a1, V);
                const long long d1 = first_diff(a1, a2, V), d2 = first_diff(a1, b1, V);
                if (d1 >= 0 || d2 >= 0) {
                    where = "a step of " + std::to_string(lens[li]) + " inputs, " +
                            (half ? "half of the routed experts in RAM" : "every expert in VRAM") + ": " +
                            (d1 >= 0 ? "the same backend gives other rows the second time, first at row " + std::to_string(d1)
                                     : "a new backend gives other rows, first at row " + std::to_string(d2));
                    ok = false;
                }
            }
        }
    }
    return ok;
}

inline void probe(const setup & s, const tiny & t) {
    if (t.probed == 0 && t.m) {
        t.probed = chunk_rows_stable(s, t, t.unstable_at) ? 1 : 2;
    }
}

// how far the rows y are from the rows r: ||y - r|| / ||r||
inline double rel_dist(const std::vector<float> & y, const std::vector<float> & r) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < r.size() && i < y.size(); ++i) {
        d2 += ((double) y[i] - r[i]) * ((double) y[i] - r[i]);
        r2 += (double) r[i] * r[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

// The rows of a long step on the fast path stay near the exact path's rows for the same inputs: whatever a fast
// kernel does with a shape (takes it, or leaves it to the general path), it must not compute something else. The
// bar is wide (these models have random weights, which amplify rounding); rows from unwritten memory are far past it.
constexpr double k_fast_bar = 0.35;

inline void case_twice(const setup & s, const tiny & t) {
    probe(s, t);
    SB_CHECK(t.probed == 1, "%s twice: %s", t.name.c_str(), t.unstable_at.c_str());
    const int64_t V = t.m->hp().n_vocab;
    double        worst = 0.0;
    for (int len : s.level >= 2 ? std::vector<int>{12, 33} : std::vector<int>{12}) {
        const std::vector<int32_t> p = tokens(len, (uint32_t) V, 71 + (uint32_t) len);
        std::vector<float>         rows[2];
        for (int exact = 0; exact < 2; ++exact) {
            env_scope e({{"MAYA_Q4_GPU_RAM_EXPERTS", t.fitq && !exact ? "gpu" : nullptr}});
            start     st;
            st.repeatable = exact != 0;
            auto          b  = make(*t.m, st);
            const int32_t sq = b->seq_new();
            rows[exact]      = append(*b, sq, p, q4::logits_mode::all);
            b->seq_free(sq);
        }
        const double d = rel_dist(rows[0], rows[1]);
        worst          = std::max(worst, d);
        SB_CHECK(d <= k_fast_bar, "%s twice: a step of %d inputs on the fast path is %.3g away from the exact path "
                 "(bar %.2f): the fast path computes something else", t.name.c_str(), len, d, k_fast_bar);
    }
    std::printf("  twice, %s: done (fast against exact: %.3g)\n", t.name.c_str(), worst);
}

// ---- counts ---------------------------------------------------------------------------------------------------
inline void case_counts(const setup & s, const tiny & t) {
    const fs::path        path = s.tmp / ("counts-" + std::string(t.fitq ? "fitq" : "gguf") + ".bin");
    std::vector<uint64_t> want;
    uint32_t              np = 0, ne = 0;
    uint64_t              v_want = 0, o_want = 0;
    {
        rig r(*t.m, 50, false);
        np = r.np;
        ne = r.ne;
        want.assign((size_t) np * ne, 0);
        SB_CHECK(r.tiers->n_ram() > 0 && r.tiers->n_vram() > 0, "%s counts: the plan keeps %u experts in VRAM and %u in RAM",
                 t.name.c_str(), r.tiers->n_vram(), r.tiers->n_ram());
        uint64_t x = 99;
        auto     rnd = [&x]() {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            return (uint32_t) (x >> 33);
        };
        // a pick log as a step leaves it: rows of k0 ids, rows no step wrote hold the fill, and ids a kernel never
        // writes are not picks. The last two experts of every layer stay out of the random picks: one is picked
        // exactly once below, the other never (a profile must keep a count of one and has no line for a count of none)
        const uint32_t ne_rnd = ne > 4 ? ne - 2 : ne;
        for (int round = 0; round < 6; ++round) {
            for (uint32_t il = 0; il < np; ++il) {
                std::vector<int32_t> log((size_t) (q4_sel_log_rows * r.k0), -1);
                const int            written = 1 + (int) (rnd() % q4_sel_log_rows);
                for (int row = 0; row < written; ++row) {
                    for (int64_t j = 0; j < r.k0; ++j) {
                        const int32_t e = (int32_t) (rnd() % ne_rnd);
                        log[(size_t) (row * r.k0 + j)] = e;
                        ++want[(size_t) il * ne + (size_t) e];
                        ++(r.tier((int) il, (uint32_t) e) == q4w_tier::vram ? v_want : o_want);
                    }
                }
                if (round == 0 && written < q4_sel_log_rows) {
                    log[(size_t) (written * r.k0)] = (int32_t) ne;  // an id past the experts in an unwritten row
                }
                r.tiers->note_picks((int) il, log.data(), (int64_t) log.size());
            }
        }
        // a prompt chunk's picks arrive as counts by expert; a negative or zero entry is no pick
        for (uint32_t il = 0; il < np; ++il) {
            std::vector<int32_t> cnt(ne, 0);
            for (uint32_t e = 0; e < ne_rnd; ++e) {
                cnt[e] = (int32_t) (rnd() % 5) - 1;
                if (cnt[e] > 0) {
                    want[(size_t) il * ne + e] += (uint64_t) cnt[e];
                    (r.tier((int) il, e) == q4w_tier::vram ? v_want : o_want) += (uint64_t) cnt[e];
                }
            }
            r.tiers->note_counts((int) il, cnt.data(), (int64_t) ne);
        }
        const int32_t one = 0;
        r.tiers->note_picks(-1, &one, 1);  // a layer that is not planned counts nothing
        r.tiers->note_picks((int) np, &one, 1);
        for (uint32_t il = 0; il < np && ne_rnd < ne; ++il) {  // the expert picked exactly once
            const int32_t last = (int32_t) ne - 1;
            r.tiers->note_picks((int) il, &last, 1);
            ++want[(size_t) il * ne + (size_t) last];
            ++(r.tier((int) il, (uint32_t) last) == q4w_tier::vram ? v_want : o_want);
        }
        SB_CHECK(r.tiers->counts() == want, "%s counts: the routing counts are not the picks of the log", t.name.c_str());
        SB_CHECK(r.tiers->picks_vram() == v_want && r.tiers->picks_other() == o_want,
                 "%s counts: picks from VRAM %llu (want %llu), from elsewhere %llu (want %llu)", t.name.c_str(),
                 (unsigned long long) r.tiers->picks_vram(), (unsigned long long) v_want,
                 (unsigned long long) r.tiers->picks_other(), (unsigned long long) o_want);
        r.tiers->profile_out = path.string();
    }
    // the profile written at close is the counts
    profile p;
    SB_CHECK(read_profile(path, p), "%s counts: no profile written at close", t.name.c_str());
    SB_CHECK(p.layers == np && p.experts == ne, "%s counts: the profile is for %llu layers of %llu experts",
             t.name.c_str(), (unsigned long long) p.layers, (unsigned long long) p.experts);
    int bad = 0;
    for (uint32_t il = 0; il < np; ++il) {
        for (uint32_t e = 0; e < ne; ++e) {
            const auto     it  = p.c.find({il, e});
            const uint64_t got = it == p.c.end() ? 0 : it->second;
            bad += got != want[(size_t) il * ne + e] ? 1 : 0;
        }
    }
    SB_CHECK(bad == 0, "%s counts: %d counts of the profile differ from the picks", t.name.c_str(), bad);
    SB_CHECK(ne <= 4 || (p.c.count({0, ne - 1}) == 1 && p.c.count({0, ne - 2}) == 0),
             "%s counts: the profile must hold the expert picked once and no line for the expert never picked", t.name.c_str());
    // read back: count descending, ties in index order (expert-major)
    const std::vector<uint32_t> hot = q4_expert_hot_order(path.string(), np, ne);
    std::vector<uint32_t>       ref;
    for (uint32_t e = 0; e < ne; ++e) {
        for (uint32_t il = 0; il < np; ++il) {
            ref.push_back(il * ne + e);
        }
    }
    std::stable_sort(ref.begin(), ref.end(), [&want](uint32_t a, uint32_t b) { return want[a] > want[b]; });
    SB_CHECK(hot == ref, "%s counts: the hot order read from the profile is not the counts' order", t.name.c_str());
    {
        // a plan made from the profile keeps the most used experts in VRAM: no expert in RAM is hotter than one of
        // its own sizes that is in VRAM (GGUF: any; FITQ: its sizes), and a start that goes on adds at half weight
        rig r(*t.m, 50, false, path.string());
        int inv = 0;
        for (uint32_t il = 0; il < np && !t.fitq; ++il) {
            for (uint32_t a = 0; a < ne; ++a) {
                for (uint32_t il2 = 0; il2 < np; ++il2) {
                    for (uint32_t b = 0; b < ne; ++b) {
                        inv += r.tier((int) il, a) == q4w_tier::ram && r.tier((int) il2, b) == q4w_tier::vram &&
                                       want[(size_t) il * ne + a] > want[(size_t) il2 * ne + b]
                                   ? 1
                                   : 0;
                    }
                }
            }
        }
        SB_CHECK(inv == 0, "%s counts: %d pairs where an expert left in RAM is more used than one in VRAM", t.name.c_str(),
                 inv);
        r.tiers->seed_counts(path.string());
        int half = 0;
        for (size_t x = 0; x < want.size(); ++x) {
            half += r.tiers->counts()[x] != want[x] / 2 ? 1 : 0;
        }
        SB_CHECK(half == 0, "%s counts: %d counts of a start that goes on are not half of the profile's", t.name.c_str(),
                 half);
    }
    std::printf("  counts, %s: ok\n", t.name.c_str());
}

inline bool find_pair(const rig & r, int & il, uint32_t & a);

// ---- a capped card ---------------------------------------------------------------------------------------------
// A device that holds about half of the routed experts (a cap in bytes, as MAYA_Q4_GPU_VRAM_MIB sets one): with a
// profile whose use runs against the file order, the plan keeps the most used experts in VRAM; a swap works there.
inline void case_capped(const setup & s, const tiny & t) {
    const char *   n = t.name.c_str();
    const uint32_t ne = t.m->hp().n_expert, np = t.m->hp().n_layer;
    uint64_t       total = 0, experts = 0;
    {
        q4w_options wo;
        wo.embd          = 0;
        const q4w_plan p = q4w_make_plan(*t.m, wo);
        for (uint64_t x : p.dev_bytes) {
            total += x;
        }
        for (const q4w_tensor & x : p.tensors) {
            experts += x.experts ? x.bytes : 0;
        }
    }
    const uint64_t cap = (1ull << 20) + total - experts / 2;  // (the rig asks for 1 MiB besides the weights)
    // use against the file order: the higher the expert's index, the more it is used
    std::vector<uint64_t> use((size_t) np * ne, 0);
    for (uint32_t il = 0; il < np; ++il) {
        for (uint32_t e = 0; e < ne; ++e) {
            use[(size_t) il * ne + e] = 1 + (uint64_t) e * 10 + il;
        }
    }
    const fs::path path = s.tmp / ("capped-" + std::string(t.fitq ? "fitq" : "gguf") + ".bin");
    q4_expert_profile_write(path.string(), np, ne, use);
    {
        rig r(*t.m, -1, false, std::string(), {}, cap);  // no profile: by position
        SB_CHECK(r.tiers->n_ram() > 0 && r.tiers->n_vram() > 0, "%s capped: the cap leaves %u experts in VRAM and %u in RAM",
                 n, r.tiers->n_vram(), r.tiers->n_ram());
        SB_CHECK(r.tier(0, 0) == q4w_tier::vram && r.tier((int) np - 1, ne - 1) == q4w_tier::ram,
                 "%s capped: without a profile the first expert is in %s and the last in %s", n, q4w_tier_name(r.tier(0, 0)),
                 q4w_tier_name(r.tier((int) np - 1, ne - 1)));
    }
    rig r(*t.m, -1, false, path.string(), {}, cap);
    SB_CHECK(r.tiers->n_ram() > 0 && r.tiers->n_vram() > 0, "%s capped: with a profile the cap leaves %u experts in VRAM and "
             "%u in RAM", n, r.tiers->n_vram(), r.tiers->n_ram());
    SB_CHECK(r.tier((int) np - 1, ne - 1) == q4w_tier::vram && r.tier(0, 0) == q4w_tier::ram,
             "%s capped: with a profile the most used expert is in %s and the least used in %s", n,
             q4w_tier_name(r.tier((int) np - 1, ne - 1)), q4w_tier_name(r.tier(0, 0)));
    int inv = 0;  // no expert left in RAM is more used than one of its sizes that is in VRAM
    for (uint32_t il = 0; il < np; ++il) {
        for (uint32_t a = 0; a < ne; ++a) {
            for (uint32_t il2 = 0; il2 < np; ++il2) {
                for (uint32_t b = 0; b < ne; ++b) {
                    inv += r.tier((int) il, a) == q4w_tier::ram && r.tier((int) il2, b) == q4w_tier::vram &&
                                   use[(size_t) il * ne + a] > use[(size_t) il2 * ne + b] && r.same_sizes((int) il, a, (int) il2, b)
                               ? 1
                               : 0;
                }
            }
        }
    }
    SB_CHECK(inv == 0, "%s capped: %d pairs where an expert left in RAM is more used than one of its sizes in VRAM", n, inv);
    int      il = -1;
    uint32_t a  = 0;
    if (find_pair(r, il, a)) {
        std::vector<int32_t> hot(200, (int32_t) a);
        r.tiers->note_picks(il, hot.data(), (int64_t) hot.size());
        SB_CHECK(r.tiers->rebalance(r.L(il), il, hot.data(), (int64_t) hot.size(), 1.0) == 1 && r.tier(il, a) == q4w_tier::vram,
                 "%s capped: a hot expert did not move into VRAM", n);
    }
    SB_CHECK(check_tables(r, "under the cap") == 0, "%s capped: wrong tables under the cap", n);
    std::printf("  capped, %s: done (%u in VRAM, %u in RAM)\n", n, r.tiers->n_vram(), r.tiers->n_ram());
}

// ---- exact mode under a VRAM cap and multi-chunk prompts ------------------------------------------------------
// Emulation-only wrapper that turns host_pinned copies into checked asynchronous reads: if host code modifies a
// pinned source buffer before an event recorded after copy() completes (or the stream syncs), hazards increments.
class async_pin_ops final : public q4_dev_ops, public q4_dev_fb {
  public:
    async_pin_ops(std::unique_ptr<q4_dev_ops> inner, uint64_t * pinned_copies, uint64_t * hazards) :
        in_(std::move(inner)), fb_(dynamic_cast<q4_dev_fb *>(in_.get())), pinned_copies_(pinned_copies),
        hazards_(hazards) {}

    int         n_devices() const override { return in_->n_devices(); }
    q4_dev_info info(int dev) const override {
        q4_dev_info di = in_->info(dev);
        if (di.backend == "emu") {
            di.backend = "emu-async";  // enable host_pinned step records in dev_backend
        }
        return di;
    }

    void * alloc(int dev, size_t bytes, q4_mem kind) override {
        void * p = in_->alloc(dev, bytes, kind);
        if (p != nullptr) {
            allocs_.push_back(alloc_rec{reinterpret_cast<uintptr_t>(p), bytes, kind});
        }
        return p;
    }

    void release(int dev, void * p, q4_mem kind) override {
        if (p != nullptr) {
            check_pending();
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            size_t          sz   = 0;
            for (size_t i = 0; i < allocs_.size(); ++i) {
                if (allocs_[i].base == addr) {
                    sz = allocs_[i].size;
                    allocs_.erase(allocs_.begin() + (ptrdiff_t) i);
                    break;
                }
            }
            if (kind == q4_mem::host_pinned && sz > 0) {
                pending_.erase(std::remove_if(pending_.begin(), pending_.end(), [&](const pend_rec & r) {
                                   return r.src >= addr && r.src < addr + sz;
                               }),
                               pending_.end());
            }
        }
        in_->release(dev, p, kind);
    }

    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override {
        check_pending();
        const bool src_pin   = is_kind(src, n, q4_mem::host_pinned);
        const bool src_alloc = is_any_alloc(src, n);
        const bool dst_alloc = is_any_alloc(dst, n);
        if (src_pin && n > 0) {
            pend_rec r;
            r.seq   = ++seq_;
            r.dev   = l.dev;
            r.queue = l.queue;
            r.src   = reinterpret_cast<uintptr_t>(src);
            r.snap.assign(static_cast<const uint8_t *>(src), static_cast<const uint8_t *>(src) + n);
            pending_.push_back(std::move(r));
            if (pinned_copies_ != nullptr) {
                ++(*pinned_copies_);
            }
        }
        in_->copy(l, dst, src, n);
        if (!src_alloc || !dst_alloc) {
            // Copies to or from pageable host memory are synchronous on l.
            clear_queue(l.dev, l.queue, seq_);
        }
    }

    void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) override {
        check_pending();
        in_->copy_peer(dst_dev, dst, src_dev, src, n);
    }

    void fill(const q4_launch & l, void * dst, int byte, size_t n) override {
        check_pending();
        in_->fill(l, dst, byte, n);
    }

    int event_record(const q4_launch & l) override {
        check_pending();
        const int ev = in_->event_record(l);
        ev_map_[ev]  = ev_rec{l.dev, l.queue, seq_};
        return ev;
    }

    void event_wait(const q4_launch & l, int ev) override {
        check_pending();
        in_->event_wait(l, ev);
    }

    bool event_done(int ev) override {
        check_pending();
        const bool done = in_->event_done(ev);
        if (done) {
            const auto it = ev_map_.find(ev);
            if (it != ev_map_.end()) {
                clear_queue(it->second.dev, it->second.queue, it->second.seq);
            }
        }
        return done;
    }

    void event_free(int ev) override {
        ev_map_.erase(ev);
        in_->event_free(ev);
    }

    void sync(const q4_launch & l) override {
        check_pending();
        in_->sync(l);
        clear_queue(l.dev, l.queue, seq_);
    }

    void graph_begin(const q4_launch & l) override { in_->graph_begin(l); }
    int  graph_end(const q4_launch & l) override { return in_->graph_end(l); }
    void graph_launch(const q4_launch & l, int g) override {
        check_pending();
        in_->graph_launch(l, g);
    }
    void graph_free(int g) override { in_->graph_free(g); }

#define Q4SB_FWD_OP(name, arg)                                       \
    void name(const q4_launch & l, const arg & a) override {         \
        check_pending();                                             \
        in_->name(l, a);                                             \
    }
    Q4_DEV_FAMILIES(Q4SB_FWD_OP)
#undef Q4SB_FWD_OP

    void     fb(const q4_launch & l, const q4a_fb & a) override {
        check_pending();
        fb_->fb(l, a);
    }
    void     set_fast(bool on) override { fb_->set_fast(on); }
    void     set_prompt_fast(bool on) override { fb_->set_prompt_fast(on); }
    void     set_verify_window(bool on) override { fb_->set_verify_window(on); }
    void     set_fast_class(uint32_t cls) override { fb_->set_fast_class(cls); }
    void     set_kernels2(bool on) override { fb_->set_kernels2(on); }
    uint64_t kernels2_launches() const override { return fb_->kernels2_launches(); }
    void     reserve_fast(int dev, uint64_t floats) override { fb_->reserve_fast(dev, floats); }
    void     reserve_tc(int dev, const q4_tc_budget & b) override { fb_->reserve_tc(dev, b); }
    void     reserve_fitq(int dev, uint64_t floats) override { fb_->reserve_fitq(dev, floats); }

  private:
    struct alloc_rec {
        uintptr_t base = 0;
        size_t    size = 0;
        q4_mem    kind = q4_mem::device;
    };
    struct pend_rec {
        uint64_t             seq     = 0;
        int                  dev     = 0;
        int                  queue   = 0;
        uintptr_t            src     = 0;
        std::vector<uint8_t> snap;
        bool                 flagged = false;
    };
    struct ev_rec {
        int      dev   = 0;
        int      queue = 0;
        uint64_t seq   = 0;
    };

    bool is_kind(const void * p, size_t n, q4_mem kind) const {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (const alloc_rec & r : allocs_) {
            if (r.kind == kind && a >= r.base && a + n <= r.base + r.size) {
                return true;
            }
        }
        return false;
    }
    bool is_any_alloc(const void * p, size_t n) const {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (const alloc_rec & r : allocs_) {
            if (a >= r.base && a + n <= r.base + r.size) {
                return true;
            }
        }
        return false;
    }
    void check_pending() {
        for (pend_rec & r : pending_) {
            if (r.flagged) {
                continue;
            }
            const uint8_t * cur = reinterpret_cast<const uint8_t *>(r.src);
            if (std::memcmp(cur, r.snap.data(), r.snap.size()) != 0) {
                r.flagged = true;
                if (hazards_ != nullptr) {
                    ++(*hazards_);
                }
            }
        }
    }
    void clear_queue(int dev, int queue, uint64_t up_to) {
        pending_.erase(std::remove_if(pending_.begin(), pending_.end(), [&](const pend_rec & r) {
                           return r.dev == dev && r.queue == queue && r.seq <= up_to;
                       }),
                       pending_.end());
    }

    std::unique_ptr<q4_dev_ops> in_;
    q4_dev_fb *                 fb_            = nullptr;
    uint64_t *                  pinned_copies_ = nullptr;
    uint64_t *                  hazards_       = nullptr;
    uint64_t                    seq_           = 0;
    std::vector<alloc_rec>      allocs_;
    std::vector<pend_rec>       pending_;
    std::map<int, ev_rec>       ev_map_;
};

inline void case_exact_cap(const setup &, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(32, (uint32_t) V, 97);
    const int                  n_dec = 6;
    auto run_last = [&](q4::backend & b) {
        run_out       o;
        const int32_t s = b.seq_new();
        // logits_mode::last leaves n_out == 0 on chunks 0..K-2, matching real prompt serving
        o.rows          = append(b, s, p, q4::logits_mode::last);
        int32_t tok     = argmax(o.rows.data(), V);
        for (int k = 0; k < n_dec; ++k) {
            o.toks.push_back(tok);
            const std::vector<float> r = append(b, s, {tok}, q4::logits_mode::last);
            o.rows.insert(o.rows.end(), r.begin(), r.end());
            tok = argmax(r.data(), V);
        }
        o.toks.push_back(tok);
        b.seq_write(s, o.state);
        o.desc = b.info().description;
        b.seq_free(s);
        not_a_loop("exact_cap", o.rows, V);
        return o;
    };

    start st_one;
    st_one.repeatable = true;
    st_one.n_ubatch   = 64;  // 1 chunk of 32
    start st_four     = st_one;
    st_four.n_ubatch  = 8;   // 4 chunks of 8 (also exercises T <= 8 graph capture on GPUs)

    run_out whole, whole_chunks, capped_one, capped_chunks;
    {
        env_scope e({});
        auto      b = make(*t.m, st_one);
        SB_CHECK(b->info().experts_ram == 0, "%s exact_cap: whole card placed experts in RAM", n);
        whole = run_last(*b);
    }
    {
        env_scope e({});
        auto      b = make(*t.m, st_four);
        whole_chunks = run_last(*b);
    }
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_KV_RAM", "1"}});
        auto      b = make(*t.m, st_one);
        SB_CHECK(b->info().experts_ram > 0, "%s exact_cap: capped 1-chunk placed no experts in RAM", n);
        SB_CHECK(b->info().description.find("KV pages in RAM") != std::string::npos,
                 "%s exact_cap: capped 1-chunk did not place KV pages in RAM: %s", n, b->info().description.c_str());
        capped_one = run_last(*b);
    }
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_KV_RAM", "1"}});
        auto      b = make(*t.m, st_four);
        SB_CHECK(b->info().experts_ram > 0, "%s exact_cap: capped 4-chunk placed no experts in RAM", n);
        SB_CHECK(b->info().description.find("KV pages in RAM") != std::string::npos,
                 "%s exact_cap: capped 4-chunk did not place KV pages in RAM: %s", n, b->info().description.c_str());
        capped_chunks = run_last(*b);
    }

    SB_CHECK(same_bits(whole_chunks.rows, whole.rows) && whole_chunks.toks == whole.toks &&
                 whole_chunks.state == whole.state,
             "%s exact_cap: uncapped 4-chunk exact run differs from 1-chunk whole card, first at row %lld", n,
             first_diff(whole_chunks.rows, whole.rows, V));
    SB_CHECK(same_bits(capped_one.rows, whole.rows) && capped_one.toks == whole.toks &&
                 capped_one.state == whole.state,
             "%s exact_cap: capped 1-chunk exact run (RAM experts + RAM KV) differs from whole card, first at row %lld",
             n, first_diff(capped_one.rows, whole.rows, V));
    SB_CHECK(same_bits(capped_chunks.rows, whole.rows) && capped_chunks.toks == whole.toks &&
                 capped_chunks.state == whole.state,
             "%s exact_cap: capped 4-chunk exact run differs from whole card, first at row %lld", n,
             first_diff(capped_chunks.rows, whole.rows, V));

    // Under CPU emulation, verify with an asynchronous pinned-copy wrapper that no chunk overwrites host_rec(0)
    // before its pinned step-record upload event has completed.
    {
        env_scope               e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_KV_RAM", "1"}});
        q4::gpu_backend_options go;
        go.n_ctx        = st_four.n_ctx;
        go.n_seq_max    = 2;
        go.n_ubatch     = st_four.n_ubatch;
        go.kv_type      = "f16";
        go.repeatable   = true;
        go.lane_threads = 2;
        go.devices      = {0};
        auto raw_ops    = q4::make_gpu_dev_ops(go);
        if (raw_ops->info(0).backend == "emu") {
            uint64_t pinned_copies = 0, hazards = 0;
            auto     wrapped = std::make_unique<async_pin_ops>(std::move(raw_ops), &pinned_copies, &hazards);
            auto     b       = q4::make_dev_backend(*t.m, go, std::move(wrapped));
            run_out  ar      = run_last(*b);
            SB_CHECK(pinned_copies > 0, "%s exact_cap: async pinned-copy check saw no pinned copies", n);
            SB_CHECK(hazards == 0,
                     "%s exact_cap: host overwrote a pinned step-record buffer while an async copy was in flight "
                     "(%llu hazards)",
                     n, (unsigned long long) hazards);
            SB_CHECK(same_bits(ar.rows, whole.rows) && ar.toks == whole.toks && ar.state == whole.state,
                     "%s exact_cap: async-checked capped 4-chunk exact run differs from whole card", n);
        }
    }
    std::printf("  exact_cap, %s: done\n", n);
}

// ---- swap -----------------------------------------------------------------------------------------------------
// a RAM-held expert of layer il that has a VRAM-held expert of its sizes in the same layer; false when none
inline bool find_pair(const rig & r, int & il, uint32_t & a) {
    for (uint32_t l = 0; l < r.np; ++l) {
        for (uint32_t e = 0; e < r.ne; ++e) {
            if (r.tier((int) l, e) != q4w_tier::ram) {
                continue;
            }
            for (uint32_t b = 0; b < r.ne; ++b) {
                if (r.tier((int) l, b) == q4w_tier::vram && r.same_sizes((int) l, e, (int) l, b)) {
                    il = (int) l;
                    a  = e;
                    return true;
                }
            }
        }
    }
    return false;
}

inline void case_swap(const setup &, const tiny & t) {
    const char * n = t.name.c_str();
    rig          r(*t.m, 50, false);
    SB_CHECK(check_tables(r, "at the start") == 0, "%s swap: the tables are wrong before any swap", n);
    int      il = -1;
    uint32_t a  = 0;
    if (!find_pair(r, il, a)) {
        SB_CHECK(false, "%s swap: no RAM-held expert has a VRAM-held partner of its sizes", n);
        return;
    }
    const std::vector<q4w_tier> before = r.all_tiers();
    const uint32_t              v0 = r.tiers->n_vram(), m0 = r.tiers->n_ram();
    std::vector<int32_t>        five(5, (int32_t) a);

    // a budget of nothing moves nothing; before any use there is nothing to move either
    SB_CHECK(r.tiers->rebalance(r.L(il), il, five.data(), 5, 1.0) == 0, "%s swap: a swap before any pick", n);
    r.tiers->note_picks(il, five.data(), 5);
    SB_CHECK(r.tiers->rebalance(r.L(il), il, five.data(), 5, 0.0) == 0 && r.all_tiers() == before,
             "%s swap: a swap with no time budget", n);

    // the forced swap
    const uint64_t other0 = r.tiers->picks_other();
    const int      done   = r.tiers->rebalance(r.L(il), il, five.data(), 5, 1.0);
    SB_CHECK(done == 1 && r.tiers->swaps() == 1, "%s swap: %d swaps for one hot expert (%llu counted)", n, done,
             (unsigned long long) r.tiers->swaps());
    const std::vector<q4w_tier> after = r.all_tiers();
    int                         moved_in = 0, moved_out = 0, bl = -1;
    uint32_t                    b = 0;
    for (size_t x = 0; x < after.size(); ++x) {
        if (before[x] == q4w_tier::ram && after[x] == q4w_tier::vram) {
            ++moved_in;
        } else if (before[x] == q4w_tier::vram && after[x] == q4w_tier::ram) {
            ++moved_out;
            bl = (int) (x / r.ne);
            b  = (uint32_t) (x % r.ne);
        } else {
            SB_CHECK(before[x] == after[x], "%s swap: an expert changed tier that took no part", n);
        }
    }
    SB_CHECK(moved_in == 1 && moved_out == 1 && r.tier(il, a) == q4w_tier::vram,
             "%s swap: %d experts moved in, %d out; the hot one is in %s", n, moved_in, moved_out,
             q4w_tier_name(r.tier(il, a)));
    SB_CHECK(moved_out != 1 || r.same_sizes(il, a, bl, b), "%s swap: the partner has other byte sizes", n);
    SB_CHECK(r.tiers->n_vram() == v0 && r.tiers->n_ram() == m0, "%s swap: the tiers' sizes changed", n);
    SB_CHECK(check_tables(r, "after the swap") == 0, "%s swap: a table entry or an expert's bytes are wrong after the swap", n);
    if (!r.plan.host.layers.empty() && moved_out == 1) {  // the plan's views follow
        SB_CHECK(r.plan.host.layers[(size_t) il].expert_tier[a] == q4w_tier::vram &&
                     r.plan.host.layers[(size_t) bl].expert_tier[b] == q4w_tier::ram,
                 "%s swap: the plan's tiers do not follow the swap", n);
    }
    // a pick of the expert that moved in is now a pick from VRAM
    const uint64_t vram0 = r.tiers->picks_vram();
    r.tiers->note_picks(il, five.data(), 1);
    SB_CHECK(r.tiers->picks_vram() == vram0 + 1 && r.tiers->picks_other() == other0,
             "%s swap: a pick of the expert that moved in is not counted as served from VRAM", n);

    // several hot experts, a budget too small for more than one swap: one swap, then none without a budget, then
    // the rest; right tables at every stop
    std::vector<int32_t> many;
    int                  n_hot = 0;
    for (uint32_t l = 0; l < r.np && n_hot < 3; ++l) {
        for (uint32_t e = 0; e < r.ne && n_hot < 3; ++e) {
            if ((int) l != il || r.tier((int) l, e) != q4w_tier::ram) {
                continue;
            }
            many.insert(many.end(), 40, (int32_t) e);
            ++n_hot;
        }
    }
    if (n_hot >= 2) {
        r.tiers->note_picks(il, many.data(), (int64_t) many.size());
        const uint64_t s0 = r.tiers->swaps();
        const int      d1 = r.tiers->rebalance(r.L(il), il, many.data(), (int64_t) many.size(), 1e-12);
        SB_CHECK(d1 <= 1 && r.tiers->swaps() == s0 + (uint64_t) d1, "%s swap: %d swaps within a budget of 1e-12 s", n, d1);
        SB_CHECK(check_tables(r, "after a budgeted rebalance") == 0, "%s swap: wrong tables after a budgeted rebalance", n);
        const int d0 = r.tiers->rebalance(r.L(il), il, many.data(), (int64_t) many.size(), 0.0);
        SB_CHECK(d0 == 0, "%s swap: %d swaps with no budget", n, d0);
        const int d2 = r.tiers->rebalance(r.L(il), il, many.data(), (int64_t) many.size(), 30.0);
        SB_CHECK(d1 + d2 >= 1, "%s swap: no swap for %d hot experts with partners (%d, then %d)", n, n_hot, d1, d2);
        SB_CHECK(check_tables(r, "after the rest") == 0, "%s swap: wrong tables after the rest of the swaps", n);
    }

    // a long random run: picks that favour a few experts, budgets of every size, judging and cooling
    std::vector<uint64_t> want = r.tiers->counts();
    uint64_t              x    = 4242;
    auto                  rnd  = [&x]() {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (x >> 33);
    };
    const double budgets[4] = {0.0, 1e-9, 1e-4, 1.0};
    int          bad = 0;
    for (int it = 0; it < 96; ++it) {
        const int            l   = (int) (rnd() % r.np);
        const uint32_t       fav = (uint32_t) ((it / 12) * 3 + l) % r.ne;  // the favourites shift as the run goes on
        std::vector<int32_t> sel(16);
        for (int32_t & e : sel) {
            e = (int32_t) (rnd() % 4 != 0 ? (fav + rnd() % 2) % r.ne : rnd() % r.ne);
            ++want[(size_t) l * r.ne + (size_t) e];
        }
        r.tiers->note_picks(l, sel.data(), (int64_t) sel.size());
        r.tiers->rebalance(r.L(l), l, sel.data(), (int64_t) sel.size(), budgets[rnd() % 4]);
        if (it % 8 == 7) {
            r.tiers->judge();
        }
        if (it % 16 == 15) {
            r.tiers->cool();
        }
        if (it % 24 == 23) {
            bad += check_tables(r, "in the random run");
        }
    }
    SB_CHECK(bad == 0, "%s swap: %d wrong table entries or expert bytes in the random run", n, bad);
    SB_CHECK(r.tiers->counts() == want, "%s swap: the routing counts are not the picks after the random run", n);
    SB_CHECK(r.tiers->n_vram() == v0 && r.tiers->n_ram() == m0, "%s swap: the tiers' sizes changed in the random run", n);
    std::printf("  swap, %s: ok (%llu swaps, lead factor %.0f)\n", n, (unsigned long long) r.tiers->swaps(),
                r.tiers->lead_factor());
}

// ---- two devices, a first start: a hot expert finds a partner in any layer of its device ----------------------
inline void case_cards(const setup & s, const tiny & t) {
    const char * n = t.name.c_str();
    if (s.n_dev < 2) {
        throw not_possible{"one device (the case needs two)"};
    }
    const uint32_t   nl = t.m->hp().n_layer;
    std::vector<int> counts = {(int) (nl / 2), (int) (nl - nl / 2)};
    rig              r(*t.m, 50, false, std::string(), counts);
    int              tested = 0;
    for (int d = 0; d < 2; ++d) {
        // the layers of this device: wholly in VRAM, partly, wholly outside
        int full = -1, out = -1;
        for (uint32_t il = 0; il < r.np; ++il) {
            if (r.plan.layer_dev[il] != d) {
                continue;
            }
            uint32_t nv = 0;
            for (uint32_t e = 0; e < r.ne; ++e) {
                nv += r.tier((int) il, e) == q4w_tier::vram ? 1 : 0;
            }
            if (nv == r.ne && full < 0) {
                full = (int) il;
            } else if (nv == 0 && out < 0) {
                out = (int) il;
            }
        }
        if (full < 0 || out < 0) {
            std::printf("  cards, %s: device %d has no layer wholly in VRAM beside one wholly outside (the plan spreads "
                        "the shortage)\n", n, d);
            continue;
        }
        ++tested;
        // every VRAM-held expert of the other layers of the device is in use; only the wholly resident layer is cold
        for (uint32_t il = 0; il < r.np; ++il) {
            if (r.plan.layer_dev[il] != d || (int) il == full) {
                continue;
            }
            std::vector<int32_t> busy;
            for (uint32_t e = 0; e < r.ne; ++e) {
                if (r.tier((int) il, e) == q4w_tier::vram) {
                    busy.insert(busy.end(), 64, (int32_t) e);
                }
            }
            if (!busy.empty()) {
                r.tiers->note_picks((int) il, busy.data(), (int64_t) busy.size());
            }
        }
        std::vector<int32_t> hot(8, 0);  // expert 0 of the layer that is wholly outside VRAM, eight picks
        r.tiers->note_picks(out, hot.data(), 8);
        const int done = r.tiers->rebalance(r.L(out), out, hot.data(), 8, 1.0);
        SB_CHECK(done == 1 && r.tier(out, 0) == q4w_tier::vram,
                 "%s cards: device %d: a hot expert of layer %d (wholly in RAM) did not trade with a cold expert of "
                 "layer %d (wholly in VRAM): %d swaps", n, d, out, full, done);
        SB_CHECK(check_tables(r, "after the swap across layers") == 0, "%s cards: wrong tables on device %d", n, d);
    }
    if (tested == 0) {
        throw not_possible{"the plan left no device with a layer wholly in VRAM beside one wholly outside"};
    }
    std::printf("  cards, %s: done (%d devices)\n", n, tested);
}

// ---- answers: the model with experts in RAM, swapping as it runs --------------------------------------------
inline void case_answers(const setup & s, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 11);
    const int                  n_dec = 4;
    const char * const         side = t.fitq ? "gpu" : nullptr;  // (the CPU side has its own case)
    start st;
    run_out all, off, on;
    {
        env_scope e({{"MAYA_Q4_GPU_RAM_EXPERTS", side}});
        auto      b = make(*t.m, st);
        SB_CHECK(b->info().experts_ram == 0, "%s answers: experts in RAM by default", n);
        all = run(*b, p, n_dec, V);
    }
    const fs::path prof_host = s.tmp / "answers-host.bin", cal = s.tmp / "answers" / "qwen4moe-calibration-tiny.json";
    fs::create_directories(cal.parent_path());
    fs::remove(cal.parent_path() / "expert-profile-tiny.bin");
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"},
                     {"MAYA_Q4_GPU_EXPERT_SWAP", "off"},
                     {"MAYA_Q4_GPU_RAM_EXPERTS", side},
                     {"MAYA_Q4_EXPERT_PROFILE_OUT", prof_host.string().c_str()}});
        auto      b = make(*t.m, st);
        SB_CHECK(b->info().experts_ram > 0, "%s answers: no expert in RAM at 50%%", n);
        off = run(*b, p, n_dec, V);
    }
    long long swaps = -1;
    {
        // (lending off: with idle VRAM to lend, a hot expert is staged there instead of traded, and this case is
        // about the trades; the case `lend` holds the staging to the same bits)
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"},
                     {"MAYA_Q4_GPU_RAM_EXPERTS", side},
                     {"MAYA_Q4_GPU_EXPERT_LEND", "off"},
                     {"MAYA_Q4_GPU_RAM_EXPERTS_STATS", "1"}});
        stderr_capture cap(s.tmp / "answers-stderr.txt");
        {
            start s2    = st;
            s2.cal_file = cal.string();
            auto b      = make(*t.m, s2);
            SB_CHECK(b->info().experts_ram > 0, "%s answers: no expert in RAM at 50%%", n);
            on = run(*b, p, n_dec, V);
        }
        swaps = swaps_in(cap.end());
    }
    SB_CHECK(swaps >= 1, "%s answers: %lld swaps in the run (the end-of-run line gives the number; -1: no line)", n, swaps);
    SB_CHECK(same_bits(on.rows, off.rows) && on.toks == off.toks,
             "%s answers: with swapping the rows differ from the run without, first at row %lld", n,
             first_diff(on.rows, off.rows, V));
    SB_CHECK(on.toks == all.toks, "%s answers: with experts in RAM the tokens differ from every expert in VRAM", n);
    // A FITQ prompt chunk runs the same kernels wherever the experts are, so its rows are the same bits. A GGUF
    // prompt chunk with experts outside VRAM runs slot by slot instead of grouped by expert (q4_dev_forward.cpp), which
    // a backend's fast path may round differently: the tokens are held equal above, the rows are only reported.
    if (t.fitq) {
        SB_CHECK(same_bits(off.rows, all.rows), "%s answers: with experts in RAM (no swapping) the rows differ from every "
                 "expert in VRAM, first at row %lld", n, first_diff(off.rows, all.rows, V));
    } else {
        std::printf("  answers, %s: rows with experts in RAM against every expert in VRAM: %s\n", n,
                    same_bits(off.rows, all.rows) ? "the same bits" : "the same tokens, other bits (another prompt kernel)");
    }
    SB_CHECK(on.desc.find("as use shifts") != std::string::npos, "%s answers: the start line does not say experts move: %s",
             n, on.desc.c_str());
    // the picks the device log gave are the picks the host counts inside a step
    profile ph, pl;
    SB_CHECK(read_profile(prof_host, ph) && read_profile(cal.parent_path() / "expert-profile-tiny.bin", pl),
             "%s answers: a profile is missing", n);
    SB_CHECK(ph.c == pl.c && ph.total() > 0, "%s answers: the counts from the device log (%llu picks) are not the counts "
             "taken inside the steps (%llu picks)", n, (unsigned long long) pl.total(), (unsigned long long) ph.total());
    std::printf("  answers, %s: %s (%lld swaps)\n", n, "done", swaps);
}

// ---- lending idle VRAM to experts (lane HOST's case) -------------------------------------------------------------
// With half of the experts in RAM, the prompt chunks' idle scratch and the cache pages no sequence holds are lent to
// RAM-held experts (MAYA_Q4_GPU_EXPERT_LEND; on by default for FITQ, asked for here on GGUF too). The rows must be
// the bits of the same start without lending: a prompt chunk, tokens one by one, a second chunk in the same
// conversation (the scratch is taken back and lent again), a second conversation (new cache pages). The run with
// lending also compares every staged expert with its RAM copy after each step (MAYA_Q4_GPU_EXPERT_LEND_CHECK=1: the
// backend throws when one differs), and at least one expert must have been staged, or the case proved nothing.
inline void case_lend(const setup & s, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 11), p2 = tokens(20, (uint32_t) V, 23);
    const int                  n_dec = 6;
    const char * const         side = t.fitq ? "gpu" : nullptr;  // (the CPU side has its own case)
    start st;
    const auto both = [&](q4::backend & b) {
        run_out a = run(b, p, n_dec, V);
        run_out c = run(b, p2, n_dec, V, true);  // (run() starts a conversation of its own: other cache pages)
        a.rows.insert(a.rows.end(), c.rows.begin(), c.rows.end());
        a.toks.insert(a.toks.end(), c.toks.begin(), c.toks.end());
        a.state  = c.state;  // the second conversation's state record and the drafts after it
        a.drafts = c.drafts;
        return a;
    };
    run_out off, on;
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}, {"MAYA_Q4_GPU_EXPERT_LEND", "off"}});
        auto      b = make(*t.m, st);
        SB_CHECK(b->info().experts_ram > 0, "%s lend: no expert in RAM at 50%%", n);
        SB_CHECK(b->info().description.find("lent to experts") == std::string::npos,
                 "%s lend: lending switched off, the start line says it lends: %s", n, b->info().description.c_str());
        off = both(*b);
    }
    long long staged = -1;
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"},
                     {"MAYA_Q4_GPU_RAM_EXPERTS", side},
                     {"MAYA_Q4_GPU_EXPERT_LEND", "on"},
                     {"MAYA_Q4_GPU_EXPERT_LEND_CHECK", "1"},
                     {"MAYA_Q4_GPU_RAM_EXPERTS_STATS", "1"}});
        stderr_capture cap(s.tmp / "lend-stderr.txt");
        {
            auto b = make(*t.m, st);
            on     = both(*b);
            SB_CHECK(b->info().description.find("lent to experts") != std::string::npos,
                     "%s lend: the start line does not say memory is lent: %s", n, b->info().description.c_str());
        }
        staged = stagings_in(cap.end());
    }
    SB_CHECK(staged >= 1, "%s lend: %lld experts staged in lent VRAM in the run (-1: no end-of-run line)", n, staged);
    SB_CHECK(same_bits(on.rows, off.rows) && on.toks == off.toks,
             "%s lend: with lending the rows differ from the run without, first at row %lld", n,
             first_diff(on.rows, off.rows, V));
    SB_CHECK(!on.state.empty() && on.state == off.state && on.drafts == off.drafts,
             "%s lend: with lending the state record or the drafts after the run differ", n);
    std::printf("  lend, %s: done (%lld experts staged, every one equal to its RAM copy after each step)\n", n, staged);
}

// ---- the profile over starts ----------------------------------------------------------------------------------
inline bool says_by_use(const std::string & d) { return d.find("by the use this PC has seen") != std::string::npos; }
inline bool says_first(const std::string & d) { return d.find("for this first start") != std::string::npos; }

inline void case_profile(const setup & s, const tiny & t, const char * folder, bool non_ascii) {
    const std::string          tag = std::string(t.name) + (non_ascii ? ", a folder with a non-ASCII name" : "");
    const char *               n   = tag.c_str();
    const int64_t              V   = t.m->hp().n_vocab;
    const std::vector<int32_t> p   = tokens(9, (uint32_t) V, 23);
    const fs::path             dir = s.tmp / from_u8(folder);
    std::error_code            ec;
    fs::create_directories(dir, ec);
    if (ec || !fs::is_directory(dir)) {
        throw not_possible{"this platform cannot make the folder (" + ec.message() + ")"};
    }
    const fs::path cal  = dir / "qwen4moe-calibration-tiny.json";
    const fs::path prof = dir / "expert-profile-tiny.bin";
    fs::remove(prof);
    const char * const side = t.fitq ? "gpu" : nullptr;
    start              st;
    st.cal_file = to_u8(cal);
    profile  p1, p2;
    run_out  r1, r2;
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}});
        auto      b = make(*t.m, st);
        r1          = run(*b, p, 2, V, false, false);
    }
    SB_CHECK(says_first(r1.desc) && !says_by_use(r1.desc), "%s profile: a first start does not say so: %s", n, r1.desc.c_str());
    if (!non_ascii) {  // with no calibration file nothing is kept, and the start line must say that instead
        env_scope   e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}});
        const auto  b = make(*t.m, start());
        const std::string d = b->info().description;
        SB_CHECK(d.find("not kept") != std::string::npos && !says_first(d) && !says_by_use(d),
                 "%s profile: a start with no calibration file must say that the use is not kept: %s", n, d.c_str());
    }
    SB_CHECK(read_profile(prof, p1) && p1.total() > 0, "%s profile: the first start wrote no profile beside the store", n);
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}});
        auto      b = make(*t.m, st);
        r2          = run(*b, p, 2, V, false, false);
    }
    SB_CHECK(says_by_use(r2.desc) && !says_first(r2.desc), "%s profile: the next start does not place by the profile: %s", n,
             r2.desc.c_str());
    SB_CHECK(same_bits(r1.rows, r2.rows) && r1.toks == r2.toks, "%s profile: a start from the profile changes the rows, "
             "first at row %lld", n, first_diff(r1.rows, r2.rows, V));
    // the same run again: its profile is the first one's at half weight plus the same picks
    SB_CHECK(read_profile(prof, p2), "%s profile: the next start left no profile", n);
    int bad = 0;
    for (const auto & kv : p1.c) {
        const auto it = p2.c.find(kv.first);
        bad += it == p2.c.end() || it->second != kv.second / 2 + kv.second ? 1 : 0;
    }
    SB_CHECK(bad == 0 && p2.c.size() == p1.c.size(), "%s profile: %d counts of the second profile are not the first's at "
             "half weight plus the run's own", n, bad);
    std::printf("  profile, %s: done\n", n);
}

// a start with the other drafting mode still uses the profile and leaves it usable for the first mode
inline void case_profile_mode(const setup & s, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(9, (uint32_t) V, 31);
    const fs::path             dir = s.tmp / (std::string("mode-") + (t.fitq ? "fitq" : "gguf"));
    fs::create_directories(dir);
    const fs::path cal = dir / "qwen4moe-calibration-tiny.json";
    fs::remove(dir / "expert-profile-tiny.bin");
    const char * const side = t.fitq ? "gpu" : nullptr;
    std::string        d[3];
    for (int k = 0; k < 3; ++k) {  // drafting on, off, on
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}});
        start     st;
        st.cal_file = cal.string();
        st.mtp      = k != 1;
        auto b      = make(*t.m, st);
        d[k]        = run(*b, p, 2, V, false, false).desc;
    }
    SB_CHECK(says_first(d[0]), "%s drafting mode: the first start does not say so: %s", n, d[0].c_str());
    SB_CHECK(says_by_use(d[1]), "%s drafting mode: a start with drafting off does not use the profile a start with "
             "drafting on wrote: %s", n, d[1].c_str());
    SB_CHECK(says_by_use(d[2]), "%s drafting mode: back to drafting on, the profile is not used (the start with "
             "drafting off replaced it in its own shape): %s", n, d[2].c_str());
    std::printf("  profile, %s, a changed drafting mode: done\n", n);
}

// exact mode keeps the placement by position, says so, and never writes the profile
inline void case_profile_exact(const setup & s, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(9, (uint32_t) V, 37);
    const fs::path             dir = s.tmp / (std::string("exact-") + (t.fitq ? "fitq" : "gguf"));
    fs::create_directories(dir);
    const fs::path cal = dir / "qwen4moe-calibration-tiny.json", prof = dir / "expert-profile-tiny.bin";
    fs::remove(prof);
    const char * const side = t.fitq ? "gpu" : nullptr;
    start              st;
    st.cal_file = cal.string();
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}});
        auto      b = make(*t.m, st);
        run(*b, p, 2, V, false, false);
    }
    const std::vector<uint8_t> before = file_bytes(prof);
    SB_CHECK(!before.empty(), "%s exact mode: no profile to start from", n);
    run_out all, part;
    st.repeatable = true;
    {
        env_scope e({});
        auto      b = make(*t.m, st);
        all         = run(*b, p, 2, V, false, false);
    }
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}});
        auto      b = make(*t.m, st);
        SB_CHECK(b->info().experts_ram > 0, "%s exact mode: no expert in RAM at 50%%", n);
        part = run(*b, p, 2, V, false, false);
    }
    SB_CHECK(same_bits(part.rows, all.rows) && part.toks == all.toks, "%s exact mode: with experts in RAM the rows differ "
             "from every expert in VRAM, first at row %lld", n, first_diff(part.rows, all.rows, V));
    SB_CHECK(file_bytes(prof) == before, "%s exact mode: the profile was rewritten by an exact run", n);
    SB_CHECK(!says_by_use(part.desc) && part.desc.find("as use shifts") == std::string::npos,
             "%s exact mode: the start line claims placement by use: %s", n, part.desc.c_str());
    SB_CHECK(part.desc.find("by position") != std::string::npos || part.desc.find("file order") != std::string::npos,
             "%s exact mode: the start line does not say that experts stay placed by position (wanted: the words "
             "\"by position\" or \"file order\"): %s", n, part.desc.c_str());
    std::printf("  profile, %s, exact mode: done\n", n);
}

// ---- the drafter block's K/V-only step ------------------------------------------------------------------------
// On a trunk step the drafter block writes its K and V and the indexer keys only. With the routing counts taken
// inside the step (a profile asked for, swapping off) the block runs in full instead: the same K, V and pools must
// come out, so the state record and the drafts that follow are the same bytes.
inline void case_kv_only(const setup & s, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(9, (uint32_t) V, 41);
    if (!t.m->has_mtp()) {
        throw not_possible{"the model has no drafter block"};
    }
    const char * const side = t.fitq ? "gpu" : nullptr;
    for (int exact = 0; exact < 2; ++exact) {
        const char * path = exact ? "exact path" : "fast path";
        start        st;
        st.mtp        = true;
        st.repeatable = exact != 0;
        run_out kv, full;
        {
            env_scope e({{"MAYA_Q4_GPU_EXPERT_SWAP", "off"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}});
            auto      b = make(*t.m, st);
            kv          = run(*b, p, 3, V, true);
        }
        {
            env_scope e({{"MAYA_Q4_GPU_EXPERT_SWAP", "off"},
                         {"MAYA_Q4_GPU_RAM_EXPERTS", side},
                         {"MAYA_Q4_EXPERT_PROFILE_OUT", (s.tmp / "kv-full.bin").string().c_str()}});
            auto      b = make(*t.m, st);
            full        = run(*b, p, 3, V, true);
        }
        // the full block ran: its routed experts were picked on trunk steps (the last planned layer has counts)
        profile pf;
        SB_CHECK(read_profile(s.tmp / "kv-full.bin", pf), "%s kv_only, %s: no profile from the full run", n, path);
        uint64_t block_picks = 0;
        for (const auto & kv2 : pf.c) {
            block_picks += kv2.first.first == t.m->hp().n_layer ? kv2.second : 0;
        }
        SB_CHECK(block_picks >= (uint64_t) p.size(), "%s kv_only, %s: the comparison run did not run the drafter block in "
                 "full on its trunk steps (%llu picks there)", n, path, (unsigned long long) block_picks);
        SB_CHECK(same_bits(kv.rows, full.rows), "%s kv_only, %s: the trunk's rows differ, first at row %lld", n, path,
                 first_diff(kv.rows, full.rows, V));
        SB_CHECK(!kv.state.empty() && kv.state == full.state, "%s kv_only, %s: the state record (the block's K/V pages, "
                 "pools and indexer keys) differs: %zu bytes against %zu", n, path, kv.state.size(), full.state.size());
        SB_CHECK(!kv.drafts.empty() && kv.drafts == full.drafts && same_bits(kv.draft_p, full.draft_p),
                 "%s kv_only, %s: the drafts after the run differ (%zu against %zu)", n, path, kv.drafts.size(),
                 full.drafts.size());
        std::printf("  kv_only, %s, %s: done (%zu state bytes, %zu drafts)\n", n, path, kv.state.size(), kv.drafts.size());
    }
}

// ---- the draft head's vocabulary prefix -----------------------------------------------------------------------
struct text_out {
    std::vector<int32_t> toks;
    q4::draft_stats      st;
};

// the engine's own decode loop (q4_draft.h), greedy, with or without the drafter block's drafts
inline text_out write_text(q4::backend & b, const std::vector<int32_t> & p, int64_t max_new, bool drafting) {
    text_out                o;
    const uint32_t          V = b.info().n_vocab;
    const int32_t           seq = b.seq_new();
    std::vector<float>      row = append(b, seq, p, q4::logits_mode::last);
    q4::sampler             smp((int32_t) V);
    smp.reset(q4::sampling_params(), 1);
    smp.accept(p.data(), p.size());
    std::vector<int32_t>    live = p;
    std::vector<uint8_t>    end_mask(V, 0);
    q4::decode_setup        ds;
    ds.be         = &b;
    ds.seq        = seq;
    ds.live       = &live;
    ds.smp        = &smp;
    ds.end_mask   = end_mask.data();
    ds.prompt     = p.data();
    ds.n_prompt   = p.size();
    ds.max_new    = max_new;
    ds.stat_every = 0;
    ds.draft.mtp    = drafting;
    ds.draft.window = drafting ? 4 : 1;
    ds.draft.n_min  = 3;  // three drafts a round whatever the head's confidence
    ds.draft.min_p  = 0.0f;
    ds.emit   = [](const std::string &) {};
    ds.halted = []() { return 0; };
    ds.wrap   = []() { return false; };
    ds.wrote  = [&o](int32_t tok) { o.toks.push_back(tok); };
    q4::spec_decoder dec(ds);
    dec.begin(row.data());
    while (!dec.done()) {
        dec.round();
    }
    dec.settle();
    o.st = dec.stats();
    b.seq_free(seq);
    SB_CHECK(o.toks.size() < 4 || distinct(o.toks) >= 3, "a text of %zu tokens made of %d different ones: a run that "
             "repeats one or two tokens proves nothing", o.toks.size(), distinct(o.toks));
    return o;
}

inline void case_prefix(const setup &, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(10, (uint32_t) V, 53);
    if (!t.m->has_mtp() || V < 512) {
        throw not_possible{"the model has no drafter block or fewer than 512 tokens"};
    }
    const char * const side = t.fitq ? "gpu" : nullptr;
    const char * const k2   = t.fitq ? nullptr : "on";  // (a GGUF model has the prefix only with the rebuilt kernels on)
    const int64_t      max_new = 6;
    start              st;
    st.mtp = true;
    text_out plain, full, small;
    std::vector<int32_t> d_full, d_small;
    {
        env_scope e({{"MAYA_Q4_GPU_DRAFT_VOCAB", "off"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}, {"MAYA_Q4_GPU_KERNELS2", k2}});
        auto      b = make(*t.m, st);
        plain       = write_text(*b, p, max_new, false);
        full        = write_text(*b, p, max_new, true);
        const int32_t sq = b->seq_new();
        append(*b, sq, p, q4::logits_mode::none);
        b->draft(sq, p.back(), 6, 0.0f, d_full);
        b->seq_free(sq);
    }
    {
        env_scope e({{"MAYA_Q4_GPU_DRAFT_VOCAB", "128"}, {"MAYA_Q4_GPU_RAM_EXPERTS", side}, {"MAYA_Q4_GPU_KERNELS2", k2}});
        auto      b = make(*t.m, st);
        small       = write_text(*b, p, max_new, true);
        const text_out small_off = write_text(*b, p, max_new, false);
        SB_CHECK(small_off.toks == plain.toks, "%s prefix: without drafts the text changes when the prefix switch is set", n);
        const int32_t sq = b->seq_new();
        append(*b, sq, p, q4::logits_mode::none);
        b->draft(sq, p.back(), 6, 0.0f, d_small);
        b->seq_free(sq);
    }
    SB_CHECK((int64_t) plain.toks.size() == max_new, "%s prefix: %zu tokens written of %lld", n, plain.toks.size(),
             (long long) max_new);
    SB_CHECK(full.toks == plain.toks, "%s prefix: drafting on (full vocabulary) writes another text than drafting off", n);
    SB_CHECK(small.toks == plain.toks, "%s prefix: drafting on with a 128-token prefix writes another text than "
             "drafting off", n);
    SB_CHECK(full.st.offered_all() > 0 && small.st.offered_all() > 0, "%s prefix: no drafts were offered (%llu, %llu)", n,
             (unsigned long long) full.st.offered_all(), (unsigned long long) small.st.offered_all());
    // the prefix was in force: its drafts stay below 128, and the full head's drafts do not all
    int above_small = 0, above_full = 0;
    for (int32_t d : d_small) {
        above_small += d >= 128 ? 1 : 0;
    }
    for (int32_t d : d_full) {
        above_full += d >= 128 ? 1 : 0;
    }
    SB_CHECK(!d_small.empty() && above_small == 0, "%s prefix: %d of %zu drafts are outside the 128-token prefix", n,
             above_small, d_small.size());
    SB_CHECK(above_full > 0, "%s prefix: the full head drafted nothing above token 128 in %zu drafts, so this model "
             "cannot show that the prefix was in force", n, d_full.size());
    std::printf("  prefix, %s: done (%llu of %llu drafts kept with the full head, %llu of %llu with the prefix)\n", n,
                (unsigned long long) full.st.kept_all(), (unsigned long long) full.st.offered_all(),
                (unsigned long long) small.st.kept_all(), (unsigned long long) small.st.offered_all());
}

// ---- the CPU side of RAM-held experts -------------------------------------------------------------------------
// FITQ: the model with half of its routed experts in RAM, computed by the host against read by the device
inline void case_cpu_side_fitq(const setup &, const tiny & t) {
    const char *               n = t.name.c_str();
    const int64_t              V = t.m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 61);
    start                      st;
    st.mtp = t.m->has_mtp();
    run_out gpu, cpu, cpu_swap;
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_EXPERT_SWAP", "off"}, {"MAYA_Q4_GPU_RAM_EXPERTS", "gpu"}});
        auto      b = make(*t.m, st);
        gpu         = run(*b, p, 4, V, true);
    }
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_EXPERT_SWAP", "off"}, {"MAYA_Q4_GPU_RAM_EXPERTS", "cpu"}});
        auto      b = make(*t.m, st);
        cpu         = run(*b, p, 4, V, true);
    }
    {
        env_scope e({{"MAYA_Q4_GPU_EXPERTS_VRAM", "50"}, {"MAYA_Q4_GPU_RAM_EXPERTS", "cpu"}});
        auto      b = make(*t.m, st);
        cpu_swap    = run(*b, p, 4, V, true);
    }
    SB_CHECK(cpu.desc.find("computed on the CPU") != std::string::npos, "%s cpu_side: the host does not compute the "
             "RAM-held experts: %s", n, cpu.desc.c_str());
    SB_CHECK(gpu.desc.find("read by the GPU") != std::string::npos, "%s cpu_side: the comparison run is not the device's "
             "side: %s", n, gpu.desc.c_str());
    SB_CHECK(same_bits(cpu.rows, gpu.rows) && cpu.toks == gpu.toks, "%s cpu_side: the host's rows differ from the "
             "device's, first at row %lld", n, first_diff(cpu.rows, gpu.rows, V));
    SB_CHECK(cpu.state == gpu.state && cpu.drafts == gpu.drafts && same_bits(cpu.draft_p, gpu.draft_p),
             "%s cpu_side: the state record or the drafts differ between the two sides", n);
    SB_CHECK(same_bits(cpu_swap.rows, gpu.rows) && cpu_swap.toks == gpu.toks, "%s cpu_side: with swapping on the host's "
             "rows differ from the device's, first at row %lld", n, first_diff(cpu_swap.rows, gpu.rows, V));
    std::printf("  cpu_side, %s: done\n", n);
}

// GGUF: the routed experts of every layer, some of them computed by the host routine (q4_dev_lane.h) and handed to
// the down pass, against all of them on the device: the canonical kernels' rows, bit for bit
inline void case_cpu_side_gguf(const setup &, const tiny & t) {
    const char *                n = t.name.c_str();
    q4::gpu_backend_options     go;
    go.devices = {0};
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    q4_dev_fb * const           fb  = dynamic_cast<q4_dev_fb *>(ops.get());
    if (fb == nullptr) {
        SB_CHECK(false, "%s cpu_side: the device library has no fallback interface", n);
        return;
    }
    const q4::hparams & hp = t.m->hp();
    q4w_options         wo;
    wo.embd          = 0;
    wo.expert_tables = true;  // every routed expert read through its table
    wo.backend       = ops->info(0).backend;
    q4w_plan plan    = q4w_make_plan(*t.m, wo);
    q4w_upload(*ops, plan);
    const q4_launch L{0, q4_queue_compute};
    const int32_t   E = (int32_t) hp.n_embd, ne = (int32_t) hp.n_expert;
    const int32_t   k0 = hp.n_expert_used.empty() ? 1 : (int32_t) hp.n_expert_used[0];
    std::vector<void *> dev;
    auto                dalloc = [&](size_t bytes) {
        void * q = ops->alloc(0, std::max<size_t>(bytes, 64), q4_mem::device);
        dev.push_back(q);
        return q;
    };
    uint64_t x   = 777;
    auto     rnd = [&x]() {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (x >> 33);
    };
    int layers = 0, slots_host = 0;
    fb->set_fast(false);
    fb->set_fast_class(0);
    for (uint32_t il = 0; il < plan.n_planned; ++il) {
        const q4w_layer & D = plan.dev.layers[il];
        const q4w_layer & H = plan.host.layers[il];
        const int32_t     nff = D.n_ff;
        if (D.down_exps.experts == nullptr || nff <= 0) {
            continue;
        }
        q4_lane_layer ll;
        ll.gate_up = H.gate_up_exps;
        ll.gate    = H.gate_exps;
        ll.up      = H.up_exps;
        ll.down    = H.down_exps;
        ll.n_ff    = nff;
        const std::string why = q4_lane_check(ll, ne);
        SB_CHECK(why.empty(), "%s cpu_side: layer %u: the host routine refuses the layer: %s", n, il, why.c_str());
        if (!why.empty()) {
            continue;
        }
        for (int32_t T : {1, 3}) {
            const int32_t        k_il = std::min<int32_t>(k0, il < hp.n_expert_used.size() ? (int32_t) hp.n_expert_used[il] : k0);
            std::vector<float>   cur((size_t) T * E), wts((size_t) T * k0), sh((size_t) T * E);
            std::vector<int32_t> sel((size_t) T * k0);
            for (float & v : cur) {
                v = (float) ((int32_t) (rnd() % 2001) - 1000) / 500.0f;
            }
            for (float & v : sh) {
                v = (float) ((int32_t) (rnd() % 2001) - 1000) / 1000.0f;
            }
            for (int32_t tt = 0; tt < T; ++tt) {
                const int32_t first = (int32_t) (rnd() % (uint32_t) ne);
                for (int32_t j = 0; j < k0; ++j) {
                    sel[(size_t) (tt * k0 + j)] = (first + j) % ne;  // distinct experts of one input
                    wts[(size_t) (tt * k0 + j)] = (float) (1 + rnd() % 100) / 100.0f;
                }
            }
            float * const   d_cur  = static_cast<float *>(dalloc(cur.size() * 4));
            float * const   d_wts  = static_cast<float *>(dalloc(wts.size() * 4));
            float * const   d_sh   = static_cast<float *>(dalloc(sh.size() * 4));
            int32_t * const d_sel  = static_cast<int32_t *>(dalloc(sel.size() * 4));
            float * const   d_act  = static_cast<float *>(dalloc((size_t) T * k0 * nff * 4));
            float * const   d_lane = static_cast<float *>(dalloc((size_t) T * k0 * E * 4));
            float * const   d_out  = static_cast<float *>(dalloc((size_t) T * E * 4));
            ops->copy(L, d_cur, cur.data(), cur.size() * 4);
            ops->copy(L, d_wts, wts.data(), wts.size() * 4);
            ops->copy(L, d_sh, sh.data(), sh.size() * 4);
            ops->copy(L, d_sel, sel.data(), sel.size() * 4);
            q4a_moe e{};
            if (D.gate_up_exps.data != nullptr || D.gate_up_exps.experts != nullptr) {
                e.gate_up = D.gate_up_exps;
            } else {
                e.gate = D.gate_exps;
                e.up   = D.up_exps;
            }
            e.down   = D.down_exps;
            e.cur    = d_cur;
            e.ldx    = E;
            e.T      = T;
            e.sel    = d_sel;
            e.lsel   = k0;
            e.k0     = k0;
            e.k_il   = k_il;
            e.wts    = d_wts;
            e.lwt    = k0;
            e.act    = d_act;
            e.lda    = nff;
            e.lane   = d_lane;
            e.ldlane = E;
            e.sh     = d_sh;
            e.ldh    = E;
            e.out    = d_out;
            e.ldo    = E;
            e.n_ff   = nff;
            e.n_embd = E;
            e.n_expert = ne;
            auto run_dev = [&](const q4a_moe & a) {
                ops->fill(L, d_out, 0, (size_t) T * E * 4);
                ops->moe_up(L, a);
                ops->moe_down(L, a);
                std::vector<float> out((size_t) T * E);
                ops->copy(L, out.data(), d_out, out.size() * 4);
                ops->sync(L);
                return out;
            };
            ops->fill(L, d_lane, 0, (size_t) T * k0 * E * 4);
            const std::vector<float> all = run_dev(e);
            // every second expert is the host's: its table entries are empty and its rows come from the host
            std::vector<float> lane((size_t) T * k0 * E, 0.0f);
            int                here = 0;
            for (int32_t tt = 0; tt < T; ++tt) {
                for (int32_t j = 0; j < k_il; ++j) {
                    const int32_t ex = sel[(size_t) (tt * k0 + j)];
                    if (ex % 2 == 1) {
                        q4_lane_expert_rows(ll, ex, cur.data() + (size_t) tt * E, E, 1,
                                            lane.data() + (size_t) (tt * k0 + j) * E, E, nullptr, ne);
                        ++here;
                    }
                }
            }
            ops->copy(L, d_lane, lane.data(), lane.size() * 4);
            q4a_moe  h = e;
            auto     halved = [&](q4_wdesc & w) {
                if (w.experts == nullptr) {
                    return;
                }
                std::vector<const uint8_t *> tab((size_t) ne);
                ops->copy(L, tab.data(), w.experts, tab.size() * sizeof(const uint8_t *));
                for (int32_t ex = 1; ex < ne; ex += 2) {
                    tab[(size_t) ex] = nullptr;
                }
                void * dt = dalloc(tab.size() * sizeof(const uint8_t *));
                ops->copy(L, dt, tab.data(), tab.size() * sizeof(const uint8_t *));
                w.experts = static_cast<const uint8_t * const *>(dt);
            };
            halved(h.gate_up);
            halved(h.gate);
            halved(h.up);
            halved(h.down);
            const std::vector<float> mixed = run_dev(h);
            SB_CHECK(same_bits(mixed, all), "%s cpu_side: layer %u, %d inputs: with %d slots computed by the host the "
                     "layer's rows differ from all on the device", n, il, T, here);
            slots_host += here;
        }
        ++layers;
    }
    ops->sync(L);
    for (void * q : dev) {
        ops->release(0, q, q4_mem::device);
    }
    q4w_release(*ops, plan);
    SB_CHECK(layers > 0 && slots_host > 0, "%s cpu_side: nothing was compared (%d layers, %d host slots)", n, layers,
             slots_host);
    std::printf("  cpu_side, %s: done (%d layers, %d slots computed by the host)\n", n, layers, slots_host);
}

// ---- the run --------------------------------------------------------------------------------------------------
// args: [--only CASE] [--gguf-dir DIR] [--gguf NAME] [--lean | --full]; returns the exit code: 0 ok, 1 failures,
// 77 when a model file was missing (what could run passed, but the run is not complete) or nothing was tested
inline int run_all(int argc, char ** argv, int n_dev, int level = 1) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    setup s;
    s.n_dev = n_dev;
    s.level = level;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) {
            s.only = argv[++i];
        } else if (a == "--gguf-dir" && i + 1 < argc) {
            s.gguf_dir = argv[++i];
        } else if (a == "--gguf" && i + 1 < argc) {
            s.gguf_unit = s.gguf_run = argv[++i];
        } else if (a == "--lean") {
            s.level = 0;
        } else if (a == "--full") {
            s.level = 2;
        }
    }
#if defined(_WIN32)
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    s.tmp = fs::temp_directory_path() / ("q4-same-bits-" + std::to_string(pid));
    std::error_code ec;
    fs::remove_all(s.tmp, ec);
    fs::create_directories(s.tmp);
    env_clear();
    const auto want = [&s](const char * name, int level) {
        if (!s.only.empty()) {
            return s.only == name;
        }
        if (s.level < level) {
            std::printf("%s: not in this run (level %d of 2; it runs from level %d)\n", name, s.level, level);
            ++g_out;
        }
        return s.level >= level;
    };
    const auto guard = [](const std::string & name, const std::function<void()> & fn) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  f0 = g_fail;
        bool na = false;
        try {
            fn();
        } catch (const not_possible & np) {
            na = g_fail == f0;  // (a case that already failed a check stays failed)
            if (na) {
                ++g_na;
                g_na_why.push_back(name + ": " + np.why);
                std::printf("%s: skipped: %s\n", name.c_str(), np.why.c_str());
            }
        } catch (const std::exception & e) {
            const std::string more = g_more ? g_more() : std::string();
            SB_CHECK(false, "%s: %s%s%s", name.c_str(), e.what(), more.empty() ? "" : " | ", more.c_str());
        }
        env_clear();
        if (na) {
            return;
        }
        g_ok += g_fail == f0 ? 1 : 0;
        std::printf("%s: %s (%.1f s)\n", name.c_str(), g_fail == f0 ? "ok" : "FAILED",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    };
    try {
        // the tiers alone: four- and eight-layer models; running the model: the smaller ones (the emulation is slow)
        const tiny fitq_unit = load_fitq(s, 4), fitq_run = load_fitq(s, 2);
        const tiny gguf_unit = load_gguf(s, s.gguf_unit, "the cases on the tiers alone");
        const tiny gguf_run  = s.gguf_run == s.gguf_unit ? tiny() : load_gguf(s, s.gguf_run, "the cases that run the model");
        const tiny & g_run   = s.gguf_run == s.gguf_unit ? gguf_unit : gguf_run;
        // On a device a case that runs a model needs the device to give the same rows twice for that model: where
        // it does not, the case fails here with the reason (what it would compare means nothing).
        const auto repeats = [&](const tiny & t, const std::string & name) {
            try {
                probe(s, t);
            } catch (const std::exception & e) {
                t.probed      = 2;
                t.unstable_at = e.what();
            }
            if (t.probed == 2) {
                SB_CHECK(false, "%s: not run: this device does not give the same rows twice for this model (%s), so a "
                         "comparison of two runs proves nothing", name.c_str(), t.unstable_at.c_str());
                std::printf("%s: FAILED (not run)\n", name.c_str());
            }
            return t.probed != 2;
        };
        const auto pair = [&](const char * name, int level, const tiny & f, const tiny & g,
                              const std::function<void(const tiny &)> & fn, bool runs_model = true) {
            if (!want(name, level)) {
                return;
            }
            for (const tiny * t : {&f, &g}) {
                if (!t->m) {
                    continue;
                }
                const std::string full = std::string(name) + (t->fitq ? ", FITQ" : ", GGUF");
                if (s.level >= 2 && runs_model && std::string(name) != "twice" && !repeats(*t, full)) {
                    continue;
                }
                guard(full, [&] { fn(*t); });
            }
        };
        pair("twice", 0, fitq_run, g_run, [&](const tiny & t) { case_twice(s, t); });
        if (s.only == "twice_small" || (s.only.empty() && s.level >= 2)) {
            // FITQ widths below the kernels' tiles (a device only: the emulation has no tiles to fall short of)
            // and indexer heads of 16 (the main shape), 32, 64 and 128: a tensor-core score kernel takes some of
            // these and must leave the others to the general path
            const int64_t shapes[7][3] = {{64, 32, 16}, {64, 128, 16}, {128, 256, 16}, {256, 128, 16},
                                          {64, 64, 32}, {64, 64, 64}, {128, 64, 128}};
            for (const auto & sh : shapes) {
                guard("twice, FITQ, width " + std::to_string(sh[0]) + ", experts " + std::to_string(sh[1]) +
                          ", indexer " + std::to_string(sh[2]),
                      [&] {
                          const tiny t = load_fitq(s, 2, sh[0], sh[1], sh[2]);
                          case_twice(s, t);
                      });
            }
        }
        pair("counts", 0, fitq_unit, gguf_unit, [&](const tiny & t) { case_counts(s, t); }, false);
        pair("swap", 0, fitq_unit, gguf_unit, [&](const tiny & t) { case_swap(s, t); }, false);
        pair("capped", 0, fitq_unit, gguf_unit, [&](const tiny & t) { case_capped(s, t); }, false);
        pair("exact_cap", 0, fitq_run, g_run, [&](const tiny & t) { case_exact_cap(s, t); });
        pair("cards", 0, fitq_unit, gguf_unit, [&](const tiny & t) { case_cards(s, t); }, false);
        pair("answers", 0, fitq_run, g_run, [&](const tiny & t) { case_answers(s, t); });
        pair("lend", 0, fitq_run, g_run, [&](const tiny & t) { case_lend(s, t); });
        pair("profile", 1, fitq_run, g_run,
             [&](const tiny & t) { case_profile(s, t, t.fitq ? "start-fitq" : "start-gguf", false); });
        pair("profile_path", 1, fitq_run, g_run, [&](const tiny & t) {  // a folder whose name is not ASCII
            case_profile(s, t, t.fitq ? "d\xC3\xA9part-\xE6\xA8\xA1\xE5\x9E\x8B-fitq" : "d\xC3\xA9part-\xE6\xA8\xA1\xE5\x9E\x8B-gguf", true);
        });
        pair("profile_mode", 1, fitq_run, g_run, [&](const tiny & t) { case_profile_mode(s, t); });
        pair("profile_exact", 1, fitq_run, g_run, [&](const tiny & t) { case_profile_exact(s, t); });
        pair("kv_only", 0, fitq_run, g_run, [&](const tiny & t) { case_kv_only(s, t); });
        // (a GGUF model reads a prefix only with the rebuilt kernels switched on, which is not its default)
        const tiny none;
        pair("prefix", 1, fitq_run, s.level >= 2 ? g_run : none, [&](const tiny & t) { case_prefix(s, t); });
        if (s.only == "prefix_gguf" && g_run.m) {
            guard("prefix, GGUF", [&] { case_prefix(s, g_run); });
        }
        if (want("cpu_side", 0)) {
            if (s.level < 2 || repeats(fitq_run, "cpu_side, FITQ")) {
                guard("cpu_side, FITQ", [&] { case_cpu_side_fitq(s, fitq_run); });
            }
            if (gguf_unit.m) {
                guard("cpu_side, GGUF", [&] { case_cpu_side_gguf(s, gguf_unit); });
            }
        }
    } catch (const std::exception & e) {
        SB_CHECK(false, "same_bits: %s", e.what());
    }
    fs::remove_all(s.tmp, ec);
    for (const std::string & w : g_na_why) {
        std::printf("skipped, not possible here: %s\n", w.c_str());
    }
    const bool nothing = g_ok == 0 && g_fail == 0;
    std::printf("test_same_bits: %s (%d failures; %d cases passed; skipped: %d for a missing model file, %d not possible "
                "here; %d left out of this run by its level)\n",
                g_fail ? "FAILED" : (nothing ? "NOTHING TESTED" : (g_skip ? "incomplete" : "ok")), g_fail, g_ok, g_skip,
                g_na, g_out);
    // 77: a model file was missing or nothing at all was tested, so the run is not a pass
    return g_fail ? 1 : (g_skip > 0 || nothing ? 77 : 0);
}

}  // namespace q4sb
