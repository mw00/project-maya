// Project Maya - qwen4moe
//
// maya-qwen4moe, the Qwen4 MoE engine process: the command line, the start lines Maya's server and tools read
// (docs/qwen4moe/PROTOCOL.md sections 1, 2, 9 and 10.1), then the protocol loop (q4_serve). Exit codes: 0 after QUIT
// or the end of input (and for --help, --version, --info); 1 when a start fails (the file cannot be read, the backend
// cannot start); 2 for a bad command line and for a file that is not a Qwen4 MoE model (another architecture, the
// dense Qwen4, Qwen3.8-Flash-Next). The last stderr line of a failed start says why.

#include "q4_backend.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_serve.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

// --- platform: binary stdio on Windows, the CPU's features and cores ---------------------------------------------
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <fstream>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define Q4_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {

// The protocol writes '\n' and reads lines that may end in "\r\n": no text-mode translation on Windows.
void stdio_binary() {
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

#if defined(Q4_X86)
bool cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int v[4];
    __cpuidex(v, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) {
        r[i] = (unsigned) v[i];
    }
    return true;
#else
    return __get_cpuid_count(leaf, sub, &r[0], &r[1], &r[2], &r[3]) != 0;
#endif
}
#endif

// what the CPU can do (the log's first line); the reference itself is plain C++
std::string cpu_features() {
#if defined(Q4_X86)
    unsigned    r[4] = {0, 0, 0, 0};
    std::string s    = "x86-64";
    if (!cpuid(0, 0, r)) {
        return s;
    }
    const unsigned max_leaf = r[0];
    if (cpuid(1, 0, r)) {
        if (r[2] & (1u << 28)) {
            s += " AVX";
        }
        if (r[2] & (1u << 12)) {
            s += " FMA";
        }
        if (r[2] & (1u << 29)) {
            s += " F16C";
        }
    }
    if (max_leaf >= 7 && cpuid(7, 0, r)) {
        if (r[1] & (1u << 5)) {
            s += " AVX2";
        }
        if (r[1] & (1u << 16)) {
            s += " AVX-512";
        }
    }
    return s;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#else
    return "cpu";
#endif
}

// the physical cores this process may run on (the default --cpu-threads); the logical CPUs when that is unknown
int physical_cores() {
    const int logical = (int) std::max(1u, std::thread::hardware_concurrency());
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        return logical;
    }
    std::vector<char> buf(len);
    auto *            info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
        return logical;
    }
    int cores = 0;
    for (DWORD off = 0; off < len;) {
        auto * rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Size == 0) {
            break;
        }
        ++cores;
        off += rec->Size;
    }
    return cores > 0 ? std::min(cores, logical) : logical;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        return logical;
    }
    std::set<std::pair<int, int>> cores;
    int                           n = 0;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) {
            continue;
        }
        ++n;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream     fc(base + "core_id"), fp(base + "physical_package_id");
        int               core = -1, pkg = -1;
        if (!(fc >> core) || !(fp >> pkg)) {
            return n > 0 ? std::max(1, (int) CPU_COUNT(&set)) : logical;
        }
        cores.insert({pkg, core});
    }
    return cores.empty() ? logical : (int) cores.size();
#else
    return logical;
#endif
}

// --- the command line ------------------------------------------------------------------------------------------

std::string strf(const char * f, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

struct args {
    bool                 serve = false, info = false, help = false, version = false;
    std::string          model;
    int64_t              max_context = 0;  // 0: min(32768, the trained context)
    std::string          kv          = "f16";
    std::string          drafting    = "auto";
    int                  cpu_threads = 0;  // 0: the physical cores
    int64_t              prefill_chunk = 512;
    int                  parallel      = 1;
    std::string          backend       = "cpu";
    std::string          cal_file;
    bool                 eos_given = false;
    std::vector<int32_t> eos;
    std::vector<std::string> gpu_only;  // accepted, unused on the CPU path: "--gpus 0,1", ...
};

const char * const USAGE =
    "maya-qwen4moe - the Qwen4 MoE engine of Project Maya (one GGUF file, the server's stdio protocol)\n"
    "\n"
    "usage: maya-qwen4moe --serve --model <file.gguf> [options]\n"
    "       maya-qwen4moe --info --model <file.gguf>\n"
    "\n"
    "  --serve                  speak the protocol on stdin / stdout (docs/qwen4moe/PROTOCOL.md); may repeat\n"
    "  --model, --gguf, -m F    the model: a Qwen4 MoE GGUF (architecture qwen4exp)\n"
    "  --max-context, --ctx N   positions a conversation holds (default: the trained context, at most 32768)\n"
    "  --kv f16|q8              KV cache format (fp16 = f16)\n"
    "  --drafting auto|off|mtp  speculative drafting (the CPU backend drafts nothing)\n"
    "  --cpu-threads N          CPU threads (default: the physical cores)\n"
    "  --prefill-chunk N        prompt tokens per step: one PP line each, STOP looked at between (default 512)\n"
    "  --eos ID,...             the end ids (default: the GGUF's eos / eot / eom, <|im_end|>, <|endoftext|>)\n"
    "  --backend cpu|cuda|hip|sycl  the compute backend (default cpu)\n"
    "  --cal-file F             where measurements are kept (nothing is measured on the CPU backend)\n"
    "  --parallel N             conversations at once (this build: one)\n"
    "  --gpus L, --reserve-gb G, --layer-split V, --profile F   GPU placement (unused on the CPU backend)\n"
    "  --info                   print what the model loader sees and exit\n"
    "  --version, --help\n"
    "\n"
    "environment: MAYA_Q4_SNAPSHOTS (restore points kept, default 8), MAYA_Q4_SNAPSHOT_EVERY (also one every N\n"
    "tokens of a long prompt, default 4096; 0: only at the prompt's end)\n";

bool to_int(const std::string & s, int64_t lo, int64_t hi, int64_t & v) {
    if (s.empty()) {
        return false;
    }
    char *          end = nullptr;
    const long long x   = std::strtoll(s.c_str(), &end, 10);
    if (end != s.c_str() + s.size() || x < lo || x > hi) {
        return false;
    }
    v = x;
    return true;
}

bool to_ids(const std::string & s, std::vector<int32_t> & out) {
    out.clear();
    size_t p = 0;
    while (p <= s.size()) {
        const size_t q = std::min(s.find(',', p), s.size());
        int64_t      v = 0;
        if (!to_int(s.substr(p, q - p), 0, INT32_MAX, v)) {
            return false;
        }
        out.push_back((int32_t) v);
        p = q + 1;
    }
    return !out.empty();
}

// "" or what is wrong with the command line
std::string parse_args(int argc, char ** argv, args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto              value = [&](std::string & v) -> bool {
            if (i + 1 >= argc) {
                return false;
            }
            v = argv[++i];
            return true;
        };
        std::string v;
        int64_t     n = 0;
        if (f == "--serve") {
            a.serve = true;
        } else if (f == "--info") {
            a.info = true;
        } else if (f == "--help" || f == "-h") {
            a.help = true;
        } else if (f == "--version") {
            a.version = true;
        } else if (f == "--model" || f == "--gguf" || f == "-m") {
            if (!value(a.model) || a.model.empty()) {
                return f + " needs a file";
            }
        } else if (f == "--max-context" || f == "--ctx") {
            if (!value(v) || !to_int(v, 16, INT32_MAX, n)) {
                return f + " needs a number of positions from 16 up";
            }
            a.max_context = n;
        } else if (f == "--kv") {
            if (!value(v) || (v != "f16" && v != "fp16" && v != "q8")) {
                return "--kv needs f16 or q8";
            }
            a.kv = v == "fp16" ? "f16" : v;
        } else if (f == "--drafting") {
            if (!value(v) || (v != "auto" && v != "off" && v != "mtp")) {
                return "--drafting needs auto, off or mtp";
            }
            a.drafting = v;
        } else if (f == "--cpu-threads") {
            if (!value(v) || !to_int(v, 1, 4096, n)) {
                return "--cpu-threads needs a number from 1 up";
            }
            a.cpu_threads = (int) n;
        } else if (f == "--prefill-chunk") {
            if (!value(v) || !to_int(v, 1, INT32_MAX, n)) {
                return "--prefill-chunk needs a number of tokens from 1 up";
            }
            a.prefill_chunk = n;
        } else if (f == "--parallel") {
            if (!value(v) || !to_int(v, 1, 1024, n)) {
                return "--parallel needs a number from 1 up";
            }
            a.parallel = (int) n;
        } else if (f == "--eos") {
            if (!value(v) || !to_ids(v, a.eos)) {
                return "--eos needs token ids: <id>,<id>,...";
            }
            a.eos_given = true;
        } else if (f == "--backend") {
            if (!value(v) || (v != "cpu" && v != "cuda" && v != "hip" && v != "sycl")) {
                return "--backend needs cpu, cuda, hip or sycl";
            }
            a.backend = v;
        } else if (f == "--cal-file") {
            if (!value(a.cal_file)) {
                return "--cal-file needs a file";
            }
        } else if (f == "--gpus" || f == "--reserve-gb" || f == "--layer-split" || f == "--profile") {
            if (!value(v)) {
                return f + " needs a value";
            }
            if (f == "--reserve-gb") {
                char *       end = nullptr;
                const double g   = std::strtod(v.c_str(), &end);
                if (v.empty() || end != v.c_str() + v.size() || !(g >= 0.0)) {
                    return "--reserve-gb needs a number of GB, 0 or more";
                }
            }
            a.gpu_only.push_back(f + " " + v);
        } else {
            return "unknown argument '" + f + "' (maya-qwen4moe --help lists the flags)";
        }
    }
    return "";
}

void say(const std::string & s) {
    std::cerr << s << '\n';
    std::cerr.flush();
}

int fail(const std::string & why, int code) {
    say("maya-qwen4moe: error: " + why);
    return code;
}

// The token ids of the end set (PROTOCOL.md 4.4) and the texts of those ids that are not a Qwen end marker.
std::vector<int32_t> end_ids_of(const q4::model & m, std::vector<std::string> & odd) {
    const q4::gguf_model_file & f = m.file();
    const uint32_t              V = m.hp().n_vocab;
    std::set<int32_t>           ids;
    const q4::gguf_kv *         tk   = f.kv("tokenizer.ggml.tokens");
    auto                        text = [&](int32_t id) -> std::string {
        return tk && (size_t) id < tk->strs.size() ? tk->strs[(size_t) id] : std::string();
    };
    for (const char * k : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
        uint32_t id = 0;
        try {
            if (!f.get(k, id)) {
                continue;
            }
        } catch (const std::exception &) {
            continue;
        }
        if (id >= V) {
            odd.push_back(strf("%s %u is outside the vocabulary of %u (left out)", k, id, V));
            continue;
        }
        ids.insert((int32_t) id);
        const std::string t = text((int32_t) id);
        if (t != "<|im_end|>" && t != "<|endoftext|>") {
            odd.push_back(strf("%s %u is \"%s\", not <|im_end|> or <|endoftext|>: the server may not count it as "
                               "an end", k, id, t.c_str()));
        }
    }
    if (tk) {
        for (size_t i = 0; i < tk->strs.size() && i < V; ++i) {
            if (tk->strs[i] == "<|im_end|>" || tk->strs[i] == "<|endoftext|>") {
                ids.insert((int32_t) i);
            }
        }
    }
    return std::vector<int32_t>(ids.begin(), ids.end());
}

std::string id_list(const std::vector<int32_t> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? "," : "") + std::to_string(v[i]);
    }
    return s.empty() ? std::string("none") : s;
}

int env_int(const char * name, int64_t lo, int64_t hi, int64_t def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == 0) {
        return (int) def;
    }
    int64_t n = 0;
    if (!to_int(v, lo, hi, n)) {
        say(strf("maya-qwen4moe: WARNING - %s=%s is not a number from %lld to %lld; using %lld", name, v,
                 (long long) lo, (long long) hi, (long long) def));
        return (int) def;
    }
    return (int) n;
}

int run(int argc, char ** argv) {
    args              a;
    const std::string bad = parse_args(argc, argv, a);
    if (a.help) {
        std::cout << USAGE;
        std::cout.flush();
        return 0;
    }
    if (a.version) {
        std::cout << "maya-qwen4moe " << q4::engine_version() << "\n";
        std::cout.flush();
        return 0;
    }

    const int threads = a.cpu_threads > 0 ? a.cpu_threads : physical_cores();
    say(strf("maya-qwen4moe: %s, %s, %d threads", q4::engine_version(), cpu_features().c_str(), threads));
    if (!bad.empty()) {
        return fail(bad, 2);
    }
    if (!a.serve && !a.info) {
        return fail("nothing to do: give --serve (the stdio protocol) or --info", 2);
    }
    if (a.model.empty()) {
        return fail("--model <file.gguf> is needed", 2);
    }
    if (a.backend != "cpu") {
        return fail("the " + a.backend + " backend is not built into this maya-qwen4moe yet; --backend cpu runs the "
                    "CPU reference", 2);
    }

    // what the file is: anything but a Qwen4 MoE model is refused with exit code 2
    try {
        std::unique_ptr<q4::gguf_model_file> f = q4::gguf_model_file::open(a.model);
        std::string                          arch, pre;
        uint32_t                             experts = 0, blocks = 0, nextn = 0;
        if (!f->get("general.architecture", arch)) {
            return fail(a.model + " is not a model GGUF (no general.architecture)", 2);
        }
        if (arch != "qwen4exp") {
            return fail(a.model + " is not a Qwen4 MoE model: its architecture is \"" + arch +
                        "\", maya-qwen4moe runs \"qwen4exp\"", 2);
        }
        f->get(arch + ".expert_count", experts);
        if (experts == 0) {
            return fail(a.model + " is the dense Qwen4 (expert_count 0): maya-qwen4moe runs the Qwen4 MoE models only",
                        2);
        }
        f->get("tokenizer.ggml.pre", pre);
        f->get(arch + ".block_count", blocks);
        f->get(arch + ".nextn_predict_layers", nextn);
        if (pre == "qwen35" && blocks - std::min(blocks, nextn) == 48) {
            return fail(a.model + " is Qwen3.8-Flash-Next (tokenizer qwen35, 48 layers): it runs on Maya's engine "
                        "for it, not on maya-qwen4moe", 2);
        }
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }

    std::unique_ptr<q4::model> m;
    const auto                 t_load = std::chrono::steady_clock::now();
    try {
        m = q4::model::load(a.model);
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
    const q4::hparams & hp = m->hp();
    uint32_t            n_recr = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        n_recr += hp.is_recr[il] ? 1 : 0;
    }
    std::vector<std::string> odd;
    std::vector<int32_t>     ends = end_ids_of(*m, odd);
    if (a.eos_given) {
        for (int32_t id : a.eos) {
            if ((uint32_t) id >= hp.n_vocab) {
                return fail(strf("--eos %d is outside the vocabulary of %u", id, hp.n_vocab), 2);
            }
        }
        ends = a.eos;
        std::sort(ends.begin(), ends.end());
        ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    }

    if (a.info) {
        std::cout << "maya-qwen4moe " << q4::engine_version() << "\n";
        std::cout << "file " << a.model << ": " << m->file().n_parts() << " part(s), "
                  << strf("%.3f GiB", (double) m->file().file_bytes() / (1u << 30)) << ", GGUF v" << m->file().version()
                  << ", " << m->file().tensors().size() << " tensors\n";
        for (const std::string & l : m->describe()) {
            std::cout << l << "\n";
        }
        std::cout << "types " << m->type_summary() << "\n";
        std::cout << "mtp " << (m->has_mtp() ? "usable" : "none") << (m->mtp_note().empty() ? "" : ": ")
                  << m->mtp_note() << "\n";
        std::cout << "end ids " << id_list(ends) << (a.eos_given ? " (--eos)" : "") << "\n";
        for (const std::string & o : odd) {
            std::cout << "note " << o << "\n";
        }
        std::cout.flush();
        return 0;
    }

    say(strf("maya-qwen4moe: model %s: %s, %u layers (%u recurrent, %u attention), %u experts top-%u, vocabulary %u, "
             "trained context %u", a.model.c_str(), hp.arch.c_str(), hp.n_layer, n_recr, hp.n_layer - n_recr,
             hp.n_expert, hp.n_expert_used.empty() ? 0u : hp.n_expert_used[0], hp.n_vocab, hp.n_ctx_train));
    say(strf("maya-qwen4moe: model family %s (tokenizer %s)%s, %s; weights mapped: %.2f GiB (%s), read as they are "
             "used", q4::family_name(hp.fam), hp.tokenizer_pre.empty() ? "-" : hp.tokenizer_pre.c_str(),
             hp.name.empty() ? "" : (", \"" + hp.name + "\"").c_str(),
             m->has_mtp() ? "MTP block present" : "no MTP block", (double) m->file().data_bytes() / (1u << 30),
             m->type_summary().c_str()));
    if (hp.fam == q4::family::unknown) {
        say("maya-qwen4moe: WARNING - " + a.model + ": tokenizer.ggml.pre is \"" + hp.tokenizer_pre +
            "\", neither Qwen4's \"qwen4\" nor Qwen3.8's \"qwen35\"; running it as Qwen4");
    }
    for (const std::string & o : odd) {
        say("maya-qwen4moe: WARNING - " + o);
    }
    if (ends.empty()) {
        say("maya-qwen4moe: WARNING - no end id (no eos in the GGUF, no <|im_end|> or <|endoftext|>): answers end at "
            "max_new or a STOP");
    }

    // the context
    int64_t ctx = a.max_context;
    if (ctx == 0) {
        ctx = std::min<int64_t>(32768, hp.n_ctx_train > 0 ? (int64_t) hp.n_ctx_train : 32768);
        ctx = std::max<int64_t>(ctx, 16);
    } else if (hp.n_ctx_train > 0 && ctx > (int64_t) hp.n_ctx_train) {
        say(strf("maya-qwen4moe: WARNING - --max-context %lld is above the trained context %u: positions past it may "
                 "not work", (long long) ctx, hp.n_ctx_train));
    }

    // the knobs
    const int snaps = env_int("MAYA_Q4_SNAPSHOTS", 0, 64, 8);
    const int every = env_int("MAYA_Q4_SNAPSHOT_EVERY", 0, INT32_MAX, 4096);
    say(strf("maya-qwen4moe: env MAYA_Q4_SNAPSHOTS=%d MAYA_Q4_SNAPSHOT_EVERY=%d (restore points kept, and one every "
             "N tokens of a long prompt besides the one at its end)", snaps, every));
    if (!a.gpu_only.empty()) {
        std::string s;
        for (const std::string & g : a.gpu_only) {
            s += (s.empty() ? "" : ", ") + g;
        }
        say("maya-qwen4moe: " + s + ": unused, the CPU backend places nothing on a GPU");
    }
    if (a.parallel > 1) {
        say(strf("maya-qwen4moe: WARNING - --parallel %d: this build runs one conversation at a time", a.parallel));
    }

    // the backend
    std::unique_ptr<q4::backend> be;
    try {
        q4::cpu_backend_options co;
        co.n_threads = threads;
        co.n_ctx     = ctx;
        co.n_seq_max = 1;
        be           = q4::make_cpu_backend(*m, co);
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
    const q4::backend_info   bi = be->info();
    const q4::backend_memory bm = be->memory();
    say(strf("maya-qwen4moe: backend %s: %s; ready in %.2f s", bi.name.c_str(), bi.description.c_str(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count()));
    say(strf("maya-qwen4moe: context %lld, kv %s (the CPU reference keeps %s) %.2f GiB at the full context, recurrent "
             "state %.2f MiB, snapshots %d (each a whole sequence state on the CPU backend)", (long long) ctx,
             a.kv.c_str(), bi.kv_type.c_str(), (double) bm.kv_per_input * (double) ctx / (1u << 30),
             (double) bm.state_per_seq / (1u << 20), snaps));
    say("maya-qwen4moe: end ids " + id_list(ends) + (a.eos_given ? " (--eos)" : " (from the GGUF)"));
    if (!a.cal_file.empty()) {
        say("maya-qwen4moe: --cal-file " + a.cal_file + ": nothing to measure on the CPU backend");
    }
    say(std::string("drafting: off - the CPU backend drafts nothing (--drafting ") + a.drafting + ")");

    q4::serve_options so;
    so.arch           = hp.arch;
    so.kv             = a.kv;
    so.spec           = "off";
    so.mtp            = false;
    so.n_ctx          = ctx;
    so.prefill_chunk  = a.prefill_chunk;
    so.end_ids        = ends;
    so.snapshots_max  = snaps;
    so.snapshot_every = every;

    if (a.parallel > 1) {
        std::cout << "NOTE maya-qwen4moe runs one conversation at a time (--parallel " << a.parallel << " asked)\n";
        std::cout.flush();
    }
    int rc = 0;
    try {
        q4::serve_session s(*be, so, std::cin, std::cout, std::cerr);
        rc = s.run();
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
    if (rc != 0) {
        // stdout is gone (the server ended); the input reader may still be blocked: end here
        say("maya-qwen4moe: the protocol output closed; ending");
        std::fflush(nullptr);
        std::_Exit(rc);
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    stdio_binary();
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
}
