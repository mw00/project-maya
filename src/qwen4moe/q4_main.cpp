// Project Maya - qwen4moe
//
// maya-qwen4moe, the Qwen4 MoE engine process: the command line, the start lines Maya's server and tools read
// (docs/qwen4moe/PROTOCOL.md sections 1, 2, 9 and 10.1), then the protocol loop (q4_serve). Exit codes: 0 after QUIT
// or the end of input (and for --help, --version, --info); 1 when a start fails (the file cannot be read, the backend
// cannot start) and when stdout closes under it (the server is gone; SIGPIPE is ignored so that a write fails
// instead); 2 for a bad command line and for a file that is not a Qwen4 MoE model (another architecture, the dense
// Qwen4, Qwen3.8-Flash-Next by plan 2.3's signals). The last stderr line of a failed start says why. On Windows the
// arguments are read as UTF-8 from the wide command line, so a model path in any script opens.

#include "q4_backend.h"
#include "q4_cal.h"
#include "q4_check.h"
#include "q4_dev.h"  // make_gpu_backend (linked when Q4_WITH_CUDA or Q4_WITH_HIP)
#include "q4_draft.h"
#include "q4_draft_cal.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "q4_threads.h"  // the physical-core thread count and the NUMA placement (q4_numa.h)
#include "q4_steer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// --- platform: binary stdio and UTF-8 arguments on Windows, the CPU's features and cores --------------------------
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
#include <shellapi.h>  // CommandLineToArgvW (shell32: in MinGW's and MSVC's default libraries)
#if defined(_MSC_VER)
#pragma comment(lib, "shell32.lib")
#endif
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

#if defined(_WIN32)
// The command line as UTF-8: main's argv is in the ANSI code page, where a path's other characters become '?'.
// q4_gguf opens a UTF-8 path with CreateFileW. False (argv kept) when Windows cannot give it.
bool utf8_args(std::vector<std::string> & out) {
    int      n = 0;
    LPWSTR * w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (w == nullptr) {
        return false;
    }
    out.clear();
    for (int i = 0; i < n; ++i) {
        const int   len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(len > 1 ? (size_t) len : 1, '\0');
        if (len > 1) {
            WideCharToMultiByte(CP_UTF8, 0, w[i], -1, &s[0], len, nullptr, nullptr);
        }
        s.resize(std::strlen(s.c_str()));
        out.push_back(s);
    }
    LocalFree(w);
    return n > 0;
}
#endif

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

// --- the command line ------------------------------------------------------------------------------------------

std::string strf(const char * f, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

// A fingerprint of a model file's bytes (FNV-1a, 64 bits): its first 16 MiB (the GGUF header, its metadata and the
// first tensors) and 64 KiB at 16 places spread over the rest. A file replaced in place by another of the same name,
// size and geometry (a fine-tune, another quantization) differs there. "0": it could not be read.
std::string file_fingerprint(const std::string & path, uint64_t size) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        return "0";
    }
    uint64_t             h = 1469598103934665603ull;
    std::vector<char>    buf;
    auto                 hash_at = [&](uint64_t at, uint64_t n) {
        n = std::min<uint64_t>(n, size > at ? size - at : 0);
        buf.resize((size_t) n);
        f.clear();
        f.seekg((std::streamoff) at);
        f.read(buf.data(), (std::streamsize) n);
        if (!f) {
            return false;
        }
        for (char c : buf) {
            h = (h ^ (uint8_t) c) * 1099511628211ull;
        }
        return true;
    };
    const uint64_t head = 16ull << 20, piece = 64ull << 10;
    if (!hash_at(0, head)) {
        return "0";
    }
    if (size > head) {
        for (uint64_t k = 1; k <= 16; ++k) {
            const uint64_t at = head + (size - head) / 17 * k;
            if (!hash_at(at, piece)) {
                return "0";
            }
        }
    }
    return strf("%016llx", (unsigned long long) h);
}

// --control-vector-scaled's list: FILE:SCALE[,FILE:SCALE...]; a file may hold a ':', the last one splits.
bool parse_cvec_list(const std::string & text, std::vector<std::pair<std::string, float>> & out) {
    size_t at = 0;
    for (;;) {
        const size_t comma = text.find(',', at);
        const std::string entry = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        const size_t colon = entry.rfind(':');
        if (entry.empty() || colon == std::string::npos || colon == 0 || colon + 1 == entry.size()) {
            return false;
        }
        const std::string num = entry.substr(colon + 1);
        char *            end = nullptr;
        const double      scale = std::strtod(num.c_str(), &end);
        if (end != num.c_str() + num.size() || !std::isfinite(scale)) {
            return false;
        }
        out.emplace_back(entry.substr(0, colon), (float) scale);
        if (comma == std::string::npos) {
            return true;
        }
        at = comma + 1;
    }
}

struct args {
    bool                 serve = false, info = false, help = false, version = false, backends = false;
    std::string          model;
    std::string          ple;                  // --ple: a table file on its own, in place of the model's table part
    int64_t              max_context = 0;  // 0: min(32768, the trained context)
    std::string          kv          = "f16";
    std::string          drafting    = "auto";
    float                spec_min_p  = 0.5f;   // --spec-min-p: the MTP draft's confidence floor
    bool                 spec_min_p_given = false;
    std::string          draft_ids;            // --draft-ids (else MAYA_Q4_DRAFT_IDS): what auto measures with
    bool                 sampler_test = false;
    int                  cpu_threads = 0;  // 0: the physical cores
    int64_t              prefill_chunk = 512;
    int                  parallel      = 1;
    int                  prompt_cache  = -1;  // restore points kept (-1: MAYA_Q4_SNAPSHOTS)
    std::string          backend       = "cpu";
    std::string          cal_file;
    std::string          profile;              // --profile: the expert profile beside the store (a GPU backend's)
    bool                 ignore_cal  = false;  // --ignore-cal: the store is neither read nor written
    bool                 recalibrate = false;  // --recalibrate: measure again what the store has
    bool                 prefill_chunk_given = false;
    bool                 eos_given = false;
    std::vector<int32_t> eos;
    // residual steering (PARITY.md: control-vectors, ablation): a control vector and/or a refusal direction
    std::vector<std::pair<std::string, float>> cvec_files;  // --control-vector FILE (1) / --control-vector-scaled
    int                  cvec_first  = -1;   // --control-vector-layer-range A B (-1: 1 .. the last)
    int                  cvec_last   = -1;
    bool                 cvec_project = false;  // --cvec-mode project
    int                  cvec_single  = -1;     // --cvec-dir single:L (-1: each layer's own direction)
    std::string          ablate_file;           // --ablate FILE
    bool                 ablate_default = true; // --ablate-default on|off
    int                  ablate_layer   = -1;   // --ablate-layer N
    double               ablate_scale   = 0.0;  // --ablate-scale F (0: the file's maya.ablate.scale, else 1)
    std::vector<std::string> gpu_only;  // accepted, unused on the CPU path: "--gpus 0,1", ...
    std::vector<std::string> glm_only;  // GLM's flags the Models page may write (PROTOCOL.md 1.1): ignored
    // the one-shot greedy mode (q4_modes): --ids / --prompt-ids, --tokens, -n, --dump-logits; --repeatable
    bool                 ids_mode   = false;
    std::vector<int32_t> ids;
    std::string          ids_text;   // --ids' value or --tokens' file, parsed after the loop
    std::string          ids_flag;
    int64_t              n_predict  = 16;
    std::string          dump_logits;
    bool                 repeatable = false;
    // the one-shot run's sampler (q4_sampler.h): --temperature, --top-p, --top-k, --min-p, --seed, --greedy,
    // --print-text, --no-stop
    q4::sampling_params  sp;
    float                temperature = 0.0f;  // <= 0: greedy (a run without the flags is greedy, as it always was)
    bool                 temperature_given = false;
    bool                 greedy        = false;  // --greedy: greedy whatever --temperature says
    bool                 seed_given    = false;
    uint64_t             seed          = 0;
    bool                 print_text    = false;  // --print-text: the written tokens' text on stdout
    bool                 no_stop       = false;  // --no-stop: the end ids do not end the run
    bool                 parts_check   = false;  // --parts-check: the prompt read in one step and in parts
    int64_t              parts         = 0;      // --parts: tokens a part (0: eight parts)
    // the measurements of q4_modes: --ppl FILE, --kld FILE [--kld-save OUT] [--chunks N], --bench-lane [LAYER]
    std::string ppl;
    std::string kld;
    std::string kld_save;
    int64_t     chunks      = 0;  // --chunks: 0, every chunk of the reference file
    bool        bench_lane  = false;
    int64_t     bench_layer = -1;
    // one picture through the vision tower alone: --encode-image FILE --dump-image OUT [--size WxH] --mmproj FILE
    std::string encode_image;
    std::string dump_image;
    std::string mmproj;
    int64_t     enc_width  = 0;
    int64_t     enc_height = 0;
};

const char * const USAGE =
    "maya-qwen4moe - the Qwen4 MoE engine of Project Maya (one GGUF file, the server's stdio protocol)\n"
    "\n"
    "usage: maya-qwen4moe --serve --model <file.gguf> [options]\n"
    "       maya-qwen4moe --info --model <file.gguf>\n"
    "       maya-qwen4moe --check-file FILE... (headers only: the llama.cpp c1ba741d format? --check-file --help)\n"
    "       maya-qwen4moe --model <file.gguf> --ids <id>,<id>,... | --tokens <file> [-n N] [--dump-logits F]\n"
    "       maya-qwen4moe --model <file.gguf> --ppl FILE | --kld FILE [--kld-save OUT] [--chunks N]\n"
    "       maya-qwen4moe --model <file.gguf> --bench-lane [LAYER]\n"
    "       maya-qwen4moe --mmproj <file.gguf> --encode-image PICTURE --dump-image OUT [--size WxH]\n"
    "\n"
    "  --serve                  speak the protocol on stdin / stdout (docs/qwen4moe/PROTOCOL.md); may repeat\n"
    "  --model, --gguf, -m F    the model: a Qwen4 MoE GGUF (architecture qwen4exp)\n"
    "  --ple FILE               a table file on its own (one tensor, per_layer_token_embd.weight, the repo's\n"
    "                           engram/*.gguf_file): it replaces the model's n-gram table, whose own table part may\n"
    "                           then be absent (llama.cpp's --ple)\n"
    "  --max-context, --ctx N   positions a conversation holds (default: the trained context, at most 32768)\n"
    "  --kv f16|q8              KV cache format (fp16 = f16)\n"
    "  --drafting auto|on|off|mtp|lookup|mtp+lookup\n"
    "                           drafts checked in one step (greedy tokens unchanged): mtp = the MTP block inside the\n"
    "                           model file, lookup = the conversation's own text, on = both; auto (default): what\n"
    "                           was measured on this PC (--cal-file), measured on --draft-ids' requests when there\n"
    "                           is no record, else the backend's default (the CPU backend: off)\n"
    "  --spec-min-p P           the MTP draft's confidence floor, 0..1 (default 0.5; GEN spec_min_p= per request)\n"
    "  --draft-ids F            requests for auto's measurement: a line of comma-separated ids each (default\n"
    "                           MAYA_Q4_DRAFT_IDS)\n"
    "  --sampler-test           check speculative sampling against the plain draw (no model) and exit\n"
    "  --cpu-threads N          CPU threads (default: the physical cores)\n"
    "  --prefill-chunk N        prompt tokens per step: one PP line each, STOP looked at between (default 512)\n"
    "  --prefill auto|N         the same (GLM's name; auto: 512)\n"
    "  --eos ID,...             the end ids (default: llama.cpp's end-of-generation set for the GGUF's vocabulary:\n"
    "                           its eos / eot / eom, the FIM pad / repo / file-separator tokens, <|im_end|>, ...)\n"
    "  --backend cpu|cuda|hip|sycl  the compute backend (default cpu)\n"
    "  --cal-file F             the calibration store: what this PC measured for this model quant, read at the\n"
    "                           start (cpu threads, prompt chunk) and written after a measurement\n"
    "  --ignore-cal             do not read or write the store (the flags' defaults are used)\n"
    "  --recalibrate            measure again what the store has (--drafting auto), instead of reading it\n"
    "  --control-vector F       a control vector GGUF (llama.cpp's format, scale 1) on the residual stream; --serve\n"
    "                           requests switch it (cvec=0|1), INFO cvec=1\n"
    "  --control-vector-scaled F:SCALE[,F:SCALE...]  the same with scales (the files' directions are summed)\n"
    "  --control-vector-layer-range A B  the layers it follows, inclusive (default 1 .. the last)\n"
    "  --cvec-mode add|project  h += s v (default) or h -= s (h . v) v, v unit\n"
    "  --cvec-dir per-layer|single:L  each layer's own direction (default) or layer L's everywhere (project)\n"
    "  --ablate F               a refusal direction (a control vector GGUF) projected out of every layer's writes;\n"
    "                           --serve requests switch it (ablate=1 / ablate=0), INFO ablate=1 ablate_default=N\n"
    "  --ablate-default on|off  on (default): every request projects it; off: only those with ablate=1\n"
    "  --ablate-layer N         which direction.N of the file (default: its only one)\n"
    "  --ablate-scale F         the strength (default: the file's maya.ablate.scale, else 1)\n"
    "  --parallel N             conversations at once, a sequence each (default 1; a GEN then carries rid=<id>)\n"
    "  --prompt-cache N         restore points kept per conversation, 0..64 (default MAYA_Q4_SNAPSHOTS, 8)\n"
    "  --gpus L, --reserve-gb G, --layer-split V   GPU placement (unused on the CPU backend)\n"
    "  --profile F              the expert profile (a GPU backend's; the CPU backend keeps none, ignored)\n"
    "  --vram-reserve-mib N, --expert-cache V, --kv-streaming V, --kv-resident N, --dflash F\n"
    "                           GLM's flags (a config the Models page wrote for GLM): ignored, one log line each\n"
    "  --info                   print what the model loader sees and exit\n"
    "  --ids, --prompt-ids L    a one-shot greedy run over these prompt ids: stdout \"ids <id>,...\", the tokens\n"
    "                           written (it ends at an end id, which is written); the timing on stderr\n"
    "  --tokens F               the same with the ids read from a file (separated by commas or white space)\n"
    "  -n, --n-predict N        tokens a one-shot run writes (default 16; 0: only read the prompt)\n"
    "  --dump-logits F          with --ids / --tokens: every logit row a token is picked from, to F (int32 n_vocab,\n"
    "                           int32 0, then the rows as float32, little-endian), to compare two builds bit for bit\n"
    "  --temperature T          with --ids / --tokens: sample with T instead of picking the largest logit (T > 0; the\n"
    "                           chain is GEN's, q4_sampler.h; default 0: greedy)\n"
    "  --top-p P, --top-k N, --min-p P   the sampler's nucleus, top-k and min-p (GEN's keys; default: off)\n"
    "  --seed N                 the sampled run's seed: decimal digits (default: one drawn and reported on stderr)\n"
    "  --greedy                 with --ids / --tokens: the largest logit whatever --temperature says\n"
    "  --print-text             with --ids / --tokens: the written tokens' text on stdout, the line of ids on stderr\n"
    "  --no-stop                with --ids / --tokens: the end ids do not end the run (all -n tokens are written)\n"
    "  --parts-check            with --ids / --tokens: read the prompt in one step, then again in parts of --parts\n"
    "                           tokens: the last row must be the same bit for bit and the -n tokens after it the\n"
    "                           same (exit code 1 when they are not; the check-modes row)\n"
    "  --parts N                with --parts-check: tokens a part (default: the prompt's length / 8)\n"
    "  --repeatable             the same bits on every run, start and backend lane (the CPU backend always is); a\n"
    "                           sampled run needs --seed with it (a drawn seed would differ)\n"
    "  --ppl FILE               perplexity: one sequence a line (token ids separated by commas or white space), each\n"
    "                           id from the second on scored against the row before it; a total line on stdout\n"
    "  --kld FILE               KL divergence against a reference logits file (a --kl-divergence-base file: \"_logits_\",\n"
    "                           n_ctx, n_vocab, n_chunk, the chunks' tokens, then per row a float32 scale and min and a\n"
    "                           uint16 per logit): mean, median, p99 and max KL, top-1 agreement, both perplexities\n"
    "  --kld-save OUT           with --kld: this run's own log-probabilities in the same layout, a reference for another\n"
    "                           setting's --kld (two settings of this engine compared, the reference's noise left out)\n"
    "  --chunks N               with --kld: score the first N chunks of the file (default: all)\n"
    "  --bench-lane [LAYER]     the CPU lane's speed on the model's weights: one token through a layer's routed experts\n"
    "                           (a decoded token's cost) and a prefill step, at one thread and at --cpu-threads\n"
    "  --encode-image FILE      one picture through the vision tower alone (no text model): a raw 8-bit RGB file with\n"
    "                           --size WxH, or an MMI1 file (the GENI picture file; its first picture)\n"
    "  --dump-image OUT         with --encode-image: the picture's rows, nx * ny rows of n_embd float32, little endian\n"
    "  --size WxH               with --encode-image: a raw RGB file's width and height\n"
    "  --mmproj FILE            with --encode-image: the model's vision projector (clip.*, qwen3vl_merger)\n"
    "  --backends               the compute backends this build carries: cpu, then the GPU one it was built with\n"
    "                           (cuda or hip; nothing there when it was built without one), and exit\n"
    "  --version, --help\n"
    "\n"
    "environment: MAYA_Q4_SNAPSHOTS (restore points kept, default 8), MAYA_Q4_SNAPSHOT_MIB (the MiB they hold\n"
    "together, default one sequence at the full context; 0: none kept), MAYA_Q4_SNAPSHOT_EVERY (also one every N\n"
    "tokens of a long prompt, default 4096; 0: only at the prompt's end), MAYA_Q4_SNAPSHOT_WRITTEN (one every N\n"
    "written tokens, default 1024; 0: none); kept conversations: MAYA_Q4_SLOT_KEEP (1: on, default 0),\n"
    "MAYA_Q4_SLOT_CAP (kept besides the live one, default 4), MAYA_Q4_SLOT_MIN (the shortest kept, tokens, default\n"
    "1024), MAYA_Q4_SLOT_MIB (their RAM, default 0: no limit), MAYA_Q4_SLOT_FILE (written at QUIT, read at the start;\n"
    "default <model>.q4slots), MAYA_Q4_SLOT_FILE_MIB (its cap, default 16384); MAYA_Q4_WATCHDOG_S (a request that\n"
    "writes no line for that long ends the engine, issue #29, exit code 4; default 1800, 0: off)\n";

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
        } else if (f == "--backends") {
            a.backends = true;
        } else if (f == "--model" || f == "--gguf" || f == "-m") {
            if (!value(a.model) || a.model.empty()) {
                return f + " needs a file";
            }
        } else if (f == "--ple") {
            if (!value(a.ple) || a.ple.empty()) {
                return "--ple needs a file (an n-gram table on its own: per_layer_token_embd.weight, the model's "
                       "table part may then be absent)";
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
            if (!value(v) || (v != "auto" && v != "on" && v != "off" && v != "mtp" && v != "lookup" &&
                              v != "mtp+lookup")) {
                return "--drafting needs auto, on, off, mtp, lookup or mtp+lookup";
            }
            a.drafting = v;
        } else if (f == "--spec-min-p") {
            char * end = nullptr;
            if (!value(v) || (a.spec_min_p = std::strtof(v.c_str(), &end), end != v.c_str() + v.size()) ||
                !(a.spec_min_p >= 0.0f && a.spec_min_p <= 1.0f)) {
                return "--spec-min-p needs a number from 0 to 1";
            }
            a.spec_min_p_given = true;
        } else if (f == "--draft-ids") {
            if (!value(a.draft_ids)) {
                return "--draft-ids needs a file";
            }
        } else if (f == "--sampler-test") {
            a.sampler_test = true;
        } else if (f == "--cpu-threads") {
            if (!value(v) || !to_int(v, 1, 4096, n)) {
                return "--cpu-threads needs a number from 1 up";
            }
            a.cpu_threads = (int) n;
        } else if (f == "--prefill-chunk") {
            if (!value(v) || !to_int(v, 1, INT32_MAX, n)) {
                return "--prefill-chunk needs a number of tokens from 1 up";
            }
            a.prefill_chunk       = n;
            a.prefill_chunk_given = true;
        } else if (f == "--prefill") {  // GLM's spelling (maya.py and the Models page write `--prefill auto`)
            if (!value(v) || (v != "auto" && !to_int(v, 1, INT32_MAX, n))) {
                return "--prefill needs auto or a number of tokens from 1 up";
            }
            a.prefill_chunk       = v == "auto" ? 512 : n;
            a.prefill_chunk_given = true;
        } else if (f == "--parallel") {
            if (!value(v) || !to_int(v, 1, 1024, n)) {
                return "--parallel needs a number from 1 up";
            }
            a.parallel = (int) n;
        } else if (f == "--prompt-cache") {
            if (!value(v) || !to_int(v, 0, 64, n)) {
                return "--prompt-cache needs a number of restore points from 0 to 64";
            }
            a.prompt_cache = (int) n;
        } else if (f == "--ids" || f == "--prompt-ids" || f == "--tokens") {
            if (!value(a.ids_text) || a.ids_text.empty()) {
                return f + (f == "--tokens" ? " needs a file of token ids" : " needs token ids: <id>,<id>,...");
            }
            if (a.ids_mode) {
                return f + ": the prompt is given twice (--ids, --prompt-ids and --tokens are one prompt)";
            }
            a.ids_mode = true;
            a.ids_flag = f;
        } else if (f == "-n" || f == "--n-predict") {
            if (!value(v) || !to_int(v, 0, INT32_MAX, n)) {
                return f + " needs a number of tokens, 0 or more";
            }
            a.n_predict = n;
        } else if (f == "--dump-logits") {
            if (!value(a.dump_logits) || a.dump_logits.empty()) {
                return "--dump-logits needs a file";
            }
        } else if (f == "--temperature" || f == "--top-p" || f == "--min-p") {
            // the same readings --serve gives these keys (PROTOCOL.md 3.2): a finite number, nothing else
            char * end = nullptr;
            if (!value(v)) {
                return f + " needs a number";
            }
            const float x = std::strtof(v.c_str(), &end);
            if (end != v.c_str() + v.size() || !std::isfinite(x)) {
                return f + " needs a finite number";
            }
            if (f == "--temperature") {
                a.temperature       = x;
                a.temperature_given = true;
            } else if (f == "--top-p") {
                a.sp.top_p = x;
            } else {
                a.sp.min_p = x;
            }
        } else if (f == "--top-k") {
            // a whole number of any length, saturated like the protocol's (past int32: off)
            if (!value(v) || !to_int(v, INT32_MIN, INT32_MAX, n)) {
                return "--top-k needs a whole number (0: off)";
            }
            a.sp.top_k = (int32_t) n;
        } else if (f == "--seed") {
            // decimal digits only, any number of them, modulo 2^64: the protocol's reading of GEN's seed= (the loop
            // of q4_serve.cpp's to_seed; strtoull would saturate at the largest value instead of wrapping)
            if (!value(v) || v.empty() || v.find_first_not_of("0123456789") != std::string::npos) {
                return "--seed needs decimal digits (an unsigned number)";
            }
            a.seed = 0;
            for (const char c : v) {
                a.seed = a.seed * 10u + (uint64_t) (c - '0');
            }
            a.seed_given = true;
        } else if (f == "--greedy") {
            a.greedy = true;
        } else if (f == "--print-text") {
            a.print_text = true;
        } else if (f == "--no-stop") {
            a.no_stop = true;
        } else if (f == "--parts-check") {
            a.parts_check = true;
        } else if (f == "--parts") {
            if (!value(v) || !to_int(v, 1, INT32_MAX, n)) {
                return "--parts needs a number of tokens from 1 up";
            }
            a.parts = n;
        } else if (f == "--ppl") {
            if (!value(a.ppl) || a.ppl.empty()) {
                return "--ppl needs a file of sequences (a line of token ids each)";
            }
        } else if (f == "--kld") {
            if (!value(a.kld) || a.kld.empty()) {
                return "--kld needs a reference logits file (a --kl-divergence-base file)";
            }
        } else if (f == "--kld-save") {
            if (!value(a.kld_save) || a.kld_save.empty()) {
                return "--kld-save needs a file to write";
            }
        } else if (f == "--kld-topk") {
            if (!value(v) || !to_int(v, 1, INT32_MAX, n)) {
                return "--kld-topk needs the number of tokens the reference kept (1 or more)";
            }
            return "--kld-topk: the reference's top-k files are its quantiser's own format; this engine compares whole "
                   "rows (--kld)";
        } else if (f == "--chunks") {
            if (!value(v) || !to_int(v, 0, INT32_MAX, n)) {
                return "--chunks needs the number of chunks to score, 0 (all) or more";
            }
            a.chunks = n;
        } else if (f == "--bench-lane") {
            a.bench_lane = true;
            // the layer is optional: a number right after it (maya-hy4's form), else the first with routed experts
            if (i + 1 < argc) {
                int64_t l = 0;
                if (to_int(argv[i + 1], 0, INT32_MAX, l)) {
                    a.bench_layer = l;
                    ++i;
                }
            }
        } else if (f == "--encode-image") {
            if (!value(a.encode_image) || a.encode_image.empty()) {
                return "--encode-image needs a picture file";
            }
        } else if (f == "--dump-image") {
            if (!value(a.dump_image) || a.dump_image.empty()) {
                return "--dump-image needs a file to write";
            }
        } else if (f == "--mmproj") {
            if (!value(a.mmproj) || a.mmproj.empty()) {
                return "--mmproj needs a file (the model's vision projector)";
            }
        } else if (f == "--size") {
            if (!value(v)) {
                return "--size needs WxH";
            }
            const size_t x = v.find('x') == std::string::npos ? v.find('X') : v.find('x');
            if (x == std::string::npos || !to_int(v.substr(0, x), 1, 65536, n)) {
                return "--size needs WxH (two whole numbers, 1 up)";
            }
            a.enc_width = n;
            if (!to_int(v.substr(x + 1), 1, 65536, n)) {
                return "--size needs WxH (two whole numbers, 1 up)";
            }
            a.enc_height = n;
        } else if (f == "--repeatable") {
            a.repeatable = true;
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
        } else if (f == "--ignore-cal") {
            a.ignore_cal = true;
        } else if (f == "--recalibrate") {
            a.recalibrate = true;
        } else if (f == "--profile") {  // the expert profile: a GPU backend's (beside the calibration store, q4_cal.h)
            if (!value(a.profile)) {
                return "--profile needs a file";
            }
        } else if (f == "--control-vector") {
            if (!value(v) || v.empty()) {
                return f + " needs a file";
            }
            a.cvec_files.emplace_back(v, 1.0f);
        } else if (f == "--control-vector-scaled") {
            if (!value(v) || !parse_cvec_list(v, a.cvec_files)) {
                return f + " needs FILE:SCALE[,FILE:SCALE...]";
            }
        } else if (f == "--control-vector-layer-range") {
            if (!value(v) || !to_int(v, 0, INT32_MAX, n)) {
                return f + " needs the first layer";
            }
            a.cvec_first = (int) n;
            if (!value(v) || !to_int(v, 0, INT32_MAX, n)) {
                return f + " needs the last layer";
            }
            a.cvec_last = (int) n;
        } else if (f == "--cvec-mode") {
            if (!value(v) || (v != "add" && v != "project")) {
                return "--cvec-mode needs add or project";
            }
            a.cvec_project = v == "project";
        } else if (f == "--cvec-dir") {
            if (!value(v) ||
                (v != "per-layer" && (v.compare(0, 7, "single:") != 0 || !to_int(v.substr(7), 1, INT32_MAX, n)))) {
                return "--cvec-dir needs per-layer or single:L";
            }
            a.cvec_single = v == "per-layer" ? -1 : (int) n;
        } else if (f == "--ablate") {
            if (!value(a.ablate_file) || a.ablate_file.empty()) {
                return f + " needs a file";
            }
        } else if (f == "--ablate-default") {
            if (!value(v) || (v != "on" && v != "off")) {
                return "--ablate-default needs on or off";
            }
            a.ablate_default = v == "on";
        } else if (f == "--ablate-layer") {
            if (!value(v) || !to_int(v, 1, INT32_MAX, n)) {
                return f + " needs a layer from 1 up";
            }
            a.ablate_layer = (int) n;
        } else if (f == "--ablate-scale") {
            if (!value(v)) {
                return f + " needs a number";
            }
            char *       send = nullptr;
            const double sc   = std::strtod(v.c_str(), &send);
            if (v.empty() || send != v.c_str() + v.size() || !std::isfinite(sc) || sc <= 0.0) {
                return f + " needs a number above 0";
            }
            a.ablate_scale = sc;
        } else if (f == "--gpus" || f == "--reserve-gb" || f == "--layer-split") {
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
        } else if (f == "--vram-reserve-mib" || f == "--expert-cache" || f == "--kv-streaming" ||
                   f == "--kv-resident" || f == "--dflash") {
            // The Models page takes an exe it does not know for GLM's and may write these into a maya-qwen4moe
            // config (serve/models.py apply()): taken with their value and ignored
            if (!value(v)) {
                return f + " needs a value";
            }
            a.glm_only.push_back(f + " " + v);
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

// "556 <|endoftext|>, 558 <|im_end|>, ..." for the log
std::string ids_and_texts(const std::vector<int32_t> & ids, const q4::vocab_facts & v) {
    std::string s;
    for (const int32_t id : ids) {
        s += (s.empty() ? "" : ", ") + std::to_string(id);
        if ((size_t) id < v.tokens.size()) {
            s += " " + v.tokens[(size_t) id];
        }
    }
    return s.empty() ? std::string("none") : s;
}

// --- --print-text: the run's text -----------------------------------------------------------------------------------
//
// The GPT-2 byte-level alphabet every Qwen vocabulary uses, run backwards: a normal token is a run of characters that
// each stand for one byte (the printable ones as themselves, the other 68 as U+0100.. in byte order). That is
// llama_token_to_piece at c1ba741d (src/llama-vocab.cpp) written for this engine: a control, unknown or user-defined
// token is its own text (a special token is not a byte string), an unused one has none, and a character outside the
// map becomes llama.cpp's "[UNK_BYTE_0x<the code point's bytes in hex><the token>]". The pieces are joined without
// llama_detokenize's clean-up passes, which a Qwen4 vocabulary turns off (tokenizer.ggml.clean_spaces false) and the
// server's own tokenizer (serve/qwen4_tokenizer.py) does the same way.
const std::map<uint32_t, uint8_t> & byte_level_inverse() {
    static const std::map<uint32_t, uint8_t> inv = [] {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) {
            bs.push_back(b);
        }
        for (int b = 0xA1; b <= 0xAC; ++b) {
            bs.push_back(b);
        }
        for (int b = 0xAE; b <= 0xFF; ++b) {
            bs.push_back(b);
        }
        std::vector<uint32_t> cs(bs.begin(), bs.end());  // the printable ones stand for themselves
        int                   n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256u + (uint32_t) n);  // the other 68, in byte order
                ++n;
            }
        }
        std::map<uint32_t, uint8_t> m;
        for (size_t i = 0; i < bs.size(); ++i) {
            m[cs[i]] = (uint8_t) bs[i];
        }
        return m;
    }();
    return inv;
}

std::string utf8_of(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char) cp);
    } else if (cp < 0x800) {
        s.push_back((char) (0xC0 | (cp >> 6)));
        s.push_back((char) (0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char) (0xE0 | (cp >> 12)));
        s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char) (0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char) (0xF0 | (cp >> 18)));
        s.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char) (0x80 | (cp & 0x3F)));
    }
    return s;
}

// One token's text as its bytes. A token whose text is not UTF-8 (no Qwen vocabulary has one) is kept as it reads.
std::string piece_of(const std::string & text) {
    std::string out;
    size_t      i = 0;
    while (i < text.size()) {
        const unsigned char c   = (unsigned char) text[i];
        const int           len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0 || i + (size_t) len > text.size()) {
            out.push_back((char) c);
            ++i;
            continue;
        }
        uint32_t cp = len == 1 ? (uint32_t) c : (uint32_t) (c & (0xFF >> (len + 1)));
        bool     ok = true;
        for (int k = 1; k < len; ++k) {
            const unsigned char cc = (unsigned char) text[i + (size_t) k];
            if ((cc >> 6) != 2) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (uint32_t) (cc & 0x3F);
        }
        if (!ok) {
            out.push_back((char) c);
            ++i;
            continue;
        }
        const auto it = byte_level_inverse().find(cp);
        if (it != byte_level_inverse().end()) {
            out.push_back((char) it->second);
        } else {
            static const char * hex = "0123456789abcdef";
            std::string         h;
            for (const char b : utf8_of(cp)) {
                h.push_back(hex[((unsigned char) b) >> 4]);
                h.push_back(hex[((unsigned char) b) & 0xF]);
            }
            out += "[UNK_BYTE_0x" + h + text + "]";  // (llama.cpp's: the whole token, not the one character)
        }
        i += (size_t) len;
    }
    return out;
}

// These ids' pieces joined. token_type is tokenizer.ggml.token_type when the file has it (1 normal, 2 unknown,
// 3 control, 4 user-defined, 5 unused, 6 byte; missing: normal). add_space_prefix (tokenizer.ggml.add_space_prefix,
// false when absent) drops the first piece's leading space, as llama_detokenize does.
std::string text_of_ids(const std::vector<int32_t> & ids, const q4::vocab_facts & v,
                        const std::vector<int32_t> & token_type, bool add_space_prefix) {
    std::string out;
    for (const int32_t id : ids) {
        if (id < 0 || (size_t) id >= v.tokens.size()) {
            continue;
        }
        const int32_t t = (size_t) id < token_type.size() ? token_type[(size_t) id] : 1;
        if (t == 5) {
            continue;
        }
        std::string p = (t == 2 || t == 3 || t == 4) ? v.tokens[(size_t) id] : piece_of(v.tokens[(size_t) id]);
        if (out.empty() && add_space_prefix && !p.empty() && p[0] == ' ') {
            p.erase(0, 1);
        }
        out += p;
    }
    return out;
}

std::string id_list(const std::vector<int32_t> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? "," : "") + std::to_string(v[i]);
    }
    return s.empty() ? std::string("none") : s;
}

// A MAYA_Q4_* knob: its value, or `def` when it is unset (also when it is not a number from lo to hi: a WARNING
// that names def_text, or def); *given says whether the value was taken
int64_t env_i64(const char * name, int64_t lo, int64_t hi, int64_t def, bool * given = nullptr,
                const char * def_text = nullptr) {
    const char * v = std::getenv(name);
    if (given) {
        *given = false;
    }
    if (v == nullptr || *v == 0) {
        return def;
    }
    int64_t n = 0;
    if (!to_int(v, lo, hi, n)) {
        say(strf("maya-qwen4moe: WARNING - %s=%s is not a number from %lld to %lld; using %s", name, v,
                 (long long) lo, (long long) hi, def_text ? def_text : std::to_string(def).c_str()));
        return def;
    }
    if (given) {
        *given = true;
    }
    return n;
}

int run(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--check-file") {
            return q4::check::main_check_file(argc, argv);  // plan 8.0: reads headers only, loads no model
        }
    }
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
    if (a.backends) {
        // The compute backends this build carries, one line, no model needed (Maya's setup asks before any download):
        // the CPU always; the GPU one only when the program links a GPU library whose --backend path is in (the CUDA
        // or HIP builds of q4_gpu). A build with the SYCL kernels but no --backend sycl path in q4_main.cpp carries
        // none, and says so, rather than a backend it would refuse at the start.
        std::cout << "cpu";
#if defined(Q4_WITH_CUDA)
        std::cout << " cuda";
#elif defined(Q4_WITH_HIP)
        std::cout << " hip";
#endif
        std::cout << "\n";
        std::cout.flush();
        return 0;
    }

    // the calibration store (q4_cal.h): what this PC measured for this model file. A flag given here wins; a record
    // for another PC, engine build, model file or backend is stale (cal_get reads it as absent) and nothing is said.
    q4::cal_record measured;
    bool           have_measured = false;
    if (bad.empty() && !a.cal_file.empty() && !a.ignore_cal && !a.model.empty()) {
        std::string warn;
        have_measured = q4::cal_get(a.cal_file, "run", q4::cal_model_key(a.model), a.backend, q4::engine_version(),
                                    measured, &warn);
        if (!warn.empty()) {
            say("maya-qwen4moe: WARNING - " + warn);
        }
    }
    int64_t cal_threads = 0, cal_chunk = 0;
    if (have_measured) {
        if (!measured.integer("cpu_threads", cal_threads) || cal_threads < 1 || cal_threads > 4096) {
            cal_threads = 0;
        }
        if (!measured.integer("prefill_chunk", cal_chunk) || cal_chunk < 1) {
            cal_chunk = 0;
        }
    }
    const int threads =
        a.cpu_threads > 0 ? a.cpu_threads : (cal_threads > 0 ? (int) cal_threads : q4::physical_core_count());
    say(strf("maya-qwen4moe: %s, %s, %d threads, spec_ref=%s", q4::engine_version(), cpu_features().c_str(), threads,
             q4::check::k_spec_ref));
    if (a.cpu_threads == 0 && cal_threads > 0) {
        std::string when = measured.str("when");
        say(strf("maya-qwen4moe: calibration %s: %lld cpu threads%s (measured on this PC)", a.cal_file.c_str(),
                 (long long) cal_threads, when.empty() ? "" : (", " + when).c_str()));
    }
    if (!a.prefill_chunk_given && cal_chunk > 0) {
        a.prefill_chunk = cal_chunk;
        say(strf("maya-qwen4moe: calibration %s: prompt chunks of %lld tokens (measured on this PC)",
                 a.cal_file.c_str(), (long long) cal_chunk));
    }
    if (!bad.empty()) {
        return fail(bad, 2);
    }
    if (a.sampler_test) {
        const int n_bad = q4::sampler_test(std::cout);
        std::cout.flush();
        return n_bad == 0 ? 0 : 1;
    }
    const bool measures = !a.ppl.empty() || !a.kld.empty() || a.bench_lane || !a.encode_image.empty();
    if (!a.serve && !a.info && !a.ids_mode && !measures) {
        return fail("nothing to do: give --serve (the stdio protocol), --info, --ids / --tokens, --ppl, --kld, "
                    "--bench-lane or --encode-image", 2);
    }
    if (a.ids_mode && (a.serve || a.info || measures)) {
        return fail(a.ids_flag + " is a one-shot run of its own: not with --serve, --info, --ppl, --kld, --bench-lane "
                    "or --encode-image", 2);
    }
    if (measures && (a.serve || a.info)) {
        return fail("--ppl, --kld, --bench-lane and --encode-image are measurements of their own: not with --serve or "
                    "--info", 2);
    }
    {
        int n = (!a.ppl.empty() ? 1 : 0) + (!a.kld.empty() ? 1 : 0) + (a.bench_lane ? 1 : 0) + (!a.encode_image.empty() ? 1 : 0);
        if (n > 1) {
            return fail("one measurement at a time: --ppl, --kld, --bench-lane or --encode-image", 2);
        }
    }
    if (!a.kld_save.empty() && a.kld.empty()) {
        return fail("--kld-save goes with --kld", 2);
    }
    if (a.chunks > 0 && a.kld.empty()) {
        return fail("--chunks goes with --kld", 2);
    }
    if (!a.mmproj.empty() && a.encode_image.empty()) {
        return fail("--mmproj goes with --encode-image (the vision tower alone)", 2);
    }
    if ((!a.dump_image.empty() || a.enc_width > 0) && a.encode_image.empty()) {
        return fail("--dump-image and --size go with --encode-image", 2);
    }
    if (!a.dump_logits.empty() && !a.ids_mode) {
        return fail("--dump-logits goes with --ids or --tokens", 2);
    }
    // the one-shot run's sampler: --serve and the measurements have their own (GEN's keys, the model's)
    if (!a.ids_mode && (a.temperature_given || a.seed_given || a.greedy || a.print_text || a.no_stop ||
                        a.sp.top_k != 0 || a.sp.top_p != 1.0f || a.sp.min_p != 0.0f)) {
        return fail("--temperature, --top-p, --top-k, --min-p, --seed, --greedy, --print-text and --no-stop go with "
                    "--ids or --tokens (--serve takes the sampler keys on its GEN lines)",
                    2);
    }

    // check-modes: --parts-check reads the prompt twice, greedy; --parts sets a part's size
    if (a.parts_check && !a.ids_mode) {
        return fail("--parts-check goes with --ids or --tokens (the prompt it reads)", 2);
    }
    if (a.parts > 0 && !a.parts_check) {
        return fail("--parts goes with --parts-check", 2);
    }
    if (a.parts_check && (!a.dump_logits.empty() || a.temperature_given || a.seed_given || a.greedy ||
                          a.print_text || a.no_stop || a.sp.top_k != 0 || a.sp.top_p != 1.0f ||
                          a.sp.min_p != 0.0f)) {
        return fail("--parts-check compares greedy reads of the prompt: not with --dump-logits, --print-text, "
                    "--no-stop or the sampler flags",
                    2);
    }
    // --repeatable is the promise of the same bits on every run: a sampled run whose seed is drawn cannot keep it
    if (a.repeatable && a.ids_mode && a.temperature > 0.0f && !a.greedy && !a.seed_given) {
        return fail("--repeatable: a sampled run needs --seed (a seed drawn here is not the same on two runs)", 2);
    }
    if (!a.encode_image.empty()) {
        if (a.dump_image.empty()) {
            return fail("--encode-image needs --dump-image OUT (the rows it gives)", 2);
        }
        if (a.mmproj.empty()) {
            return fail("--encode-image needs --mmproj <file.gguf> (the model's vision projector)", 2);
        }
        try {
            q4::encode_image_options eo;
            eo.mmproj     = a.mmproj;
            eo.image      = a.encode_image;
            eo.width      = (int32_t) a.enc_width;
            eo.height     = (int32_t) a.enc_height;
            eo.dump_image = a.dump_image;
            eo.n_threads  = threads;
            const q4::encode_image_result r = q4::run_encode_image(eo);
            say(strf("maya-qwen4moe: vision: %d x %d pixels, %d x %d encoded, %lld rows of %d in %.1f ms (%.1f ms "
                     "warm); text position %d, the text after it continues at %d; row 0 at (t, y, x, z) %d, %d, %d, "
                     "%d; rows to %s",
                     r.source.width, r.source.height, r.prepared.width, r.prepared.height, (long long) r.n_rows,
                     r.n_embd, r.ms, r.ms_warm, r.p0, r.p0 + r.n_pos, r.pos[0], r.pos[1], r.pos[2], r.pos[3],
                     a.dump_image.c_str()));
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
        return 0;
    }
    if (a.ids_mode) {
        std::string text = a.ids_text;
        if (a.ids_flag == "--tokens") {
            std::ifstream in(std::filesystem::u8path(a.ids_text), std::ios::binary);
            if (!in.is_open()) {
                return fail("--tokens: " + a.ids_text + " cannot be opened", 2);
            }
            text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            if (in.bad()) {
                return fail("--tokens: " + a.ids_text + " cannot be read", 2);
            }
        }
        const std::string why = q4::parse_id_text(text, a.ids);
        if (!why.empty()) {
            return fail(a.ids_flag + ": " + why, 2);
        }
    }
    if (a.model.empty()) {
        return fail("--model <file.gguf> is needed", 2);
    }
#if defined(Q4_WITH_CUDA)
    const std::string gpu_name = "cuda";
#elif defined(Q4_WITH_HIP)
    const std::string gpu_name = "hip";
#else
    const std::string gpu_name;
#endif
    // the GPU backend of this build (q4_dev.h), or the CPU reference
    const auto make_backend = [&](const q4::model & mm, int th, int64_t n_ctx, bool mtp) {
#if defined(Q4_WITH_CUDA) || defined(Q4_WITH_HIP)
        if (a.backend == gpu_name) {
            q4::gpu_backend_options g;
            g.n_ctx     = n_ctx;
            g.n_seq_max = std::max(1, a.parallel);
            g.kv_type   = a.kv;  // (the backend refuses a KV type it does not build yet)
            g.mtp        = mtp;
            g.repeatable = a.repeatable;  // the canonical paths only
            return q4::make_gpu_backend(mm, g);
        }
#endif
        q4::cpu_backend_options c;
        c.n_threads = th;
        c.n_ctx     = n_ctx;
        c.n_seq_max = std::max(1, a.parallel);
        c.mtp       = mtp;  // (the block runs over every input: only when it drafts)
        return q4::make_cpu_backend(mm, c);
    };
    if (a.backend != "cpu" && a.backend != gpu_name) {
        return fail("the " + a.backend + " backend is not built into this maya-qwen4moe yet; --backend cpu runs the "
                    "CPU reference", 2);
    }

    // what the file is: anything but a Qwen4 MoE model is refused with exit code 2
    try {
        std::vector<std::string>             probe = {a.model};     // (with --ple: the table part may be absent)
        if (!a.ple.empty()) {
            probe.push_back(a.ple);
        }
        std::unique_ptr<q4::gguf_model_file> f = q4::gguf_model_file::open(probe);
        std::string                          arch, pre, tmpl;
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
        // Qwen4 or Qwen3.8 (plan 2.3): Qwen4 when one signal holds - tokenizer.ggml.pre "qwen4", the chat template
        // (thinking off writes <think></think>, or it has the <|im_start|>tool turn), trunk layers other than 48
        f->get("tokenizer.ggml.pre", pre);
        f->get("tokenizer.chat_template", tmpl);
        f->get(arch + ".block_count", blocks);
        f->get(arch + ".nextn_predict_layers", nextn);
        const uint32_t         trunk = blocks - std::min(blocks, nextn);
        const q4::qwen4_signal sig   = q4::qwen4_decide(pre, tmpl, trunk);
        if (sig == q4::qwen4_signal::none) {
            return fail(a.model + " is Qwen3.8-Flash-Next, not Qwen4 (" + q4::qwen4_signal_text(sig, trunk) +
                        "): it runs on Maya's engine for it, not on maya-qwen4moe", 2);
        }
        say("maya-qwen4moe: " + a.model + " is Qwen4, " + q4::qwen4_signal_text(sig, trunk));
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }

    std::unique_ptr<q4::model> m;
    const auto                 t_load = std::chrono::steady_clock::now();
    try {
        if (a.ple.empty()) {
            m = q4::model::load(a.model);
        } else {                                     // (--ple: the table file is one of the model's files)
            q4::model_files files;
            files.model.push_back(a.model);
            files.ple = a.ple;
            m = q4::model::load(files);
        }
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
    const q4::hparams & hp = m->hp();
    // NUMA (q4_numa.h, MAYA_Q4_NUMA): one log line, and with =interleave the weight pages spread over the nodes before
    // the CPU lane reads them
    {
        const q4::numa::mode nm = q4::numa::mode_from_env();
        const std::string     note = q4::numa::start_note(nm);
        if (!note.empty()) {
            say("maya-qwen4moe: " + note);
        }
        if (nm == q4::numa::mode::interleave && q4::numa::placeable_nodes().size() >= 2) {
            // (one node: start_note is silent and there is nothing to spread, so no 0.00 GiB line either)
            for (const std::string & f : m->files()) {
                std::string why;
                uint64_t    placed = 0;
                if (q4::numa::interleave_file(f, &why, &placed)) {
                    const double mib = (double) placed / (1u << 20);  // (a GiB, or a part small enough for MiB)
                    say(strf("maya-qwen4moe: NUMA: %s, %0.2f %s interleaved", f.c_str(), mib < 1024.0 ? mib : mib / 1024.0,
                             mib < 1024.0 ? "MiB" : "GiB"));
                } else {
                    say("maya-qwen4moe: WARNING - NUMA: " + f + " not interleaved: " + why);
                }
            }
        }
    }
    uint32_t            n_recr = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        n_recr += hp.is_recr[il] ? 1 : 0;
    }
    // the end set (PROTOCOL.md 4.4): llama.cpp's end-of-generation set for this vocabulary, unless --eos
    std::vector<std::string> odd;
    const q4::vocab_facts    vf   = q4::vocab_facts_of(m->file(), &odd);
    std::vector<int32_t>     ends = q4::default_end_ids(vf, &odd);
    {
        std::vector<int32_t> in;
        for (const int32_t id : ends) {
            if ((uint32_t) id < hp.n_vocab) {
                in.push_back(id);
            } else {
                odd.push_back(strf("the end id %d is past the model's %u logits (left out)", id, hp.n_vocab));
            }
        }
        ends.swap(in);
    }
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
        std::cout << "cal_host " << q4::cal_host_key() << " (" << q4::cal_host_text() << ")\n";
        std::cout << "cpu_threads_default " << q4::physical_core_count() << "\n";  // (the tool measures against this default)
        std::cout << "end ids " << (a.eos_given ? id_list(ends) + " (--eos)" : ids_and_texts(ends, vf)) << "\n";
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
        say("maya-qwen4moe: WARNING - no end id (llama.cpp's end-of-generation set is empty for this vocabulary): "
            "answers end at max_new or a STOP");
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

    // the knobs (MAYA_Q4_SNAPSHOT_MIB's default is the backend's: one sequence at the full context)
    const int     snaps_env = (int) env_i64("MAYA_Q4_SNAPSHOTS", 0, 64, 8);
    const int     snaps     = a.prompt_cache >= 0 ? a.prompt_cache : snaps_env;  // (--prompt-cache wins)
    const int64_t written   = env_i64("MAYA_Q4_SNAPSHOT_WRITTEN", 0, INT32_MAX, 1024);
    const bool    no_reuse  = env_i64("MAYA_Q4_NO_REUSE", 0, 1, 0) == 1;
    const bool    keep_on   = env_i64("MAYA_Q4_SLOT_KEEP", 0, 1, 0) == 1;
    const int     keep_cap  = (int) env_i64("MAYA_Q4_SLOT_CAP", 0, 64, 4);
    const int64_t keep_min  = env_i64("MAYA_Q4_SLOT_MIN", 1, INT32_MAX, 1024);
    const int64_t keep_mib  = env_i64("MAYA_Q4_SLOT_MIB", 0, INT64_C(1) << 40, 0);
    const int64_t file_mib  = env_i64("MAYA_Q4_SLOT_FILE_MIB", 1, INT64_C(1) << 40, 16384);
    const char *  file_env  = std::getenv("MAYA_Q4_SLOT_FILE");
    const std::string keep_file = file_env && *file_env ? std::string(file_env) : a.model + ".q4slots";
    const int     every     = (int) env_i64("MAYA_Q4_SNAPSHOT_EVERY", 0, INT32_MAX, 4096);
    const int64_t watchdog  = env_i64("MAYA_Q4_WATCHDOG_S", 0, 7 * 86400, 1800);
    bool          mib_given = false;
    const int64_t mib_env   = env_i64("MAYA_Q4_SNAPSHOT_MIB", 0, INT64_C(1) << 40, 0, &mib_given, "the default");
    if (!a.gpu_only.empty()) {
        std::string s;
        for (const std::string & g : a.gpu_only) {
            s += (s.empty() ? "" : ", ") + g;
        }
        say("maya-qwen4moe: " + s + ": unused, the CPU backend places nothing on a GPU");
    }
    if (!a.profile.empty()) {
        say("maya-qwen4moe: --profile " + a.profile + ": the CPU backend keeps no expert profile (the setup names the "
            "one a GPU backend learns beside the calibration store), ignored");
    }
    for (const std::string & g : a.glm_only) {
        say("maya-qwen4moe: " + g + ": a GLM engine's flag (the Models page writes it into a config it takes for "
            "GLM's), ignored");
    }
    if (a.parallel > 1) {
        say(strf("maya-qwen4moe: --parallel %d: %d conversations at once, a sequence each", a.parallel, a.parallel));
    }

    // drafting (q4_draft_cal.h): what this start drafts with, measured once on this PC for auto
    q4::drafting_choice dc;
    dc.min_p = a.spec_min_p;
    if (a.serve) {
        q4::drafting_request rq;
        rq.mode         = a.drafting;
        rq.has_mtp      = m->has_mtp();
        rq.min_p        = a.spec_min_p;
        rq.min_p_given  = a.spec_min_p_given;
        rq.cal_file     = a.ignore_cal ? std::string() : a.cal_file;
        rq.backend_name = "cpu";
        rq.engine       = q4::engine_version();
        rq.remeasure    = a.recalibrate;
        rq.n_ctx        = ctx;
        rq.model_key    = q4::cal_model_key(a.model);
        std::string ids_path = a.draft_ids;
        if (ids_path.empty() && std::getenv("MAYA_Q4_DRAFT_IDS")) {
            ids_path = std::getenv("MAYA_Q4_DRAFT_IDS");
        }
        if (a.drafting == "auto" && !ids_path.empty()) {
            size_t      skipped = 0;
            std::string err;
            rq.requests = q4::read_ids_file(ids_path, hp.n_vocab, &skipped, &err);
            if (!err.empty() || skipped > 0) {
                say("maya-qwen4moe: WARNING - draft ids " + ids_path + ": " +
                    (err.empty() ? strf("%zu lines are not ids of the vocabulary (left out)", skipped) : err));
            }
        }
        const q4::backend_factory make = [&](bool mtp) { return make_backend(*m, threads, ctx, mtp); };
        dc = q4::choose_drafting(rq, make, std::cerr);
        std::cerr.flush();
    }

    // the backend
    std::unique_ptr<q4::backend> be;
    try {
        be = make_backend(*m, threads, ctx, dc.mtp);  // (CPU: n_seq_max = --parallel, as before)
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
    const q4::backend_info   bi = be->info();
    const q4::backend_memory bm = be->memory();
    if (a.parallel > 1) {
        say(strf("maya-qwen4moe: %d sequences of %lld positions: %.2f GiB each, %.2f GiB for the state alone",
                 a.parallel, (long long) ctx,
                 ((double) bm.state_per_seq + (double) ctx * (double) bm.kv_per_input) / (1u << 30),
                 (double) a.parallel * ((double) bm.state_per_seq + (double) ctx * (double) bm.kv_per_input) /
                     (1u << 30)));
    }
    say(strf("maya-qwen4moe: backend %s: %s; ready in %.2f s", bi.name.c_str(), bi.description.c_str(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count()));
    if (a.repeatable) {
        say("maya-qwen4moe: --repeatable: on (the CPU backend has one path only, the canonical one: the same bits on "
            "every run and start)");
    }
    if (!a.ppl.empty()) {
        q4::ppl_options po;
        po.path  = a.ppl;
        po.chunk = a.prefill_chunk;
        try {
            const q4::ppl_result r = q4::run_ppl(*be, po);
            for (size_t i = 0; i < r.seq.size(); ++i) {
                say(strf("maya-qwen4moe: ppl: sequence %zu, %zu tokens: %.4f", i, r.seq[i].ids.size(), r.seq[i].ppl));
            }
            if (r.skipped > 0) {
                say(strf("maya-qwen4moe: ppl: %lld line(s) held one id: nothing to score", (long long) r.skipped));
            }
            std::cout << strf("perplexity %.4f over %lld tokens of %zu sequences\n", r.ppl, (long long) r.scored,
                              r.seq.size());
            std::cout.flush();
            say(strf("maya-qwen4moe: --ppl %s: %lld tokens scored in %.1f s", a.ppl.c_str(), (long long) r.scored,
                     r.ms / 1000.0));
            if (!std::cout) {
                return fail("stdout cannot be written", 1);
            }
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
        return 0;
    }
    if (!a.kld.empty()) {
        q4::kld_options ko;
        ko.path   = a.kld;
        ko.save   = a.kld_save;
        ko.chunks = a.chunks;
        ko.chunk  = a.prefill_chunk;
        try {
            const q4::kld_result r = q4::run_kld(*be, ko);
            const double scored = r.scored > 0 ? (double) r.scored : 1.0;
            std::cout << strf("KLD over %lld positions of %lld chunks: mean %.6f, median %.6f, p99 %.6f, max %.6f\n",
                              (long long) r.scored, (long long) r.chunks, r.kl, r.median, r.p99, r.max)
                      << strf("top-1 same: %.3f%%;  PPL this %.4f, reference %.4f\n", 100.0 * (double) r.same / scored,
                              r.ppl, r.ppl_ref);
            std::cout.flush();
            say(strf("maya-qwen4moe: --kld %s (%lld positions a chunk, %lld rows a chunk; %lld of %lld chunks scored)%s: "
                     "%lld rows in %.1f s",
                     a.kld.c_str(), (long long) r.n_ctx, (long long) (r.n_ctx - 1 - r.n_ctx / 2), (long long) r.chunks,
                     (long long) r.n_chunk,
                     a.kld_save.empty() ? "" : (", its own log-probabilities to " + a.kld_save).c_str(),
                     (long long) r.scored, r.ms / 1000.0));
            if (!std::cout) {
                return fail("stdout cannot be written", 1);
            }
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
        return 0;
    }
    if (a.bench_lane) {
        q4::bench_lane_options bo;
        bo.layer   = (int) a.bench_layer;
        bo.threads = threads;
        try {
            const q4::bench_lane_result r = q4::run_bench_lane(*m, bo);
            std::cout << "bench-lane: " << r.lane << "\n";
            std::cout << strf("layer %d: %u experts, %u a token, n_embd %lld, n_ff %lld; %llu bytes of expert weights "
                              "a token\n",
                              r.layer, r.n_expert, r.n_used, (long long) r.n_embd, (long long) r.n_ff,
                              (unsigned long long) r.bytes);
            for (const q4::bench_lane_measure & b : r.at) {
                const double gbs = b.decode_us > 0.0 ? (double) r.bytes / (b.decode_us * 1000.0) : 0.0;
                std::cout << strf("  %2d threads: %.1f us a token (%.1f GB/s of weights), a prefill step of %lld tokens "
                                  "in %.2f ms (%.1f tokens/s)\n",
                                  b.threads, b.decode_us, gbs, (long long) r.n_tokens, b.prefill_ms, b.tokens_s);
            }
            std::cout.flush();
            if (!std::cout) {
                return fail("stdout cannot be written", 1);
            }
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
        return 0;
    }
    // residual steering (PARITY.md rows control-vectors and ablation): the tables the backend applies to the requests
    // that switch them. A file the user named is loaded here or the run fails (nothing runs unsteered unnoticed).
    bool        cvec_loaded = false, ablate_loaded = false;
    std::string cvec_desc, ablate_desc;
    if (!a.cvec_files.empty()) {
        try {
            if (!be->steering(q4::steer_kind::control_vector)) {
                return fail("this backend cannot apply a control vector", 1);
            }
            q4::steer_load_options o;
            o.first   = a.cvec_first;
            o.last    = a.cvec_last;
            o.project = a.cvec_project;
            o.single  = a.cvec_single;
            std::vector<std::string> notes;
            const q4::steer_table    t =
                q4::load_control_vector(a.cvec_files, o, (int64_t) hp.n_layer, (int64_t) hp.n_embd, &notes);
            be->set_steer(t);
            for (const std::string & n : notes) {
                say("maya-qwen4moe: WARNING - " + n);
            }
            cvec_desc   = q4::describe_steer(t);
            cvec_loaded = true;
            say("maya-qwen4moe: control vector " + cvec_desc + " on the residual stream; INFO cvec=1 (a request "
                "switches it with cvec=0|1, absent = on)");
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
    }
    if (!a.ablate_file.empty()) {
        try {
            if (!be->steering(q4::steer_kind::ablation)) {
                return fail("this backend cannot project a refusal direction out", 1);
            }
            q4::steer_load_options o;
            o.layer = a.ablate_layer;
            o.scale = a.ablate_scale;
            std::vector<std::string> notes;
            const q4::steer_table    t = q4::load_refusal_direction(a.ablate_file, o, (int64_t) hp.n_layer,
                                                                   (int64_t) hp.n_embd, &notes);
            be->set_steer(t);
            for (const std::string & n : notes) {
                say("maya-qwen4moe: WARNING - " + n);
            }
            ablate_desc   = q4::describe_steer(t);
            ablate_loaded = true;
            say("maya-qwen4moe: refusal direction " + ablate_desc + " from " + a.ablate_file + ", scale " +
                strf("%g", (double) t.scale[1]) + "; INFO ablate=1 ablate_default=" +
                (a.ablate_default ? "1" : "0") +
                (a.ablate_default ? " (every request projects it)" : " (only a request with ablate=1)"));
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
    }

    if (a.ids_mode && a.parts_check) {
        q4::parts_check_options po;
        po.ids       = a.ids;
        po.n_predict = a.n_predict;
        po.parts     = a.parts;
        try {
            const q4::parts_check_result r = q4::run_parts_check(*be, po);
            std::string                  toks;
            for (size_t i = 0; i < r.tokens.size(); ++i) {
                toks += (i ? "," : "") + std::to_string(r.tokens[i]);
            }
            const bool ok = r.same_row && r.same_tokens;
            std::cout << strf("parts-check: %zu prompt tokens read in %lld step and in %lld part%s of %lld: the last "
                              "row %s (largest difference %g), the %zu tokens after it %s%s\n",
                              a.ids.size(), (long long) r.steps_whole, (long long) r.steps_parts,
                              r.steps_parts == 1 ? "" : "s", (long long) r.part,
                              r.same_row ? "is the same bit for bit" : "DIFFERS",
                              r.same_row ? 0.0 : r.max_diff, r.tokens.size(),
                              r.same_tokens ? "the same" : "DIFFER", toks.empty() ? "" : (": " + toks).c_str());
            std::cout.flush();
            if (!std::cout) {
                return fail("stdout cannot be written", 1);
            }
            if (!ok) {
                return 1;  // the check failed: the difference is on the line above
            }
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
        return 0;
    }
    if (a.ids_mode) {
        q4::ids_run_options io;
        io.ids         = a.ids;
        io.n_predict   = a.n_predict;
        io.end_ids     = a.no_stop ? std::vector<int32_t>{} : ends;
        io.chunk       = a.prefill_chunk;
        io.dump_logits = a.dump_logits;
        io.cvec        = cvec_loaded;
        io.ablate      = ablate_loaded && a.ablate_default;
        // --temperature above 0 samples, --greedy picks the largest logit whatever --temperature says; without a
        // --seed a sampled run draws one and reports it, so a run can be repeated (a greedy run has no seed)
        io.sampled = a.temperature > 0.0f && !a.greedy;
        io.sp      = a.sp;
        if (io.sampled) {
            io.sp.temperature = a.temperature;
            io.seed           = a.seed_given ? a.seed : q4::sampler::entropy_seed();
        }
        std::vector<int32_t> token_type;  // --print-text: tokenizer.ggml.token_type, when the file has it
        bool                 space_prefix = false;
        if (a.print_text) {
            m->file().get_arr("tokenizer.ggml.token_type", token_type);
            m->file().get("tokenizer.ggml.add_space_prefix", space_prefix);
        }
        try {
            const q4::ids_run_result r = q4::run_ids(*be, io);
            std::string              line = "ids ";
            for (size_t i = 0; i < r.out.size(); ++i) {
                line += (i ? "," : "") + std::to_string(r.out[i]);
            }
            if (a.print_text) {
                // the text on stdout (it is what a run is for), the line of ids a tool reads on stderr
                std::cout << text_of_ids(r.out, vf, token_type, space_prefix) << "\n";
                std::cerr << line << "\n";
            } else {
                std::cout << line << "\n";
            }
            std::cout.flush();
            say(strf("maya-qwen4moe: %s: prompt %zu tokens in %.1f ms; %zu tokens written in %.1f ms (%s)%s%s%s",
                     a.ids_flag.c_str(), a.ids.size(), r.prompt_ms, r.out.size(), r.decode_ms,
                     r.ended ? "ended at an end id" : a.no_stop ? "-n reached (--no-stop)" : "-n reached",
                     io.sampled ? strf("; temperature %g, seed %llu", (double) io.sp.temperature,
                                       (unsigned long long) r.seed).c_str()
                                : "",
                     a.dump_logits.empty() ? "" : strf("; %lld rows to %s", (long long) r.rows,
                                                       a.dump_logits.c_str()).c_str(),
                     a.print_text ? "; the text on stdout" : ""));
            if (!std::cout) {
                return fail("stdout cannot be written", 1);
            }
        } catch (const std::exception & e) {
            return fail(e.what(), 1);
        }
        return 0;
    }
    // the restore points' budget: by default what one sequence at the full context holds (a CPU reference point is
    // a whole sequence state, so they hold at most about one more live sequence together)
    const uint64_t one_seq = bm.state_per_seq + (uint64_t) ctx * bm.kv_per_input;
    const int64_t  mib     = mib_given ? mib_env : std::max<int64_t>(1, (int64_t) ((one_seq + (1u << 20) - 1) >> 20));
    say(strf("maya-qwen4moe: env MAYA_Q4_SNAPSHOTS=%d MAYA_Q4_SNAPSHOT_MIB=%lld%s MAYA_Q4_SNAPSHOT_EVERY=%d (restore "
             "points: at most %d, holding at most %lld MiB together, the least recently used given up first; one every "
             "%d tokens of a long prompt besides the one at its end)", snaps, (long long) mib,
             mib_given ? "" : " (the default: one sequence at the full context)", every, snaps, (long long) mib,
             every));
    say(strf("maya-qwen4moe: context %lld, kv %s (the CPU reference keeps %s) %.2f GiB at the full context, recurrent "
             "state %.2f MiB, restore points at most %d and %lld MiB (each the recurrent state alone)",
             (long long) ctx, a.kv.c_str(), bi.kv_type.c_str(), (double) bm.kv_per_input * (double) ctx / (1u << 30),
             (double) bm.state_per_seq / (1u << 20), snaps, (long long) mib));
    say(strf("maya-qwen4moe: env MAYA_Q4_SNAPSHOT_WRITTEN=%lld (a restore point every %lld written tokens%s)%s",
             (long long) written, (long long) written, written ? "" : ": none",
             a.prompt_cache >= 0 ? strf(" --prompt-cache %d", a.prompt_cache).c_str() : ""));
    say(strf("maya-qwen4moe: env MAYA_Q4_NO_REUSE=%d (%s)", no_reuse ? 1 : 0,
             no_reuse ? "every prompt is read from 0: cold measurements; the state, its restore points and the kept "
                        "conversations are still kept"
                      : "reuse on"));
    if (keep_on) {
        say(strf("maya-qwen4moe: env MAYA_Q4_SLOT_KEEP=1 MAYA_Q4_SLOT_CAP=%d MAYA_Q4_SLOT_MIN=%lld MAYA_Q4_SLOT_MIB=%lld "
                 "MAYA_Q4_SLOT_FILE_MIB=%lld (kept conversations: at most %d besides the live one, from %lld tokens; "
                 "written at QUIT to ", keep_cap, (long long) keep_min, (long long) keep_mib, (long long) file_mib,
                 keep_cap, (long long) keep_min) + keep_file + ")");
    } else {
        say("maya-qwen4moe: env MAYA_Q4_SLOT_KEEP=0 (no kept conversations but a PAUSE keep's; 1 keeps them, also "
            "across starts)");
    }
    say(strf("maya-qwen4moe: env MAYA_Q4_WATCHDOG_S=%lld (%s)", (long long) watchdog,
             watchdog ? "a request that writes no line for that long ends the engine, issue #29" : "no watchdog"));
    if (a.eos_given) {
        say("maya-qwen4moe: end ids " + id_list(ends) + " (--eos)");
    } else {
        say("maya-qwen4moe: end ids " + ids_and_texts(ends, vf) + " (llama.cpp's end-of-generation set for this "
            "vocabulary; Maya's server stops on <|im_end|> and <|endoftext|> only, and reads an answer that ends at "
            "another as cut short)");
    }
    say(std::string("drafting: ") + dc.name() + " - " + dc.why);

    q4::serve_options so;
    so.arch           = hp.arch;
    so.kv             = a.kv;
    so.spec           = dc.name();
    so.mtp            = dc.mtp && bi.mtp;
    so.draft.mtp      = so.mtp;
    so.draft.lookup   = dc.lookup;
    so.draft.min_p    = dc.min_p;
    so.n_ctx          = ctx;
    so.prefill_chunk  = a.prefill_chunk;
    so.end_ids        = ends;
    so.snapshots_max  = snaps;
    so.snapshot_bytes = (uint64_t) mib << 20;
    so.snapshot_every = every;
    so.cvec_loaded    = cvec_loaded;
    so.ablate_loaded  = ablate_loaded;
    so.ablate_default = a.ablate_default;
    so.info_extra.push_back(std::string("spec_ref=") + q4::check::k_spec_ref);
    so.snapshot_written = written;
    so.no_reuse         = no_reuse;
    so.watchdog_s       = (double) watchdog;
    for (size_t i = 0; i < vf.tokens.size(); ++i) {
        if (vf.tokens[i] == "<|im_start|>") {
            so.turn_id = (int32_t) i;  // the turn token: restore points at the root and the last turn (7.2)
            break;
        }
    }
    if (keep_on) {
        std::error_code ec;
        const uintmax_t fsz = std::filesystem::file_size(std::filesystem::u8path(a.model), ec);
        so.keep_max        = keep_cap;
        so.keep_min        = keep_min;
        so.keep_bytes      = keep_mib > 0 ? (uint64_t) keep_mib << 20 : UINT64_MAX;
        so.keep_file       = keep_file;
        so.keep_file_bytes = (uint64_t) file_mib << 20;
        // the identity a file must carry: the engine, the model file (name, size, a fingerprint of its bytes), the
        // state's layout
        so.keep_key = strf("maya-qwen4moe %s|%s|%llu|%s|%s|kv %s|mtp %d", q4::engine_version(),
                           std::filesystem::u8path(a.model).filename().u8string().c_str(),
                           (unsigned long long) (ec ? 0 : fsz),
                           file_fingerprint(a.model, ec ? 0 : (uint64_t) fsz).c_str(), hp.arch.c_str(),
                           bi.kv_type.c_str(), bi.mtp ? 1 : 0);
    }

    if (a.parallel > 1) {
        so.parallel = a.parallel;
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
#if !defined(_WIN32)
    // a closed stdout (the server is gone) is a write that fails, answered with exit code 1 (q4_serve's emit), not a
    // signal that kills the process
    std::signal(SIGPIPE, SIG_IGN);
#endif
#if defined(_WIN32)
    std::vector<std::string> wide_args;
    std::vector<char *>      wide_argv;
    if (utf8_args(wide_args)) {
        for (std::string & s : wide_args) {
            wide_argv.push_back(&s[0]);
        }
        wide_argv.push_back(nullptr);
        argc = (int) wide_args.size();
        argv = wide_argv.data();
    }
#endif
    stdio_binary();
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        return fail(e.what(), 1);
    }
}
