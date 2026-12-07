// Project Maya - qwen4moe
//
// The calibration store (q4_cal.h): one text file a model quant, one line a record, keyed by the PC, the engine
// version, the model file and the backend.

#include "q4_cal.h"

#include "q4_backend.h"
#include "q4_serve.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <system_error>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <io.h>       // _commit, _fileno
#    include <windows.h>  // GlobalMemoryStatusEx, MoveFileExW, WideCharToMultiByte
#    include <winreg.h>   // RegOpenKeyExW, RegQueryValueExW (after windows.h: its types)
#    include <process.h>  // _getpid
#else
#    include <unistd.h>  // getpid, fsync
#endif

namespace q4 {

namespace {

const char * const NONE = "none";

std::string slug(const std::string & s) {
    // A field's value holds no space, '=' or '|': any of them would end it early or split the host's parts.
    std::string out;
    for (const char ch : s) {
        out.push_back(ch == ' ' || ch == '\t' || ch == '=' || ch == '|' ? '_' : ch);
    }
    return out;
}

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) {
        ++a;
    }
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) {
        --b;
    }
    return s.substr(a, b - a);
}

#if defined(_WIN32)
// A wide string as UTF-8: the registry's ProcessorNameString is UTF-16 (the tool's winreg gives the same text).
std::string narrow(const wchar_t * w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) {
        return std::string();
    }
    std::string out((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &out[0], n, nullptr, nullptr);
    out.resize((size_t) n - 1);  // (the terminator is not part of the text)
    return out;
}
#endif

// /proc/cpuinfo's model name (the first one), else its `Hardware` line (busybox on ARM); on Windows the registry's
// ProcessorNameString (tools/qwen4moe_cal.py's cpu_name reads the same value, so the two keys agree there too); else
// "unknown" - a system that cannot tell makes the key match every PC of it, so no CPU name is invented.
std::string cpu_name() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string   l, hardware;
    while (std::getline(f, l)) {
        const size_t c = l.find(':');
        if (c == std::string::npos) {
            continue;
        }
        const std::string k = trim(l.substr(0, c)), v = trim(l.substr(c + 1));
        if (k == "model name" && !v.empty()) {
            return v;
        }
        if (k == "Hardware" && hardware.empty() && !v.empty()) {
            hardware = v;
        }
    }
    if (!hardware.empty()) {
        return hardware;
    }
#elif defined(_WIN32)
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0, KEY_QUERY_VALUE,
                      &key) == ERROR_SUCCESS) {
        wchar_t  name[512] = {0};
        DWORD    bytes     = sizeof name;
        DWORD    type      = 0;
        const LONG rc = RegQueryValueExW(key, L"ProcessorNameString", nullptr, &type,
                                         reinterpret_cast<LPBYTE>(name), &bytes);
        RegCloseKey(key);
        if (rc == ERROR_SUCCESS && type == REG_SZ) {
            name[511] = 0;
            const std::string text = trim(narrow(name));
            if (!text.empty()) {
                return text;
            }
        }
    }
#else
    (void) 0;
#endif
    return "unknown";
}

// /proc/meminfo's MemTotal in whole GiB, as text; on Windows GlobalMemoryStatusEx's total physical memory (the same
// number tools/qwen4moe_cal.py reads); "unknown" where the system does not say.
std::string ram_gib() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string   l;
    while (std::getline(f, l)) {
        if (l.rfind("MemTotal:", 0) != 0) {
            continue;
        }
        const char * p   = l.c_str() + 9;
        char *       end = nullptr;
        const long long kb = std::strtoll(p, &end, 10);
        if (end != p && kb > 0) {
            return std::to_string(kb / (1024 * 1024));
        }
        break;
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = (DWORD) sizeof ms;
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0) {
        return std::to_string((unsigned long long) (ms.ullTotalPhys / (1024ull * 1024ull * 1024ull)));
    }
#else
    (void) 0;
#endif
    return "unknown";
}

std::string host_text(const std::string & gpu, const std::string & driver) {
    return "cpu=" + slug(cpu_name()) + " ram=" + slug(ram_gib()) + "GiB gpu=" + slug(gpu.empty() ? NONE : gpu) +
           " driver=" + slug(driver.empty() ? NONE : driver);
}

uint64_t fnv1a(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char ch : s) {
        h ^= (uint64_t) ch;
        h *= 1099511628211ULL;
    }
    return h;
}

// A line parsed: the kind and its fields. False for a line of this kind that holds a word without '='.
bool parse_line(const std::string & line, cal_record & out) {
    std::istringstream is(line);
    std::string        w;
    if (!(is >> w)) {
        return false;
    }
    out.kind   = w;
    out.fields.clear();
    while (is >> w) {
        const size_t eq = w.find('=');
        if (eq == std::string::npos || eq == 0) {
            return false;
        }
        out.fields.emplace_back(w.substr(0, eq), w.substr(eq + 1));
    }
    return true;
}

bool same_key(const cal_record & r, const std::string & model, const std::string & backend, const std::string & engine,
              const std::string & host) {
    return r.str("model") == model && r.str("backend") == backend && r.str("engine") == engine &&
           r.str("host") == host;
}

long process_id() {
#if defined(_WIN32)
    return (long) _getpid();
#else
    return (long) getpid();
#endif
}

}  // namespace

const std::string * cal_record::find(const std::string & name) const {
    for (const auto & f : fields) {
        if (f.first == name) {
            return &f.second;
        }
    }
    return nullptr;
}

std::string cal_record::str(const std::string & name, const std::string & fallback) const {
    const std::string * v = find(name);
    return v ? *v : fallback;
}

bool cal_record::number(const std::string & name, double & out) const {
    const std::string * v = find(name);
    if (!v || v->empty()) {
        return false;
    }
    char *       end = nullptr;
    const double d   = std::strtod(v->c_str(), &end);
    if (!end || *end != 0 || !std::isfinite(d)) {
        return false;
    }
    out = d;
    return true;
}

bool cal_record::integer(const std::string & name, int64_t & out) const {
    const std::string * v = find(name);
    if (!v || v->empty()) {
        return false;
    }
    char *           end = nullptr;
    const long long  n   = std::strtoll(v->c_str(), &end, 10);
    if (!end || *end != 0) {
        return false;
    }
    out = (int64_t) n;
    return true;
}

void cal_record::set(const std::string & name, const std::string & value) {
    for (auto & f : fields) {
        if (f.first == name) {
            f.second = value;
            return;
        }
    }
    fields.emplace_back(name, value);
}

std::string cal_record::line() const {
    std::string out = kind;
    for (const auto & f : fields) {
        out += " " + f.first + "=" + f.second;
    }
    return out;
}

std::string cal_host_text(const std::string & gpu, const std::string & driver) {
    return host_text(gpu, driver);
}

std::string cal_host_key(const std::string & gpu, const std::string & driver) {
    char b[32];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) fnv1a(host_text(gpu, driver)));
    return b;
}

std::string cal_model_key(const std::string & path) {
    std::string cleaned = path;
    while (cleaned.size() > 1 && (cleaned.back() == '/' || cleaned.back() == '\\')) {
        cleaned.pop_back();
    }
    const std::filesystem::path p = std::filesystem::u8path(cleaned);
    std::error_code             ec;
    uint64_t                    bytes = 0;
    if (std::filesystem::is_directory(p, ec) && !ec) {
        // EXL3 model directory: sum direct regular file sizes so any re-quant or replacement invalidates the key.
        for (const auto & ent : std::filesystem::directory_iterator(p, ec)) {
            if (ec) {
                break;
            }
            std::error_code fec;
            if (ent.is_regular_file(fec) && !fec) {
                const uintmax_t sz = ent.file_size(fec);
                if (!fec) {
                    bytes += (uint64_t) sz;
                }
            }
        }
    } else {
        ec.clear();
        const uintmax_t sz = std::filesystem::file_size(p, ec);
        bytes              = ec ? 0 : (uint64_t) sz;
    }
    const auto        u8 = p.filename().u8string();  // (std::u8string under C++20)
    const std::string name(u8.begin(), u8.end());
    return slug(name) + ":" + std::to_string((unsigned long long) bytes);
}

std::vector<std::string> cal_lines(const std::string & path) {
    std::vector<std::string> out;
    std::ifstream            f(std::filesystem::u8path(path), std::ios::binary);
    std::string              l;
    while (f && std::getline(f, l)) {
        if (!l.empty() && l.back() == '\r') {
            l.pop_back();
        }
        out.push_back(l);
    }
    return out;
}

bool cal_get(const std::string & path, const std::string & kind, const std::string & model_key,
             const std::string & backend_name, const std::string & engine, cal_record & out, std::string * warn,
             const std::string & gpu, const std::string & driver) {
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::u8path(path), ec)) {
        return false;  // (nothing measured yet: not a warning)
    }
    const std::string host = cal_host_key(gpu, driver);
    std::ifstream     f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        if (warn) {
            *warn = "cannot read " + path;
        }
        return false;
    }
    bool        found = false;
    std::string l;
    int         damaged = 0;
    while (std::getline(f, l)) {
        if (!l.empty() && l.back() == '\r') {
            l.pop_back();
        }
        if (l.empty() || l[0] == '#') {
            continue;
        }
        const size_t sp = l.find(' ');
        if (sp == std::string::npos || l.compare(0, sp, kind) != 0) {
            continue;  // (another kind, or a line without fields: not ours to judge)
        }
        cal_record r;
        if (!parse_line(l, r)) {
            ++damaged;
            continue;
        }
        if (same_key(r, model_key, backend_name, engine, host)) {
            out   = r;
            found = true;  // (the last one wins)
        }
    }
    if (damaged > 0 && warn) {
        *warn = path + ": " + std::to_string(damaged) + " damaged " + kind + " record(s) left out";
    }
    return found;
}

bool cal_put(const std::string & path, const cal_record & in, std::string * warn, const std::string & gpu,
             const std::string & driver) {
    const std::string model   = in.str("model");
    const std::string backend = in.str("backend");
    const std::string engine  = in.str("engine");
    if (in.kind.empty() || model.empty() || backend.empty() || engine.empty()) {
        if (warn) {
            *warn = "a record needs a kind, model=, backend= and engine=";
        }
        return false;
    }
    const std::string host = cal_host_key(gpu, driver);

    // the record as it is written: the key's fields first, in one order, then the measurements
    cal_record rec;
    rec.kind = in.kind;
    rec.fields.emplace_back("model", slug(model));
    rec.fields.emplace_back("backend", slug(backend));
    rec.fields.emplace_back("engine", slug(engine));
    rec.fields.emplace_back("host", host);
    for (const auto & f : in.fields) {
        const std::string & k = f.first;
        if (k == "model" || k == "backend" || k == "engine" || k == "host" || k.empty() ||
            k.find_first_of(" =\t|") != std::string::npos) {
            continue;
        }
        rec.fields.emplace_back(k, slug(f.second));   // (a value with a space would split the line)
    }

    // every line but the record this replaces stays, in order
    std::vector<std::string> keep;
    {
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        std::string   l;
        while (f && std::getline(f, l)) {
            if (!l.empty() && l.back() == '\r') {
                l.pop_back();
            }
            cal_record r;
            if (!l.empty() && l[0] != '#' && parse_line(l, r) && same_key(r, model, backend, engine, host) &&
                r.kind == rec.kind) {
                continue;  // replaced
            }
            keep.push_back(l);
        }
    }

    // the store's text, then a temporary file beside it, flushed to the disk and renamed over: a start that dies
    // mid-write leaves the old store whole, and one that dies after the rename finds a whole one (not an empty file
    // the OS still holds in its cache)
    std::string text;
    for (const std::string & l : keep) {
        text += l;
        text += '\n';
    }
    text += rec.line();
    text += '\n';

    const std::string tmp = path + ".tmp." + std::to_string(process_id());
#if defined(_WIN32)
    std::FILE * f = ::_wfopen(std::filesystem::u8path(tmp).c_str(), L"wb");  // (a UTF-8 path is wide on Windows)
#else
    std::FILE * f = std::fopen(std::filesystem::u8path(tmp).c_str(), "wb");
#endif
    bool ok = f != nullptr && std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (ok && std::fflush(f) != 0) {
        ok = false;
    }
    if (ok) {
#if defined(_WIN32)
        ok = ::_commit(::_fileno(f)) == 0;  // (the bytes are on the disk before the rename)
#else
        ok = ::fsync(::fileno(f)) == 0;
#endif
    }
    if (f != nullptr && std::fclose(f) != 0) {
        ok = false;
    }
    if (!ok) {
        if (warn) {
            *warn = "cannot write " + tmp;
        }
        std::error_code rc;
        std::filesystem::remove(std::filesystem::u8path(tmp), rc);
        return false;
    }
    std::error_code ec;
#if defined(_WIN32)
    // (Windows' rename does not replace an existing file; MoveFileExW does, and it does not lose the old store when
    // the replacement fails)
    if (!::MoveFileExW(std::filesystem::u8path(tmp).c_str(), std::filesystem::u8path(path).c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        ec = std::error_code((int) ::GetLastError(), std::system_category());
    }
#else
    std::filesystem::rename(std::filesystem::u8path(tmp), std::filesystem::u8path(path), ec);
#endif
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

gpu_cal_result run_gpu_calibration(backend & be, const gpu_cal_options & opt, std::ostream & log) {
    gpu_cal_result res;
    res.prefill_chunk = opt.prefill_chunk;
    res.pcie_share    = opt.pcie_share;
    if (opt.cal_file.empty()) {
        return res;
    }

    const backend_info bi  = be.info();
    const std::string  eng = engine_version();
    const std::string  mk  = opt.model_key;

    auto fmt_f = [](double v, int prec) {
        char b[64];
        std::snprintf(b, sizeof b, "%.*f", prec, v);
        return std::string(b);
    };

    // 1. Try cached fresh `gpu_run` record unless --recalibrate was requested.
    if (!opt.recalibrate) {
        cal_record  rec;
        std::string warn;
        if (cal_get(opt.cal_file, "gpu_run", mk, bi.name, eng, rec, &warn, bi.host_gpu, bi.host_driver)) {
            int64_t c_chunk = 0;
            double  c_pcie = -1.0, c_dec = 0.0, c_pp = 0.0;
            if (rec.integer("prefill_chunk", c_chunk) && c_chunk >= 1 && !opt.prefill_chunk_given) {
                res.prefill_chunk = c_chunk;
            }
            if (rec.number("pcie_share", c_pcie) && c_pcie >= 0.0 && c_pcie <= 1.0 && !opt.pcie_share_given &&
                bi.experts_ram > 0) {
                res.pcie_share = (float) c_pcie;
                be.set_pcie_share(res.pcie_share);
            }
            rec.number("decode_tok_s", c_dec);
            rec.number("prefill_tok_s", c_pp);
            res.decode_tok_s  = c_dec;
            res.prefill_tok_s = c_pp;
            res.loaded        = true;
            log << "maya-qwen4moe: calibration " << opt.cal_file << ": loaded gpu_run (prefill_chunk="
                << res.prefill_chunk << ", pcie_share=" << fmt_f(res.pcie_share, 2) << ", decode="
                << fmt_f(res.decode_tok_s, 1) << " tok/s, prefill=" << fmt_f(res.prefill_tok_s, 1)
                << " tok/s, gpu=" << slug(bi.host_gpu.empty() ? NONE : bi.host_gpu) << ")\n";
            return res;
        }
        if (!warn.empty()) {
            log << "maya-qwen4moe: WARNING - " << warn << "\n";
        }
    }

    // 2. Live non-destructive GPU benchmark on a throwaway sequence.
    using clk  = std::chrono::steady_clock;
    const auto t_start = clk::now();
    log << "maya-qwen4moe: measuring this PC once: gpu_run (" << bi.name
        << (bi.host_gpu.empty() ? "" : (", " + bi.host_gpu)) << ")...\n";
    log.flush();

    int32_t seq = -1;
    try {
        seq = be.seq_new();
    } catch (const std::exception & e) {
        log << "maya-qwen4moe: WARNING - gpu_run calibration skipped: " << e.what() << "\n";
        return res;
    }
    struct seq_guard {
        backend & b;
        int32_t   s;
        ~seq_guard() {
            if (s >= 0) {
                try {
                    b.seq_free(s);
                } catch (...) {
                }
            }
        }
    } guard{be, seq};

    const uint32_t V = std::max<uint32_t>(bi.n_vocab, 4u);
    auto argmax = [](const std::vector<float> & lg) -> int32_t {
        if (lg.empty()) {
            return 1;
        }
        size_t best = 0;
        for (size_t i = 1; i < lg.size(); ++i) {
            if (lg[i] > lg[best]) {
                best = i;
            }
        }
        return (int32_t) best;
    };

    try {
        std::vector<float> logits;

        // 2a. Prefill chunk sweep (when context is large enough and --prefill-chunk was not forced).
        const int64_t pp_len = std::min<int64_t>(512, std::max<int64_t>(0, bi.n_ctx - 32));
        if (pp_len >= 64) {
            std::vector<int32_t> prompt((size_t) pp_len);
            for (int64_t i = 0; i < pp_len; ++i) {
                prompt[(size_t) i] = (int32_t) (1u + (uint32_t) ((i * 131 + 17) % (V - 1u)));
            }
            // Warmup step (16 tokens) so CUDA kernels/graphs are ready.
            {
                be.seq_clear(seq);
                seq_input si;
                si.n      = 16;
                si.tokens = prompt.data();
                append_options ao;
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.chunk      = 16;
                be.append(seq, si, ao);
            }

            std::vector<int64_t> cands;
            if (opt.prefill_chunk_given) {
                cands.push_back(opt.prefill_chunk);
            } else {
                for (int64_t c : {int64_t(128), int64_t(256), int64_t(512)}) {
                    if (c <= pp_len) {
                        cands.push_back(c);
                    }
                }
                if (cands.empty()) {
                    cands.push_back(pp_len);
                }
            }

            double  best_pp_tps = 0.0;
            int64_t best_chunk  = res.prefill_chunk;
            for (int64_t ch : cands) {
                be.seq_clear(seq);
                seq_input si;
                si.n      = pp_len;
                si.tokens = prompt.data();
                append_options ao;
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.chunk      = ch;
                const auto   t0  = clk::now();
                be.append(seq, si, ao);
                const double sec = std::chrono::duration<double>(clk::now() - t0).count();
                const double tps = sec > 0.0 ? (double) pp_len / sec : 0.0;
                if (tps > best_pp_tps) {
                    best_pp_tps = tps;
                    best_chunk  = ch;
                }
            }
            res.prefill_tok_s = best_pp_tps;
            if (!opt.prefill_chunk_given) {
                res.prefill_chunk = best_chunk;
            }
        }

        // 2b. Decode burst (+ hybrid PCIe/CPU expert split sweep when RAM experts exist and --pcie-share not forced).
        const int64_t pfx_len = std::min<int64_t>(16, std::max<int64_t>(1, bi.n_ctx - 20));
        const int64_t dec_n   = std::min<int64_t>(12, std::max<int64_t>(1, bi.n_ctx - pfx_len - 1));
        std::vector<int32_t> pfx((size_t) pfx_len);
        for (int64_t i = 0; i < pfx_len; ++i) {
            pfx[(size_t) i] = (int32_t) (1u + (uint32_t) ((i * 37 + 5) % (V - 1u)));
        }
        be.seq_clear(seq);
        {
            seq_input si;
            si.n      = pfx_len;
            si.tokens = pfx.data();
            append_options ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = &logits;
            ao.chunk      = pfx_len;
            be.append(seq, si, ao);
        }
        const int32_t first_tok = argmax(logits);
        restore_point rp        = be.rp_take(seq);
        struct rp_guard {
            backend & b;
            int32_t   id;
            ~rp_guard() {
                if (id >= 0) {
                    try {
                        b.rp_free(id);
                    } catch (...) {
                    }
                }
            }
        } rpg{be, rp.id};

        auto measure_decode = [&](float pcie_f) -> double {
            be.seq_restore(seq, rp.id);
            int32_t tok = first_tok;
            // 2 warmup tokens outside timer
            for (int w = 0; w < 2 && w < dec_n; ++w) {
                seq_input si;
                si.n      = 1;
                si.tokens = &tok;
                append_options ao;
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.pcie_frac  = pcie_f;
                be.append(seq, si, ao);
                tok = argmax(logits);
            }
            const int64_t timed = std::max<int64_t>(1, dec_n - 2);
            const auto    t0    = clk::now();
            for (int64_t k = 0; k < timed; ++k) {
                seq_input si;
                si.n      = 1;
                si.tokens = &tok;
                append_options ao;
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.pcie_frac  = pcie_f;
                be.append(seq, si, ao);
                tok = argmax(logits);
            }
            const double sec = std::chrono::duration<double>(clk::now() - t0).count();
            return sec > 0.0 ? (double) timed / sec : 0.0;
        };

        if (bi.experts_ram > 0 && !opt.pcie_share_given) {
            double best_tps = 0.0;
            float  best_f   = res.pcie_share;
            for (float f : {1.0f, 0.75f, 0.50f, 0.25f, 0.0f}) {
                const double tps = measure_decode(f);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_f   = f;
                }
            }
            res.pcie_share   = best_f;
            res.decode_tok_s = best_tps;
            be.set_pcie_share(best_f);
        } else {
            res.decode_tok_s = measure_decode(res.pcie_share);
        }
        res.measured = true;
    } catch (const std::exception & e) {
        log << "maya-qwen4moe: WARNING - gpu_run calibration failed: " << e.what() << "\n";
        return res;
    }

    // 3. Persist measured gpu_run record atomically to cal_file.
    cal_record rec;
    rec.kind = "gpu_run";
    rec.set("model", mk);
    rec.set("backend", bi.name);
    rec.set("engine", eng);
    rec.set("prefill_chunk", std::to_string((long long) res.prefill_chunk));
    rec.set("pcie_share", fmt_f(res.pcie_share, 2));
    rec.set("decode_tok_s", fmt_f(res.decode_tok_s, 1));
    rec.set("prefill_tok_s", fmt_f(res.prefill_tok_s, 1));
    rec.set("tp", std::to_string(std::max(1, bi.tp)));
    rec.set("vram_slots", std::to_string((unsigned long long) bi.experts_vram));
    rec.set("ram_slots", std::to_string((unsigned long long) bi.experts_ram));

    std::string warn;
    res.saved          = cal_put(opt.cal_file, rec, &warn, bi.host_gpu, bi.host_driver);
    const double tot_s = std::chrono::duration<double>(clk::now() - t_start).count();
    if (!res.saved && !warn.empty()) {
        log << "maya-qwen4moe: WARNING - " << warn << "\n";
    }
    log << "maya-qwen4moe: measured this PC once in " << fmt_f(tot_s, 1) << " s: gpu_run (prefill_chunk="
        << res.prefill_chunk << ", pcie_share=" << fmt_f(res.pcie_share, 2) << ", decode="
        << fmt_f(res.decode_tok_s, 1) << " tok/s, prefill=" << fmt_f(res.prefill_tok_s, 1) << " tok/s)"
        << (res.saved ? (" -> saved to " + opt.cal_file) : "") << "\n";
    log.flush();
    return res;
}

}  // namespace q4
