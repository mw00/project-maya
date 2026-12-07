// Project Maya - qwen4moe
//
// The calibration store (q4_cal.h): one text file a model quant, one line a record, keyed by the PC, the engine
// version, the model file and the backend.

#include "q4_cal.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

std::string cal_gpu_driver(const std::string & backend_name) {
    if (backend_name.empty() || backend_name == "cpu") {
        return std::string();
    }
#if defined(__linux__)
    auto first_line = [](const char * p) -> std::string {
        std::ifstream f(p);
        std::string   l;
        if (f && std::getline(f, l)) {
            return trim(l);
        }
        return std::string();
    };
    if (backend_name == "cuda") {
        const std::string v = first_line("/sys/module/nvidia/version");
        if (!v.empty()) {
            return v;
        }
        std::ifstream pf("/proc/driver/nvidia/version");
        std::string   l;
        while (pf && std::getline(pf, l)) {
            if (l.find("NVRM version:") == std::string::npos) {
                continue;
            }
            // Match the numeric driver release token (e.g. 595.58 or 620.70.06)
            std::istringstream is(l);
            std::string        w;
            while (is >> w) {
                if (!w.empty() && w[0] >= '0' && w[0] <= '9' && w.find('.') != std::string::npos &&
                    w.find_first_not_of("0123456789.") == std::string::npos) {
                    return w;
                }
            }
        }
    } else if (backend_name == "hip") {
        const std::string v = first_line("/sys/module/amdgpu/version");
        if (!v.empty()) {
            return v;
        }
        const std::string sv = first_line("/sys/module/amdgpu/srcversion");
        if (!sv.empty()) {
            return sv;
        }
    }
#endif
    return "unknown";
}

std::string cal_gpu_desc(const std::vector<std::string> & devices) {
    std::vector<std::pair<std::string, int>> runs;
    for (const std::string & raw : devices) {
        const std::string s = trim(raw);
        if (s.empty()) {
            continue;
        }
        if (!runs.empty() && runs.back().first == s) {
            ++runs.back().second;
        } else {
            runs.emplace_back(s, 1);
        }
    }
    std::string out;
    for (const auto & r : runs) {
        if (!out.empty()) {
            out += "+";
        }
        out += r.first;
        if (r.second > 1) {
            out += " x" + std::to_string(r.second);
        }
    }
    return out;
}

std::string cal_model_key(const std::string & path) {
    std::error_code ec;
    const uintmax_t bytes = std::filesystem::file_size(std::filesystem::u8path(path), ec);
    const auto      u8    = std::filesystem::u8path(path).filename().u8string();  // (std::u8string under C++20)
    const std::string name(u8.begin(), u8.end());
    return slug(name) + ":" + std::to_string((unsigned long long) (ec ? 0 : bytes));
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

    const std::filesystem::path p_dst    = std::filesystem::u8path(path);
    const std::filesystem::path p_parent = p_dst.parent_path();
    if (!p_parent.empty()) {
        std::error_code dir_ec;
        std::filesystem::create_directories(p_parent, dir_ec);
    }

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

}  // namespace q4
