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
#    include <fcntl.h>    // open
#    include <sys/file.h> // flock
#    include <unistd.h>   // getpid, fsync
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

// One engine's read-modify-write of the calibration store at a time: engines sharing a model
// directory on network storage all write the same store, and an unlocked one silently drops
// whichever of them wrote in between.  The sidecar lock file is never removed; the OS hands it
// back if the process dies.  One that cannot be opened simply runs unlocked, as before.
class cal_lock {
public:
    explicit cal_lock(const std::string & path) {
#if defined(_WIN32)
        _h = ::CreateFileW(std::filesystem::u8path(path + ".lock").c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (_h == INVALID_HANDLE_VALUE) {
            _h = nullptr;
        } else {
            OVERLAPPED ov{};
            ::LockFileEx(_h, LOCKFILE_EXCLUSIVE_LOCK, 0, ~0u, ~0u, &ov);
        }
#else
        _fd = ::open((path + ".lock").c_str(), O_RDWR | O_CREAT, 0666);
        if (_fd >= 0) ::flock(_fd, LOCK_EX);
#endif
    }
    ~cal_lock() {
#if defined(_WIN32)
        if (_h != nullptr) {
            OVERLAPPED ov{};
            ::UnlockFileEx(_h, 0, ~0u, ~0u, &ov);
            ::CloseHandle(_h);
        }
#else
        if (_fd >= 0) {
            ::flock(_fd, LOCK_UN);
            ::close(_fd);
        }
#endif
    }
    cal_lock(const cal_lock &) = delete;
    cal_lock & operator=(const cal_lock &) = delete;

private:
#if defined(_WIN32)
    HANDLE _h = nullptr;
#else
    int _fd = -1;
#endif
};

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

std::string cal_model_key(const std::string & given) {
    namespace fs = std::filesystem;
    std::error_code ec;
    // A model named by its folder (FITQ: the folder holds one *.fitq file) is keyed on that file: a folder has no
    // size of its own, and the file is what a new download replaces.
    std::string path = given;
    if (fs::is_directory(fs::u8path(given), ec)) {
        std::vector<fs::path> found;
        for (fs::directory_iterator it(fs::u8path(given), ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() == ".fitq" && it->is_regular_file(ec)) {
                found.push_back(it->path());
            }
        }
        if (found.size() == 1) {
            const auto f8 = found[0].u8string();
            path          = std::string(f8.begin(), f8.end());
        }
    }
    // Only a file has a size to key on. A folder's "size" is the file system's own business: an error on one system,
    // a number that moves with the folder's contents on another, so a key made from it would differ between systems
    // and change when a file is added. A path that is not a file (missing, a folder that is not a model folder)
    // counts 0 bytes everywhere. A path that ends in a separator is named by its last folder.
    ec.clear();
    const fs::path  p8      = fs::u8path(path);
    const bool      is_file = fs::is_regular_file(p8, ec) && !ec;
    ec.clear();
    const uintmax_t bytes = is_file ? fs::file_size(p8, ec) : 0;
    const fs::path  leaf  = p8.has_filename() ? p8.filename() : p8.parent_path().filename();
    const auto      u8    = leaf.u8string();  // (std::u8string under C++20)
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

    // every line but the record this replaces stays, in order - the whole read-modify-write under
    // the store's lock (see cal_lock)
    const cal_lock lock(path);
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

}  // namespace q4
