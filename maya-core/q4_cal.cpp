// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// The calibration store (q4_cal.h): one text file a model quant, one line a record, keyed by the PC, the engine
// version, the model file and the backend.

#include "q4_cal.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <system_error>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <io.h>       // _commit, _fileno
#    include <windows.h>  // GlobalMemoryStatusEx, MoveFileExW, WideCharToMultiByte, LockFileEx
#    include <winreg.h>   // RegOpenKeyExW, RegQueryValueExW (after windows.h: its types)
#    include <process.h>  // _getpid
#else
#    include <fcntl.h>     // open, O_CREAT, O_EXCL, O_NOFOLLOW
#    include <sys/file.h>  // flock
#    include <sys/stat.h>  // fstat, lstat
#    include <unistd.h>    // getpid, fsync, close, write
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
// ProcessorNameString (the calibration tool's cpu_name reads the same value, so the two keys agree there too); else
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
// number the calibration tool reads); "unknown" where the system does not say.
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

std::string cal_model_key_with_digest(const std::string & given, const std::string & content_digest) {
    const std::string base = cal_model_key(given);
    if (content_digest.empty()) return base;
    const std::string tag = slug(content_digest.size() > 16u ? content_digest.substr(0, 16u) : content_digest);
    return tag.empty() ? base : (base + ":" + tag);
}

namespace {

std::atomic<cal_durability_fault_hook> g_cal_durability_fault_hook{nullptr};

bool trigger_durability_fault(cal_durability_stage stage, const std::string & path) {
    const cal_durability_fault_hook fn = g_cal_durability_fault_hook.load(std::memory_order_acquire);
    return fn != nullptr && fn(stage, path);
}

enum class stat_presence : uint8_t {
    absent = 0,
    exists,
    error,
};

stat_presence check_store_or_sidecar_presence(const std::string & store_path, std::string & err_out) {
    namespace fs = std::filesystem;
    err_out.clear();
    bool any = false;
    for (const std::string & cand : {store_path, store_path + ".neg"}) {
        std::error_code sec;
        const auto st = fs::symlink_status(fs::u8path(cand), sec);
        if (sec) {
            if (sec == std::errc::no_such_file_or_directory || sec == std::errc::not_a_directory) {
                continue;
            }
            err_out = "cannot stat calibration file '" + cand + "': " + sec.message();
            return stat_presence::error;
        }
        if (fs::exists(st)) {
            any = true;
        }
    }
    return any ? stat_presence::exists : stat_presence::absent;
}

std::mutex & cal_inproc_mutex() {
    static std::mutex mu;
    return mu;
}

bool read_existing_lines_strict(const std::string & path,
                                std::vector<std::string> & lines,
                                bool & exists,
                                std::string * warn) {
    lines.clear();
    exists = false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    const auto st = fs::symlink_status(p, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return true;
        if (warn) *warn = "cannot stat " + path + ": " + ec.message();
        return false;
    }
    if (!fs::exists(st)) return true;
    if (st.type() != fs::file_type::regular) {
        if (warn) *warn = "refusing symlink or non-regular calibration store: " + path;
        return false;
    }
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        if (warn) *warn = "refusing reparse-point calibration store: " + path;
        return false;
    }
#endif
    exists = true;
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        if (warn) *warn = "cannot read " + path;
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) {
        if (warn) *warn = "read error on " + path;
        return false;
    }
    if (raw.find('\0') != std::string::npos) {
        if (warn) *warn = path + ": contains NUL bytes (preserving existing store)";
        return false;
    }
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t nl = raw.find('\n', pos);
        std::string l = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
        if (!l.empty() && l.back() == '\r') l.pop_back();
        lines.push_back(std::move(l));
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return true;
}

}  // namespace

cal_file_lock::cal_file_lock(const std::string & store_path, bool for_write, std::string * warn) {
    cal_inproc_mutex().lock();
    has_inproc_ = true;
    if (store_path.empty()) {
        ok_ = !for_write;
        return;
    }
    namespace fs = std::filesystem;
    const std::string lock_path = store_path + ".lock";
    const fs::path lock_p = fs::u8path(lock_path);
    const fs::path parent = lock_p.parent_path();

    if (for_write && !parent.empty()) {
        std::error_code pec;
        fs::create_directories(parent, pec);
        if (pec) {
            if (warn) *warn = "cannot create calibration lock directory for " + store_path + ": " + pec.message();
            return;
        }
    }

    // Refuse symlink/reparse lock file on both read and write.
    {
        std::error_code lec;
        const auto lst = fs::symlink_status(lock_p, lec);
        if (!lec && fs::exists(lst) && lst.type() != fs::file_type::regular) {
            if (warn) *warn = "refusing symlink or non-regular calibration lock file: " + lock_path;
            return;
        }
#if defined(_WIN32)
        if (!lec && fs::exists(lst)) {
            const DWORD attrs = GetFileAttributesW(lock_p.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                if (warn) *warn = "refusing Windows reparse-point calibration lock file: " + lock_path;
                return;
            }
        }
#endif
    }

#if defined(_WIN32)
    HANDLE h = CreateFileW(lock_p.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           for_write ? OPEN_ALWAYS : OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD code = GetLastError();
        // P1-06: Distinguish absence vs stat failure vs genuine ERROR_WRITE_PROTECT!
        // Acquire a real reader lock even on first use when parent exists and is writable;
        // otherwise return a definite absent snapshot so callers NEVER read later arrivals unlocked!
        if (!for_write && (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND)) {
            std::string stat_err;
            const stat_presence pres = check_store_or_sidecar_presence(store_path, stat_err);
            if (pres == stat_presence::error) {
                if (warn) *warn = stat_err;
                return;
            }
            h = CreateFileW(lock_p.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                const DWORD c2 = GetLastError();
                if (pres == stat_presence::absent &&
                    (c2 == ERROR_PATH_NOT_FOUND || c2 == ERROR_FILE_NOT_FOUND ||
                     c2 == ERROR_WRITE_PROTECT || c2 == ERROR_ACCESS_DENIED)) {
                    definite_absent_ = true;
                    lock_absent_     = true;
                    ok_              = true;
                    return;
                }
                if (pres == stat_presence::exists && c2 == ERROR_WRITE_PROTECT) {
                    lock_absent_ = true;
                    ok_          = true;
                    return;
                }
                if (warn) {
                    *warn = "calibration store lacks lock file and cannot create " + lock_path +
                            " (Windows error " + std::to_string(c2) + ")";
                }
                return;
            }
        } else if (!for_write && code == ERROR_WRITE_PROTECT) {
            HANDLE rh = CreateFileW(lock_p.c_str(), GENERIC_READ,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                    OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (rh != INVALID_HANDLE_VALUE) {
                BY_HANDLE_FILE_INFORMATION rbfi{};
                OVERLAPPED rov{};
                if (GetFileInformationByHandle(rh, &rbfi) &&
                    (rbfi.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) == 0 &&
                    LockFileEx(rh, 0u, 0, MAXDWORD, MAXDWORD, &rov)) {
                    os_handle_ = reinterpret_cast<intptr_t>(rh);
                    os_locked_ = true;
                    ok_        = true;
                    return;
                }
                CloseHandle(rh);
            }
            if (warn) *warn = "cannot open write-protected calibration lock file " + lock_path;
            return;
        } else {
            if (warn) *warn = "cannot open calibration lock file " + lock_path + " (Windows error " + std::to_string(code) + ")";
            return;
        }
    }
    BY_HANDLE_FILE_INFORMATION bfi{};
    if (!GetFileInformationByHandle(h, &bfi) ||
        (bfi.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
        CloseHandle(h);
        if (warn) *warn = "refusing non-regular calibration lock file: " + lock_path;
        return;
    }
    OVERLAPPED ov{};
    if (!LockFileEx(h, for_write ? LOCKFILE_EXCLUSIVE_LOCK : 0u, 0, MAXDWORD, MAXDWORD, &ov)) {
        const DWORD code = GetLastError();
        CloseHandle(h);
        if (warn) *warn = "LockFileEx failed on " + lock_path + " (Windows error " + std::to_string(code) + ")";
        return;
    }
    os_handle_ = reinterpret_cast<intptr_t>(h);
    os_locked_ = true;
    ok_        = true;
#else
    int flags = O_RDWR | O_NOFOLLOW;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    if (for_write) flags |= O_CREAT;
    int fd = ::open(lock_p.c_str(), flags, 0600);
    if (fd < 0) {
        const int e = errno;
        if (e == ELOOP) {
            if (warn) *warn = "refusing symlinked calibration lock file: " + lock_path;
            return;
        }
        // P1-06: Distinguish absence vs stat failure vs genuine EROFS!
        // Acquire a real reader lock even on first use when parent exists and is writable;
        // if parent is absent/read-only and no store/sidecar exists, return definite_absent_
        // so readers NEVER read later concurrent arrivals unlocked!
        if (!for_write && (e == ENOENT || e == ENOTDIR)) {
            std::string stat_err;
            const stat_presence pres = check_store_or_sidecar_presence(store_path, stat_err);
            if (pres == stat_presence::error) {
                if (warn) *warn = stat_err;
                return;
            }
            int cflags = O_RDWR | O_CREAT | O_NOFOLLOW;
#ifdef O_CLOEXEC
            cflags |= O_CLOEXEC;
#endif
            fd = ::open(lock_p.c_str(), cflags, 0600);
            if (fd < 0) {
                const int e2 = errno;
                if (pres == stat_presence::absent &&
                    (e2 == ENOENT || e2 == ENOTDIR || e2 == EROFS || e2 == EACCES)) {
                    definite_absent_ = true;
                    lock_absent_     = true;
                    ok_              = true;
                    return;
                }
                if (pres == stat_presence::exists && e2 == EROFS) {
                    lock_absent_ = true;
                    ok_          = true;
                    return;
                }
                if (warn) {
                    *warn = "calibration store lacks lock file and cannot create " + lock_path + ": " +
                            std::strerror(e2);
                }
                return;
            }
        } else if (!for_write && e == EROFS) {
            int rflags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
            rflags |= O_CLOEXEC;
#endif
            fd = ::open(lock_p.c_str(), rflags);
            if (fd < 0) {
                if (errno == ENOENT || errno == ENOTDIR) {
                    std::string stat_err;
                    const stat_presence pres = check_store_or_sidecar_presence(store_path, stat_err);
                    if (pres == stat_presence::error) {
                        if (warn) *warn = stat_err;
                        return;
                    }
                    definite_absent_ = (pres == stat_presence::absent);
                    lock_absent_     = true;
                    ok_              = true;
                    return;
                }
                if (warn) *warn = "cannot open read-only calibration lock file " + lock_path + ": " + std::strerror(errno);
                return;
            }
        } else {
            if (warn) *warn = "cannot open calibration lock file " + lock_path + ": " + std::strerror(e);
            return;
        }
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        if (warn) *warn = "refusing non-regular calibration lock file: " + lock_path;
        return;
    }
    const int flock_op = for_write ? LOCK_EX : LOCK_SH;
    while (::flock(fd, flock_op) != 0) {
        if (errno == EINTR) continue;
        const int e = errno;
        ::close(fd);
        if (warn) *warn = "flock failed on " + lock_path + ": " + std::strerror(e);
        return;
    }
    os_handle_ = static_cast<intptr_t>(fd);
    os_locked_ = true;
    ok_        = true;
#endif
}

cal_file_lock::~cal_file_lock() {
    unlock();
}

void cal_file_lock::unlock() noexcept {
    if (os_locked_) {
#if defined(_WIN32)
        HANDLE h = reinterpret_cast<HANDLE>(os_handle_);
        OVERLAPPED ov{};
        (void)UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
        CloseHandle(h);
#else
        const int fd = static_cast<int>(os_handle_);
        (void)::flock(fd, LOCK_UN);
        ::close(fd);
#endif
        os_handle_ = -1;
        os_locked_ = false;
    }
    if (has_inproc_) {
        cal_inproc_mutex().unlock();
        has_inproc_ = false;
    }
    ok_ = false;
}

bool cal_atomic_write_exclusive(const std::string & path, const std::string & text, std::string * warn) {
    namespace fs = std::filesystem;
    if (path.empty()) {
        if (warn) *warn = "empty calibration path";
        return false;
    }
    const fs::path dst_p = fs::u8path(path);
    const fs::path parent = dst_p.parent_path();
    if (!parent.empty()) {
        std::error_code pec;
        fs::create_directories(parent, pec);
        if (pec) {
            if (warn) *warn = "cannot create directory for " + path + ": " + pec.message();
            return false;
        }
    }
    // Reject symlink/reparse or directory destination.
    {
        std::error_code dec;
        const auto dst_st = fs::symlink_status(dst_p, dec);
        if (!dec && fs::exists(dst_st) && dst_st.type() != fs::file_type::regular) {
            if (warn) *warn = "refusing to overwrite symlink or non-regular calibration path: " + path;
            return false;
        }
#if defined(_WIN32)
        if (!dec && fs::exists(dst_st)) {
            const DWORD attrs = GetFileAttributesW(dst_p.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                if (warn) *warn = "refusing to overwrite reparse-point calibration path: " + path;
                return false;
            }
        }
#endif
    }

    static std::atomic<uint64_t> tmp_seq{1};
    std::string tmp;
    fs::path tmp_p;

#if defined(_WIN32)
    HANDLE fh = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 64; ++attempt) {
        tmp = path + ".tmp." + std::to_string(process_id()) + "." +
              std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
        tmp_p = fs::u8path(tmp);
        fh = CreateFileW(tmp_p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (fh != INVALID_HANDLE_VALUE) break;
        if (GetLastError() != ERROR_FILE_EXISTS) {
            if (warn) *warn = "cannot create exclusive temp file " + tmp +
                              " (Windows error " + std::to_string(GetLastError()) + ")";
            return false;
        }
    }
    if (fh == INVALID_HANDLE_VALUE) {
        if (warn) *warn = "failed to allocate unique temp file for " + path;
        return false;
    }
    bool ok = true;
    size_t written_total = 0;
    while (written_total < text.size()) {
        const size_t chunk = std::min<size_t>(text.size() - written_total, 1u << 20);
        DWORD got = 0;
        if (!WriteFile(fh, text.data() + written_total, static_cast<DWORD>(chunk), &got, nullptr) || got == 0) {
            ok = false;
            break;
        }
        written_total += static_cast<size_t>(got);
    }
    if (ok && !FlushFileBuffers(fh)) ok = false;
    if (!CloseHandle(fh)) ok = false;
    if (!ok) {
        if (warn) *warn = "cannot write " + tmp;
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    if (trigger_durability_fault(cal_durability_stage::pre_rename_write, path)) {
        if (warn) *warn = "injected pre-rename write failure for '" + path + "'";
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    if (!::MoveFileExW(tmp_p.c_str(), dst_p.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD code = GetLastError();
        if (warn) *warn = "cannot rename " + tmp + " to " + path + " (Windows error " + std::to_string(code) + ")";
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    if (trigger_durability_fault(cal_durability_stage::post_rename_parent_fsync, path)) {
        if (warn) *warn = "injected parent directory fsync failure after rename for '" + path + "'";
        return false;
    }
    return true;
#else
    int fd = -1;
    int oflags = O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    oflags |= O_CLOEXEC;
#endif
    for (int attempt = 0; attempt < 64; ++attempt) {
        tmp = path + ".tmp." + std::to_string(process_id()) + "." +
              std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
        tmp_p = fs::u8path(tmp);
        fd = ::open(tmp_p.c_str(), oflags, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) {
            if (warn) *warn = "cannot create exclusive temp file " + tmp + ": " + std::strerror(errno);
            return false;
        }
    }
    if (fd < 0) {
        if (warn) *warn = "failed to allocate unique temp file for " + path;
        return false;
    }
    bool ok = true;
    size_t written_total = 0;
    while (written_total < text.size()) {
        const ssize_t got = ::write(fd, text.data() + written_total, text.size() - written_total);
        if (got < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (got == 0) {
            ok = false;
            break;
        }
        written_total += static_cast<size_t>(got);
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        if (warn) *warn = "cannot write " + tmp;
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    // P1-05: Open parent directory BEFORE fs::rename so a parent-open failure aborts before
    // publishing the renamed file on disk!
    const fs::path dir_to_sync = parent.empty() ? fs::path(".") : parent;
    int dflags = O_RDONLY | O_DIRECTORY;
#ifdef O_CLOEXEC
    dflags |= O_CLOEXEC;
#endif
    const int dir_fd = ::open(dir_to_sync.c_str(), dflags);
    if (dir_fd < 0) {
        if (warn) {
            *warn = "cannot open parent directory for fsync '" + dir_to_sync.string() + "': " + std::strerror(errno);
        }
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    if (trigger_durability_fault(cal_durability_stage::pre_rename_write, path)) {
        (void)::close(dir_fd);
        if (warn) *warn = "injected pre-rename write failure for '" + path + "'";
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp_p, dst_p, ec);
    if (ec) {
        (void)::close(dir_fd);
        if (warn) *warn = "cannot rename " + tmp + " to " + path + ": " + ec.message();
        std::error_code rc;
        fs::remove(tmp_p, rc);
        return false;
    }
    const int sync_rc  = trigger_durability_fault(cal_durability_stage::post_rename_parent_fsync, path)
                             ? -1
                             : ::fsync(dir_fd);
    const int sync_err = (sync_rc != 0 && errno == 0) ? EIO : errno;
    const int close_rc = ::close(dir_fd);
    if (sync_rc != 0) {
        if (warn) {
            *warn = "parent directory fsync failed for '" + dir_to_sync.string() + "': " + std::strerror(sync_err);
        }
        return false;
    }
    if (close_rc != 0) {
        if (warn) *warn = "parent directory close failed for '" + dir_to_sync.string() + "'";
        return false;
    }
    return true;
#endif
}

void set_cal_durability_fault_hook(cal_durability_fault_hook hook) noexcept {
    g_cal_durability_fault_hook.store(hook, std::memory_order_release);
}

bool cal_truncate_to_complete_line_boundary(const std::string & path, std::string * warn) {
    if (path.empty()) {
        if (warn) *warn = "empty commit log path";
        return false;
    }
    namespace fs = std::filesystem;
    const fs::path p = fs::u8path(path);
    std::error_code st_ec;
    const auto st = fs::symlink_status(p, st_ec);
    if (st_ec || !fs::exists(st) || st.type() != fs::file_type::regular) {
        if (warn) *warn = "commit log target is missing, symlinked, or non-regular: " + path;
        return false;
    }
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        if (warn) *warn = "refusing Windows reparse-point commit log target: " + path;
        return false;
    }
    HANDLE fh = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (warn) *warn = "cannot open commit log for boundary recovery: " + path;
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 0) {
        CloseHandle(fh);
        if (warn) *warn = "cannot query commit log size: " + path;
        return false;
    }
    if (fsz.QuadPart == 0) {
        if (!CloseHandle(fh)) {
            if (warn) *warn = "cannot close commit log " + path;
            return false;
        }
        return true;
    }
    std::string raw(static_cast<size_t>(fsz.QuadPart), '\0');
    size_t got_total = 0;
    while (got_total < raw.size()) {
        const size_t chunk = std::min<size_t>(raw.size() - got_total, 1u << 20);
        DWORD got = 0;
        if (!ReadFile(fh, &raw[got_total], static_cast<DWORD>(chunk), &got, nullptr) || got == 0) {
            CloseHandle(fh);
            if (warn) *warn = "cannot read commit log for boundary recovery: " + path;
            return false;
        }
        got_total += static_cast<size_t>(got);
    }
    if (raw.find('\0') != std::string::npos) {
        CloseHandle(fh);
        if (warn) *warn = path + ": contains NUL bytes (corrupt commit log)";
        return false;
    }
    if (raw.back() == '\n') {
        if (!CloseHandle(fh)) {
            if (warn) *warn = "cannot close commit log " + path;
            return false;
        }
        return true;
    }
    // R8-P1-01: Truncate and sync back to last complete newline boundary (never append '\n').
    const size_t last_nl = raw.rfind('\n');
    const int64_t new_size = (last_nl == std::string::npos) ? 0 : static_cast<int64_t>(last_nl + 1u);
    LARGE_INTEGER sp{};
    sp.QuadPart = new_size;
    bool ok = SetFilePointerEx(fh, sp, nullptr, FILE_BEGIN) &&
              SetEndOfFile(fh) &&
              FlushFileBuffers(fh);
    if (!CloseHandle(fh)) ok = false;
    if (!ok && warn) *warn = "failed to truncate and sync incomplete commit log tail in " + path;
    return ok;
#else
    int oflags = O_RDWR | O_NOFOLLOW;
#ifdef O_CLOEXEC
    oflags |= O_CLOEXEC;
#endif
    const int fd = ::open(p.c_str(), oflags);
    if (fd < 0) {
        if (warn) *warn = "cannot open commit log for boundary recovery " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
        (void)::close(fd);
        if (warn) *warn = "commit log target is not a regular file: " + path;
        return false;
    }
    if (fst.st_size == 0) {
        if (::close(fd) != 0) {
            if (warn) *warn = "cannot close commit log " + path;
            return false;
        }
        return true;
    }
    std::string raw(static_cast<size_t>(fst.st_size), '\0');
    size_t got_total = 0;
    while (got_total < raw.size()) {
        const ssize_t got = ::read(fd, &raw[got_total], raw.size() - got_total);
        if (got < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            if (warn) *warn = "cannot read commit log for boundary recovery " + path + ": " + std::strerror(errno);
            return false;
        }
        if (got == 0) break;
        got_total += static_cast<size_t>(got);
    }
    raw.resize(got_total);
    if (raw.find('\0') != std::string::npos) {
        (void)::close(fd);
        if (warn) *warn = path + ": contains NUL bytes (corrupt commit log)";
        return false;
    }
    if (raw.empty() || raw.back() == '\n') {
        if (::close(fd) != 0) {
            if (warn) *warn = "cannot close commit log " + path;
            return false;
        }
        return true;
    }
    // R8-P1-01: Truncate and sync back to last complete newline boundary (never append '\n').
    const size_t last_nl = raw.rfind('\n');
    const off_t new_size = (last_nl == std::string::npos) ? static_cast<off_t>(0) : static_cast<off_t>(last_nl + 1u);
    bool ok = (::ftruncate(fd, new_size) == 0) && (::fsync(fd) == 0);
    if (::close(fd) != 0) ok = false;
    if (!ok && warn) *warn = "failed to truncate and sync incomplete commit log tail in " + path;
    return ok;
#endif
}

cal_append_outcome cal_append_durable_line_ex(const std::string & path, const std::string & line, std::string * warn) {
    if (path.empty() || line.empty() || line.back() != '\n') {
        if (warn) *warn = "cal_append_durable_line requires a non-empty path and newline-terminated record";
        return cal_append_outcome::uncommitted;
    }
    namespace fs = std::filesystem;
    const fs::path p = fs::u8path(path);
    std::error_code st_ec;
    const auto st = fs::symlink_status(p, st_ec);
    if (st_ec || !fs::exists(st) || st.type() != fs::file_type::regular) {
        if (warn) *warn = "commit log target is missing, symlinked, or non-regular: " + path;
        return cal_append_outcome::uncommitted;
    }
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        if (warn) *warn = "refusing Windows reparse-point commit log target: " + path;
        return cal_append_outcome::uncommitted;
    }
    HANDLE fh = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (warn) *warn = "cannot open commit log " + path;
        return cal_append_outcome::uncommitted;
    }
    LARGE_INTEGER zero{}, start_pos{};
    if (!SetFilePointerEx(fh, zero, &start_pos, FILE_END)) {
        CloseHandle(fh);
        if (warn) *warn = "cannot seek commit log " + path;
        return cal_append_outcome::uncommitted;
    }
    if (trigger_durability_fault(cal_durability_stage::pre_commit_tx, path)) {
        CloseHandle(fh);
        if (warn) *warn = "injected pre-commit durability fault for '" + path + "'";
        return cal_append_outcome::uncommitted;
    }
    auto try_rollback_win = [&]() -> bool {
        if (trigger_durability_fault(cal_durability_stage::commit_rollback_tx, path)) {
            return false;
        }
        if (!SetFilePointerEx(fh, start_pos, nullptr, FILE_BEGIN)) return false;
        if (!SetEndOfFile(fh)) return false;
        if (!FlushFileBuffers(fh)) return false;
        return true;
    };
    bool write_ok = true;
    size_t written_total = 0;
    while (written_total < line.size()) {
        const size_t chunk = std::min<size_t>(line.size() - written_total, 1u << 20);
        DWORD got = 0;
        if (!WriteFile(fh, line.data() + written_total, static_cast<DWORD>(chunk), &got, nullptr) || got == 0) {
            write_ok = false;
            break;
        }
        written_total += static_cast<size_t>(got);
    }
    if (!write_ok) {
        if (written_total == 0) {
            CloseHandle(fh);
            if (warn) *warn = "commit write failed before emitting any bytes to " + path;
            return cal_append_outcome::uncommitted;
        }
        const bool rb = try_rollback_win();
        CloseHandle(fh);
        if (rb) {
            if (warn) *warn = "partial commit write rolled back and synced cleanly in " + path;
            return cal_append_outcome::uncommitted;
        }
        if (warn) *warn = "partial commit write rollback failed (uncertain outcome) in " + path;
        return cal_append_outcome::uncertain;
    }
    if (trigger_durability_fault(cal_durability_stage::post_commit_write_tx, path)) {
        const bool rb = try_rollback_win();
        CloseHandle(fh);
        if (rb) {
            if (warn) *warn = "post-write commit error rolled back and synced cleanly in " + path;
            return cal_append_outcome::uncommitted;
        }
        if (warn) *warn = "post-write commit error with failed rollback (uncertain outcome) in " + path;
        return cal_append_outcome::uncertain;
    }
    const bool flush_fault = trigger_durability_fault(cal_durability_stage::commit_flush_tx, path);
    if (flush_fault || !FlushFileBuffers(fh)) {
        const bool rb = try_rollback_win();
        CloseHandle(fh);
        if (rb) {
            if (warn) *warn = "commit FlushFileBuffers failed and rolled back cleanly in " + path;
            return cal_append_outcome::uncommitted;
        }
        if (warn) *warn = "commit FlushFileBuffers failed and rollback failed (uncertain outcome) in " + path;
        return cal_append_outcome::uncertain;
    }
    // Flush succeeded: commit is now durable on disk; close error is a close warning on a completed commit!
    const bool close_fault = trigger_durability_fault(cal_durability_stage::commit_close_tx, path);
    const bool close_ok    = (CloseHandle(fh) != 0) && !close_fault;
    if (!close_ok) {
        if (warn) *warn = "commit FlushFileBuffers succeeded, but CloseHandle reported an error for " + path;
        return cal_append_outcome::committed_close_warning;
    }
    return cal_append_outcome::committed;
#else
    int oflags = O_RDWR | O_NOFOLLOW;
#ifdef O_CLOEXEC
    oflags |= O_CLOEXEC;
#endif
    const int fd = ::open(p.c_str(), oflags);
    if (fd < 0) {
        if (warn) *warn = "cannot open commit log " + path + ": " + std::strerror(errno);
        return cal_append_outcome::uncommitted;
    }
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
        (void)::close(fd);
        if (warn) *warn = "commit log target is not a regular file: " + path;
        return cal_append_outcome::uncommitted;
    }
    const off_t start_size = ::lseek(fd, 0, SEEK_END);
    if (start_size < 0) {
        (void)::close(fd);
        if (warn) *warn = "cannot seek commit log " + path + ": " + std::strerror(errno);
        return cal_append_outcome::uncommitted;
    }
    if (trigger_durability_fault(cal_durability_stage::pre_commit_tx, path)) {
        (void)::close(fd);
        if (warn) *warn = "injected pre-commit durability fault for '" + path + "'";
        return cal_append_outcome::uncommitted;
    }
    auto try_rollback_posix = [&]() -> bool {
        if (trigger_durability_fault(cal_durability_stage::commit_rollback_tx, path)) {
            return false;
        }
        if (::ftruncate(fd, start_size) != 0) return false;
        if (::fsync(fd) != 0) return false;
        return true;
    };
    bool write_ok = true;
    size_t written_total = 0;
    while (written_total < line.size()) {
        const ssize_t got = ::write(fd, line.data() + written_total, line.size() - written_total);
        if (got < 0) {
            if (errno == EINTR) continue;
            write_ok = false;
            break;
        }
        if (got == 0) {
            write_ok = false;
            break;
        }
        written_total += static_cast<size_t>(got);
    }
    if (!write_ok) {
        if (written_total == 0) {
            (void)::close(fd);
            if (warn) *warn = "commit write failed before emitting any bytes to " + path;
            return cal_append_outcome::uncommitted;
        }
        const bool rb = try_rollback_posix();
        (void)::close(fd);
        if (rb) {
            if (warn) *warn = "partial commit write rolled back and synced cleanly in " + path;
            return cal_append_outcome::uncommitted;
        }
        if (warn) *warn = "partial commit write rollback failed (uncertain outcome) in " + path;
        return cal_append_outcome::uncertain;
    }
    if (trigger_durability_fault(cal_durability_stage::post_commit_write_tx, path)) {
        const bool rb = try_rollback_posix();
        (void)::close(fd);
        if (rb) {
            if (warn) *warn = "post-write commit error rolled back and synced cleanly in " + path;
            return cal_append_outcome::uncommitted;
        }
        if (warn) *warn = "post-write commit error with failed rollback (uncertain outcome) in " + path;
        return cal_append_outcome::uncertain;
    }
    const bool flush_fault = trigger_durability_fault(cal_durability_stage::commit_flush_tx, path);
    if (flush_fault || ::fsync(fd) != 0) {
        const bool rb = try_rollback_posix();
        (void)::close(fd);
        if (rb) {
            if (warn) *warn = "commit fsync failed and rolled back cleanly in " + path;
            return cal_append_outcome::uncommitted;
        }
        if (warn) *warn = "commit fsync failed and rollback failed (uncertain outcome) in " + path;
        return cal_append_outcome::uncertain;
    }
    // fsync succeeded: commit is now durable on disk; close error is a close warning on a completed commit!
    const bool close_fault = trigger_durability_fault(cal_durability_stage::commit_close_tx, path);
    const int  close_rc    = ::close(fd);
    if (close_fault || close_rc != 0) {
        if (warn) *warn = "commit fsync succeeded, but close reported an error for " + path;
        return cal_append_outcome::committed_close_warning;
    }
    return cal_append_outcome::committed;
#endif
}

bool cal_append_durable_line(const std::string & path, const std::string & line, std::string * warn) {
    const cal_append_outcome out = cal_append_durable_line_ex(path, line, warn);
    return out == cal_append_outcome::committed || out == cal_append_outcome::committed_close_warning;
}

bool cal_sync_parent_dir(const std::string & path, std::string * warn) {
    if (trigger_durability_fault(cal_durability_stage::post_unlink_parent_fsync, path)) {
        if (warn) *warn = "injected parent directory fsync failure after unlink for '" + path + "'";
        return false;
    }
#if defined(_WIN32)
    (void)path;
    (void)warn;
    return true;
#else
    namespace fs = std::filesystem;
    const fs::path p = fs::u8path(path);
    const fs::path dir_to_sync = p.parent_path().empty() ? fs::path(".") : p.parent_path();
    int dflags = O_RDONLY | O_DIRECTORY;
#ifdef O_CLOEXEC
    dflags |= O_CLOEXEC;
#endif
    const int dir_fd = ::open(dir_to_sync.c_str(), dflags);
    if (dir_fd < 0) {
        if (warn) {
            *warn = "cannot open parent directory for fsync '" + dir_to_sync.string() + "': " + std::strerror(errno);
        }
        return false;
    }
    const int sync_rc  = ::fsync(dir_fd);
    const int sync_err = errno;
    const int close_rc = ::close(dir_fd);
    if (sync_rc != 0) {
        if (warn) {
            *warn = "parent directory fsync failed for '" + dir_to_sync.string() + "': " + std::strerror(sync_err);
        }
        return false;
    }
    if (close_rc != 0) {
        if (warn) *warn = "parent directory close failed for '" + dir_to_sync.string() + "'";
        return false;
    }
    return true;
#endif
}

std::vector<std::string> cal_lines(const std::string & path) {
    cal_file_lock lk(path, /*for_write=*/false);
    if (!lk.ok() || lk.store_definitely_absent()) {
        return {};
    }
    std::vector<std::string> out;
    bool exists = false;
    (void)read_existing_lines_strict(path, out, exists, nullptr);
    return out;
}

bool cal_get_raw(const std::string & path, const std::string & kind, const std::string & model_key,
                 const std::string & backend_name, const std::string & engine, cal_record & out, std::string * warn,
                 const std::string & gpu, const std::string & driver) {
    cal_file_lock lk(path, /*for_write=*/false, warn);
    if (!lk.ok() || lk.store_definitely_absent()) {
        return false;
    }
    std::vector<std::string> lines;
    bool exists = false;
    if (!read_existing_lines_strict(path, lines, exists, warn)) {
        return false;
    }
    if (!exists) {
        return false;  // (nothing measured yet: not a warning)
    }
    const std::string host = cal_host_key(gpu, driver);
    bool found   = false;
    int  damaged = 0;
    for (const std::string & l : lines) {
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

bool cal_get(const std::string & path, const std::string & kind, const std::string & model_key,
             const std::string & backend_name, const std::string & engine, cal_record & out, std::string * warn,
             const std::string & gpu, const std::string & driver) {
    // P1-05: Keep `cal_get(..., "drafting", ...)` and `cal_read_status(...)` strictly consistent
    // on the committed-record view (consulting `<path>.tx` and `<path>.neg`)!
    if (kind == "drafting") {
        return cal_get_committed_drafting(path, model_key, backend_name, engine, out, warn, gpu, driver);
    }
    return cal_get_raw(path, kind, model_key, backend_name, engine, out, warn, gpu, driver);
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

    // Serialize across processes and threads via shared .lock transaction.
    cal_file_lock lk(path, /*for_write=*/true, warn);
    if (!lk.ok()) {
        return false;
    }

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

    // Read existing store strictly; abort and preserve the old store on read error or NUL corruption.
    std::vector<std::string> existing;
    bool exists = false;
    if (!read_existing_lines_strict(path, existing, exists, warn)) {
        return false;
    }
    std::vector<std::string> keep;
    keep.reserve(existing.size() + 1u);
    for (const std::string & l : existing) {
        cal_record r;
        if (!l.empty() && l[0] != '#' && parse_line(l, r) && same_key(r, model, backend, engine, host) &&
            r.kind == rec.kind) {
            continue;  // replaced
        }
        keep.push_back(l);
    }

    std::string text;
    for (const std::string & l : keep) {
        text += l;
        text += '\n';
    }
    text += rec.line();
    text += '\n';

    return cal_atomic_write_exclusive(path, text, warn);
}

}  // namespace q4
