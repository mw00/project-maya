// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/blobs.md
#include "pack_loader_h11.h"
#include "client.h"
#include "../loader/library.h"
#include "q4_os.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace maya::backend {
namespace {

bool is_power_of_two(uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

bool is_valid_c_identifier(const char *name, size_t max_len) noexcept {
    if (!name) return false;
    size_t len = 0;
    while (len < max_len && name[len] != '\0') ++len;
    if (len == 0 || len == max_len) return false; // empty or missing NUL terminator
    const unsigned char c0 = static_cast<unsigned char>(name[0]);
    if (!(std::isalpha(c0) || c0 == '_')) return false;
    for (size_t i = 1; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

bool is_safe_token(const char * s) noexcept {
    if (!s || !*s) return false;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        const unsigned char c = *p;
        if (c < 0x21u || c > 0x7Eu || c == '/' || c == '\\') return false;
    }
    return true;
}

bool is_known_vendor(const std::string & v) noexcept {
    return v == "cpu" || v == "cuda" || v == "hip" || v == "sycl" || v == "metal";
}

bool check_no_symlink_ancestors(const std::filesystem::path &path, PackLoadError &err, std::string &detail) noexcept {
    try {
        std::filesystem::path cur;
        std::error_code ec;
        for (const auto &part : path) {
            cur /= part;
            if (cur == path.root_path() || cur == path.root_name()) continue;
            const auto st = std::filesystem::symlink_status(cur, ec);
            if (ec) {
                err = PackLoadError::invalid_path;
                detail = "cannot stat path component '" + cur.string() + "': " + ec.message();
                return false;
            }
            if (st.type() == std::filesystem::file_type::symlink) {
                err = PackLoadError::unsafe_file;
                detail = "refusing symlink component in library path: " + cur.string();
                return false;
            }
#ifdef _WIN32
            const DWORD attrs = GetFileAttributesW(cur.c_str());
            if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                err = PackLoadError::unsafe_file;
                detail = "refusing Windows reparse point in library path: " + cur.string();
                return false;
            }
#endif
        }
        return true;
    } catch (const std::exception &e) {
        err = PackLoadError::internal_error;
        detail = e.what();
        return false;
    } catch (...) {
        err = PackLoadError::internal_error;
        detail = "unexpected error inspecting library path ancestors";
        return false;
    }
}

bool is_safe_regular_file(const std::filesystem::path &path, PackLoadError &err, std::string &detail) noexcept {
    try {
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(path, ec);
        if (ec) {
            err = PackLoadError::invalid_path;
            detail = "cannot stat library path: " + ec.message();
            return false;
        }
        if (!std::filesystem::exists(st)) {
            err = PackLoadError::invalid_path;
            detail = "library file does not exist: " + path.string();
            return false;
        }
        if (st.type() != std::filesystem::file_type::regular) {
            err = PackLoadError::unsafe_file;
            detail = "refusing non-regular file or symlink: " + path.string();
            return false;
        }
        if (!check_no_symlink_ancestors(path, err, detail)) {
            return false;
        }
        return true;
    } catch (const std::exception &e) {
        err = PackLoadError::internal_error;
        detail = e.what();
        return false;
    } catch (...) {
        err = PackLoadError::internal_error;
        detail = "unexpected error inspecting library path";
        return false;
    }
}

bool capture_file_identity_nofollow(const std::filesystem::path &path,
                                    DynamicLibrary::FileIdentity &out_id,
                                    PackLoadError &err,
                                    std::string &detail) noexcept {
    out_id = {};
#ifdef _WIN32
    HANDLE fh = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        const DWORD code = GetLastError();
        err = (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND)
                  ? PackLoadError::invalid_path
                  : PackLoadError::unsafe_file;
        detail = "cannot pin library file '" + path.string() + "' (Windows error " + std::to_string(code) + ")";
        return false;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    const BOOL ok = GetFileInformationByHandle(fh, &info);
    const DWORD attrs = ok ? info.dwFileAttributes : INVALID_FILE_ATTRIBUTES;
    CloseHandle(fh);
    if (!ok || (attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
        err = PackLoadError::unsafe_file;
        detail = "library file is not an ordinary regular file: " + path.string();
        return false;
    }
    out_id.valid = true;
    out_id.dev_or_vol = static_cast<uint64_t>(info.dwVolumeSerialNumber);
    out_id.ino_or_idx = (static_cast<uint64_t>(info.nFileIndexHigh) << 32) |
                        static_cast<uint64_t>(info.nFileIndexLow);
    out_id.size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) |
                  static_cast<uint64_t>(info.nFileSizeLow);
    return true;
#else
    int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        const int e = errno;
        err = (e == ENOENT || e == ENOTDIR) ? PackLoadError::invalid_path : PackLoadError::unsafe_file;
        detail = "cannot open library without following symlinks: " + path.string();
        return false;
    }
    struct stat st{};
    const int rc = ::fstat(fd, &st);
    ::close(fd);
    if (rc != 0 || !S_ISREG(st.st_mode)) {
        err = PackLoadError::unsafe_file;
        detail = "refusing non-regular file: " + path.string();
        return false;
    }
    out_id.valid = true;
    out_id.dev_or_vol = static_cast<uint64_t>(st.st_dev);
    out_id.ino_or_idx = static_cast<uint64_t>(st.st_ino);
    out_id.size = static_cast<uint64_t>(st.st_size);
    return true;
#endif
}

q4_launch local_launch(int queue) noexcept {
    q4_launch l{};
    l.dev = 0;
    l.queue = queue;
    return l;
}

} // namespace

// =============================================================================
// Error names
// =============================================================================

const char *pack_load_error_name(PackLoadError err) noexcept {
    switch (err) {
        case PackLoadError::ok:                   return "ok";
        case PackLoadError::invalid_path:         return "invalid_path";
        case PackLoadError::unsafe_file:          return "unsafe_file";
        case PackLoadError::dlopen_failed:        return "dlopen_failed";
        case PackLoadError::missing_entry_symbol: return "missing_entry_symbol";
        case PackLoadError::null_descriptor:      return "null_descriptor";
        case PackLoadError::abi_major_mismatch:   return "abi_major_mismatch";
        case PackLoadError::abi_minor_too_old:    return "abi_minor_too_old";
        case PackLoadError::struct_size_mismatch: return "struct_size_mismatch";
        case PackLoadError::build_id_mismatch:    return "build_id_mismatch";
        case PackLoadError::pack_id_mismatch:     return "pack_id_mismatch";
        case PackLoadError::vendor_id_mismatch:   return "vendor_id_mismatch";
        case PackLoadError::ops_table_invalid:    return "ops_table_invalid";
        case PackLoadError::duplicate_vendor:     return "duplicate_vendor";
        case PackLoadError::unknown_vendor:       return "unknown_vendor";
        case PackLoadError::invalid_device_index: return "invalid_device_index";
        case PackLoadError::internal_error:       return "internal_error";
    }
    return "unknown";
}

const char *blob_validation_error_name(BlobValidationError err) noexcept {
    switch (err) {
        case BlobValidationError::ok:                      return "ok";
        case BlobValidationError::bad_magic:               return "bad_magic";
        case BlobValidationError::bad_version:             return "bad_version";
        case BlobValidationError::empty_entry_name:        return "empty_entry_name";
        case BlobValidationError::invalid_entry_name:      return "invalid_entry_name";
        case BlobValidationError::invalid_arg_bytes:       return "invalid_arg_bytes";
        case BlobValidationError::invalid_arg_alignment:   return "invalid_arg_alignment";
        case BlobValidationError::invalid_grid_or_block:   return "invalid_grid_or_block";
        case BlobValidationError::invalid_lds_alignment:   return "invalid_lds_alignment";
        case BlobValidationError::lds_below_minimum:       return "lds_below_minimum";
        case BlobValidationError::lds_exceeds_limit:       return "lds_exceeds_limit";
        case BlobValidationError::not_graph_capture_safe:  return "not_graph_capture_safe";
        case BlobValidationError::invalid_image:           return "invalid_image";
        case BlobValidationError::checksum_mismatch:       return "checksum_mismatch";
        case BlobValidationError::cpu_reference_mismatch:  return "cpu_reference_mismatch";
        case BlobValidationError::repeatability_mismatch:  return "repeatability_mismatch";
        case BlobValidationError::row_invariance_mismatch: return "row_invariance_mismatch";
        case BlobValidationError::partition_mismatch:      return "partition_mismatch";
        case BlobValidationError::guard_corrupted:         return "guard_corrupted";
    }
    return "unknown";
}

// =============================================================================
// DynamicLibrary
// =============================================================================

DynamicLibrary::DynamicLibrary(void *handle,
                               std::filesystem::path path,
                               std::filesystem::path observed_path,
                               FileIdentity identity,
                               void *dll_dir_cookie) noexcept
    : handle_(handle),
      dll_dir_cookie_(dll_dir_cookie),
      path_(std::move(path)),
      observed_path_(std::move(observed_path)),
      identity_(identity) {}

DynamicLibrary::~DynamicLibrary() {
    close();
}

DynamicLibrary::DynamicLibrary(DynamicLibrary &&other) noexcept
    : handle_(other.handle_),
      dll_dir_cookie_(other.dll_dir_cookie_),
      path_(std::move(other.path_)),
      observed_path_(std::move(other.observed_path_)),
      identity_(other.identity_) {
    other.handle_ = nullptr;
    other.dll_dir_cookie_ = nullptr;
    other.identity_ = {};
}

DynamicLibrary &DynamicLibrary::operator=(DynamicLibrary &&other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        dll_dir_cookie_ = other.dll_dir_cookie_;
        path_ = std::move(other.path_);
        observed_path_ = std::move(other.observed_path_);
        identity_ = other.identity_;
        other.handle_ = nullptr;
        other.dll_dir_cookie_ = nullptr;
        other.identity_ = {};
    }
    return *this;
}

void DynamicLibrary::close() noexcept {
    if (handle_) {
#ifdef _WIN32
        static_assert(sizeof(HMODULE) == sizeof(void *), "HMODULE must fit in void *");
        (void)FreeLibrary(reinterpret_cast<HMODULE>(handle_));
#else
        (void)dlclose(handle_);
#endif
        handle_ = nullptr;
    }
#ifdef _WIN32
    if (dll_dir_cookie_) {
        static_assert(sizeof(DLL_DIRECTORY_COOKIE) == sizeof(void *),
                      "DLL_DIRECTORY_COOKIE must fit in void *");
        (void)RemoveDllDirectory(reinterpret_cast<DLL_DIRECTORY_COOKIE>(dll_dir_cookie_));
        dll_dir_cookie_ = nullptr;
    }
#else
    dll_dir_cookie_ = nullptr;
#endif
    path_.clear();
    observed_path_.clear();
    identity_ = {};
}

DynamicLibrary::OpenResult DynamicLibrary::open(const std::filesystem::path &path,
                                                bool require_regular_file) noexcept {
    OpenResult res{};
    try {
        if (path.empty() || !path.is_absolute()) {
            res.error = PackLoadError::invalid_path;
            res.detail = "library path must be non-empty and absolute";
            return res;
        }
        FileIdentity pre_id{};
        if (require_regular_file) {
            if (!is_safe_regular_file(path, res.error, res.detail)) {
                return res;
            }
            if (!capture_file_identity_nofollow(path, pre_id, res.error, res.detail)) {
                return res;
            }
        }
        std::filesystem::path observed = path;
        void *dll_dir_cookie = nullptr;
#ifdef _WIN32
        static_assert(sizeof(HMODULE) == sizeof(void *), "HMODULE must fit in void *");
        static_assert(sizeof(DLL_DIRECTORY_COOKIE) == sizeof(void *),
                      "DLL_DIRECTORY_COOKIE must fit in void *");
        // Restrict plain LoadLibrary calls inside loaded runtimes (e.g., sycl9.dll,
        // ur_win_proxy_loader.dll, ur_loader_shared.dll loading ur_adapter_level_zero*.dll ->
        // UMF.dll -> libhwloc-15.dll) to Application Dir + System32 + explicit verified pack
        // directories added via AddDllDirectory, eliminating CWD/PATH hijacking while letting
        // transitive pack dependencies resolve without oneAPI on PATH.
        static std::once_flag win_default_dirs_once;
        std::call_once(win_default_dirs_once, []() noexcept {
            (void)SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        });
        // Hold a FILE_SHARE_READ-only handle across LoadLibraryExW so another process
        // cannot rename, delete, or overwrite the DLL between verification and load.
        HANDLE pin_handle = INVALID_HANDLE_VALUE;
        if (require_regular_file) {
            pin_handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                     OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (pin_handle == INVALID_HANDLE_VALUE) {
                res.error = PackLoadError::unsafe_file;
                res.detail = "cannot pin library handle before LoadLibraryExW: " + path.string();
                return res;
            }
            BY_HANDLE_FILE_INFORMATION pin_info{};
            if (!GetFileInformationByHandle(pin_handle, &pin_info) ||
                static_cast<uint64_t>(pin_info.dwVolumeSerialNumber) != pre_id.dev_or_vol ||
                ((static_cast<uint64_t>(pin_info.nFileIndexHigh) << 32) |
                 static_cast<uint64_t>(pin_info.nFileIndexLow)) != pre_id.ino_or_idx) {
                CloseHandle(pin_handle);
                res.error = PackLoadError::unsafe_file;
                res.detail = "library file identity changed before load: " + path.string();
                return res;
            }
        }
        DLL_DIRECTORY_COOKIE dir_cookie = nullptr;
        const std::filesystem::path pack_dir = path.parent_path();
        if (!pack_dir.empty()) {
            dir_cookie = AddDllDirectory(pack_dir.c_str());
        }
        auto release_dir_cookie = [&]() noexcept {
            if (dir_cookie) {
                (void)RemoveDllDirectory(dir_cookie);
                dir_cookie = nullptr;
            }
        };
        HMODULE h = nullptr;
        DWORD code = 0;
        const DWORD kRetryBackoffMs[2] = {50u, 100u};
        const int max_attempts = require_regular_file ? 3 : 1;
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            h = LoadLibraryExW(path.c_str(), nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (h) {
                code = 0;
                break;
            }
            code = GetLastError();
            if (attempt + 1 < max_attempts &&
                (code == ERROR_MOD_NOT_FOUND || code == ERROR_SHARING_VIOLATION)) {
                Sleep(kRetryBackoffMs[attempt]);
                continue;
            }
            break;
        }
        if (pin_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(pin_handle);
        }
        if (!h) {
            release_dir_cookie();
            res.error = PackLoadError::dlopen_failed;
            res.detail = "LoadLibraryExW failed for " + path.string() +
                         " (Windows error " + std::to_string(code) + ")";
            return res;
        }
        std::wstring mod_buf(32768u, L'\0');
        const DWORD mod_len = GetModuleFileNameW(h, mod_buf.data(), static_cast<DWORD>(mod_buf.size()));
        if (mod_len == 0 || mod_len >= mod_buf.size()) {
            (void)FreeLibrary(h);
            release_dir_cookie();
            res.error = PackLoadError::unsafe_file;
            res.detail = "GetModuleFileNameW failed to report mapped library path";
            return res;
        }
        mod_buf.resize(mod_len);
        observed = std::filesystem::path(mod_buf);
        if (require_regular_file && pre_id.valid) {
            FileIdentity post_id{};
            PackLoadError post_err = PackLoadError::ok;
            std::string post_detail;
            if (!capture_file_identity_nofollow(observed, post_id, post_err, post_detail) ||
                post_id.dev_or_vol != pre_id.dev_or_vol ||
                post_id.ino_or_idx != pre_id.ino_or_idx ||
                post_id.size != pre_id.size) {
                (void)FreeLibrary(h);
                release_dir_cookie();
                res.error = PackLoadError::unsafe_file;
                res.detail = "mapped DLL identity mismatch after LoadLibraryExW";
                return res;
            }
        }
        void *raw = reinterpret_cast<void *>(h);
        dll_dir_cookie = reinterpret_cast<void *>(dir_cookie);
#else
        int pin_fd = -1;
        if (require_regular_file) {
            int pflags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
            pflags |= O_CLOEXEC;
#endif
            pin_fd = ::open(path.c_str(), pflags);
            if (pin_fd < 0) {
                res.error = PackLoadError::unsafe_file;
                res.detail = "cannot pin library descriptor before dlopen: " + path.string();
                return res;
            }
            struct stat pst{};
            if (::fstat(pin_fd, &pst) != 0 || !S_ISREG(pst.st_mode) ||
                static_cast<uint64_t>(pst.st_dev) != pre_id.dev_or_vol ||
                static_cast<uint64_t>(pst.st_ino) != pre_id.ino_or_idx ||
                static_cast<uint64_t>(pst.st_size) != pre_id.size) {
                ::close(pin_fd);
                res.error = PackLoadError::unsafe_file;
                res.detail = "library file identity changed before dlopen: " + path.string();
                return res;
            }
        }
        (void)dlerror();
        void *raw = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (pin_fd >= 0) {
            if (raw && pre_id.valid) {
                FileIdentity post_id{};
                PackLoadError post_err = PackLoadError::ok;
                std::string post_detail;
                if (!capture_file_identity_nofollow(path, post_id, post_err, post_detail) ||
                    post_id.dev_or_vol != pre_id.dev_or_vol ||
                    post_id.ino_or_idx != pre_id.ino_or_idx ||
                    post_id.size != pre_id.size) {
                    (void)dlclose(raw);
                    ::close(pin_fd);
                    res.error = PackLoadError::unsafe_file;
                    res.detail = "library file replaced during dlopen: " + path.string();
                    return res;
                }
            }
            ::close(pin_fd);
        }
        if (!raw) {
            const char *msg = dlerror();
            res.error = PackLoadError::dlopen_failed;
            res.detail = std::string("dlopen(RTLD_NOW|RTLD_LOCAL) failed: ") + (msg ? msg : "unknown error");
            return res;
        }
#endif
        res.library = std::shared_ptr<DynamicLibrary>(
            new DynamicLibrary(raw, path, std::move(observed), pre_id, dll_dir_cookie));
        res.error = PackLoadError::ok;
        return res;
    } catch (const std::exception &e) {
        res.error = PackLoadError::internal_error;
        res.detail = e.what();
        return res;
    } catch (...) {
        res.error = PackLoadError::internal_error;
        res.detail = "unexpected error in DynamicLibrary::open";
        return res;
    }
}

bool DynamicLibrary::verify_symbol_owner(void *sym,
                                         std::filesystem::path *observed_path_out,
                                         std::string *detail) const noexcept {
    if (!handle_ || !sym) {
        if (detail) *detail = "cannot verify owner of null handle or symbol";
        return false;
    }
    try {
#ifdef _WIN32
        HMODULE owner = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(sym), &owner) ||
            owner != reinterpret_cast<HMODULE>(handle_)) {
            if (detail) *detail = "resolved entry symbol does not belong to the loaded pack DLL";
            return false;
        }
        std::wstring buf(32768u, L'\0');
        const DWORD len = GetModuleFileNameW(owner, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0 || len >= buf.size()) {
            if (detail) *detail = "GetModuleFileNameW failed while verifying symbol owner";
            return false;
        }
        buf.resize(len);
        const std::filesystem::path owner_path(buf);
        if (identity_.valid) {
            FileIdentity owner_id{};
            PackLoadError err = PackLoadError::ok;
            std::string err_detail;
            if (!capture_file_identity_nofollow(owner_path, owner_id, err, err_detail) ||
                owner_id.dev_or_vol != identity_.dev_or_vol ||
                owner_id.ino_or_idx != identity_.ino_or_idx) {
                if (detail) *detail = "symbol owner DLL identity does not match verified pack file";
                return false;
            }
        }
        if (observed_path_out) *observed_path_out = owner_path;
        return true;
#else
        Dl_info info{};
        if (dladdr(sym, &info) == 0 || !info.dli_fname || !info.dli_fname[0]) {
            if (detail) *detail = "dladdr failed to identify mapped image owning entry symbol";
            return false;
        }
        const std::filesystem::path owner_path = std::filesystem::u8path(info.dli_fname);
        if (identity_.valid) {
            FileIdentity owner_id{};
            PackLoadError err = PackLoadError::ok;
            std::string err_detail;
            if (!capture_file_identity_nofollow(owner_path, owner_id, err, err_detail) ||
                owner_id.dev_or_vol != identity_.dev_or_vol ||
                owner_id.ino_or_idx != identity_.ino_or_idx) {
                if (detail) {
                    *detail = "symbol owner image '" + std::string(info.dli_fname) +
                              "' does not match pre-verified library identity";
                }
                return false;
            }
        }
        if (observed_path_out) *observed_path_out = owner_path;
        return true;
#endif
    } catch (const std::exception &e) {
        if (detail) *detail = e.what();
        return false;
    } catch (...) {
        if (detail) *detail = "unexpected error verifying symbol owner";
        return false;
    }
}

void *DynamicLibrary::resolve_symbol(const char *symbol_name, std::string *detail) const noexcept {
    if (!handle_ || !symbol_name || !*symbol_name) {
        if (detail) *detail = "invalid handle or empty symbol name";
        return nullptr;
    }
#ifdef _WIN32
    FARPROC proc = GetProcAddress(reinterpret_cast<HMODULE>(handle_), symbol_name);
    if (!proc) {
        if (detail) {
            const DWORD code = GetLastError();
            *detail = std::string("GetProcAddress failed for '") + symbol_name +
                      "' (Windows error " + std::to_string(code) + ")";
        }
        return nullptr;
    }
    void *sym = nullptr;
    static_assert(sizeof(proc) == sizeof(sym), "FARPROC must fit in void *");
    std::memcpy(&sym, &proc, sizeof(sym));
    return sym;
#else
    (void)dlerror();
    void *sym = dlsym(handle_, symbol_name);
    const char *err = dlerror();
    if (err || !sym) {
        if (detail) {
            *detail = std::string("dlsym failed for '") + symbol_name + "': " + (err ? err : "null symbol");
        }
        return nullptr;
    }
    return sym;
#endif
}

// =============================================================================
// Semver ABI handshake, ops table validation, and pack loading
// =============================================================================

PackLoadError check_semver_handshake(uint32_t got_major, uint32_t got_minor,
                                     uint32_t expected_major, uint32_t min_minor,
                                     std::string *detail) noexcept {
    if (got_major != expected_major) {
        if (detail) {
            *detail = "ABI major mismatch: got " + std::to_string(got_major) +
                      ", expected " + std::to_string(expected_major);
        }
        return PackLoadError::abi_major_mismatch;
    }
    if (got_minor < min_minor) {
        if (detail) {
            *detail = "ABI minor too old: got " + std::to_string(got_minor) +
                      ", minimum required " + std::to_string(min_minor);
        }
        return PackLoadError::abi_minor_too_old;
    }
    return PackLoadError::ok;
}

PackLoadError validate_backend_ops_table(const maya_backend_ops_v1 *t, std::string *detail) noexcept {
    if (!t) {
        if (detail) *detail = "null maya_backend_ops_v1 pointer";
        return PackLoadError::ops_table_invalid;
    }
    if (t->abi_major != MAYA_BACKEND_ABI_MAJOR) {
        if (detail) {
            *detail = "backend ops abi_major mismatch: got " + std::to_string(t->abi_major) +
                      ", expected " + std::to_string(MAYA_BACKEND_ABI_MAJOR);
        }
        return PackLoadError::ops_table_invalid;
    }
    if (t->struct_size != sizeof(*t)) {
        if (detail) {
            *detail = "backend ops struct_size mismatch: got " + std::to_string(t->struct_size) +
                      ", expected " + std::to_string(sizeof(*t));
        }
        return PackLoadError::ops_table_invalid;
    }
    const bool missing =
        !t->probe || !t->create || !t->destroy || !t->n_devices || !t->info ||
        !t->alloc || !t->release || !t->copy || !t->copy_peer || !t->fill ||
        !t->event_record || !t->event_wait || !t->event_done || !t->event_free || !t->sync ||
        !t->graph_begin || !t->graph_end || !t->graph_launch || !t->graph_free ||
#define MAYA_H11_MISSING(name, type) !t->name ||
        Q4_DEV_FAMILIES(MAYA_H11_MISSING)
#undef MAYA_H11_MISSING
        !t->load_kernel_blob || !t->get_kernel_fn || !t->launch_custom || !t->fb;
    if (missing) {
        if (detail) *detail = "incomplete maya_backend_ops_v1 function table (missing required entry)";
        return PackLoadError::ops_table_invalid;
    }
    return PackLoadError::ok;
}

std::string infer_vendor_from_pack_id(const std::string &pack_id) {
    if (pack_id == "cpu" || pack_id.rfind("cpu-", 0) == 0) return "cpu";
    if (pack_id == "cuda" || pack_id == "cuda12" || pack_id == "cuda13" || pack_id.rfind("cuda", 0) == 0)
        return "cuda";
    if (pack_id == "sycl" || pack_id.rfind("sycl-", 0) == 0) return "sycl";
    if (pack_id == "hip" || pack_id == "hip-win" || pack_id.rfind("hip-rocm", 0) == 0 || pack_id.rfind("hip-", 0) == 0)
        return "hip";
    if (pack_id == "metal" || pack_id.rfind("metal-", 0) == 0) return "metal";
    return {};
}

std::string vendor_for_installed_pack_id(const std::string &pack_id) {
    if (pack_id == "cuda12" || pack_id == "cuda13") return "cuda";
    if (pack_id == "sycl") return "sycl";
#ifdef _WIN32
    if (pack_id == "hip-win") return "hip";
#else
    const std::string prefix = "hip-rocm";
    if (pack_id.compare(0, prefix.size(), prefix) == 0 && pack_id.size() > prefix.size() &&
        pack_id.find_first_not_of("0123456789", prefix.size()) == std::string::npos) {
        return "hip";
    }
#endif
    return {};
}

namespace {
bool ordinary_pack_entry(const std::filesystem::path &path, std::filesystem::file_type kind) {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(path, ec);
    if (ec || st.type() != kind) return false;
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
#endif
    return true;
}

bool pack_ancestors_ordinary(const std::filesystem::path &path) {
    std::filesystem::path cur;
    std::error_code ec;
    for (const auto &part : path) {
        cur /= part;
        if (cur == path.root_path() || cur == path.root_name()) continue;
        const auto st = std::filesystem::symlink_status(cur, ec);
        if (ec || st.type() == std::filesystem::file_type::symlink) return false;
#ifdef _WIN32
        const DWORD attrs = GetFileAttributesW(cur.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
#endif
    }
    return true;
}
} // namespace

InstalledPacksDiscovery inspect_installed_packs_root(
    const std::filesystem::path &override_packs_root,
    const std::string &vendor_filter) {
    namespace fs = std::filesystem;
    using maya::loader::path_utf8;
    InstalledPacksDiscovery out;
    fs::path root;
    if (!override_packs_root.empty()) {
        if (!override_packs_root.is_absolute()) {
            out.root_error = "packs root override must be absolute";
            return out;
        }
        root = override_packs_root;
    } else {
        const fs::path exe = fs::u8path(q4::os::executable_path());
        if (!exe.is_absolute()) {
            out.root_error = "cannot locate the engine installation";
            return out;
        }
        root = exe.parent_path() / "packs";
    }
    out.packs_root = root;

    std::error_code exists_ec;
    const auto root_st = fs::symlink_status(root, exists_ec);
    if (exists_ec) {
        if (exists_ec == std::errc::no_such_file_or_directory) {
            out.root_exists = false;
            out.root_ok = true;
            return out;
        }
        out.root_error = "cannot inspect packs folder: " + exists_ec.message();
        return out;
    }
    if (!fs::exists(root_st)) {
        out.root_exists = false;
        out.root_ok = true;
        return out;
    }
    out.root_exists = true;
    if (!ordinary_pack_entry(root, fs::file_type::directory) || !pack_ancestors_ordinary(root)) {
        out.root_error = "unsafe packs folder: " + path_utf8(root);
        return out;
    }
    out.root_ok = true;

    const auto is_gpu_vendor = [](const std::string &v) {
        return v == "cuda" || v == "hip" || v == "sycl";
    };
    const auto wanted = [&](const std::string &kind) {
        if (vendor_filter.empty() || vendor_filter == kind) return true;
        const size_t plus = vendor_filter.find('+');
        if (plus == std::string::npos || vendor_filter.find('+', plus + 1u) != std::string::npos) return false;
        const std::string a = vendor_filter.substr(0u, plus);
        const std::string b = vendor_filter.substr(plus + 1u);
        return a != b && is_gpu_vendor(a) && is_gpu_vendor(b) && (kind == a || kind == b);
    };

    std::map<std::string, std::vector<std::string>> candidates;
    std::error_code it_ec;
    fs::directory_iterator it(root, it_ec);
    if (it_ec) {
        out.root_error = "cannot enumerate packs folder '" + path_utf8(root) + "': " + it_ec.message();
        out.root_ok = false;
        return out;
    }
    for (const fs::directory_iterator end; it != end; it.increment(it_ec)) {
        if (it_ec) {
            out.root_error = "error enumerating packs folder '" + path_utf8(root) + "': " + it_ec.message();
            out.root_ok = false;
            return out;
        }
        const std::string id = path_utf8(it->path().filename());
        const std::string kind = vendor_for_installed_pack_id(id);
        if (kind.empty() || !wanted(kind)) continue;
        if (!ordinary_pack_entry(it->path(), fs::file_type::directory)) {
            out.vendor_errors[kind] = id + ": unsafe pack folder";
            continue;
        }
        candidates[kind].push_back(id);
    }
    if (it_ec) {
        out.root_error = "error enumerating packs folder '" + path_utf8(root) + "': " + it_ec.message();
        out.root_ok = false;
        return out;
    }
    for (auto &[kind, ids] : candidates) {
        if (out.vendor_errors.count(kind)) continue;
        std::sort(ids.begin(), ids.end());
        if (ids.size() != 1u) {
            std::string list;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) list += ", ";
                list += ids[i];
            }
            out.vendor_errors[kind] = "multiple " + kind + " packs installed under '" + path_utf8(root) +
                                      "' (" + list + "). Keep only one.";
            continue;
        }
        const std::string &win_id = ids.front();
        const fs::path lib = root / win_id / ("maya-backend-" + win_id + maya::loader::suffix);
        out.by_vendor.emplace(kind, InstalledPackCandidate{win_id, kind, lib});
    }
    return out;
}

bool validate_staged_pack_file_pre_load(const std::filesystem::path &pack_file,
                                        std::string &pack_id_out,
                                        std::string &vendor_id_out,
                                        std::filesystem::path &packs_root_out,
                                        std::string &err_out) {
    namespace fs = std::filesystem;
    using maya::loader::path_utf8;
    pack_id_out.clear();
    vendor_id_out.clear();
    packs_root_out.clear();
    err_out.clear();
    if (pack_file.empty() || !pack_file.is_absolute()) {
        err_out = "installed pack path must be absolute";
        return false;
    }
    if (!ordinary_pack_entry(pack_file, fs::file_type::regular) || !pack_ancestors_ordinary(pack_file)) {
        err_out = "unsafe or symlinked pack file path: " + path_utf8(pack_file);
        return false;
    }
    const fs::path pack_dir = pack_file.parent_path();
    const std::string got_id = path_utf8(pack_dir.filename());
    const fs::path packs_root = pack_dir.parent_path();
    const std::string got_root = path_utf8(packs_root.filename());
    if (got_root != "packs") {
        err_out = "installed pack root mismatch: expected enclosing 'packs' directory, got '" +
                  got_root + "' (matching .../packs/<id>/maya-backend-<id>" +
                  std::string(maya::loader::suffix) +
                  "; use --diagnostic-pack-probe for non-installed paths)";
        return false;
    }
    const std::string vendor = vendor_for_installed_pack_id(got_id);
    if (vendor.empty()) {
        err_out = "pack_id_mismatch: installed pack folder mismatch: unrecognized installed pack id '" + got_id +
                  "' (matching packs/<id>/maya-backend-<id>" + std::string(maya::loader::suffix) +
                  "; use --diagnostic-pack-probe for non-installed paths)";
        return false;
    }
    const std::string want_fn = "maya-backend-" + got_id + maya::loader::suffix;
    const std::string got_fn = path_utf8(pack_file.filename());
    if (got_fn != want_fn) {
        err_out = "installed pack filename mismatch: expected '" + want_fn + "', got '" + got_fn +
                  "' (use --diagnostic-pack-probe for non-installed paths)";
        return false;
    }
    const auto disc = inspect_installed_packs_root(packs_root, vendor);
    if (!disc.root_error.empty()) {
        err_out = disc.root_error;
        return false;
    }
    const auto verr = disc.vendor_errors.find(vendor);
    if (verr != disc.vendor_errors.end()) {
        err_out = verr->second;
        return false;
    }
    const auto sel = disc.by_vendor.find(vendor);
    if (sel == disc.by_vendor.end() || sel->second.pack_id != got_id) {
        err_out = "pack '" + got_id + "' was not selected for vendor '" + vendor + "' under '" +
                  path_utf8(packs_root) + "'";
        return false;
    }
    std::error_code eq_ec;
    if (!fs::equivalent(sel->second.library_path, pack_file, eq_ec) || eq_ec) {
        err_out = "selected pack path '" + path_utf8(sel->second.library_path) +
                  "' does not match supplied pack file '" + path_utf8(pack_file) + "'";
        return false;
    }
    pack_id_out = got_id;
    vendor_id_out = vendor;
    packs_root_out = packs_root;
    return true;
}

bool validate_installed_pack_layout(const std::filesystem::path &pack_file,
                                    const std::string &pack_id,
                                    const std::string &vendor_id,
                                    std::string &err_out) {
    std::string got_id, got_vendor;
    std::filesystem::path packs_root;
    if (!validate_staged_pack_file_pre_load(pack_file, got_id, got_vendor, packs_root, err_out)) {
        return false;
    }
    if (got_id != pack_id) {
        err_out = "installed pack folder mismatch: expected parent folder '" + pack_id +
                  "', got '" + got_id + "' (matching packs/<id>/maya-backend-<id>" +
                  std::string(maya::loader::suffix) + ")";
        return false;
    }
    if (got_vendor != vendor_id) {
        err_out = "installed pack vendor mismatch: expected '" + vendor_id + "', got '" + got_vendor + "'";
        return false;
    }
    return true;
}

PackLoadResult load_backend_pack(const std::filesystem::path &library_path,
                                 const PackLoadPolicy &policy) noexcept {
    PackLoadResult res{};
    try {
        auto opened = DynamicLibrary::open(library_path, policy.require_regular_file);
        if (!opened.ok()) {
            res.error = opened.error;
            res.detail = std::move(opened.detail);
            return res;
        }

        maya_pack_v2_entry_fn entry_v2 = nullptr;
        std::string v2_err;
        if (opened.library->resolve_fn("maya_backend_entry_v2", entry_v2, &v2_err) && entry_v2) {
            std::filesystem::path observed_path = opened.library->observed_path();
            if (!opened.library->verify_symbol_owner(reinterpret_cast<void *>(entry_v2), &observed_path, &res.detail)) {
                res.error = PackLoadError::unsafe_file;
                return res;
            }
            const maya_pack_v2 *p = entry_v2();
            if (!p) {
                res.error = PackLoadError::null_descriptor;
                res.detail = "maya_backend_entry_v2 returned nullptr";
                return res;
            }
            const PackLoadError sem = check_semver_handshake(p->abi_major, p->abi_minor,
                                                             policy.expected_abi_major, policy.min_abi_minor,
                                                             &res.detail);
            if (sem != PackLoadError::ok) {
                res.error = sem;
                return res;
            }
            if (p->struct_size != sizeof(maya_pack_v2)) {
                res.error = PackLoadError::struct_size_mismatch;
                res.detail = "maya_pack_v2 struct_size mismatch: got " + std::to_string(p->struct_size) +
                             ", expected " + std::to_string(sizeof(maya_pack_v2));
                return res;
            }
            if (!is_safe_token(p->id)) {
                res.error = PackLoadError::pack_id_mismatch;
                res.detail = "pack descriptor has null, empty, or unsafe id";
                return res;
            }
            if (!policy.expected_pack_id.empty() && policy.expected_pack_id != p->id) {
                res.error = PackLoadError::pack_id_mismatch;
                res.detail = std::string("pack id mismatch: got '") + p->id +
                             "', expected '" + policy.expected_pack_id + "'";
                return res;
            }
            const std::string inferred_vendor = policy.require_installed_pack_id
                                                    ? vendor_for_installed_pack_id(p->id)
                                                    : infer_vendor_from_pack_id(p->id);
            if (policy.require_installed_pack_id && inferred_vendor.empty()) {
                res.error = PackLoadError::pack_id_mismatch;
                res.detail = std::string("unsupported installed pack id '") + p->id + "'";
                return res;
            }
            if (!is_safe_token(p->vendor)) {
                res.error = PackLoadError::vendor_id_mismatch;
                res.detail = "v2 pack descriptor has null, empty, or unsafe vendor (silent inference is disabled)";
                return res;
            }
            const std::string vendor(p->vendor);
            if (!is_known_vendor(vendor)) {
                res.error = PackLoadError::vendor_id_mismatch;
                res.detail = "pack descriptor has unrecognized vendor '" + vendor + "'";
                return res;
            }
            if (!inferred_vendor.empty() && vendor != inferred_vendor) {
                res.error = PackLoadError::vendor_id_mismatch;
                res.detail = "pack vendor '" + vendor + "' contradicts pack id '" + std::string(p->id) +
                             "' (expected '" + inferred_vendor + "')";
                return res;
            }
            if (!policy.expected_vendor_id.empty() && policy.expected_vendor_id != vendor) {
                res.error = PackLoadError::vendor_id_mismatch;
                res.detail = "vendor mismatch: got '" + vendor + "', expected '" + policy.expected_vendor_id + "'";
                return res;
            }
            if (!is_safe_token(p->build_id)) {
                res.error = PackLoadError::build_id_mismatch;
                res.detail = "pack descriptor has null, empty, or unsafe build_id";
                return res;
            }
            if (policy.require_installed_pack_id && policy.expected_build_id.empty()) {
                res.error = PackLoadError::build_id_mismatch;
                res.detail = "installed pack policy requires non-empty expected_build_id";
                return res;
            }
            if (!policy.expected_build_id.empty() && policy.expected_build_id != p->build_id) {
                res.error = PackLoadError::build_id_mismatch;
                res.detail = std::string("build_id mismatch: got '") + p->build_id +
                             "', expected '" + policy.expected_build_id + "'";
                return res;
            }
            if (policy.validate_ops_table) {
                const PackLoadError oe = validate_backend_ops_table(p->ops, &res.detail);
                if (oe != PackLoadError::ok) {
                    res.error = oe;
                    return res;
                }
            }
            res.error = PackLoadError::ok;
            res.pack.meta.abi_major = p->abi_major;
            res.pack.meta.abi_minor = p->abi_minor;
            res.pack.meta.flags = p->flags;
            res.pack.meta.pack_id = p->id;
            res.pack.meta.vendor_id = std::move(vendor);
            res.pack.meta.build_id = p->build_id;
            res.pack.meta.library_path = std::move(observed_path);
            res.pack.meta.is_builtin = false;
            res.pack.library = std::move(opened.library);
            res.pack.ops = p->ops;
            return res;
        }

        if (!policy.allow_v1_fallback) {
            res.error = PackLoadError::missing_entry_symbol;
            res.detail = "missing maya_backend_entry_v2 (" + v2_err + ")";
            return res;
        }

        maya_pack_entry_fn entry_v1 = nullptr;
        std::string v1_err;
        if (!opened.library->resolve_fn("maya_backend_entry", entry_v1, &v1_err) || !entry_v1) {
            res.error = PackLoadError::missing_entry_symbol;
            res.detail = "missing maya_backend_entry_v2 and maya_backend_entry (" + v1_err + ")";
            return res;
        }
        std::filesystem::path observed_path = opened.library->observed_path();
        if (!opened.library->verify_symbol_owner(reinterpret_cast<void *>(entry_v1), &observed_path, &res.detail)) {
            res.error = PackLoadError::unsafe_file;
            return res;
        }

        const maya_pack_v1 *p1 = entry_v1();
        if (!p1) {
            res.error = PackLoadError::null_descriptor;
            res.detail = "maya_backend_entry returned nullptr";
            return res;
        }
        const PackLoadError sem = check_semver_handshake(p1->abi_major, 0u,
                                                         policy.expected_abi_major, 0u,
                                                         &res.detail);
        if (sem != PackLoadError::ok) {
            res.error = sem;
            return res;
        }
        if (p1->struct_size != sizeof(maya_pack_v1)) {
            res.error = PackLoadError::struct_size_mismatch;
            res.detail = "maya_pack_v1 struct_size mismatch: got " + std::to_string(p1->struct_size) +
                         ", expected " + std::to_string(sizeof(maya_pack_v1));
            return res;
        }
        if (!is_safe_token(p1->id)) {
            res.error = PackLoadError::pack_id_mismatch;
            res.detail = "v1 pack descriptor has null, empty, or unsafe id";
            return res;
        }
        if (!policy.expected_pack_id.empty() && policy.expected_pack_id != p1->id) {
            res.error = PackLoadError::pack_id_mismatch;
            res.detail = std::string("v1 pack id mismatch: got '") + p1->id +
                         "', expected '" + policy.expected_pack_id + "'";
            return res;
        }
        std::string vendor = policy.require_installed_pack_id
                                 ? vendor_for_installed_pack_id(p1->id)
                                 : infer_vendor_from_pack_id(p1->id);
        if (vendor.empty()) {
            res.error = PackLoadError::vendor_id_mismatch;
            res.detail = std::string("cannot infer vendor from v1 pack id '") + p1->id + "'";
            return res;
        }
        if (!policy.expected_vendor_id.empty() && policy.expected_vendor_id != vendor) {
            res.error = PackLoadError::vendor_id_mismatch;
            res.detail = "v1 vendor mismatch: got '" + vendor + "', expected '" + policy.expected_vendor_id + "'";
            return res;
        }
        if (!is_safe_token(p1->build_id)) {
            res.error = PackLoadError::build_id_mismatch;
            res.detail = "v1 pack descriptor has null, empty, or unsafe build_id";
            return res;
        }
        if (policy.require_installed_pack_id && policy.expected_build_id.empty()) {
            res.error = PackLoadError::build_id_mismatch;
            res.detail = "installed v1 pack policy requires non-empty expected_build_id";
            return res;
        }
        if (!policy.expected_build_id.empty() && policy.expected_build_id != p1->build_id) {
            res.error = PackLoadError::build_id_mismatch;
            res.detail = std::string("v1 build_id mismatch: got '") + p1->build_id +
                         "', expected '" + policy.expected_build_id + "'";
            return res;
        }
        if (policy.validate_ops_table) {
            const PackLoadError oe = validate_backend_ops_table(p1->ops, &res.detail);
            if (oe != PackLoadError::ok) {
                res.error = oe;
                return res;
            }
        }
        res.error = PackLoadError::ok;
        res.pack.meta.abi_major = p1->abi_major;
        res.pack.meta.abi_minor = 0u;
        res.pack.meta.flags = 0u;
        res.pack.meta.pack_id = p1->id;
        res.pack.meta.vendor_id = std::move(vendor);
        res.pack.meta.build_id = p1->build_id;
        res.pack.meta.library_path = std::move(observed_path);
        res.pack.meta.is_builtin = false;
        res.pack.library = std::move(opened.library);
        res.pack.ops = p1->ops;
        return res;
    } catch (const std::exception &e) {
        res.error = PackLoadError::internal_error;
        res.detail = e.what();
        return res;
    } catch (...) {
        res.error = PackLoadError::internal_error;
        res.detail = "unexpected exception in load_backend_pack";
        return res;
    }
}

// =============================================================================
// MAYA_BLOB_ENTRY Dynamic-LDS Device Blob Descriptor, Validator & Verifier
// =============================================================================

void BlobEntryHeader::set_entry_name(const char *name) noexcept {
    std::memset(entry_name, 0, sizeof(entry_name));
    if (!name) return;
    size_t i = 0;
    for (; i + 1 < sizeof(entry_name) && name[i] != '\0'; ++i) {
        entry_name[i] = name[i];
    }
    entry_name[i] = '\0';
}

uint32_t blob_crc32(const void *data, size_t bytes) noexcept {
    if (!data || bytes == 0) return 0u;
    const auto *p = static_cast<const uint8_t *>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < bytes; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

bool align_lds_bytes(uint32_t raw_bytes, uint32_t alignment, uint32_t &out_aligned) noexcept {
    if (!is_power_of_two(alignment) || alignment > 256u) return false;
    const uint64_t mask = static_cast<uint64_t>(alignment) - 1u;
    const uint64_t rounded = (static_cast<uint64_t>(raw_bytes) + mask) & ~mask;
    if (rounded > std::numeric_limits<uint32_t>::max()) return false;
    out_aligned = static_cast<uint32_t>(rounded);
    return true;
}

BlobValidationResult validate_blob_header(const BlobEntryHeader &header) noexcept {
    try {
        if (header.magic != kBlobHeaderMagic) {
            return {BlobValidationError::bad_magic, "invalid BlobEntryHeader magic"};
        }
        if (header.header_version != kBlobHeaderVersion) {
            return {BlobValidationError::bad_version,
                    "unsupported BlobEntryHeader version " + std::to_string(header.header_version)};
        }
        if (header.entry_name[0] == '\0') {
            return {BlobValidationError::empty_entry_name, "empty MAYA_BLOB_ENTRY name"};
        }
        if (!is_valid_c_identifier(header.entry_name, sizeof(header.entry_name))) {
            return {BlobValidationError::invalid_entry_name, "invalid MAYA_BLOB_ENTRY identifier"};
        }
        if (header.arg_bytes == 0u || header.arg_bytes > kBlobMaxArgBytes) {
            return {BlobValidationError::invalid_arg_bytes,
                    "arg_bytes must be in [1, 4096], got " + std::to_string(header.arg_bytes)};
        }
        if (!is_power_of_two(header.arg_align) || header.arg_align > 64u ||
            (header.arg_bytes % header.arg_align) != 0u) {
            return {BlobValidationError::invalid_arg_alignment,
                    "invalid arg_align or arg_bytes not a multiple of arg_align"};
        }
        if (header.max_block_threads == 0u || header.max_block_threads > kBlobMaxBlockThreads) {
            return {BlobValidationError::invalid_grid_or_block,
                    "max_block_threads must be in [1, 1024]"};
        }
        if (header.warp_multiple != 0u &&
            (!is_power_of_two(header.warp_multiple) || header.warp_multiple > header.max_block_threads)) {
            return {BlobValidationError::invalid_grid_or_block,
                    "warp_multiple must be 0 or a power of two <= max_block_threads"};
        }
        if (!is_power_of_two(header.lds_align) || header.lds_align > 256u) {
            return {BlobValidationError::invalid_lds_alignment,
                    "lds_align must be a power of two in [1, 256]"};
        }
        if (header.uses_dynamic_lds() && header.lds_align < 4u) {
            return {BlobValidationError::invalid_lds_alignment,
                    "dynamic-LDS blobs require lds_align >= 4 bytes"};
        }
        if ((header.min_lds_bytes % header.lds_align) != 0u ||
            (header.max_lds_bytes % header.lds_align) != 0u) {
            return {BlobValidationError::invalid_lds_alignment,
                    "min_lds_bytes and max_lds_bytes must be multiples of lds_align"};
        }
        if (header.min_lds_bytes > header.max_lds_bytes) {
            return {BlobValidationError::lds_exceeds_limit, "min_lds_bytes exceeds max_lds_bytes"};
        }
        return {BlobValidationError::ok, {}};
    } catch (...) {
        return {BlobValidationError::invalid_image, "unexpected exception in validate_blob_header"};
    }
}

BlobValidationResult validate_blob_image(const BlobEntryHeader &header,
                                         const void *image, size_t image_bytes) noexcept {
    const auto hdr = validate_blob_header(header);
    if (!hdr.ok()) return hdr;
    if (header.image_format == BlobImageFormat::cpu_emulated) {
        return {BlobValidationError::ok, {}};
    }
    if (!image || image_bytes < 16u) {
        return {BlobValidationError::invalid_image, "null or truncated device blob image (<16 bytes)"};
    }
    if (header.image_size != 0u && header.image_size != static_cast<uint64_t>(image_bytes)) {
        return {BlobValidationError::invalid_image,
                "device blob image size mismatch: header=" + std::to_string(header.image_size) +
                ", actual=" + std::to_string(image_bytes)};
    }
    if (header.image_format == BlobImageFormat::sycl_spirv && (image_bytes < 20u || (image_bytes % 4u) != 0u)) {
        return {BlobValidationError::invalid_image, "SPIR-V blob must be >= 20 bytes and 4-byte aligned"};
    }
    if (header.image_crc32 != 0u) {
        const uint32_t actual = blob_crc32(image, image_bytes);
        if (actual != header.image_crc32) {
            return {BlobValidationError::checksum_mismatch, "device blob CRC32 mismatch"};
        }
    }
    return {BlobValidationError::ok, {}};
}

BlobValidationResult validate_blob_launch_plan(const BlobEntryHeader &header,
                                               const BlobLaunchPlan &plan) noexcept {
    try {
        const auto hdr = validate_blob_header(header);
        if (!hdr.ok()) return hdr;

        if (plan.grid_x == 0u || plan.block_x == 0u || plan.block_x > header.max_block_threads ||
            plan.block_x > kBlobMaxBlockThreads) {
            return {BlobValidationError::invalid_grid_or_block,
                    "grid_x must be > 0 and block_x must be in [1, max_block_threads]"};
        }
        if (header.warp_multiple != 0u && (plan.block_x % header.warp_multiple) != 0u) {
            return {BlobValidationError::invalid_grid_or_block,
                    "block_x is not a multiple of header.warp_multiple"};
        }
        if (plan.arg_bytes != header.arg_bytes) {
            return {BlobValidationError::invalid_arg_bytes,
                    "launch arg_bytes (" + std::to_string(plan.arg_bytes) +
                    ") != header.arg_bytes (" + std::to_string(header.arg_bytes) + ")"};
        }
        if (plan.in_graph_capture && !header.graph_capture_safe()) {
            return {BlobValidationError::not_graph_capture_safe,
                    "blob entry '" + std::string(header.entry_name) +
                    "' is not marked graph-capture safe"};
        }
        if ((plan.dynamic_lds_bytes % header.lds_align) != 0u) {
            return {BlobValidationError::invalid_lds_alignment,
                    "dynamic_lds_bytes (" + std::to_string(plan.dynamic_lds_bytes) +
                    ") is not aligned to lds_align (" + std::to_string(header.lds_align) + ")"};
        }
        if (plan.dynamic_lds_bytes < header.min_lds_bytes) {
            return {BlobValidationError::lds_below_minimum,
                    "dynamic_lds_bytes (" + std::to_string(plan.dynamic_lds_bytes) +
                    ") < min_lds_bytes (" + std::to_string(header.min_lds_bytes) + ")"};
        }
        const uint32_t portable_cap = plan.allow_extended_lds
                                          ? plan.device_lds_limit
                                          : std::min<uint32_t>(plan.device_lds_limit, kBlobDefaultMaxLdsBytes);
        const uint32_t hard_cap = std::min<uint32_t>(header.max_lds_bytes, portable_cap);
        if (plan.dynamic_lds_bytes > hard_cap) {
            return {BlobValidationError::lds_exceeds_limit,
                    "dynamic_lds_bytes (" + std::to_string(plan.dynamic_lds_bytes) +
                    ") exceeds limit (" + std::to_string(hard_cap) + " bytes)"};
        }
        return {BlobValidationError::ok, {}};
    } catch (...) {
        return {BlobValidationError::invalid_image, "unexpected exception in validate_blob_launch_plan"};
    }
}

BlobValidationResult verify_blob_u32_against_cpu_ref(const BlobEntryHeader &header,
                                                     const std::vector<BlobVerifyShape> &shapes,
                                                     const BlobU32Runner &runner,
                                                     const BlobU32CpuRef &cpu_ref) {
    const auto hdr = validate_blob_header(header);
    if (!hdr.ok()) return hdr;
    if (!runner || !cpu_ref || shapes.empty()) {
        return {BlobValidationError::invalid_image, "missing runner, cpu_ref, or verification shapes"};
    }

    for (const auto &sh : shapes) {
        if (sh.rows == 0u || sh.row_elems == 0u) {
            return {BlobValidationError::invalid_grid_or_block, "verify shape has zero rows or row_elems"};
        }
        BlobLaunchPlan plan{};
        plan.grid_x = sh.rows;
        plan.block_x = sh.block_x;
        plan.dynamic_lds_bytes = sh.dynamic_lds_bytes;
        plan.arg_bytes = header.arg_bytes;
        plan.in_graph_capture = sh.in_graph_capture;
        const auto pv = validate_blob_launch_plan(header, plan);
        if (!pv.ok()) return pv;

        std::vector<uint32_t> solo_in(sh.row_elems);
        for (uint32_t i = 0; i < sh.row_elems; ++i) {
            solo_in[i] = i * 178992251u + 13u;
        }
        BlobLaunchPlan solo_plan = plan;
        solo_plan.grid_x = 1u;
        const auto solo_out = runner(solo_in, sh.row_elems, solo_plan);
        const auto solo_ref = cpu_ref(solo_in, sh.row_elems);
        if (solo_out != solo_ref) {
            return {BlobValidationError::cpu_reference_mismatch,
                    "solo row output diverged from CPU reference"};
        }

        std::vector<uint32_t> batch_in(static_cast<size_t>(sh.rows) * sh.row_elems);
        for (size_t i = 0; i < batch_in.size(); ++i) {
            batch_in[i] = static_cast<uint32_t>(i) * 3719u + 7u;
        }
        std::copy(solo_in.begin(), solo_in.end(), batch_in.end() - sh.row_elems);

        const auto batch_out = runner(batch_in, sh.row_elems, plan);
        const auto batch_ref = cpu_ref(batch_in, sh.row_elems);
        if (batch_out.size() != batch_ref.size()) {
            return {BlobValidationError::cpu_reference_mismatch, "output length mismatch vs CPU reference"};
        }
        if (header.row_invariant() &&
            !std::equal(solo_out.begin(), solo_out.end(), batch_out.end() - sh.row_elems)) {
            return {BlobValidationError::row_invariance_mismatch,
                    "batched last row did not match isolated solo row"};
        }
        if (batch_out != batch_ref) {
            return {BlobValidationError::cpu_reference_mismatch,
                    "batched output diverged from CPU reference"};
        }
        if (header.repeatable()) {
            for (int r = 0; r < 3; ++r) {
                if (runner(batch_in, sh.row_elems, plan) != batch_out) {
                    return {BlobValidationError::repeatability_mismatch,
                            "repeated execution produced non-deterministic output"};
                }
            }
        }
        if (header.partition_rows() && sh.rows >= 2u) {
            const uint32_t first_rows = sh.rows / 2u;
            const uint32_t second_rows = sh.rows - first_rows;
            const size_t split_idx = static_cast<size_t>(first_rows) * sh.row_elems;
            std::vector<uint32_t> part_a_in(batch_in.begin(), batch_in.begin() + static_cast<ptrdiff_t>(split_idx));
            std::vector<uint32_t> part_b_in(batch_in.begin() + static_cast<ptrdiff_t>(split_idx), batch_in.end());
            BlobLaunchPlan plan_a = plan;
            plan_a.grid_x = first_rows;
            BlobLaunchPlan plan_b = plan;
            plan_b.grid_x = second_rows;
            auto merged = runner(part_a_in, sh.row_elems, plan_a);
            const auto b_out = runner(part_b_in, sh.row_elems, plan_b);
            merged.insert(merged.end(), b_out.begin(), b_out.end());
            if (merged != batch_out) {
                return {BlobValidationError::partition_mismatch,
                        "row-partitioned execution did not match full-batch output"};
            }
        }
    }
    return {BlobValidationError::ok, {}};
}

BlobValidationResult verify_blob_f32_against_cpu_ref(const BlobEntryHeader &header,
                                                     const std::vector<BlobVerifyShape> &shapes,
                                                     const BlobF32Runner &runner,
                                                     const BlobF32CpuRef &cpu_ref,
                                                     float abs_tol) {
    const auto hdr = validate_blob_header(header);
    if (!hdr.ok()) return hdr;
    if (!runner || !cpu_ref || shapes.empty() || abs_tol < 0.0f) {
        return {BlobValidationError::invalid_image, "missing runner, cpu_ref, shapes, or invalid tol"};
    }
    auto close_vec = [abs_tol](const std::vector<float> &a, const std::vector<float> &b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::isnan(a[i]) || std::isnan(b[i])) return false;
            if (std::fabs(a[i] - b[i]) > abs_tol) return false;
        }
        return true;
    };

    for (const auto &sh : shapes) {
        if (sh.rows == 0u || sh.row_elems == 0u) {
            return {BlobValidationError::invalid_grid_or_block, "verify shape has zero rows or row_elems"};
        }
        BlobLaunchPlan plan{};
        plan.grid_x = sh.rows;
        plan.block_x = sh.block_x;
        plan.dynamic_lds_bytes = sh.dynamic_lds_bytes;
        plan.arg_bytes = header.arg_bytes;
        plan.in_graph_capture = sh.in_graph_capture;
        const auto pv = validate_blob_launch_plan(header, plan);
        if (!pv.ok()) return pv;

        std::vector<float> input(static_cast<size_t>(sh.rows) * sh.row_elems);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>((static_cast<int>(i % 29u) - 14)) * 0.125f;
        }
        const auto got = runner(input, sh.row_elems, plan);
        const auto ref = cpu_ref(input, sh.row_elems);
        if (!close_vec(got, ref)) {
            return {BlobValidationError::cpu_reference_mismatch,
                    "float blob output diverged from CPU reference"};
        }
        if (header.repeatable()) {
            const auto again = runner(input, sh.row_elems, plan);
            if (again != got) {
                return {BlobValidationError::repeatability_mismatch,
                        "float blob replay was not bit-identical"};
            }
        }
    }
    return {BlobValidationError::ok, {}};
}

// =============================================================================
// MixedVendorPackRegistry
// =============================================================================

MixedVendorPackRegistry::~MixedVendorPackRegistry() {
    close_all();
    vendors_.clear();
}

void MixedVendorPackRegistry::close_all() noexcept {
    // Destroy every vendor device context BEFORE any DynamicLibrary is unloaded.
    contexts_.clear();
}

PackLoadResult MixedVendorPackRegistry::load_pack(const std::filesystem::path &library_path,
                                                  const PackLoadPolicy &policy) {
    PackLoadResult res = load_backend_pack(library_path, policy);
    if (!res.ok()) return res;

    const std::string &vendor = res.pack.meta.vendor_id;
    if (vendors_.count(vendor) != 0) {
        PackLoadResult dup{};
        dup.error = PackLoadError::duplicate_vendor;
        dup.detail = "vendor '" + vendor + "' is already registered in MixedVendorPackRegistry";
        return dup;
    }

    std::vector<q4_dev_info> devices;
    try {
        devices = q4::probe_backend(res.pack.ops);
    } catch (const std::exception &e) {
        PackLoadResult err{};
        err.error = PackLoadError::ops_table_invalid;
        err.detail = std::string("probe failed for vendor '") + vendor + "': " + e.what();
        return err;
    }

    vendors_.emplace(vendor, VendorSlot{res.pack, std::move(devices)});
    return res;
}

PackLoadResult MixedVendorPackRegistry::register_builtin(const std::string &vendor_id,
                                                         const std::string &pack_id,
                                                         const std::string &build_id,
                                                         uint32_t abi_major,
                                                         uint32_t abi_minor,
                                                         const maya_backend_ops_v1 *ops,
                                                         const PackLoadPolicy &policy) {
    PackLoadResult res{};
    if (vendor_id.empty()) {
        res.error = PackLoadError::vendor_id_mismatch;
        res.detail = "builtin vendor_id cannot be empty";
        return res;
    }
    if (pack_id.empty()) {
        res.error = PackLoadError::pack_id_mismatch;
        res.detail = "builtin pack_id cannot be empty";
        return res;
    }
    if (vendors_.count(vendor_id) != 0) {
        res.error = PackLoadError::duplicate_vendor;
        res.detail = "vendor '" + vendor_id + "' is already registered";
        return res;
    }
    const PackLoadError sem = check_semver_handshake(abi_major, abi_minor,
                                                     policy.expected_abi_major, policy.min_abi_minor,
                                                     &res.detail);
    if (sem != PackLoadError::ok) {
        res.error = sem;
        return res;
    }
    if (!policy.expected_build_id.empty() && policy.expected_build_id != build_id) {
        res.error = PackLoadError::build_id_mismatch;
        res.detail = "builtin build_id mismatch";
        return res;
    }
    if (policy.validate_ops_table) {
        const PackLoadError oe = validate_backend_ops_table(ops, &res.detail);
        if (oe != PackLoadError::ok) {
            res.error = oe;
            return res;
        }
    }

    std::vector<q4_dev_info> devices;
    try {
        devices = q4::probe_backend(ops);
    } catch (const std::exception &e) {
        res.error = PackLoadError::ops_table_invalid;
        res.detail = std::string("builtin probe failed for vendor '") + vendor_id + "': " + e.what();
        return res;
    }

    res.error = PackLoadError::ok;
    res.pack.meta.abi_major = abi_major;
    res.pack.meta.abi_minor = abi_minor;
    res.pack.meta.pack_id = pack_id;
    res.pack.meta.vendor_id = vendor_id;
    res.pack.meta.build_id = build_id;
    res.pack.meta.is_builtin = true;
    res.pack.ops = ops;
    vendors_.emplace(vendor_id, VendorSlot{res.pack, std::move(devices)});
    return res;
}

bool MixedVendorPackRegistry::has_vendor(const std::string &vendor_id) const {
    return vendors_.count(vendor_id) != 0;
}

std::vector<std::string> MixedVendorPackRegistry::vendors() const {
    std::vector<std::string> out;
    out.reserve(vendors_.size());
    for (const auto &kv : vendors_) out.push_back(kv.first);
    return out;
}

std::vector<DeviceRoute> MixedVendorPackRegistry::list_routes() const {
    std::vector<DeviceRoute> routes;
    for (const auto &kv : vendors_) {
        for (const auto &dev : kv.second.devices) {
            routes.push_back({kv.first, dev.index});
        }
    }
    return routes;
}

const LoadedPack *MixedVendorPackRegistry::find_pack(const std::string &vendor_id) const {
    const auto it = vendors_.find(vendor_id);
    return it == vendors_.end() ? nullptr : &it->second.pack;
}

std::vector<q4_dev_info> MixedVendorPackRegistry::vendor_devices(const std::string &vendor_id) const {
    const auto it = vendors_.find(vendor_id);
    return it == vendors_.end() ? std::vector<q4_dev_info>{} : it->second.devices;
}

bool MixedVendorPackRegistry::validate_route(const DeviceRoute &route,
                                             PackLoadError *err_out,
                                             std::string *detail) const noexcept {
    const auto it = vendors_.find(route.vendor_id);
    if (it == vendors_.end()) {
        if (err_out) *err_out = PackLoadError::unknown_vendor;
        if (detail) *detail = "unknown vendor '" + route.vendor_id + "'";
        return false;
    }
    for (const auto &d : it->second.devices) {
        if (d.index == route.dev_index) {
            if (err_out) *err_out = PackLoadError::ok;
            return true;
        }
    }
    if (err_out) *err_out = PackLoadError::invalid_device_index;
    if (detail) {
        *detail = "device index " + std::to_string(route.dev_index) +
                  " not present in vendor '" + route.vendor_id + "'";
    }
    return false;
}

q4_dev_ops &MixedVendorPackRegistry::open_route(const DeviceRoute &route, bool repeatable) {
    PackLoadError err = PackLoadError::ok;
    std::string detail;
    if (!validate_route(route, &err, &detail)) {
        throw q4::error(detail);
    }
    const auto existing = contexts_.find(route);
    if (existing != contexts_.end()) return *existing->second;

    const auto &slot = vendors_.at(route.vendor_id);
    q4::gpu_backend_options opt{};
    opt.devices = {route.dev_index};
    opt.repeatable = repeatable;
    auto ctx = q4::open_backend(slot.pack.ops, opt);
    if (!ctx || ctx->n_devices() != 1) {
        throw q4::error("vendor '" + route.vendor_id + "' failed to open isolated single-device context");
    }
    auto &ref = *ctx;
    contexts_.emplace(route, std::move(ctx));
    return ref;
}

q4_dev_info MixedVendorPackRegistry::device_info(const DeviceRoute &route) {
    return open_route(route).info(0);
}

void *MixedVendorPackRegistry::alloc(const DeviceRoute &route, size_t bytes, q4_mem kind) {
    return open_route(route).alloc(0, bytes, kind);
}

void MixedVendorPackRegistry::release(const DeviceRoute &route, void *ptr, q4_mem kind) {
    open_route(route).release(0, ptr, kind);
}

void MixedVendorPackRegistry::copy(const DeviceRoute &route, int queue,
                                   void *dst, const void *src, size_t bytes) {
    open_route(route).copy(local_launch(queue), dst, src, bytes);
}

void MixedVendorPackRegistry::fill(const DeviceRoute &route, int queue,
                                   void *dst, int byte_val, size_t bytes) {
    open_route(route).fill(local_launch(queue), dst, byte_val, bytes);
}

void MixedVendorPackRegistry::sync(const DeviceRoute &route, int queue) {
    open_route(route).sync(local_launch(queue));
}

void MixedVendorPackRegistry::copy_cross_vendor(const DeviceRoute &dst_route, void *dst,
                                                const DeviceRoute &src_route, const void *src,
                                                size_t bytes, size_t chunk_bytes) {
    if (bytes == 0) return;
    if (dst_route == src_route) {
        copy(dst_route, q4_queue_compute, dst, src, bytes);
        return;
    }
    auto &src_ctx = open_route(src_route);
    auto &dst_ctx = open_route(dst_route);
    const size_t step = std::max<size_t>(1u, std::min<size_t>(bytes, chunk_bytes ? chunk_bytes : (8u << 20)));
    if (cross_vendor_staging_.size() < step) cross_vendor_staging_.resize(step);
    const q4_launch l = local_launch(q4_queue_compute);
    const auto *s_bytes = static_cast<const unsigned char *>(src);
    auto *d_bytes = static_cast<unsigned char *>(dst);
    for (size_t off = 0; off < bytes;) {
        const size_t n = std::min<size_t>(step, bytes - off);
        src_ctx.copy(l, cross_vendor_staging_.data(), s_bytes + off, n);
        src_ctx.sync(l);
        dst_ctx.copy(l, d_bytes + off, cross_vendor_staging_.data(), n);
        dst_ctx.sync(l);
        off += n;
    }
}

void MixedVendorPackRegistry::graph_begin(const DeviceRoute &route, int queue) {
    open_route(route).graph_begin(local_launch(queue));
}

int MixedVendorPackRegistry::graph_end(const DeviceRoute &route, int queue) {
    return open_route(route).graph_end(local_launch(queue));
}

void MixedVendorPackRegistry::graph_launch(const DeviceRoute &route, int graph_id, int queue) {
    open_route(route).graph_launch(local_launch(queue), graph_id);
}

void MixedVendorPackRegistry::graph_free(const DeviceRoute &route, int graph_id) {
    open_route(route).graph_free(graph_id);
}

RoutedBlobModule MixedVendorPackRegistry::load_kernel_blob(const DeviceRoute &route,
                                                           const BlobEntryHeader &header,
                                                           const void *image, size_t image_bytes) {
    const auto v = validate_blob_image(header, image, image_bytes);
    if (!v.ok()) {
        throw q4::error(std::string("blob image validation failed (") +
                        blob_validation_error_name(v.error) + "): " + v.detail);
    }
    auto &ctx = open_route(route);
    const uint32_t mod = ctx.load_kernel_blob(0, image, image_bytes);
    return {route, mod};
}

RoutedBlobKernel MixedVendorPackRegistry::get_kernel_fn(const RoutedBlobModule &mod,
                                                        const BlobEntryHeader &header) {
    const auto v = validate_blob_header(header);
    if (!v.ok()) {
        throw q4::error(std::string("blob header validation failed (") +
                        blob_validation_error_name(v.error) + "): " + v.detail);
    }
    auto &ctx = open_route(mod.route);
    const uint32_t fn = ctx.get_kernel_fn(mod.native_module, header.entry_name, header.arg_bytes);
    return {mod.route, fn, header};
}

void MixedVendorPackRegistry::launch_custom_blob(const RoutedBlobKernel &kernel,
                                                 const BlobLaunchPlan &plan,
                                                 const void *args,
                                                 int queue) {
    if (!args) throw q4::error("null args passed to launch_custom_blob");
    const auto v = validate_blob_launch_plan(kernel.header, plan);
    if (!v.ok()) {
        throw q4::error(std::string("blob launch validation failed (") +
                        blob_validation_error_name(v.error) + "): " + v.detail);
    }
    auto &ctx = open_route(kernel.route);
    ctx.launch_custom(local_launch(queue), kernel.native_fn,
                      plan.grid_x, plan.block_x,
                      args, plan.arg_bytes, plan.dynamic_lds_bytes);
}

} // namespace maya::backend
