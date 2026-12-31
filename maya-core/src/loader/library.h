// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/modules.md
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace maya::loader {

#ifdef _WIN32
inline constexpr char suffix[] = ".dll";
#else
inline constexpr char suffix[] = ".so";
#endif

// C++17 and C++20 portable UTF-8 path conversion (avoids char8_t string mismatch in C++20).
inline std::string path_utf8(const std::filesystem::path &p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

struct ImageIdentity {
    bool valid = false;
    uint64_t dev_or_vol = 0;
    uint64_t ino_or_idx = 0;
    uint64_t size = 0;

    bool matches(const ImageIdentity &o) const noexcept {
        return valid && o.valid && dev_or_vol == o.dev_or_vol && ino_or_idx == o.ino_or_idx && size == o.size;
    }
};

inline ImageIdentity stat_regular_nofollow(const std::filesystem::path &file, std::string &err_out) {
    ImageIdentity id{};
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(file.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        err_out = "missing or inaccessible library: " + path_utf8(file);
        return id;
    }
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 || (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        err_out = "refusing reparse point or non-regular library: " + path_utf8(file);
        return id;
    }
    HANDLE h = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err_out = "cannot open library for identity check: " + path_utf8(file);
        return id;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    const BOOL ok = GetFileInformationByHandle(h, &info);
    CloseHandle(h);
    if (!ok || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        err_out = "refusing non-regular or reparse-point library handle: " + path_utf8(file);
        return id;
    }
    id.valid = true;
    id.dev_or_vol = static_cast<uint64_t>(info.dwVolumeSerialNumber);
    id.ino_or_idx = (static_cast<uint64_t>(info.nFileIndexHigh) << 32) | static_cast<uint64_t>(info.nFileIndexLow);
    id.size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | static_cast<uint64_t>(info.nFileSizeLow);
#else
    const int fd = ::open(file.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        err_out = "cannot open library without following links: " + path_utf8(file);
        return id;
    }
    struct stat st{};
    const int rc = ::fstat(fd, &st);
    ::close(fd);
    if (rc != 0 || !S_ISREG(st.st_mode)) {
        err_out = "refusing non-regular library file: " + path_utf8(file);
        return id;
    }
    id.valid = true;
    id.dev_or_vol = static_cast<uint64_t>(st.st_dev);
    id.ino_or_idx = static_cast<uint64_t>(st.st_ino);
    id.size = static_cast<uint64_t>(st.st_size);
#endif
    return id;
}

// Callers verify the trusted directory, name and file type before loading.
class Library {
#ifdef _WIN32
    HMODULE handle = nullptr;
#else
    void *handle = nullptr;
#endif
    std::string observed_path_;
    ImageIdentity expected_id_{};

    void verify_symbol_and_image(void *symbol, const std::filesystem::path &expected_file) {
        if (!symbol) return;
#ifdef _WIN32
        HMODULE owner = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(symbol), &owner) ||
            owner != handle) {
            throw std::runtime_error("resolved symbol does not belong to loaded image: " + path_utf8(expected_file));
        }
        std::wstring buf(32768u, L'\0');
        const DWORD len = GetModuleFileNameW(handle, &buf[0], static_cast<DWORD>(buf.size()));
        if (len == 0 || len >= buf.size()) {
            throw std::runtime_error("cannot query loaded module filename: " + path_utf8(expected_file));
        }
        buf.resize(len);
        const std::filesystem::path obs(buf);
        observed_path_ = path_utf8(obs);
        std::string id_err;
        const ImageIdentity post_id = stat_regular_nofollow(obs, id_err);
        if (!post_id.matches(expected_id_)) {
            throw std::runtime_error("loaded image identity mismatch for " + path_utf8(expected_file));
        }
#else
        Dl_info dli{};
        if (dladdr(symbol, &dli) == 0 || !dli.dli_fname || !*dli.dli_fname) {
            throw std::runtime_error("cannot verify mapped image ownership via dladdr for " + path_utf8(expected_file));
        }
        std::error_code ec;
        const std::filesystem::path raw_obs(dli.dli_fname);
        std::filesystem::path obs = std::filesystem::weakly_canonical(raw_obs, ec);
        if (ec || obs.empty()) obs = raw_obs;
        observed_path_ = path_utf8(obs);
        std::string id_err;
        const ImageIdentity post_id = stat_regular_nofollow(obs, id_err);
        if (!post_id.matches(expected_id_)) {
            throw std::runtime_error("loaded image or symbol owner mismatch (expected " + path_utf8(expected_file) +
                                     ", observed " + observed_path_ + ")");
        }
        const ImageIdentity recheck_id = stat_regular_nofollow(expected_file, id_err);
        if (!recheck_id.matches(expected_id_)) {
            throw std::runtime_error("library file was replaced during load: " + path_utf8(expected_file));
        }
#endif
    }

public:
    Library() = default;
    Library(const Library &) = delete;
    Library &operator=(const Library &) = delete;

    ~Library() {
#ifdef _WIN32
        if (handle) FreeLibrary(handle);
#else
        if (handle) dlclose(handle);
#endif
    }

    const std::string &observed_path() const noexcept { return observed_path_; }
    const ImageIdentity &identity() const noexcept { return expected_id_; }

    template<class Entry>
    Entry load(const std::filesystem::path &file, const char *name) {
        if (handle || !file.is_absolute()) throw std::runtime_error("invalid library path or handle");
        std::string id_err;
        expected_id_ = stat_regular_nofollow(file, id_err);
        if (!expected_id_.valid) {
            throw std::runtime_error(id_err);
        }
#ifdef _WIN32
        handle = LoadLibraryExW(file.c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!handle) {
            const auto code = GetLastError();
            throw std::runtime_error("cannot load " + path_utf8(file) + " (Windows error " +
                                     std::to_string(code) + ")");
        }
        FARPROC raw_sym = GetProcAddress(handle, name);
        void *symbol = nullptr;
        static_assert(sizeof raw_sym == sizeof symbol);
        std::memcpy(&symbol, &raw_sym, sizeof symbol);
#else
        (void)dlerror();
        handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(std::string("cannot load module: ") + dlerror());
        void *symbol = dlsym(handle, name);
#endif
        if (symbol) {
            verify_symbol_and_image(symbol, file);
        } else {
            observed_path_ = path_utf8(file);
        }
        Entry entry;
        static_assert(sizeof entry == sizeof symbol);
        std::memcpy(&entry, &symbol, sizeof entry);
        return entry;
    }

    template<class Entry>
    Entry resolve(const char *name) const {
        if (!handle) return nullptr;
#ifdef _WIN32
        FARPROC raw_sym = GetProcAddress(handle, name);
        void *symbol = nullptr;
        static_assert(sizeof raw_sym == sizeof symbol);
        std::memcpy(&symbol, &raw_sym, sizeof symbol);
#else
        void *symbol = dlsym(handle, name);
#endif
        Entry entry;
        static_assert(sizeof entry == sizeof symbol);
        std::memcpy(&entry, &symbol, sizeof entry);
        return entry;
    }
};

} // namespace maya::loader
