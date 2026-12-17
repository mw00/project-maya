// src/hy4/hy4_kv_lock.hpp - exclusive per-KV-directory engine lock.
//
// One engine process owns one KV directory.  The lock is an advisory flock on
// <absolute-root>.engine.lock (a sibling, not a file inside the cache dir that
// an operator might clean) held for the process lifetime; the kernel drops it
// even on kill -9, so a stale lock can never survive.  CLOEXEC keeps forked
// helpers from inheriting it.  Windows builds are a no-op.
//
// Generalized from maya-ling-alt:src/ling/ling_kv_lock.hpp (pure OS layer, no
// Ling/KDA dependency): only the namespace and this header comment changed.
#pragma once

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace hy4 {

class KvDirLock {
public:
    KvDirLock() = default;
    ~KvDirLock() { release(); }
    KvDirLock(const KvDirLock&) = delete;
    KvDirLock& operator=(const KvDirLock&) = delete;

    bool acquire(const std::string& root, std::string& err) {
        release();
        if (root.empty()) { err = "KV directory is empty"; return false; }
        std::string abs_root = std::filesystem::absolute(root).lexically_normal().string();
        while (abs_root.size() > 1 &&
               (abs_root.back() == '/' || abs_root.back() == '\\')) abs_root.pop_back();
        std::error_code ec;
        std::filesystem::create_directories(abs_root, ec);
        if (ec) { err = "cannot create KV directory " + abs_root + ": " + ec.message(); return false; }
#if !defined(_WIN32)
        const std::string path = abs_root + ".engine.lock";
        fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        if (fd_ < 0) {
            err = "cannot open KV lock " + path + ": " + std::generic_category().message(errno);
            return false;
        }
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            std::string owner = read_owner(path);
            err = "KV directory " + abs_root + " is already used by another engine" +
                  (owner.empty() ? std::string() : " (pid " + owner + ")");
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        // Record the owner for the diagnostic above; the lock itself is the
        // authority, not this file's contents.
        const std::string pid = std::to_string((long long) ::getpid());
        (void) ::ftruncate(fd_, 0);
        (void) ::pwrite(fd_, pid.data(), pid.size(), 0);
        (void) ::fsync(fd_);
        return true;
#else
        (void) root;
        return true;
#endif
    }

    void release() {
#if !defined(_WIN32)
        if (fd_ >= 0) {
            (void) ::flock(fd_, LOCK_UN);
            (void) ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool held() const { return fd_ >= 0; }

private:
    int fd_ = -1;
#if !defined(_WIN32)
    static std::string read_owner(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return {};
        char buf[64] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        return std::string(buf, n);
    }
#endif
};

}  // namespace hy4
