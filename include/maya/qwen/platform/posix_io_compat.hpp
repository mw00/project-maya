// include/strata/platform/posix_io_compat.hpp - open / pread / close on a plain file for code that is written against POSIX.
// On Linux and Mac these are the system calls; on Windows they are the CRT descriptor plus ReadFile with an explicit offset
// (no shared file position, so several threads may read one descriptor, as pread allows).
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#ifdef OUT
#undef OUT
#endif
#ifdef IN
#undef IN
#endif
#ifdef small
#undef small
#endif

namespace maya::qwen::platform {
/// open a file read-only for pread; -1 on failure
inline int posix_open_ro(const char* path) { return ::_open(path, _O_RDONLY | _O_BINARY | _O_RANDOM); }
inline int posix_close(int fd) { return ::_close(fd); }
/// pread(2): up to `n` bytes at `off`; the number read, 0 at the end of the file, -1 on an error. Reads are capped at 1 GiB per call.
inline int64_t posix_pread(int fd, void* buf, size_t n, uint64_t off) {
    const intptr_t h = ::_get_osfhandle(fd);
    if (h == -1) return -1;
    const DWORD want = (DWORD) (n < (size_t) (1u << 30) ? n : (size_t) (1u << 30));
    OVERLAPPED ov{};
    ov.Offset = (DWORD) (off & 0xffffffffull);
    ov.OffsetHigh = (DWORD) (off >> 32);
    DWORD got = 0;
    if (!::ReadFile((HANDLE) h, buf, want, &got, &ov)) {
        if (::GetLastError() == ERROR_HANDLE_EOF) return 0;
        return -1;
    }
    return (int64_t) got;
}
}  // namespace strata::platform
#else
#include <fcntl.h>
#include <unistd.h>
namespace maya::qwen::platform {
inline int posix_open_ro(const char* path) { return ::open(path, O_RDONLY | O_CLOEXEC); }
inline int posix_close(int fd) { return ::close(fd); }
inline int64_t posix_pread(int fd, void* buf, size_t n, uint64_t off) { return (int64_t) ::pread(fd, buf, n, (off_t) off); }
}  // namespace strata::platform
#endif
