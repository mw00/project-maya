// src/core/glm_slot_io.hpp - sequential slot file writer/reader with opt-in Linux O_DIRECT
// (MAYA_GLM_SLOT_DIRECT=1, auto-falling back to buffered I/O on unsupported filesystems such as tmpfs).
// Guarantees 100% byte-identical files (arbitrary header/payload/trailer lengths) while keeping multi-GB
// conversation switches out of the Linux OS page cache when O_DIRECT is enabled.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace maya::core::slot_io {

inline bool direct_requested() {
#if defined(__linux__) && defined(O_DIRECT)
    const char* v = std::getenv("MAYA_GLM_SLOT_DIRECT");
    return v != nullptr && std::atoi(v) != 0;
#else
    return false;
#endif
}

#if defined(__linux__) && defined(O_DIRECT)
constexpr size_t kDirectAlign = 4096;
constexpr size_t kDirectBufBytes = 2u << 20;   // 2 MiB aligned sequential staging

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    ~AlignedBuf() {
        if (ptr) std::free(ptr);
    }
    bool alloc(size_t bytes) {
        if (bytes <= cap) return true;
        const size_t n = (bytes + kDirectAlign - 1u) & ~(kDirectAlign - 1u);
        void* p = nullptr;
        if (::posix_memalign(&p, kDirectAlign, n) != 0 || !p) return false;
        if (ptr) std::free(ptr);
        ptr = static_cast<uint8_t*>(p);
        cap = n;
        return true;
    }
};
#endif

class SlotFileWriter {
public:
    SlotFileWriter() = default;
    SlotFileWriter(const SlotFileWriter&) = delete;
    SlotFileWriter& operator=(const SlotFileWriter&) = delete;
    ~SlotFileWriter() { close_raw(); }

    bool open(const std::string& path, bool request_direct, std::string& err) {
        close_raw();
        path_ = path;
        bytes_written_ = 0;
        direct_ = false;
#if defined(__linux__) && defined(O_DIRECT)
        if (request_direct) {
            fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
            if (fd_ >= 0) {
                if (buf_.alloc(kDirectBufBytes)) {
                    direct_ = true;
                    buf_len_ = 0;
                    return true;
                }
                ::close(fd_);
                fd_ = -1;
            }
            // Fall through to buffered POSIX open on EINVAL / EOPNOTSUPP / tmpfs.
        }
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) {
            err = "cannot write " + path;
            return false;
        }
        return true;
#else
        (void) request_direct;
        ofs_.open(path, std::ios::binary | std::ios::trunc);
        if (!ofs_) {
            err = "cannot write " + path;
            return false;
        }
        return true;
#endif
    }

    bool is_direct() const { return direct_; }
    uint64_t bytes_written() const { return bytes_written_; }

    bool write(const void* data, size_t n) {
        if (n == 0) return true;
        const auto* src = static_cast<const uint8_t*>(data);
#if defined(__linux__) && defined(O_DIRECT)
        if (direct_) {
            size_t left = n;
            while (left > 0) {
                // Zero-copy aligned fast path when accumulator is empty and src is 4 KiB-aligned.
                if (buf_len_ == 0 && (reinterpret_cast<uintptr_t>(src) & (kDirectAlign - 1u)) == 0 &&
                    left >= kDirectAlign) {
                    const size_t aligned = left & ~(kDirectAlign - 1u);
                    if (!write_fd_all(src, aligned)) {
                        if (!fallback_from_direct()) return false;
                        return write_fd_all(src, left);
                    }
                    src += aligned;
                    left -= aligned;
                    bytes_written_ += aligned;
                    continue;
                }
                const size_t room = kDirectBufBytes - buf_len_;
                const size_t take = std::min(left, room);
                std::memcpy(buf_.ptr + buf_len_, src, take);
                buf_len_ += take;
                src += take;
                left -= take;
                if (buf_len_ == kDirectBufBytes) {
                    if (!write_fd_all(buf_.ptr, kDirectBufBytes)) {
                        if (!fallback_from_direct()) return false;
                        if (!write_fd_all(buf_.ptr, kDirectBufBytes)) return false;
                        bytes_written_ += kDirectBufBytes;
                        buf_len_ = 0;
                        return left == 0 ? true : write_fd_all(src, left) && ((bytes_written_ += left), true);
                    }
                    bytes_written_ += kDirectBufBytes;
                    buf_len_ = 0;
                }
            }
            return true;
        }
        if (!write_fd_all(src, n)) return false;
        bytes_written_ += n;
        return true;
#else
        ofs_.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(n));
        if (!ofs_) return false;
        bytes_written_ += n;
        return true;
#endif
    }

    bool finish(std::string& err) {
#if defined(__linux__) && defined(O_DIRECT)
        if (fd_ < 0) return false;
        bool ok = true;
        if (direct_ && buf_len_ > 0) {
            const size_t aligned = buf_len_ & ~(kDirectAlign - 1u);
            const size_t tail = buf_len_ - aligned;
            if (aligned > 0) {
                if (!write_fd_all(buf_.ptr, aligned)) {
                    ok = fallback_from_direct() && write_fd_all(buf_.ptr, buf_len_);
                    if (ok) bytes_written_ += buf_len_;
                    buf_len_ = 0;
                } else {
                    bytes_written_ += aligned;
                }
            }
            if (ok && tail > 0 && buf_len_ > 0) {
                // Strip O_DIRECT only for the final < 4 KiB unaligned tail so file size is exact.
                if (!strip_direct_flag() || !write_fd_all(buf_.ptr + aligned, tail)) {
                    ok = false;
                } else {
                    bytes_written_ += tail;
                }
            }
            buf_len_ = 0;
        }
        const int rc = ::close(fd_);
        fd_ = -1;
        if (!ok || rc != 0) {
            err = "writing " + path_ + " failed (disk full?)";
            return false;
        }
        return true;
#else
        ofs_.flush();
        const bool ok = static_cast<bool>(ofs_);
        ofs_.close();
        if (!ok) {
            err = "writing " + path_ + " failed (disk full?)";
            return false;
        }
        return true;
#endif
    }

private:
#if defined(__linux__) && defined(O_DIRECT)
    bool strip_direct_flag() {
        const int fl = ::fcntl(fd_, F_GETFL, 0);
        if (fl < 0) return false;
        if (::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }

    bool fallback_from_direct() {
        if (errno != EINVAL && errno != EOPNOTSUPP) return false;
        return strip_direct_flag();
    }

    bool write_fd_all(const uint8_t* p, size_t n) {
        size_t done = 0;
        while (done < n) {
            const ssize_t w = ::write(fd_, p + done, n - done);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            done += static_cast<size_t>(w);
        }
        return true;
    }
#endif

    void close_raw() {
#if defined(__linux__) && defined(O_DIRECT)
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        buf_len_ = 0;
#else
        if (ofs_.is_open()) ofs_.close();
#endif
    }

    std::string path_;
    bool direct_ = false;
    uint64_t bytes_written_ = 0;
#if defined(__linux__) && defined(O_DIRECT)
    int fd_ = -1;
    AlignedBuf buf_;
    size_t buf_len_ = 0;
#else
    std::ofstream ofs_;
#endif
};

class SlotFileReader {
public:
    SlotFileReader() = default;
    SlotFileReader(const SlotFileReader&) = delete;
    SlotFileReader& operator=(const SlotFileReader&) = delete;
    ~SlotFileReader() { close_raw(); }

    bool open(const std::string& path, bool request_direct, std::string& err) {
        close_raw();
        path_ = path;
        direct_ = false;
#if defined(__linux__) && defined(O_DIRECT)
        if (request_direct) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd_ >= 0) {
                if (buf_.alloc(kDirectBufBytes)) {
                    direct_ = true;
                    buf_pos_ = 0;
                    buf_end_ = 0;
                    return true;
                }
                ::close(fd_);
                fd_ = -1;
            }
        }
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "cannot read " + path;
            return false;
        }
        return true;
#else
        (void) request_direct;
        ifs_.open(path, std::ios::binary);
        if (!ifs_) {
            err = "cannot read " + path;
            return false;
        }
        return true;
#endif
    }

    bool is_direct() const { return direct_; }

    bool read(void* dst_v, size_t n) {
        if (n == 0) return true;
        auto* dst = static_cast<uint8_t*>(dst_v);
#if defined(__linux__) && defined(O_DIRECT)
        if (direct_) {
            size_t left = n;
            while (left > 0) {
                const size_t avail = buf_end_ - buf_pos_;
                if (avail > 0) {
                    const size_t take = std::min(left, avail);
                    std::memcpy(dst, buf_.ptr + buf_pos_, take);
                    buf_pos_ += take;
                    dst += take;
                    left -= take;
                    continue;
                }
                // Zero-copy aligned fast path when buffer is empty, file offset is 4 KiB-aligned, and dst is 4 KiB-aligned.
                if ((file_off_ & (kDirectAlign - 1u)) == 0 &&
                    (reinterpret_cast<uintptr_t>(dst) & (kDirectAlign - 1u)) == 0 && left >= kDirectAlign) {
                    const size_t aligned = left & ~(kDirectAlign - 1u);
                    const ssize_t got = read_fd_chunk(dst, aligned);
                    if (got < 0) {
                        if (!fallback_from_direct()) return false;
                        return read_fd_all(dst, left);
                    }
                    if (got == 0) return false;
                    const size_t got_u = static_cast<size_t>(got);
                    file_off_ += got_u;
                    dst += got_u;
                    left -= got_u;
                    if ((got_u & (kDirectAlign - 1u)) != 0) {
                        // Hit EOF on short final sector.
                        return left == 0;
                    }
                    continue;
                }
                // Refill aligned staging buffer.
                buf_pos_ = 0;
                buf_end_ = 0;
                const ssize_t got = read_fd_chunk(buf_.ptr, kDirectBufBytes);
                if (got < 0) {
                    if (!fallback_from_direct()) return false;
                    return read_fd_all(dst, left);
                }
                if (got == 0) return false;
                buf_end_ = static_cast<size_t>(got);
                file_off_ += buf_end_;
            }
            return true;
        }
        return read_fd_all(dst, n);
#else
        return static_cast<bool>(ifs_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
#endif
    }

    /// Read all remaining bytes of the file into `out` (used for the small v3 MTP carrier trailer).
    bool read_rest(std::string& out) {
        out.clear();
#if defined(__linux__) && defined(O_DIRECT)
        if (direct_) {
            if (buf_end_ > buf_pos_) {
                out.append(reinterpret_cast<const char*>(buf_.ptr + buf_pos_), buf_end_ - buf_pos_);
                buf_pos_ = buf_end_;
            }
            for (;;) {
                const ssize_t got = read_fd_chunk(buf_.ptr, kDirectBufBytes);
                if (got < 0) {
                    if (!fallback_from_direct()) return false;
                    break;
                }
                if (got == 0) return true;
                out.append(reinterpret_cast<const char*>(buf_.ptr), static_cast<size_t>(got));
                file_off_ += static_cast<size_t>(got);
                if ((static_cast<size_t>(got) & (kDirectAlign - 1u)) != 0) return true;
            }
        }
        uint8_t tmp[65536];
        for (;;) {
            const ssize_t got = read_fd_chunk(tmp, sizeof(tmp));
            if (got < 0) return false;
            if (got == 0) return true;
            out.append(reinterpret_cast<const char*>(tmp), static_cast<size_t>(got));
        }
#else
        char tmp[65536];
        while (ifs_.read(tmp, sizeof(tmp)) || ifs_.gcount() > 0) {
            out.append(tmp, static_cast<size_t>(ifs_.gcount()));
            if (!ifs_) break;
        }
        return true;
#endif
    }

private:
#if defined(__linux__) && defined(O_DIRECT)
    bool fallback_from_direct() {
        if (errno != EINVAL && errno != EOPNOTSUPP) return false;
        const int fl = ::fcntl(fd_, F_GETFL, 0);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }

    ssize_t read_fd_chunk(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            return r;
        }
    }

    bool read_fd_all(uint8_t* p, size_t n) {
        size_t done = 0;
        while (done < n) {
            const ssize_t r = read_fd_chunk(p + done, n - done);
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }
#endif

    void close_raw() {
#if defined(__linux__) && defined(O_DIRECT)
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        buf_pos_ = buf_end_ = 0;
        file_off_ = 0;
#else
        if (ifs_.is_open()) ifs_.close();
#endif
    }

    std::string path_;
    bool direct_ = false;
#if defined(__linux__) && defined(O_DIRECT)
    int fd_ = -1;
    AlignedBuf buf_;
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
    uint64_t file_off_ = 0;
#else
    std::ifstream ifs_;
#endif
};

}  // namespace maya::core::slot_io
