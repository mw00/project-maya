// Project Maya - Maya-Core
//
// The process-wide residual capture of q4_ablate_capture.h. The serve worker is the only caller in the engine; the
// mutex also makes direct backend users' records atomic (the header and its row cannot be interleaved).

#include "q4_ablate_capture.h"

#include "q4_gguf.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>

namespace q4 {
namespace {

struct capture_state {
    std::FILE *       file = nullptr;
    std::string       path;
    std::atomic<bool> open{false};

    ~capture_state() {
        if (file != nullptr) {
            std::fclose(file);
        }
    }
};

capture_state & state() {
    static capture_state s;
    return s;
}

std::mutex & mutex() {
    static std::mutex m;
    return m;
}

const char * path_from_env() {
    const char * p = std::getenv("MAYA_ABLATE_CAPTURE");
    return p != nullptr && *p != 0 ? p : nullptr;
}

[[noreturn]] void io_error(const std::string & path, const char * doing) {
    const int e = errno;
    throw error("MAYA_ABLATE_CAPTURE " + path + ": " + doing + " failed" +
                (e != 0 ? std::string(": ") + std::strerror(e) : std::string()));
}

}  // namespace

bool ablate_capture_on() {
    if (path_from_env() != nullptr) {
        return true;
    }
    capture_state & s = state();
    if (s.open.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(mutex());
        if (s.file != nullptr) {
            std::fclose(s.file);
            s.file = nullptr;
            s.path.clear();
        }
        s.open.store(false, std::memory_order_release);
    }
    return false;
}

bool ablate_capture_res() {
    const char * m = std::getenv("MAYA_ABLATE_CAPTURE_MODE");
    if (m == nullptr || *m == 0 || std::strcmp(m, "writes") == 0) {
        return false;
    }
    if (std::strcmp(m, "res") == 0) {
        return true;
    }
    throw error(std::string("MAYA_ABLATE_CAPTURE_MODE=") + m + ": writes (the default) or res");
}

void ablate_capture_record(int64_t T, const float * last_row, int64_t dim) {
    const char * path = path_from_env();
    if (path == nullptr) {
        return;
    }
    if (T <= 0 || T > std::numeric_limits<int32_t>::max() || dim <= 0 ||
        dim > std::numeric_limits<int32_t>::max() || last_row == nullptr) {
        throw error("MAYA_ABLATE_CAPTURE: a record needs T >= 1, dim >= 1 and a row");
    }
    std::lock_guard<std::mutex> lock(mutex());
    capture_state &             s = state();
    if (s.file != nullptr && s.path != path) {
        const std::string old = s.path;
        if (std::fclose(s.file) != 0) {
            s.file = nullptr;
            s.path.clear();
            s.open.store(false, std::memory_order_release);
            io_error(old, "close");
        }
        s.file = nullptr;
        s.path.clear();
        s.open.store(false, std::memory_order_release);
    }
    if (s.file == nullptr) {
        s.file = std::fopen(path, "ab");
        if (s.file == nullptr) {
            io_error(path, "open for append");
        }
        s.path = path;
        s.open.store(true, std::memory_order_release);
    }
    const int32_t header[2] = {(int32_t) T, (int32_t) dim};
    if (std::fwrite(header, sizeof(header), 1, s.file) != 1 ||
        std::fwrite(last_row, sizeof(float), (size_t) dim, s.file) != (size_t) dim) {
        io_error(s.path, "write");
    }
    if (std::fflush(s.file) != 0) {
        io_error(s.path, "flush");
    }
}

}  // namespace q4
