// Test-only, explicitly enabled fs-verity on a fresh scratch copy. Never enable
// verity on caller-provided fixture paths or installed assets.
#pragma once
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if defined(__linux__) && __has_include(<linux/fsverity.h>)
#define Q4T_HAS_VERITY 1
#include <fcntl.h>
#include <linux/fsverity.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif
namespace q4t {
inline bool verity_enabled() {
    const char * e = std::getenv("MAYA_Q4_TEST_ENABLE_VERITY");
    return e && std::string(e) == "1";
}
struct verity_fixture {
    std::string dir, path;
    explicit verity_fixture(const std::string & source) {
#ifdef Q4T_HAS_VERITY
        if (!verity_enabled()) throw std::runtime_error("scratch verity test requires explicit opt-in");
        dir = (std::filesystem::temp_directory_path() / "q4-verity-emu-XXXXXX").string();
        if (!::mkdtemp(dir.data())) throw std::runtime_error("scratch mkdtemp failed");
        try {
            path = dir + "/model.gguf";
            std::filesystem::copy_file(source, path);
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("scratch verity file open failed");
            fsverity_enable_arg arg{};
            arg.version = 1; arg.hash_algorithm = 1; arg.block_size = 4096;
            const int rc = ::ioctl(fd, FS_IOC_ENABLE_VERITY, &arg), e = errno;
            ::close(fd);
            if (rc) throw std::runtime_error(std::string("scratch verity enable: ") + std::strerror(e));
        } catch (...) { std::filesystem::remove_all(dir); throw; }
#else
        (void)source;
        throw std::runtime_error("scratch verity unavailable");
#endif
    }
    ~verity_fixture() { if (!dir.empty()) { std::error_code e; std::filesystem::remove_all(dir, e); } }
    verity_fixture(const verity_fixture &) = delete;
};
}