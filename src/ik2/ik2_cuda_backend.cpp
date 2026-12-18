#include "ik2_cuda_backend.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <unistd.h>

namespace ik2 {
namespace {

bool same_file(const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
           a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
           a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

void report(const std::string& path, const char* error) {
    std::fprintf(stderr, "maya-ik2: CUDA kernel module %s: %s\n", path.c_str(), error);
}

}  // namespace

bool CudaBackend::refresh(void (*quiesce)()) {
    if (path_.empty()) return false;
    struct stat source{};
    if (stat(path_.c_str(), &source) != 0) {
        if (!missing_) report(path_, std::strerror(errno));
        missing_ = true;
        have_attempted_ = false;
        return false;
    }
    missing_ = false;
    if (have_attempted_ && same_file(source, attempted_)) return false;
    attempted_ = source;
    have_attempted_ = true;
    if (!S_ISREG(source.st_mode) || source.st_size <= 0) {
        report(path_, "expected a nonempty regular file");
        return false;
    }

    std::error_code error;
    auto directory = std::filesystem::temp_directory_path(error);
    if (error) {
        report(path_, error.message().c_str());
        return false;
    }
    std::string staged = (directory / "maya-ik2-cuda-XXXXXX").string();
    const int fd = mkstemp(staged.data());
    if (fd < 0) {
        report(path_, std::strerror(errno));
        return false;
    }
    close(fd);
    std::filesystem::copy_file(path_, staged, std::filesystem::copy_options::overwrite_existing, error);
    struct stat after{};
    if (error || stat(path_.c_str(), &after) != 0 || !same_file(source, after)) {
        report(path_, error ? error.message().c_str() : "file changed during staging");
        unlink(staged.c_str());
        return false;
    }
    void* next = dlopen(staged.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!next) report(path_, dlerror());
    unlink(staged.c_str());
    if (!next) return false;

    using GetApi = decltype(&maya_ik2_cuda_backend_v1);
    const auto entry = reinterpret_cast<GetApi>(dlsym(next, "maya_ik2_cuda_backend_v1"));
    const auto* api = entry ? entry() : nullptr;
    if (!api || api->version != CudaBackendApi::kVersion || api->size != sizeof(CudaBackendApi)
#define IK2_REQUIRE_KERNEL(name) || !api->name
        IK2_CUDA_BACKEND_KERNELS(IK2_REQUIRE_KERNEL)
#undef IK2_REQUIRE_KERNEL
    ) {
        report(path_, "incompatible ABI; keeping the current backend");
        dlclose(next);
        return false;
    }
    quiesce();  // the built-in backend can also have captured graphs at the first successful load
    void* previous = module_;
    module_ = next;
    api_ = api;
    if (previous) dlclose(previous);
    report(path_, "loaded");
    return true;
}

}  // namespace ik2
