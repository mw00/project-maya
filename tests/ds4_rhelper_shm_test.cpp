// tests/ds4_rhelper_shm_test.cpp - host-only unit test for DS4 rhelper shm cleanup and error formatting (#2050).
#include "../src/ds4/ds4_rhelper_shm.hpp"

#include <cstdio>
#include <cstring>
#include <string>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "ds4_rhelper_shm_test:%d: %s\n", __LINE__, #expr); \
            return 1;                                                             \
        }                                                                         \
    } while (0)

int main() {
    using namespace maya::ds4;

    const std::string e1 = rh_register_error_msg("operation not supported");
    CHECK(e1.find("registering its shared memory with the GPU") != std::string::npos);
    CHECK(e1.find(": operation not supported") != std::string::npos);

    const std::string e2 = rh_register_error_msg(nullptr);
    CHECK(e2 == "a helper in another engine: registering its shared memory with the GPU");

    const std::string e3 = rh_register_error_msg("");
    CHECK(e3 == "a helper in another engine: registering its shared memory with the GPU");

#ifndef _WIN32
    // Verify munmap + host unregister + shm_unlink cleanup on simulated cudaHostRegister failure and teardown.
    const std::string shm_name = "/maya-rh-test-" + std::to_string((long long) ::getpid());
    ::shm_unlink(shm_name.c_str());
    int fd = ::shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd >= 0);
    const size_t sz = 4096;
    CHECK(::ftruncate(fd, (off_t) sz) == 0);
    void* p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    CHECK(p != MAP_FAILED);

    uint8_t* base = (uint8_t*) p;
    size_t bytes = sz;
    bool registered = true;
    int unreg_calls = 0;
    rh_unmap_shm(base, bytes, registered, shm_name, true, [&](void* ptr) {
        if (ptr == p) ++unreg_calls;
    });
    CHECK(base == nullptr);
    CHECK(bytes == 0);
    CHECK(!registered);
    CHECK(unreg_calls == 1);

    // Confirm /dev/shm entry was unlinked (re-opening without O_CREAT must fail with ENOENT).
    int fd2 = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
    CHECK(fd2 < 0 && errno == ENOENT);

    // Calling rh_unmap_shm again when already unmapped must be a safe no-op.
    rh_unmap_shm(base, bytes, registered, shm_name, true, [&](void*) { ++unreg_calls; });
    CHECK(unreg_calls == 1);

    // Verify unlink_shm=false leaves the shm entry intact (lead cleanup path) while still unmapping.
    int fd3 = ::shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd3 >= 0);
    CHECK(::ftruncate(fd3, (off_t) sz) == 0);
    void* p3 = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd3, 0);
    ::close(fd3);
    CHECK(p3 != MAP_FAILED);
    base = (uint8_t*) p3;
    bytes = sz;
    registered = false;
    rh_unmap_shm(base, bytes, registered, shm_name, false, [&](void*) { ++unreg_calls; });
    CHECK(base == nullptr && bytes == 0 && unreg_calls == 1);
    int fd4 = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
    CHECK(fd4 >= 0);
    ::close(fd4);
    ::shm_unlink(shm_name.c_str());
#endif

    std::printf("ds4_rhelper_shm_test: ok\n");
    return 0;
}
