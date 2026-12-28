// src/ds4/ds4_rhelper_shm.hpp - shared-memory teardown and error formatting for ds4_rhelper.inc (#2050).
// Pure host logic so it compiles and unit-tests on all platforms without CUDA/HIP.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace maya::ds4 {

inline std::string rh_register_error_msg(const char* cuda_err) {
    std::string msg = "a helper in another engine: registering its shared memory with the GPU";
    if (cuda_err != nullptr && *cuda_err != '\0') {
        msg += ": ";
        msg += cuda_err;
    }
    return msg;
}

template <class UnregisterFn>
inline void rh_unmap_shm(uint8_t*& base, size_t& bytes, bool& registered, const std::string& name, bool unlink_shm,
                         UnregisterFn&& unregister_fn) {
#ifdef _WIN32
    (void) base;
    (void) bytes;
    (void) registered;
    (void) name;
    (void) unlink_shm;
    (void) unregister_fn;
#else
    if (base != nullptr) {
        if (registered) {
            unregister_fn(base);
            registered = false;
        }
        if (bytes > 0) (void) ::munmap(base, bytes);
        base = nullptr;
    }
    bytes = 0;
    if (unlink_shm && !name.empty()) (void) ::shm_unlink(name.c_str());
#endif
}

}  // namespace maya::ds4
