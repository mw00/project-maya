#pragma once
// engine/include/strata/core/r9700_q4_pf.hpp
// R9700 (gfx1201, discrete, >= 30 GiB VRAM) Qwen4 prefill switch & card guard.
// Umbrella (resolved once for the whole main engine by r9700_q4_resolve, strata/core/r9700_q4.hpp):
//   unset = exact on a validated R9700 (default), =0 off, =1 fast, =1 + STRATA_R9700_Q4_EXACT=1 exact.
// Sub-switches: STRATA_R9700_Q4_PF_*

#include <cstdlib>
#include <cstring>

#include "strata/core/r9700_q4.hpp"

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace strata::core {

// 0 = off, 1 = exact, 2 = fast (the same request as r9700_q4.hpp and r9700_q4_draft.hpp)
inline int r9700_pf_env_mode() { return r9700_q4_request().mode; }

inline bool r9700_pf_sub(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return v[0] != '0';
}

inline int r9700_pf_sub_int(const char* name, int def_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::atoi(v);
}

inline bool r9700_pf_device_ok(int dev = -1) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    static int cache[64] = {};   // 0=unknown, 1=R9700 gfx1201 >=30GiB, 2=no
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    }
    if (dev < 0 || dev >= 64) return false;
    int st = cache[dev];
    if (st == 0) {
        hipDeviceProp_t p{};
        bool ok = false;
        if (hipGetDeviceProperties(&p, dev) == hipSuccess) {
            const char* colon = std::strchr(p.gcnArchName, ':');
            const size_t alen = colon ? static_cast<size_t>(colon - p.gcnArchName) : std::strlen(p.gcnArchName);
            const bool is_g1201 = (alen == 7 && std::strncmp(p.gcnArchName, "gfx1201", 7) == 0);
            const bool is_disc = (p.integrated == 0);
            const bool is_32g = (p.totalGlobalMem >= (size_t(30) << 30));
            const bool is_64cu = (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
            ok = is_g1201 && is_disc && is_32g && is_64cu;
        } else {
            (void) hipGetLastError();
        }
        st = ok ? 1 : 2;
        cache[dev] = st;
    }
    return st == 1;
#else
    (void) dev;
    return false;
#endif
}

inline int r9700_pf_mode(int dev = -1) {
    const int env = r9700_pf_env_mode();
    if (env == 0) return 0;
    return r9700_pf_device_ok(dev) ? env : 0;
}

inline bool r9700_pf_active(int dev = -1) { return r9700_pf_mode(dev) != 0; }
inline bool r9700_pf_fast(int dev = -1) { return r9700_pf_mode(dev) == 2; }
inline bool r9700_pf_exact(int dev = -1) { return r9700_pf_mode(dev) == 1; }

}  // namespace strata::core
