// The register file a kernel gets on Xe2 (the B70): 128 registers a thread by default, 256 in the large mode at half
// the threads an EU.  The compat layer drops __launch_bounds__ and every launch is a sub-group of 32, so a kernel
// whose values do not fit in 128 spills to memory.  IGC's numbers for maya-ds4's decode kernels (ocloc, bmg, 2026.1.1,
// its own report of each kernel): mv_rows_kernel<Q6_K, NC, R> spills 448 to 9984 bytes a
// thread from one column on (4 columns, 2 rows: 4608), some sparse_attn_packed instances 448 to 2752; mv_kernel,
// gate_up / down (IQ1_S, one entry), q8_mv to 8 columns and top-k do not.
//
// DS4_XE_GRF=1: IGC chooses per kernel (its auto large-GRF mode: 256 registers for a kernel whose 128-register
// allocation would spill or nearly so, 128 for the rest), by adding -ze-intel-enable-auto-large-GRF-mode to
// SYCL_PROGRAM_APPEND_COMPILE_OPTIONS before the first program is built (an option already there that names the
// register file is left as it is).  Default off, every kernel at 128 as before: measured on a plain token (one B70,
// MAYA_SYCL_PROF=2) mv_rows_kernel<Q6_K, 1, 2> at 256 is slower (4.84 -> 5.29 ms a token; half the threads an EU),
// and the window path's mv_kernel does not spill.  Included by ds4_gguf.cu (Intel).
#pragma once
#include <cstdlib>
#include <string>

namespace maya::sycl_compat::ds4 {

inline bool xe_grf_start() {
    const char* e = std::getenv("DS4_XE_GRF");
    if (e == nullptr || std::atoi(e) == 0) return false;
    const char* o = std::getenv("SYCL_PROGRAM_APPEND_COMPILE_OPTIONS");
    std::string s = o != nullptr ? o : "";
    if (s.find("GRF") != std::string::npos || s.find("register-file") != std::string::npos) return true;
    s += s.empty() ? "" : " ";
    s += "-ze-intel-enable-auto-large-GRF-mode";
    setenv("SYCL_PROGRAM_APPEND_COMPILE_OPTIONS", s.c_str(), 1);
    return true;
}
// (once a program, at its start: the SYCL runtime reads the variable when it builds a program, at the first launch)
inline const bool xe_grf_on = xe_grf_start();

}  // namespace maya::sycl_compat::ds4
