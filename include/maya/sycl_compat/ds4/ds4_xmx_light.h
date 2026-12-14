// maya-ds4 on Intel Xe2 (Arc Pro B70): the prompt sets' light experts (ds4_iq.cu light_kernel, experts of 16 rows or
// fewer in a chunk) with their int8 dots on the hardware's dp4a.
// The compat layer's __dp4a (include/maya/sycl_compat/intrinsics.hpp) is CUDA's in plain C++: four sign-extended byte
// products added to the accumulator.  IGC does fold it into a dp4a instruction, but only after unpacking both words into
// bytes and packing them again: per dp4a about 15 mov / shr more (measured, IGC's asm of a dp4a loop on the B70:
// 259 mov, 192 shr, 32 dp4a for 32 calls; with the builtin below 16 dp4a and 3 mov for 16; the loop 6.7 times faster,
// every output equal).  IGC's own builtin __builtin_IB_dp4a_ss is that
// instruction alone: the same integer (signed bytes, a 32-bit sum, no saturation), so the light kernels' sums keep
// every bit.  The Intel pass (tools/intel_src_pass.py, LINE_PATCH of ds4_iq.cu) points ds4_iq.cu's dp4 and light_hw here.
#pragma once
#include <sycl/sycl.hpp>

#include <cstdlib>

#define MAYA_DS4_XMX_LIGHT 1

#if defined(__SYCL_DEVICE_ONLY__)
extern "C" SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int c, int a, int b, bool sat) __attribute__((const));
#endif

namespace maya::sycl_compat::ds4 {

// DS4_XMX_LIGHT=0: the light kernels as before (the compat layer's __dp4a); default on
inline bool xmx_light_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XMX_LIGHT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// DS4_XE_DP4A=0: the token and window kernels (ds4_iq.cu mv_kernel, mv_rows_kernel, gate_up_kernel, down_kernel - a
// plain decode step's dense Q6_K GEMVs and IQ1_S experts, a verify window's) as before, on the compat __dp4a; default
// on: their sub_dot on the hardware's dp4a, as the light kernels'.  The same integers, so the same bits.  ds4_iq.cu's
// launch_gu / launch_dn / mv_nc turn to their HW instances by it (ds4_iq.cuh gives other builds false).
inline bool xe_dp4a_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_DP4A");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// CUDA's signed __dp4a: HW the hardware's instruction, else the compat layer's
template <bool HW>
inline int light_dp4a(int a, int b, int c) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (HW) return __builtin_IB_dp4a_ss(c, a, b, false);
#endif
    return __dp4a(a, b, c);
}

}  // namespace maya::sycl_compat::ds4

#define DS4_XE_HW true
#define DS4_XE_DP4A() ::maya::sycl_compat::ds4::xe_dp4a_on()
