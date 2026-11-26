// include/maya/sycl_math.hpp - the SYCL port's device math: the CUDA intrinsics whose rounding the kernels rely on.
#pragma once
#include <sycl/sycl.hpp>

namespace maya::gpuport {
// CUDA's __fadd_rn and its kin: one IEEE operation, rounded once, never fused with a neighbouring product. maya
// writes them where a sum must round exactly as written (native_qsa_score's `__fadd_rn(__fadd_rn(h[0], h[1]),
// h[2])`, exl3's tile accumulators). A plain `a + b` lets the compiler contract `a + b * c` into one FMA, which
// rounds once instead of twice; the pragma forbids that inside these functions, so the calls can be rewritten
// mechanically.
inline float fadd_rn(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
inline float fsub_rn(float a, float b) {
#pragma clang fp contract(off)
    return a - b;
}
inline float fmul_rn(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}
inline float fdiv_rn(float a, float b) {
#pragma clang fp contract(off)
    return a / b;
}
inline float fmaf_rn(float a, float b, float c) {
    return sycl::fma(a, b, c);              // one rounding, by definition
}

// No clock reaches a SYCL kernel from this compiler release (oneAPI 2026.2 ships no device timestamp header, and
// Strata's %globaltimer replacement reads zeros as well). The two in-kernel stage profilers that call it, glm_fast's
// ROUTE_PROF marks and the verify window's gpu stamps, are inert on this backend: one place to change if that does.
inline long long dev_clock64() {
    return 0;
}
}  // namespace maya::gpuport
