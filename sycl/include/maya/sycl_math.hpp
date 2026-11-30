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

// A lane sum in the order it is written. The card's compiler (oneAPI 2026.2, bmg-g21) rewrites a floating-point sum
// over an exclusive-or tree of lane exchanges that lies inside one 16-lane half of the sub-group into a tree of
// neighbours: another association, so other last bits, where maya's CPU lane reproduces the written order (ds4's
// lanes_sum<2>, a down row of the IQ experts). A sum calls this after every addition but the last: the tree is then
// no pattern to the compiler, and each exchange is lowered on its own, in registers and in the written order, at the
// written tree's speed. It has to sit after the addition. On an exchange's operand instead the sum is no sum of the
// row: measured on the card, lane 0's value is neither the written tree's nor the neighbours' tree's in any of 1600
// groups. The register is an integer's: a float's is refused.
inline float opaque(float v) {
    int u = sycl::bit_cast<int>(v);
    asm volatile("" : "+r"(u));
    return sycl::bit_cast<float>(u);
}

// No clock reaches a SYCL kernel from this compiler release (oneAPI 2026.2 ships no device timestamp header, and
// Strata's %globaltimer replacement reads zeros as well). The two in-kernel stage profilers that call it, glm_fast's
// ROUTE_PROF marks and the verify window's gpu stamps, are inert on this backend: one place to change if that does.
inline long long dev_clock64() {
    return 0;
}
}  // namespace maya::gpuport
