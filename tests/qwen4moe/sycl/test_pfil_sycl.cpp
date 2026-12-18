// Project Maya - qwen4moe
//
// test_pfil_sycl.cpp - the grouped prompt GEMM tests of tests/qwen4moe/gpu/test_pfil.cpp through the SYCL
// launchers (src/qwen4moe/sycl/q4s_pfil.cpp), on the device ONEAPI_DEVICE_SELECTOR picks, at sub-group width 16
// or 32 (-DQ4_SYCL_SG): the same cases and the same F(2e-3) bar against the canonical grouped GEMM.
// Build with icpx -fsycl -fno-fast-math -ffp-contract=off and link q4_core.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_pfil_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_pfil.cpp"
