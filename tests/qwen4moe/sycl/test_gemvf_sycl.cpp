// Project Maya - qwen4moe
//
// test_gemvf_sycl.cpp - the fast GEMV tests of tests/qwen4moe/gpu/test_gemvf.cpp through the SYCL launchers
// (src/qwen4moe/sycl/q4s_gemvf.cpp), on the device ONEAPI_DEVICE_SELECTOR picks (opencl:cpu without an Intel GPU), at
// the sub-group width of the build (-DQ4_SYCL_SG=16 or 32): the same cases, bars and recorded result hash as the
// emulation. Build with icpx -fsycl -fno-fast-math -ffp-contract=off and link q4_core.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_gemvf_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_gemvf.cpp"
