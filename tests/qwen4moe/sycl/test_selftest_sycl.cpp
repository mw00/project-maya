// Project Maya - qwen4moe
//
// test_selftest_sycl.cpp - the self-test tests of tests/qwen4moe/gpu/test_selftest.cpp through the SYCL launcher
// (src/qwen4moe/sycl/q4s_selftest.cpp) and its kernel check (q4s_check_kernel of sycl/q4_sycl.h), on the device
// ONEAPI_DEVICE_SELECTOR picks (the OpenCL CPU device, ONEAPI_DEVICE_SELECTOR=opencl:cpu, without an Intel GPU), at
// the sub-group width of the build (-DQ4_SYCL_SG=16 or 32): the same scalar model, so SYCL and the emulation give
// the same bits (docs/qwen4moe/GPU_DESIGN.md, package G0). Build with icpx -fsycl -fno-fast-math -ffp-contract=off
// and link q4_core.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_selftest_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_selftest.cpp"
