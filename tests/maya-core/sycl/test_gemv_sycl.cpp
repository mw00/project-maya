// Project Maya - qwen4moe
//
// test_gemv_sycl.cpp - the GEMV tests of tests/maya-core/gpu/test_gemv.cpp through the SYCL launchers
// (maya-core/sycl/q4s_gemv.cpp), on the device ONEAPI_DEVICE_SELECTOR picks (the OpenCL CPU device,
// ONEAPI_DEVICE_SELECTOR=opencl:cpu, without an Intel GPU), at the sub-group width of the build (-DQ4_SYCL_SG=16 or
// 32): the same cases and the same bars (docs/maya-core/GPU_DESIGN.md 7.4), so SYCL, the emulation and the CPU agree
// bit for bit on the canonical path before any GPU runs. Build with icpx -fsycl -fno-fast-math -ffp-contract=off and
// link q4_core.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_gemv_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_gemv.cpp"
