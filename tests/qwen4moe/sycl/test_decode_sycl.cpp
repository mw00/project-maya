// Project Maya - qwen4moe
//
// test_decode_sycl.cpp - the decoder and weight-plan tests of tests/qwen4moe/gpu/test_decode.cpp through the SYCL
// launchers (src/qwen4moe/sycl/q4s_decode.cpp), on the device ONEAPI_DEVICE_SELECTOR picks (the OpenCL CPU device,
// ONEAPI_DEVICE_SELECTOR=opencl:cpu, without an Intel GPU), at the sub-group width of the build (-DQ4_SYCL_SG=16 or
// 32): the same cases and the same bars (docs/qwen4moe/GPU_DESIGN.md 7.4), so SYCL, the emulation and the CPU agree
// bit for bit before any GPU runs. Build with icpx -fsycl -fno-fast-math -ffp-contract=off and link q4_core.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_decode_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_decode.cpp"
