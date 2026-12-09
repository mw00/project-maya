// Project Maya - qwen4moe
//
// test_steer_dev_sycl.cpp - the refusal-direction tests of tests/qwen4moe/gpu/test_steer_dev.cpp through the SYCL
// q4_dev_ops (src/qwen4moe/sycl/q4s_elem.cpp q4s_steer, sycl/q4s_backend.cpp), on the device ONEAPI_DEVICE_SELECTOR
// picks (the OpenCL CPU device, ONEAPI_DEVICE_SELECTOR=opencl:cpu, without an Intel GPU), at the sub-group width of
// the build (-DQ4_SYCL_SG=16 or 32): the same cases and bars. Build with icpx -fsycl -fno-fast-math -ffp-contract=off
// and link q4_core; run from the repository root.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_steer_dev_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_steer_dev.cpp"
