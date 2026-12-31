// Project Maya - qwen4moe
//
// test_attn_sycl.cpp - the tests of tests/maya-core/gpu/test_attn.cpp through the SYCL launchers (sycl/q4s_attn.cpp,
// sycl/q4s_qsa.cpp) on the device ONEAPI_DEVICE_SELECTOR picks (opencl:cpu without an Intel GPU), at the sub-group
// width of the build (-DQ4_SYCL_SG=16 or 32): the same cases and bars (docs/maya-core/GPU_DESIGN.md 7.4).

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_attn_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_attn.cpp"
