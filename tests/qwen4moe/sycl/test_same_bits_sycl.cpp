// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// test_same_bits_sycl.cpp - the cases of tests/qwen4moe/gpu/q4t_same_bits.h through the SYCL q4_dev_ops, on the
// device ONEAPI_DEVICE_SELECTOR picks (the OpenCL CPU device, ONEAPI_DEVICE_SELECTOR=opencl:cpu, without a GPU), at
// the sub-group width of the build (-DQ4_SYCL_SG=16 or 32). Build with icpx -fsycl -fno-fast-math -ffp-contract=off
// and link q4_core; run from the repository root.

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_same_bits_sycl.cpp: compile with icpx -fsycl"
#endif

#include "../gpu/test_same_bits.cpp"
