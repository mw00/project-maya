// Project Maya - qwen4moe
//
// test_layer_sycl.cpp - the proof kernels of the portability layer through SYCL (docs/maya-core/GPU_DESIGN.md, 7.4):
// the cases of tests/maya-core/gpu/test_layer.cpp, launched by q4t::launch's SYCL half (q4_test_util.h) on the device
// that ONEAPI_DEVICE_SELECTOR picks (tools/qwen4/gpu_emu_tests.sh runs it on the OpenCL CPU device), built with
// icpx -fsycl -DQ4_SYCL_SG=16 and =32. Class B against q4_canon.h and the host, so SYCL, the emulation and the CPU
// agree bit for bit before any GPU runs; layer_probe also runs q4s_probe (the width and the lane order).
//
// Flags (tools/qwen4/SYCL_TOOLCHAIN.md): -fno-fast-math -ffp-contract=off, and -foffload-fp32-prec-div
// -foffload-fp32-prec-sqrt (layer_fp checks the quotients and square roots bit for bit).

#include "../gpu/test_layer.cpp"
