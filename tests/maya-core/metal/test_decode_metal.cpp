// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// test_decode_metal.cpp - the kernel tests of tests/qwen4moe/gpu/test_decode.cpp on the Mac's GPU, through the Metal backend's
// launchers (tests/qwen4moe/metal/q4t_metal.h): the host side compiles as the emulation at width 32, the kernels run
// on Metal against the same CPU twins and bars. Run from the repository root.

#define Q4_TEST_METAL 1
#define Q4_GPU_EMU 1
#define Q4_EMU_WARP 32
#include "../gpu/test_decode.cpp"
