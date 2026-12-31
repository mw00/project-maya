// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// test_selftest_metal.cpp - G0's self-test (tests/qwen4moe/gpu/test_selftest.cpp: the sub-group machinery, group-local
// memory, atomics, conversions and int8 dots of gpu/q4_gpu.h against a scalar model) on the Mac's GPU, through the
// Metal backend's launcher (tests/qwen4moe/metal/q4t_metal.h): tf[0..2], ti, gf and gi bit for bit, tf[3] (the math
// wrappers) within 2^-20 of the sum of its terms' magnitudes, info[0] 32. Run from anywhere.

#define Q4_TEST_METAL 1
#define Q4_GPU_EMU 1
#define Q4_EMU_WARP 32
#include "../gpu/test_selftest.cpp"
