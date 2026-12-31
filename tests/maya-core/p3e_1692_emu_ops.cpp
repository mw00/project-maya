// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
//
// Dedicated compilation unit for the CPU-emulated q4_dev_ops provider used by
// p3e_1692_parallel_mtp_test.cpp so test edits recompile without rebuilding all emulated kernels.

#if defined(Q4_TEST_HAS_EMU)
#include "emulated_provider.h"
#endif
