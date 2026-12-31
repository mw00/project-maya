// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// test_backend_metal.cpp - the backend tests of tests/qwen4moe/gpu/test_backend.cpp through the Metal q4_dev_ops
// (src/qwen4moe/metal/q4m_backend.cpp, row G12 of docs/qwen4moe/GPU_DESIGN.md section 8) on the Mac's GPU: the same
// models, checks and bars against make_cpu_backend, with F32 KV and the canonical paths. Linked with q4_metal and
// q4_core; run from the repository root. Without an Apple7 GPU under macOS 27 it skips (exit 77).

#define Q4_TEST_METAL 1
#include "../gpu/test_backend.cpp"
