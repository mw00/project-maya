// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_selftest.metal - the Metal entry points of the self-test body gpu/q4k_selftest.h (package G0 of
// docs/qwen4moe/GPU_DESIGN.md), the twin of gpu/q4g_selftest.cu and sycl/q4s_selftest.cpp: q4m_selftest_64, _128,
// _256 and _512. The launcher passes the q4a_selftest struct at buffer 0 and q4k_selftest_lds_bytes(NT) bytes of
// threadgroup memory at index 0, and dispatches n_groups work-groups of exactly NT threads.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4a_selftest.h"
#include "../gpu/q4k_selftest.h"

#define Q4M_SELFTEST(NT)                                                                                    \
    [[kernel, max_total_threads_per_threadgroup(NT)]] void q4m_selftest_##NT(                                \
        device const q4a_selftest & a [[buffer(0)]], threadgroup unsigned char * lds [[threadgroup(0)]],     \
        Q4M_ITEM_ARGS) {                                                                                     \
        q4k_selftest<NT>(Q4M_ITEM, a.x, a.tf, a.ti, a.gf, a.gi, a.info, lds);                                \
    }

Q4M_SELFTEST(64)
Q4M_SELFTEST(128)
Q4M_SELFTEST(256)
Q4M_SELFTEST(512)
