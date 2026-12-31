// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_sizes.metal - q4m_sizes: the size and alignment of every struct of metal/q4m_structs.h under the Metal
// compiler, two uints a struct in list order (one thread).

#include "q4_metal.h"
#include "q4m_structs.h"

kernel void q4m_sizes(device uint * out [[buffer(0)]]) {
    uint k = 0;
#define Q4M_SIZE(S)                   \
    out[k++] = (uint) sizeof(S);      \
    out[k++] = (uint) alignof(S);
    Q4M_STRUCTS(Q4M_SIZE)
#undef Q4M_SIZE
}
