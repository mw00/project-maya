// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// metal/q4m_args.h - the argument structs of the Metal context's own kernels (metal/q4m_ctx.metal): copies and fills
// on a queue (metal/q4m_ctx.h). Plain structs, read by the host compiler and the Metal compiler.
#pragma once

#if !defined(__METAL_VERSION__)
#    include <cstdint>
#endif

constexpr int q4m_bytes_nt = 256;  // the work-group size of the copy and fill kernels

struct q4m_copy_args {
    uint8_t *       dst = nullptr;  // GPU addresses
    const uint8_t * src = nullptr;
    uint64_t        n   = 0;  // bytes
};

struct q4m_fill_args {
    uint8_t * dst  = nullptr;
    uint64_t  n    = 0;
    uint32_t  byte = 0;
};
