// Project Maya - qwen4moe
//
// metal/q4m_args.h - the argument structs of the Metal context's own kernels (metal/q4m_ctx.metal): copies and fills
// on a queue (metal/q4m_ctx.h); and of the Metal backend's fused hc_combine and norm (metal/q4m_norm.metal). Plain
// structs, read by the host compiler and the Metal compiler.
#pragma once

#if !defined(__METAL_VERSION__)
#    include <cstdint>
#endif

#include "../gpu/q4a_hc.h"
#include "../gpu/q4a_norm.h"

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

// q4m_hc_combine_norm (metal/q4m_launch.h): the combine of c, then the norm n of the rows it wrote
struct q4m_hc_norm_args {
    q4a_hc_combine c;
    q4a_norm       n;
};
