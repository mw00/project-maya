// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_ctx.metal - the Metal context's own kernels (metal/q4m_ctx.h): a copy and a fill of n bytes on a queue, so that
// they are ordered with the kernels around them by the encoder's barriers. 16 bytes a thread where both ends allow
// it, else bytes; a grid-stride loop over the launch's work-groups.

#include "q4_metal.h"
#include "q4m_args.h"

[[kernel, max_total_threads_per_threadgroup(q4m_bytes_nt)]] void q4m_copy(device const uchar * raw [[buffer(0)]],
                                                                          uint i [[thread_position_in_grid]],
                                                                          uint n_threads [[threads_per_grid]]) {
    const device q4m_copy_args & a = *reinterpret_cast<const device q4m_copy_args *>(raw);
    uint8_t *                    d = a.dst;
    const uint8_t *              s = a.src;
    if ((((ulong) d | (ulong) s) & 15) == 0) {
        const ulong n16 = a.n >> 4;
        for (ulong k = i; k < n16; k += n_threads) {
            reinterpret_cast<uint4 *>(d)[k] = reinterpret_cast<const uint4 *>(s)[k];
        }
        for (ulong k = (n16 << 4) + i; k < a.n; k += n_threads) {
            d[k] = s[k];
        }
    } else {
        for (ulong k = i; k < a.n; k += n_threads) {
            d[k] = s[k];
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(q4m_bytes_nt)]] void q4m_fill(device const uchar * raw [[buffer(0)]],
                                                                          uint i [[thread_position_in_grid]],
                                                                          uint n_threads [[threads_per_grid]]) {
    const device q4m_fill_args & a = *reinterpret_cast<const device q4m_fill_args *>(raw);
    uint8_t *                    d = a.dst;
    const uchar                  b = (uchar) a.byte;
    if ((((ulong) d) & 15) == 0) {
        const uint4 v   = uint4(b * 0x01010101u);
        const ulong n16 = a.n >> 4;
        for (ulong k = i; k < n16; k += n_threads) {
            reinterpret_cast<uint4 *>(d)[k] = v;
        }
        for (ulong k = (n16 << 4) + i; k < a.n; k += n_threads) {
            d[k] = b;
        }
    } else {
        for (ulong k = i; k < a.n; k += n_threads) {
            d[k] = b;
        }
    }
}
