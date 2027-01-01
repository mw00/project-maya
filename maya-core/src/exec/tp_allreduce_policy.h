// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include <cstdint>
#include <string_view>

namespace maya::exec {

enum class TpAllReduceTransport : uint8_t {
    Auto          = 0,  // Probe full P2P -> p2p-bf16-direct, else host-bf16 (or p2p-bf16-copy if requested)
    P2pBf16Direct = 1,  // 1-hop P2P BF16 direct read in symmetric reduce kernel
    P2pBf16Copy   = 2,  // Async P2P BF16 copy staging + local symmetric reduce
    HostBf16      = 3,  // Pinned host BF16 gather -> fixed-order FP32 sum -> H2D broadcast
    ExactFp64     = 4,  // Deterministic FP64 host all-reduce (--repeatable)
};

inline TpAllReduceTransport tp_allreduce_mode(std::string_view name) {
    if (name.empty() || name == "auto") return TpAllReduceTransport::Auto;
    if (name == "direct" || name == "p2p-bf16-direct" || name == "p2p_direct") {
        return TpAllReduceTransport::P2pBf16Direct;
    }
    if (name == "copy" || name == "p2p-bf16-copy" || name == "p2p_copy") {
        return TpAllReduceTransport::P2pBf16Copy;
    }
    if (name == "host" || name == "host-bf16" || name == "host_bf16") {
        return TpAllReduceTransport::HostBf16;
    }
    if (name == "fp64" || name == "host-fp64" || name == "repeatable" || name == "exact" || name == "exact-fp64") {
        return TpAllReduceTransport::ExactFp64;
    }
    return TpAllReduceTransport::Auto;
}

// Peer-off still permits exact host sums.
// The mode environment only supplies a preference when the caller asked for Auto.
inline TpAllReduceTransport resolve_tp_allreduce_transport(TpAllReduceTransport requested, bool repeatable,
                                                          const char *peer, const char *mode) {
    using T = TpAllReduceTransport;
    if (repeatable) return T::ExactFp64;
    if (requested == T::Auto && mode) requested = tp_allreduce_mode(mode);
    if (requested == T::ExactFp64) return requested;
    const std::string_view access = peer ? peer : "";
    return access == "0" || access == "off" ? T::HostBf16 : requested;
}

}  // namespace maya::exec
