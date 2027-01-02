// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "gpu/q4g_tp_allreduce.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace maya::exec {

// Match q4g_tp_parse_bool_env. Missing or unrecognized values use the backend default.
inline std::optional<bool> tp_comm_bool(const char *value) noexcept {
    if (!value || !*value) return std::nullopt;
    const auto matches = [value](const char *word) noexcept {
        const char *p = value;
        while (*p && *word) {
            const char c = *p++;
            if ((c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c) != *word++) return false;
        }
        return !*p && !*word;
    };
    if (matches("1") || matches("on") || matches("yes") || matches("true")) return true;
    if (matches("0") || matches("off") || matches("no") || matches("false")) return false;
    return std::nullopt;
}

struct TpCommVramOptions {
    std::optional<bool> large_dma;
    bool multi_numa    = false;
    bool device_sync   = false;
    bool fast_1k       = false;
    bool graph_barrier = false;

    // Avoid looking up PCI topology when the constructor cannot stage Direct.
    bool dma_candidate(uint64_t n_devs, uint64_t max_floats, uint8_t mode, bool is_cuda_backend) const noexcept {
        using Mode = maya::tp::AllReduceMode;
        const auto transport = static_cast<Mode>(mode);
        return (transport == Mode::Auto || transport == Mode::P2pA2aDirect) && n_devs > 1 &&
               max_floats >= 65536u && large_dma.value_or(n_devs >= (is_cuda_backend ? 3u : 5u));
    }
};

// Constructor allocations in TpA2aCommunicator. Q8 reuses the BF16 banks and
// unpack stage. The two d_rs_recv banks are lazy, allocated on first RS/AG use.
inline uint64_t estimate_tp_comm_per_dev_bytes(uint64_t n_devs, uint64_t max_floats, uint8_t mode,
                                                bool full_p2p, bool is_cuda_backend, bool rank_zero,
                                                const TpCommVramOptions &opt) noexcept {
    using Mode = maya::tp::AllReduceMode;
    // MultiGpuAllReduce::ensure_tp_comm bypasses native creation for ExactFp64 and TP=1.
    if (n_devs <= 1 || !max_floats || mode > static_cast<uint8_t>(Mode::HostSummerBf16)) return 0;
    const auto add = [](uint64_t a, uint64_t b) noexcept { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
    const auto mul = [](uint64_t a, uint64_t b) noexcept { return b && a > UINT64_MAX / b ? UINT64_MAX : a * b; };
    if (max_floats > UINT64_MAX - 3u) return UINT64_MAX;
    const uint64_t stride = (max_floats + 3u) & ~uint64_t{3};
    const uint64_t bf16 = mul(stride, sizeof(uint16_t));
    const auto transport = static_cast<Mode>(mode);
    const bool direct = full_p2p && (transport == Mode::Auto || transport == Mode::P2pA2aDirect);
    const bool copy = transport == Mode::P2pA2aCopy;

    // One send plus n-1 receives for P2P. Only Direct doubles both banks.
    // Reserve the device fault winner, never the host-mapped fault records.
    const uint64_t bank_bytes = direct ? mul(2, bf16) : bf16;
    uint64_t total = add(sizeof(uint32_t), mul(direct || copy ? n_devs : 1u, bank_bytes));
    if ((!direct && !copy) || (opt.multi_numa && opt.dma_candidate(n_devs, max_floats, mode, is_cuda_backend))) {
        // ensure_host_summer_buffers: d_h2d_bf16 is padded, d_unpack_stage is not.
        total = add(total, add(bf16, mul(max_floats, sizeof(float))));
    }
    if (!direct) return total;

    // q4k_tp_allreduce.h constants. Each two-phase commit uses one decision
    // ring per rank, plus votes, coordinator decisions and acknowledgements on rank 0.
    constexpr uint64_t ranks = 8, slots = 16;
    constexpr uint64_t decisions = slots * sizeof(uint64_t);
    constexpr uint64_t votes = ranks * decisions;
    const uint64_t commit = decisions + (rank_zero ? 2 * votes + decisions : 0u);
    if (opt.device_sync) {
        constexpr uint64_t floats = 65536, blocks = 16;
        constexpr uint64_t flags_seq = blocks * (ranks + 1) * sizeof(uint64_t);
        const uint64_t recv = mul(n_devs, 2 * floats * sizeof(uint16_t));
        total = add(total, add(recv, flags_seq + floats * sizeof(float) + commit));
    }
    if (opt.fast_1k) {
        // Both banks have a stage. Reserve device buffers, flags and commit
        // rings even if the optional host mapping later succeeds.
        constexpr uint64_t floats = 16384;
        const uint64_t recv = mul(n_devs, floats * sizeof(uint16_t));
        const uint64_t bank = add(recv, ranks * sizeof(uint64_t) + floats * sizeof(float) + commit);
        total = add(total, mul(2, bank));
    }
    if (is_cuda_backend && opt.graph_barrier) {
        constexpr uint64_t banks = 4, blocks = 16, flag_stride = 16;
        const uint64_t cap = std::clamp<uint64_t>(max_floats, 4096, 32768);
        const uint64_t width = (cap + 7u) & ~uint64_t{7};
        const uint64_t recv = banks * width * sizeof(uint16_t);
        constexpr uint64_t flags = banks * blocks * flag_stride * sizeof(uint32_t);
        const uint64_t local = sizeof(uint32_t) + width * sizeof(float) + commit;
        total = add(total, add(mul(n_devs, recv + flags), local));
    }
    return total;
}

}  // namespace maya::exec
