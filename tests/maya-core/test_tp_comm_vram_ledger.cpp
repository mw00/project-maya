// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
#include "src/exec/tp_comm_vram_policy.h"

#include <cstdint>
#include <initializer_list>
#include <iostream>

namespace {

using maya::exec::tp_comm_bool;

// Wire values from transport_to_a2a_mode. ExactFp64 bypasses the native communicator.
constexpr uint8_t Auto = 0, P2pBf16Direct = 1, P2pBf16Copy = 2, HostBf16 = 3, ExactFp64 = 4;
constexpr uint64_t fault = 4;  // d_fault_winner. The fault records themselves live on the host.
int failures = 0;

struct Comm {
    uint64_t n;
    uint64_t capacity;
    bool cuda;
    bool full_p2p = true;
    bool rank_zero = false;
    maya::exec::TpCommVramOptions opt{};

    void check(uint8_t mode, uint64_t expected, int line) const {
        const auto actual = maya::exec::estimate_tp_comm_per_dev_bytes(
            n, capacity, mode, full_p2p, cuda, rank_zero, opt);
        if (actual == expected) return;
        ++failures;
        std::cerr << "line " << line << " n=" << n << " capacity=" << capacity << " mode=" << unsigned(mode)
                  << " cuda=" << cuda << " full_p2p=" << full_p2p << " rank_zero=" << rank_zero
                  << " expected " << expected << " bytes, got " << actual << '\n';
    }
};

#define CHECK_BYTES(comm, mode, expected) (comm).check((mode), (expected), __LINE__)

void transport_matrix() {
    // 65,537 floats require 65,540 BF16 slots but exactly 65,537 FP32 slots.
    constexpr uint64_t bf16 = 131080, unpack = 262148;
    constexpr uint64_t staging = bf16 + unpack;
    for (bool cuda : {false, true}) {
        for (uint64_t n : {1u, 2u, 3u, 4u, 5u, 8u}) {
            Comm c{n, 65537, cuda};
            const uint64_t direct = n == 1 ? 0 : fault + 2 * n * bf16;
            const uint64_t copy = n == 1 ? 0 : fault + n * bf16;
            const uint64_t host = n == 1 ? 0 : fault + bf16 + staging;
            const bool default_dma = n == 5 || n == 8 || (cuda && (n == 3 || n == 4));
            const uint64_t staged = direct + (default_dma ? staging : 0);

            CHECK_BYTES(c, P2pBf16Direct, direct);
            c.opt.multi_numa = true;
            CHECK_BYTES(c, P2pBf16Direct, staged);
            CHECK_BYTES(c, Auto, staged);
            CHECK_BYTES(c, P2pBf16Copy, copy);
            CHECK_BYTES(c, HostBf16, host);
            CHECK_BYTES(c, ExactFp64, 0);

            c.opt.large_dma = tp_comm_bool("1");
            CHECK_BYTES(c, P2pBf16Direct, n == 1 ? 0 : direct + staging);
            CHECK_BYTES(c, P2pBf16Copy, copy);
            c.opt.multi_numa = false;
            CHECK_BYTES(c, P2pBf16Direct, direct);

            c.opt.multi_numa = true;
            c.opt.large_dma = tp_comm_bool("off");
            CHECK_BYTES(c, P2pBf16Direct, direct);
            CHECK_BYTES(c, HostBf16, host);
            c.full_p2p = false;
            CHECK_BYTES(c, Auto, host);
            CHECK_BYTES(c, P2pBf16Direct, host);
            CHECK_BYTES(c, P2pBf16Copy, copy);  // Copy viability is independent of direct peer reads.
        }
    }
}

void dma_overrides() {
    // Inject the env text without modifying the process environment.
    for (bool cuda : {false, true}) {
        for (uint64_t n : {3u, 4u}) {
            Comm c{n, 65536, cuda};
            c.opt.multi_numa = true;
            const uint64_t base = fault + n * 262144;
            const uint64_t staged = base + 393216;
            for (const char *value : {"0", "off", "OFF", "No", "fAlSe"}) {
                c.opt.large_dma = tp_comm_bool(value);
                CHECK_BYTES(c, P2pBf16Direct, base);
            }
            for (const char *value : {"1", "On", "YES", "tRuE"}) {
                c.opt.large_dma = tp_comm_bool(value);
                CHECK_BYTES(c, P2pBf16Direct, staged);
            }
            for (const char *value : {"", "invalid", "0 ", " 1", "01", "of", "onward"}) {
                c.opt.large_dma = tp_comm_bool(value);
                CHECK_BYTES(c, P2pBf16Direct, cuda ? staged : base);
            }
            c.opt.large_dma = tp_comm_bool(nullptr);
            CHECK_BYTES(c, P2pBf16Direct, cuda ? staged : base);
            c.capacity = 65535;  // same padded stride, still below the allocation threshold
            c.opt.large_dma = tp_comm_bool("1");
            CHECK_BYTES(c, P2pBf16Direct, base);
        }
    }
}

void size_boundaries() {
    // Constructor threshold 65,536 precedes the 98,304 live dispatch threshold.
    struct Example {
        uint64_t floats, direct, host, copy;
    };
    constexpr Example examples[] = {
        {0, 0, 0, 0}, {1, 52, 24, 28}, {4, 52, 36, 28}, {5, 100, 56, 52},
        {16384, 196612, 131076, 98308},  // no eager RS/AG charge
        {65535, 786436, 524288, 393220}, {65536, 1179652, 524292, 393220},
        {65537, 1179712, 524312, 393244}, {98303, 1769472, 786432, 589828},
        {98304, 1769476, 786436, 589828}, {98305, 1769536, 786456, 589852},
    };
    for (const auto &e : examples) {
        Comm c{3, e.floats, true};
        c.opt.multi_numa = true;
        CHECK_BYTES(c, P2pBf16Direct, e.direct);
        CHECK_BYTES(c, HostBf16, e.host);
        CHECK_BYTES(c, P2pBf16Copy, e.copy);
    }
}

void optional_banks() {
    // Rank 0 owns a pair of 1,024-byte vote/ack rings and a 128-byte decision ring per commit.
    constexpr uint64_t coordinator = 2176;
    for (bool root : {false, true}) {
        Comm c{3, 4097, true};
        c.rank_zero = root;
        const uint64_t base = 49204;
        const uint64_t extra = root ? coordinator : 0;
        const uint64_t sync = 1049856 + extra;
        const uint64_t fast = 328064 + 2 * extra;
        const uint64_t barrier = 127332 + extra;  // 4,097 rounded to an 8-element stride of 4,104
        c.opt.device_sync = true;
        CHECK_BYTES(c, P2pBf16Direct, base + sync);
        c.opt.device_sync = false;
        c.opt.fast_1k = true;
        CHECK_BYTES(c, P2pBf16Direct, base + fast);
        c.opt.fast_1k = false;
        c.opt.graph_barrier = true;
        CHECK_BYTES(c, P2pBf16Direct, base + barrier);
        c.capacity = 1;
        CHECK_BYTES(c, P2pBf16Direct, 52 + 127108 + extra);
        c.capacity = 65536;
        CHECK_BYTES(c, P2pBf16Direct, 786436 + 929924 + extra);
        c.opt.device_sync = true;
        c.opt.fast_1k = true;
        c.opt.multi_numa = true;
        CHECK_BYTES(c, Auto, 1179652 + sync + fast + 929924 + extra);
        c.cuda = false;
        CHECK_BYTES(c, P2pBf16Direct, 786436 + sync + fast);
        CHECK_BYTES(c, HostBf16, 524292);
        CHECK_BYTES(c, P2pBf16Copy, 393220);
        c.full_p2p = false;
        CHECK_BYTES(c, Auto, 524292);
    }
}

void saturation() {
    Comm c{8, UINT64_MAX, true};
    c.opt.multi_numa = true;
    CHECK_BYTES(c, P2pBf16Direct, UINT64_MAX);  // align4 overflow
    CHECK_BYTES(c, HostBf16, UINT64_MAX);
    CHECK_BYTES(c, ExactFp64, 0);
    c.capacity = UINT64_MAX - 3;
    CHECK_BYTES(c, P2pBf16Copy, UINT64_MAX);  // stride times two overflows
    c.capacity = uint64_t{1} << 61;
    CHECK_BYTES(c, HostBf16, UINT64_MAX);  // both BF16 allocations and FP32 stage fit separately
    CHECK_BYTES(c, P2pBf16Direct, UINT64_MAX);
    c.capacity = uint64_t{1} << 59;
    CHECK_BYTES(c, P2pBf16Copy, (uint64_t{1} << 63) + fault);
    CHECK_BYTES(c, P2pBf16Direct, UINT64_MAX);
    c.capacity -= 4;
    c.opt.multi_numa = false;
    CHECK_BYTES(c, P2pBf16Direct, UINT64_MAX - 123);  // 32 * (2^59 - 4) + 4
    c.opt.device_sync = true;
    CHECK_BYTES(c, P2pBf16Direct, UINT64_MAX);  // only the optional bank overflows the sum
    c.n = UINT64_MAX;
    c.capacity = 1;
    CHECK_BYTES(c, P2pBf16Copy, UINT64_MAX);
    c.n = 1;
    c.capacity = UINT64_MAX;
    CHECK_BYTES(c, Auto, 0);
    c.n = 0;
    CHECK_BYTES(c, HostBf16, 0);
}

#undef CHECK_BYTES
}  // namespace

int main() {
    transport_matrix();
    dma_overrides();
    size_boundaries();
    optional_banks();
    saturation();
    return failures == 0 ? 0 : 1;
}
