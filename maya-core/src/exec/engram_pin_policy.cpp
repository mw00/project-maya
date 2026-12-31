// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// engram_pin_policy.cpp - #1931 MAYA_DS4_ENGRAM_PIN_THREADS policy & parallel
// Engram table prefaulting / cache warming bounded cleanly to physical cores.

#include "engram_pin_policy.h"

#include "include/maya/side_table.h"
#include "q4_threads.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace maya::exec {

namespace {

constexpr int k_engram_pin_unset = -1;
constexpr int k_engram_pin_auto  = -2;

bool eq_ci_span(const char * b, size_t n, const char * lit) noexcept {
    size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i) {
        const unsigned char a = static_cast<unsigned char>(b[i]);
        const unsigned char c = static_cast<unsigned char>(lit[i]);
        if (std::tolower(a) != std::tolower(c)) {
            return false;
        }
    }
    return i == n && lit[i] == '\0';
}

}  // namespace

int parse_engram_pin_threads_value(const char * val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return k_engram_pin_unset;
    }
    const char * b = val;
    while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) {
        ++b;
    }
    const char * e = b;
    while (*e != '\0') {
        ++e;
    }
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) {
        --e;
    }
    const size_t n = static_cast<size_t>(e - b);
    if (n == 0u) {
        return k_engram_pin_unset;
    }
    if (eq_ci_span(b, n, "0") || eq_ci_span(b, n, "off") || eq_ci_span(b, n, "false") || eq_ci_span(b, n, "no")) {
        return 0;
    }
    if (eq_ci_span(b, n, "auto")) {
        return k_engram_pin_auto;
    }
    char buf[32];
    if (n >= sizeof(buf)) {
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        buf[i] = b[i];
    }
    buf[n] = '\0';
    char *     end = nullptr;
    const long v   = std::strtol(buf, &end, 10);
    if (end == buf || *end != '\0' || v <= 0) {
        return 0;
    }
    return v > 4096L ? 4096 : static_cast<int>(v);
}

EngramPinPolicy resolve_engram_pin_policy(const char * env_val, int physical_cores, int max_cap) noexcept {
    EngramPinPolicy pol{};
    const int       phys   = std::max(1, physical_cores);
    const int       cap    = std::min(phys, std::max(1, max_cap));
    const int       parsed = parse_engram_pin_threads_value(env_val);

    if (parsed == k_engram_pin_unset || parsed == 0) {
        pol.requested_threads = (parsed == 0) ? 0 : -1;
        pol.effective_threads = 0;
        pol.enabled           = false;
        return pol;
    }
    if (parsed == k_engram_pin_auto) {
        pol.requested_threads = -1;
        pol.effective_threads = std::min(cap, 8);
        pol.enabled           = pol.effective_threads > 0;
        return pol;
    }
    pol.requested_threads = parsed;
    pol.effective_threads = std::clamp(parsed, 1, cap);
    pol.enabled           = pol.effective_threads > 0;
    return pol;
}

EngramPinPolicy resolve_engram_pin_policy_from_env(int max_cap) noexcept {
    const char * ev   = std::getenv("MAYA_DS4_ENGRAM_PIN_THREADS");
    const int    phys = q4::physical_core_count();
    return resolve_engram_pin_policy(ev, phys, max_cap);
}

EngramPrefaultStats prefault_engram_bytes(const uint8_t * data, size_t bytes, int n_threads, size_t page_bytes) {
    EngramPrefaultStats stats{};
    if (data == nullptr || bytes == 0u || n_threads <= 0) {
        return stats;
    }
    const size_t step    = page_bytes == 0u ? 4096u : page_bytes;
    const size_t n_pages = (bytes + step - 1u) / step;
    const int    workers = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_threads), n_pages));
    stats.bytes_touched  = bytes;
    stats.pages_touched  = n_pages;
    stats.threads_used   = workers;

    std::vector<uint64_t> partial(static_cast<size_t>(workers), 0u);
    auto                  touch_range = [&](int tid, size_t p0, size_t p1) {
        uint64_t acc = 0u;
        for (size_t p = p0; p < p1; ++p) {
            const size_t           off = p * step;
            const volatile uint8_t b   = data[off];
            acc += static_cast<uint64_t>(b);
        }
        partial[static_cast<size_t>(tid)] = acc;
    };

    if (workers <= 1) {
        touch_range(0, 0, n_pages);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(workers - 1));
        for (int t = 1; t < workers; ++t) {
            const size_t p0 = (n_pages * static_cast<size_t>(t)) / static_cast<size_t>(workers);
            const size_t p1 = (n_pages * static_cast<size_t>(t + 1)) / static_cast<size_t>(workers);
            ths.emplace_back(touch_range, t, p0, p1);
        }
        const size_t p1_0 = n_pages / static_cast<size_t>(workers);
        touch_range(0, 0, p1_0);
        for (auto & th : ths) {
            th.join();
        }
    }

    uint64_t sum = 0u;
    for (uint64_t v : partial) {
        sum += v;
    }
    stats.checksum = sum;
    return stats;
}

EngramPrefaultStats prefault_engram_reader(maya::side::Reader & reader, int n_threads, uint64_t max_rows) {
    EngramPrefaultStats stats{};
    if (n_threads <= 0) {
        return stats;
    }
    const uint64_t cap = reader.capacity();
    if (cap == 0u) {
        return stats;
    }
    uint64_t target = std::min(reader.table().rows, cap);
    if (max_rows > 0u) {
        target = std::min(target, max_rows);
    }
    if (target == 0u) {
        return stats;
    }

    // Batch prefetch in deterministic row-id order; parallel batch preparation when n_threads > 1.
    constexpr uint64_t     k_chunk = 256u;
    std::vector<uint32_t>  ids(static_cast<size_t>(target));
    const int              workers = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(n_threads), target));
    if (workers <= 1) {
        for (uint64_t i = 0; i < target; ++i) {
            ids[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
    } else {
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(workers - 1));
        for (int t = 1; t < workers; ++t) {
            const uint64_t r0 = (target * static_cast<uint64_t>(t)) / static_cast<uint64_t>(workers);
            const uint64_t r1 = (target * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(workers);
            ths.emplace_back([&, r0, r1]() {
                for (uint64_t i = r0; i < r1; ++i) {
                    ids[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
                }
            });
        }
        const uint64_t r1_0 = target / static_cast<uint64_t>(workers);
        for (uint64_t i = 0; i < r1_0; ++i) {
            ids[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
        for (auto & th : ths) {
            th.join();
        }
    }

    for (uint64_t off = 0; off < target; off += k_chunk) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(k_chunk, target - off));
        reader.prefetch(ids.data() + off, n);
    }
    stats.rows_warmed   = target;
    stats.bytes_touched = static_cast<size_t>(target) * static_cast<size_t>(reader.table().encoded);
    stats.pages_touched = (stats.bytes_touched + 4095u) / 4096u;
    stats.threads_used  = workers;
    return stats;
}

}  // namespace maya::exec
