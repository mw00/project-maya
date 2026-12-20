// Host-only calculations shared by the GGUF helper and its placement tests.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace maya::ds4::adapt {

// mem_info has already protected shared RAM and kept any BIOS carve-out. Leave the
// requested reserve and enough space for the helper's stream, tables and prompt stages.
inline size_t pool_bytes(size_t free_bytes, size_t reserve_bytes, size_t scratch_bytes) {
    const size_t margin = std::max({reserve_bytes, scratch_bytes, free_bytes / 20});
    return free_bytes > margin ? (free_bytes - margin) & ~size_t(255) : 0;
}

// Dedicated memory set aside by firmware is already excluded from host free RAM.
// Count the whole pool against RAM when the carve-out cannot be read.
inline size_t host_charge(size_t pool, size_t dedicated, size_t used) {
    const size_t free = dedicated > used ? dedicated - used : 0;
    return pool > free ? pool - free : 0;
}

// A calibration supplies one positive measured rate per lead, in HIP-visible order.
// The last GPU (helper) owns no layers and does not appear in this list.
inline std::vector<double> parse_rates(const char* p, size_t n) {
    std::vector<double> rates;
    if (!p) return rates;
    for (size_t i = 0; i < n; ++i) {
        char* end = nullptr;
        const double x = std::strtod(p, &end);
        if (p == end || !std::isfinite(x) || x <= 0 || *end != (i + 1 == n ? '\0' : ',')) return {};
        rates.push_back(x);
        if (*end) p = end + 1;
    }
    return rates;
}

// Minimise the time of the busiest pipeline stage. Trunk layers are contiguous.
// room excludes the head, drafter and device reserves. A split that cannot place
// every layer with positive room on every lead is not a candidate.
inline std::vector<int> split(const std::vector<double>& rates, const std::vector<double>& room,
                              const std::vector<double>& dense) {
    const size_t n = rates.size(), layers = dense.size();
    if (!n || n > layers || n != room.size()) return {};
    for (size_t i = 0; i < n; ++i)
        if (!(rates[i] > 0 && room[i] > 0 && std::isfinite(rates[i]) && std::isfinite(room[i]))) return {};
    std::vector<double> bytes(layers + 1, 0);
    for (size_t j = 0; j < layers; ++j) {
        if (!(dense[j] > 0 && std::isfinite(dense[j]))) return {};
        bytes[j + 1] = bytes[j] + dense[j];
    }
    std::vector<std::vector<int>> cut(n, std::vector<int>(layers + 1, -1));
    std::vector<double> prev(layers + 1, -1);
    prev[0] = 0;
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> next(layers + 1, -1);
        for (size_t b = i + 1; b <= layers; ++b) {
            for (size_t a = i; a < b; ++a) {
                if (prev[a] < 0 || bytes[b] - bytes[a] >= room[i]) continue;
                const double cost = std::max(prev[a], (double) (b - a) / rates[i]);
                if (next[b] < 0 || cost < next[b]) {
                    next[b] = cost;
                    cut[i][b] = (int) a;
                }
            }
        }
        prev.swap(next);
    }
    if (prev[layers] < 0) return {};
    std::vector<int> counts(n);
    size_t b = layers;
    for (size_t i = n; i-- > 0;) {
        counts[i] = (int) b - cut[i][b];
        b = (size_t) cut[i][b];
    }
    return counts;
}

}  // namespace maya::ds4::adapt
