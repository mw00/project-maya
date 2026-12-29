// Whole-layer admission for HY4_TP_PSTREAM_MAX_GB (host only).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hy4::pstream_cap {

// Decimal GB, down to one byte. Unset, zero and malformed values leave the pool uncapped.
inline std::uint64_t parse_bytes(const char* s) {
    if (!s || *s < '0' || *s > '9') return 0;
    constexpr std::uint64_t gb = 1'000'000'000;
    std::uint64_t whole = 0, fraction = 0;
    while (*s >= '0' && *s <= '9') {
        const unsigned digit = static_cast<unsigned>(*s++ - '0');
        if (whole > (UINT64_MAX / gb - digit) / 10) return 0;
        whole = whole * 10 + digit;
    }
    if (*s == '.') {
        ++s;
        if (!*s) return 0;
        for (auto unit = gb / 10; *s; unit /= 10) {
            if (!unit || *s < '0' || *s > '9') return 0;
            fraction += static_cast<unsigned>(*s++ - '0') * unit;
        }
    }
    if (*s || whole > (UINT64_MAX - fraction) / gb) return 0;
    return whole * gb + fraction;
}

inline std::size_t stream_count(const std::vector<char>& mask) {
    return std::count_if(mask.begin(), mask.end(), [](char c) { return c != 0; });
}

// The input contains only streaming ranks with a stage. Preserve their order within each layer.
// Debit a trial balance so a rejected layer consumes nothing, even if its total would overflow.
template<class Layer>
std::uint64_t select_layers(std::vector<Layer*>& layers, std::uint64_t cap) {
    std::stable_sort(layers.begin(), layers.end(), [](const Layer* a, const Layer* b) { return a->il < b->il; });
    std::uint64_t remaining = cap;
    std::size_t kept = 0;
    for (std::size_t first = 0, end; first < layers.size(); first = end) {
        end = first + 1;
        while (end < layers.size() && layers[end]->il == layers[first]->il) ++end;

        auto left = remaining;
        std::size_t i = first;
        for (; i < end; ++i) {
            const auto& rank = *layers[i];
            const auto count = stream_count(rank.stream_e);
            if (!rank.blob || count > SIZE_MAX / rank.blob || count > left / rank.blob) break;
            left -= count * rank.blob;
        }
        if (i != end) continue;
        remaining = left;
        for (i = first; i < end; ++i) layers[kept++] = layers[i];
    }
    layers.resize(kept);
    return cap - remaining;
}

// Leave both the original rank-major list and its floating-point headroom calculation alone by default.
template<class Layer>
void apply(std::vector<Layer*>& layers, const char* raw, double& need, std::vector<std::string>& info) {
    const auto cap = parse_bytes(raw);
    if (!cap) return;
    const auto total = layers.size();
    const auto used = select_layers(layers, cap);
    need = static_cast<double>(used);
    info.push_back("INFO HY4_TP_PSTREAM_MAX_GB: selected_bytes=" + std::to_string(used) +
                   " cap_bytes=" + std::to_string(cap) + " rank_layers=" + std::to_string(layers.size()) +
                   "/" + std::to_string(total));
}

}  // namespace hy4::pstream_cap
