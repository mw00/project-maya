#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace ik2::kv_pages {

struct Claim {
    std::array<size_t, 2> remaining{};
    std::array<size_t, 2> new_pages{};
};

// Every owner mask describes one mapped physical page. New pages are private.
// A request can retire once its remaining pages fit on both GPUs. Retiring it
// frees its private pages and any mapped page whose final owner just retired.
inline bool safe_completion_order(const std::vector<Claim>& claims,
                                  const std::array<std::vector<unsigned>, 2>& owners) {
    std::array<size_t, 2> available{};
    for (int d = 0; d < 2; ++d) {
        for (unsigned mask : owners[d])
            if (!mask) ++available[d];
        for (const auto& claim : claims) {
            if (claim.new_pages[d] > available[d]) return false;
            available[d] -= claim.new_pages[d];
        }
    }

    unsigned pending = (1u << claims.size()) - 1;
    while (pending) {
        bool retired = false;
        for (size_t i = 0; i < claims.size(); ++i) {
            const unsigned bit = 1u << i;
            const auto& claim = claims[i];
            if (!(pending & bit) || claim.remaining[0] > available[0] || claim.remaining[1] > available[1])
                continue;
            for (int d = 0; d < 2; ++d) {
                available[d] += claim.new_pages[d];
                for (unsigned mask : owners[d])
                    if ((mask & pending) == bit) ++available[d];
            }
            pending &= ~bit;
            retired = true;
        }
        if (!retired) return false;
    }
    return true;
}

}  // namespace ik2::kv_pages
