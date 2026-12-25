#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ik2::pfx_cost {

struct ReturnTraffic {
    int tokens;
    std::size_t row_bytes;
    std::size_t scratch_bytes;
    bool subtotal_available;

    bool fits(std::size_t rows) const { return rows * row_bytes <= scratch_bytes; }

    // A subtotal pays for a whole token slab. Require at least a halving of the outgoing bytes.
    bool subtotal(std::size_t peer_rows) const {
        return subtotal_available && tokens > 0 && peer_rows >= 2 * std::size_t(tokens) && fits(tokens);
    }

    std::size_t bytes(std::size_t peer_rows) const {
        return (subtotal(peer_rows) ? std::size_t(tokens) : peer_rows) * row_bytes;
    }
};

// Owner GPU 0 is local. A peer's resident experts keep their original owner as long as its rows fit scratch.
// Unavailable peer links have zero bandwidth. Timing estimates describe parallel compute and copy streams.
template <std::size_t Devices>
std::size_t assign(int expert_count, const int* counts, const int* local, const std::uint8_t* held,
                   const std::array<double, Devices>& upload_bw, std::size_t activation_bytes,
                   std::size_t slot_bytes, double compute_base, double compute_per_pick,
                   ReturnTraffic traffic, bool price_subtotals, std::vector<std::int8_t>& owners) {
    std::array<double, Devices> link{}, compute{};
    const auto expert_time = [&](int rows) { return compute_base + compute_per_pick * rows; };
    std::size_t peer_rows = 0;
    const auto return_delay = [&](int rows) {
        if (price_subtotals) {
            // Crossing the subtotal threshold can shrink the total payload. Keep this delta signed.
            return (double(traffic.bytes(peer_rows + rows)) - double(traffic.bytes(peer_rows))) / upload_bw[0];
        }
        return double(rows) * traffic.row_bytes / upload_bw[0];
    };
    const auto put_on_peer = [&](int e, int GPU) {
        link[0] += return_delay(counts[e]);
        peer_rows += counts[e];
        owners[e] = std::int8_t(GPU);
    };
    owners.assign(expert_count, 0);
    std::vector<int> ram;
    for (std::size_t g = 1; g < Devices; ++g)
        if (upload_bw[g]) link[g] = double(activation_bytes) / upload_bw[g];
    for (int e = 0; e < expert_count; ++e) {
        const int rows = counts[e], h = held[e];
        if (!rows) continue;
        const double t = expert_time(rows);
        const bool fits = traffic.fits(rows);
        if (local[e] >= 0) compute[0] += t;
        else if (h && std::size_t(h) < Devices && upload_bw[h] && fits) {
            compute[h] += t;
            put_on_peer(e, h);
        } else if (fits) ram.push_back(e);
        else {
            compute[0] += t;
            link[0] += double(slot_bytes) / upload_bw[0];
        }
    }
    // Place the highest-pick misses first, choosing the GPU that minimizes the estimated layer time.
    std::stable_sort(ram.begin(), ram.end(), [&](int a, int b) { return counts[a] > counts[b]; });
    for (int e : ram) {
        const double t = expert_time(counts[e]), back = return_delay(counts[e]);
        int best = 0;
        double best_layer = 1e300, best_own = 1e300;
        for (std::size_t g = 0; g < Devices; ++g) {
            if (!upload_bw[g]) continue;
            double layer = 0, own = 0;
            for (std::size_t h = 0; h < Devices; ++h) {
                if (!upload_bw[h]) continue;
                double L = link[h], P = compute[h];
                if (h == g) L += double(slot_bytes) / upload_bw[g], P += t;
                if (h == 0 && g > 0) L += back;
                layer = std::max(layer, std::max(L, P));
                if (h == g) own = std::max(L, P);
            }
            if (layer < best_layer * (1 - 1e-9) || (layer <= best_layer * (1 + 1e-9) && own < best_own)) {
                best_layer = layer;
                best_own = own;
                best = int(g);
            }
        }
        link[best] += double(slot_bytes) / upload_bw[best];
        compute[best] += t;
        if (best) put_on_peer(e, best);
    }
    return peer_rows;
}

} // namespace ik2::pfx_cost
