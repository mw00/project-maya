#pragma once

#include "maya/core/layout.hpp"

#include <cstring>
#include <stdexcept>
#include <string_view>

namespace maya::core {

inline bool use_stage_qsa(const char* setting, size_t later_devices, std::string_view kv, int64_t resident_cells,
                          const char* sequences, bool stage_only) {
    return setting && std::strcmp(setting, "1") == 0 && later_devices == 1 && stage_only &&
           kv == "int8" && resident_cells == 0 && (!sequences || std::strcmp(sequences, "1") == 0);
}

struct QsaRange {
    int64_t first = 0;
    int64_t count = 0;

    bool covers(QsaRange needed) const {
        return first >= 0 && needed.first >= first && needed.count >= 0 && needed.count <= count &&
               needed.first - first <= count - needed.count;
    }

    int64_t local_index(int64_t global) const {
        if (!covers({global, 1})) throw std::out_of_range("QSA layer outside session range");
        return global - first;
    }
};

inline QsaRange qsa_stage_range(const ModelGeometry& g, int64_t begin, int64_t end) {
    if (g.qsa_interval <= 0 || begin < 0 || end <= begin || end > g.n_layers)
        throw std::invalid_argument("invalid QSA stage layer range");
    const int64_t first = begin / g.qsa_interval;
    const int64_t count = end / g.qsa_interval - first;
    // Prefill, verify and MTP need a real state for metadata and RoPE even on a GDN-only stage.
    return count == 0 ? QsaRange{0, g.n_qsa_layers()} : QsaRange{first, count};
}

inline uint64_t qsa_span_bytes(int64_t count, uint64_t with_rope, uint64_t without_rope) {
    return count == 0 ? 0 : with_rope + (uint64_t) (count - 1) * without_rope;
}

}  // namespace maya::core
