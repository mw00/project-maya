#include "maya/core/qsa_range.hpp"

#include <cstdio>

namespace {

bool check_stage(const maya::core::ModelGeometry& g, int begin, int end, int first, int count) {
    const auto range = maya::core::qsa_stage_range(g, begin, end);
    if (range.first != first || range.count != count) {
        std::fprintf(stderr, "layers [%d,%d): expected %d QSA from %d, got %lld from %lld\n",
                     begin, end, count, first, (long long) range.count, (long long) range.first);
        return false;
    }

    // The local RoPE owner is larger. Each following state starts after the preceding states,
    // including that table exactly once. Use strides large enough to overflow 32-bit offsets.
    constexpr uint64_t owner = 1258291200, shared = 1153433600;
    uint64_t used = 0;
    int local = 0;
    for (int layer = 0; layer < g.n_layers; ++layer) {
        if (!is_qsa_layer(g, layer)) continue;
        const int64_t global = layer / g.qsa_interval;
        if (global < first || global >= first + count) continue;
        if (range.local_index(global) != local || maya::core::qsa_span_bytes(local, owner, shared) != used)
            return false;
        used += local == 0 ? owner : shared;
        ++local;
    }
    for (const int outside : {first - 1, first + count}) {
        if (range.covers({outside, 1})) return false;
        try {
            range.local_index(outside);
        } catch (const std::out_of_range&) {
            continue;
        }
        return false;
    }
    return local == count && range.covers({first, count}) && maya::core::qsa_span_bytes(range.count, owner, shared) == used;
}

}  // namespace

int main() {
    using maya::core::use_stage_qsa;
    if (!use_stage_qsa("1", 1, "int8", 0, nullptr, true) ||
        !use_stage_qsa("1", 1, "int8", 0, "1", true)) return 1;
    for (const char* off : {static_cast<const char*>(nullptr), "", "0", "true"}) {
        if (use_stage_qsa(off, 1, "int8", 0, nullptr, true)) return 1;
    }
    for (const char* kv : {"fp16", "q4_0", "k8v4"}) {
        if (use_stage_qsa("1", 1, kv, 0, nullptr, true)) return 1;
    }
    if (use_stage_qsa("1", 0, "int8", 0, nullptr, true) ||   // mono or same-device split
        use_stage_qsa("1", 2, "int8", 0, nullptr, true) ||
        use_stage_qsa("1", 1, "int8", 32768, nullptr, true) ||
        use_stage_qsa("1", 1, "int8", 0, "2", true) ||
        use_stage_qsa("1", 1, "int8", 0, nullptr, false)) return 1;

    maya::core::ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    struct Split { int k, left, right_first; };
    for (const Split split : {Split{2, 10, 0}, {3, 10, 0}, {4, 1, 1}, {22, 5, 5}, {39, 9, 9}}) {
        if (!check_stage(g, 0, split.k, 0, split.left) ||
            !check_stage(g, split.k, 40, split.right_first, 10 - split.right_first)) return 1;
    }
    if (!check_stage(g, 0, 40, 0, 10)) return 1;
    g.n_layers = 17;
    g.qsa_interval = 3;
    if (!check_stage(g, 8, 14, 2, 2) || !check_stage(g, 15, 17, 0, 5)) return 1;
    return 0;
}
