// src/hy4/hy4_eg_sets.hpp - the host memory a window's Engram rows are looked up into.  A set belongs to one window at a time:
// its rows stay until every GPU that needs them has read them.  Set 0 is the engine's own, kEgPipe the second one of HY4_PP's
// prompts (its chunks take the two in turn), and with --parallel each window that may be in flight has one to itself: no two
// of them ever write into the same rows, however many requests run
#pragma once

#include <cstddef>
#include <cstdint>

#include "hy4_rows.hpp"

namespace hy4 {

struct EgSet {
    uint8_t* rows = nullptr;   // [modules][cap][cols][dim]
    float* valid = nullptr;    // [cap]
    float* scale = nullptr;    // [modules][cap][cols] (a table with row scales, else null)
    int cap = 0;               // (the rows of the longest window it takes: a prompt's chunk, or a token window's)
    // where module e's rows begin for token t of the window
    uint8_t* row(int e, int t, int cols, int dim) const { return rows + ((size_t) e * cap + (size_t) t) * cols * dim; }
    float* scales(int e, int t, int cols) const { return scale + ((size_t) e * cap + (size_t) t) * cols; }
};

inline constexpr int kEgPipe = 1;
inline constexpr int kEgSets = 2 + kChatsMax + kRowSlots;
// the set of a chat's own window (hy4_chats.hpp), and that of the Rows in a slot (hy4_rows.hpp)
constexpr int eg_set_of(int chat) { return 2 + chat; }
constexpr int eg_set_of_rows(int slot) { return 2 + kChatsMax + slot; }

}  // namespace hy4
