// src/hy4/hy4_chats_probe.hpp - what the test driver (hy4_chats_test.inc) asks the engine beyond Model's own calls.  No
// answer runs any of it
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hy4_model.hpp"

namespace hy4 {

struct ChatsProbe {
    /// HY4_HOT's picks since the last swaps, [layer][expert], of the kept tokens (empty: off)
    static std::vector<uint32_t> picks(const Model& m);
    static int layers(const Model& m);
    /// the answers run over the two stages of the layer split (false: one GPU, where HY4_ROWS' runner alone runs them -
    /// one request alone, or several in one window; nothing takes turns over stages there)
    static bool staged(const Model& m);
    /// a hash of every expert's slot and score: two ways to the same answers end alike
    static uint64_t place(const Model& m);
    /// in the bound chat's first sliding-window layer the row of position a takes the one of position b
    static bool spoil_row(Model& m, int64_t a, int64_t b, std::string& err);
};

}  // namespace hy4
