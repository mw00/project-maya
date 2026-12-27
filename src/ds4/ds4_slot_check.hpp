// src/ds4/ds4_slot_check.hpp - checks on a kept conversation's (slot's) fields before the state is used.
// Pure host logic: ds4_model.cu's slot_save / slot_load and tests/ds4_slot_check_test.cpp.
#pragma once

#include <cstdint>

namespace maya::ds4 {

// a token the model can index: a slot's token bytes are checked against the vocabulary before they reach the
// Engram map or the state's ctoks
inline bool slot_token_ok(int32_t token, int vocab) { return token >= 0 && token < vocab; }

// a picture's mark (start, span length) lies in a conversation of `pos` tokens: the span's sum can not wrap
inline bool slot_mark_ok(int64_t start, uint64_t len, uint64_t pos) {
    return start >= 0 && len > 0 && (uint64_t) start < pos && len <= pos - (uint64_t) start;
}

}  // namespace maya::ds4
