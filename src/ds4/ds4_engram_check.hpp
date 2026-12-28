// src/ds4/ds4_engram_check.hpp - the engram.bin header's shape and its byte length (Pack::load).
// Pure host logic: ds4_model.cu's Pack::load and tests/ds4_engram_check_test.cpp.
#pragma once

#include <cstdint>

namespace maya::ds4 {

// The header's six int32 fields: vocab, layers, ngram, heads, hd, pad.  `cols` returns (ngram - 1) * heads.
// The file is 28 header bytes + the four arrays; a header is accepted only when the counted length is the file's.
inline bool engram_header_ok(int64_t vocab, int64_t layers, int64_t ngram, int64_t heads, int64_t hd, int64_t pad,
                             uint64_t file_bytes, uint64_t& cols) {
    cols = 0;
    if (file_bytes < 28 || vocab <= 0 || vocab > (1ll << 30) || layers < 0 || layers > (1ll << 20) ||
        ngram < 2 || ngram > 8 || heads <= 0 || heads > (1ll << 16) || hd <= 0 || hd > (1ll << 16) ||
        pad < 0 || pad >= vocab)
        return false;
    cols = (uint64_t) (ngram - 1) * (uint64_t) heads;
    const uint64_t need = 28u + 4u * (uint64_t) vocab + 8u * (uint64_t) layers * (uint64_t) ngram +
                          16u * (uint64_t) layers * cols;
    return need == file_bytes;
}

}  // namespace maya::ds4
