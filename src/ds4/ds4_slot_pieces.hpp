// src/ds4/ds4_slot_pieces.hpp - where the parts of a kept conversation that never change are in its bytes, so the
// folder stores them once for every conversation that holds them (include/maya/core/slot_pieces.hpp).  A slot is the
// buffer Model::slot_save writes: the header (magic, identity, position), the tokens, the pictures' marks, every
// layer's window ring and partial group, every KV source's rows - all its compressed-KV rows, then all its index-key
// rows - then the checkpoints (role, position, every layer's ring and group), the magic.  Two of these are the same
// bytes in every slot of conversations with a common start, once written:
//   - a source's rows of a position: the rows are appended by position and never written again, so each full
//     kSlotChunk tokens' rows, of every source, are one piece (a conversation that forks at token p shares the
//     pieces before p; a part read again after going back to a checkpoint may differ in its last bits, and is then
//     another piece: pieces go by their bytes);
//   - a checkpoint's rings and groups: the state at a position, the same in every slot that keeps that point (its
//     role is not - the end of one prompt is the anchor of a later one - so role and position stay in the slot).
// The rest stays in the slot's own file: the header, the tokens, the rings at the slot's position, the rows past the
// last full chunk.  Pure logic, no GPU (tests/slot_pieces_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace maya::ds4 {

// the tokens whose rows are one piece (DeepSeek-V4.1-Flash: 3.6 MiB)
constexpr uint64_t kSlotChunk = 4096;

// what a slot's layout is made of that its own bytes do not say
struct SlotShape {
    uint64_t state = 0;           // every layer's window ring and partial group, each behind its count
    std::vector<int> ratios;      // every KV source's tokens a row
    uint64_t row = 0, key = 0;    // a compressed-KV row's bytes, an index-key row's
    uint64_t check = 0;           // a checkpoint's rings and groups (after its role and position)
};

// the pieces of the slot in `data`, each its byte ranges (offset, bytes) in order: every full `chunk` tokens' rows,
// then every checkpoint.  None: the bytes are not a slot of this shape (it is then kept whole).
inline std::vector<std::vector<std::pair<uint64_t, uint64_t>>> slot_pieces(const uint8_t* data, uint64_t bytes,
                                                                           const SlotShape& s,
                                                                           uint64_t chunk = kSlotChunk) {
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> v;
    uint64_t off = 8, il = 0, n = 0, np = 0, nc = 0;
    const auto word = [&](uint64_t& w) {   // (the next count, when the buffer still holds one)
        if (off > bytes || bytes - off < 8) return false;
        std::memcpy(&w, data + off, 8);
        off += 8;
        return true;
    };
    if (!word(il) || il > bytes - off) return {};
    off += il;
    if (!word(n) || n > (bytes - off) / 4) return {};
    off += n * 4;
    if (!word(np) || np > (bytes - off) / 24) return {};
    off += np * 24;
    if (s.state > bytes - off) return {};
    off += s.state;
    v.resize(n / std::max<uint64_t>(1, chunk));
    for (int ratio : s.ratios) {
        const uint64_t r = (uint64_t) std::max(1, ratio), rows = n / r;
        uint64_t have = 0;
        if (!word(have) || have != rows || (rows > 0 && (bytes - off) / rows < s.row + s.key)) return {};
        for (uint64_t k = 0; k < v.size(); ++k) {
            const uint64_t lo = k * chunk / r, hi = (k + 1) * chunk / r;   // (the rows its tokens completed)
            if (hi > lo && s.row > 0) v[k].push_back({off + lo * s.row, (hi - lo) * s.row});
            if (hi > lo && s.key > 0) v[k].push_back({off + rows * s.row + lo * s.key, (hi - lo) * s.key});
        }
        off += rows * (s.row + s.key);
    }
    // (a chunk that has no rows - no source, or none with a row that short - is no piece)
    v.erase(std::remove_if(v.begin(), v.end(), [](const auto& at) { return at.empty(); }), v.end());
    if (!word(nc)) return {};
    for (uint64_t k = 0; k < nc; ++k) {
        if (bytes - off < 16 || bytes - off - 16 < s.check || s.check == 0) return {};
        v.push_back({{off + 16, s.check}});
        off += 16 + s.check;
    }
    if (bytes - off != 8) return {};
    return v;
}

}  // namespace maya::ds4
