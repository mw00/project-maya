#pragma once
// The row layout of a batch window (Verifier::stage_batch), as pure logic so a CPU test can pin it down.
//
// A batch window carries S rows, each a token of one slot.  A slot owns one row (plain --batch) or a contiguous group
// of rows at consecutive positions (--batch-mtp: the slot's current token and its MTP proposal; a layer split's every
// stage sees the same layout).  The rows travel between the stages of a layer split in hand-off buffers of
// `handoff_rows` rows, the window's group starting at row `hbase`.

#include <cstdint>

namespace strata::core {

/// nullptr when the layout is valid, else why not.  `rows[t]` is row t's slot, `pos[t]` its position.  `n_slots`: the
/// slots the verifier holds; `max_t`: its window capacity; `via_handoff`: the stage hands its rows on or takes them from
/// another stage (a layer split), so [hbase, hbase + S) must fit the `handoff_rows` rows of the hand-off buffers.
inline const char* batch_rows_error(const int* rows, int S, const int64_t* pos, int n_slots, int max_t, int hbase,
                                    bool via_handoff, int handoff_rows) {
    if (S < 1 || S > max_t || hbase < 0 || (via_handoff && hbase + S > handoff_rows))
        return "verify: batch rows out of range (init_slots)";
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots) return "verify: a batch row's slot is out of range";
        for (int u = 0; u < t - 1; ++u)
            if (rows[u] == rows[t] && rows[t - 1] != rows[t]) return "verify: a slot's proposed rows must be contiguous";
        if (t > 0 && rows[t] == rows[t - 1] && pos[t] != pos[t - 1] + 1)
            return "verify: proposed rows must have consecutive positions";
    }
    return nullptr;
}

/// Compact a window in place. source[i] is the old row of retained row i; the
/// predicate sees the slot and its row number within a contiguous run.
template<class Keep>
inline int batch_select_rows(int* rows, int32_t* tokens, int64_t* pos, int count, int* source, Keep keep) {
    int n = 0, first = 0, last = -1;
    for (int t = 0; t < count; ++t) {
        if (rows[t] != last) { last = rows[t]; first = t; }
        if (!keep(last, t - first)) continue;
        source[n] = t;
        rows[n] = last;
        tokens[n] = tokens[t];
        pos[n++] = pos[t];
    }
    return n;
}

/// A split handoff is three planes, not an array of row structs. Even dropping
/// just the last row moves bo and inj. Ordered source indices only move data
/// left; each individual move must support overlap.
template<class Move>
inline void batch_repack_handoff(int old_count, int count, const int* source, int64_t embd, int64_t hc, Move move) {
    int64_t offset = 0;
    const int64_t widths[] = {hc * embd, embd, hc};
    for (const int64_t width : widths) {
        for (int i = 0; i < count; ++i) {
            const int64_t dst = offset * count + i * width;
            const int64_t src = offset * old_count + source[i] * width;
            if (src != dst) move(dst, src, width);
        }
        offset += width;
    }
}

}  // namespace strata::core
