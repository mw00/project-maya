// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "q4_gguf.h"

#include <limits>

// One metadata entry per physical snapshot range. Sequence IDs are validated by the backend.
// Shared scratch retains the legacy rule that any non-empty append retires the previous window.
class q4_dev_windows {
  public:
    struct window {
        int32_t seq = -1;
        int64_t start = 0, end = 0, committed = -1;
    };

    void reset(int32_t capacity, int32_t ranges) {
        snapshots_ = capacity >= 2 ? capacity - 1 : 0;
        pending_.assign(snapshots_ ? ranges : 1, window{});
    }

    uint64_t bytes(uint64_t slot_bytes) const {
        const uint64_t blocks = snapshots_ * pending_.size();
        if (blocks && slot_bytes > std::numeric_limits<uint64_t>::max() / blocks) {
            throw q4::error("GPU backend: verify window size overflow");
        }
        return blocks * slot_bytes;
    }

    uint8_t * base(uint8_t * storage, uint64_t slot_bytes, int32_t seq) const {
        return storage ? storage + index(seq) * snapshots_ * slot_bytes : nullptr;
    }

    void begin_append(int32_t seq) { pending_[index(seq)] = {}; }

    void invalidate(int32_t seq) {
        window & w = pending_[index(seq)];
        if (w.seq == seq) {
            w = {};
        }
    }

    void publish(int32_t seq, int64_t start, int64_t end, int32_t committed) {
        pending_[index(seq)] = {seq, start, end, committed > 0 && committed <= end - start ? start + committed : -1};
    }

    window consume(int32_t seq, int64_t len, int64_t current) {
        window & w = pending_[index(seq)];
        if (w.seq != seq || w.end != current) {
            invalidate(seq);
            throw q4::error("window_keep: no active verify window on sequence " + std::to_string(seq));
        }
        if (len <= w.start || len > w.end) {
            throw q4::error("window_keep: length " + std::to_string(len) + " is outside the active verify window (" +
                            std::to_string(w.start) + ", " + std::to_string(w.end) + "]");
        }
        const window result = w;
        w = {};
        return result;
    }

  private:
    size_t index(int32_t seq) const { return pending_.size() == 1 ? 0 : (size_t) seq; }

    uint64_t snapshots_ = 0;
    std::vector<window> pending_;
};
