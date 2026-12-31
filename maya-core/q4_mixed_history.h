// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace q4 {

// Keep each layer contiguous for device downloads, then interleave only requested rows.
class mixed_history {
    static constexpr int64_t window = 2048, capacity = window + 128;
    static constexpr size_t layers = 5;
    size_t width_;
    std::vector<float> rows_;
    int64_t begin_ = 0, end_ = 0;

public:
    explicit mixed_history(size_t width) : width_(width), rows_(layers * capacity * width) {}

    void reset(int64_t pos) { begin_ = end_ = pos; }
    void truncate(int64_t pos) {
        if (pos < begin_ || pos > end_) {
            reset(pos);
        } else {
            end_ = pos;
        }
    }

    template<class Copy>
    void append(int64_t pos, int64_t count, Copy copy) {
        if (pos != end_) {
            reset(pos);
        }
        const int64_t next = pos + count;
        begin_ = std::max(begin_, next - capacity);
        for (int64_t i = std::max(begin_, pos); i < next;) {
            const int64_t slot = i % capacity;
            const int64_t n = std::min(next - i, capacity - slot);
            for (size_t k = 0; k < layers; ++k) {
                copy(k, rows_.data() + (k * capacity + slot) * width_, (i - pos) * width_, n * width_);
            }
            i += n;
        }
        end_ = next;
    }

    bool read(int64_t first, int64_t len, std::vector<float> & out) const {
        out.clear();
        if (first < begin_ || len != end_ || first > len || len - first > window) {
            return false;
        }
        out.resize((len - first) * layers * width_);
        float * dst = out.data();
        for (int64_t i = first; i < len; ++i) {
            for (size_t k = 0; k < layers; ++k) {
                const float * row = rows_.data() + (k * capacity + i % capacity) * width_;
                dst = std::copy_n(row, width_, dst);
            }
        }
        return true;
    }
};

} // namespace q4
