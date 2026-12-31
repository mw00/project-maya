// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_dev_windows.h"

#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    q4_dev_windows windows;
    const auto refused = [&](int seq, int len, int current) {
        try {
            windows.consume(seq, len, current);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    windows.reset(0, 3);
    CHECK(windows.bytes(64) == 0);
    windows.begin_append(2);
    CHECK(refused(2, 1, 1));

    windows.reset(4, 1);
    CHECK(windows.bytes(64) == 192);
    windows.publish(2, 5, 9, 0);
    windows.invalidate(1);
    CHECK(refused(1, 6, 9));
    CHECK(windows.consume(2, 6, 9).start == 5);
    windows.publish(0, 5, 9, 0);
    windows.begin_append(1);
    CHECK(refused(0, 6, 9));

    windows.reset(4, 3);
    for (uint64_t stride : {64, 256}) {
        std::vector<uint8_t> storage(windows.bytes(stride));
        CHECK(storage.size() == 9 * stride);
        for (int seq : {2, 0, 1}) {
            windows.begin_append(seq);
            auto * base = windows.base(storage.data(), stride, seq);
            CHECK(base == storage.data() + seq * 3 * stride);
            base[3 * stride - 1] = (uint8_t) (seq + 1);
            windows.publish(seq, seq, seq + 4, seq);
        }
        windows.begin_append(1);
        CHECK(refused(1, 2, 5));
        CHECK(refused(2, 2, 6));
        CHECK(refused(2, 7, 6));
        CHECK(windows.consume(2, 4, 6).committed == 4);
        CHECK(refused(2, 4, 6));
        CHECK(windows.consume(0, 4, 4).committed == -1);
        for (int seq : {0, 1, 2}) {
            CHECK(windows.base(storage.data(), stride, seq)[3 * stride - 1] == seq + 1);
        }
    }
    windows.publish(0, 4, 8, 1);
    windows.publish(1, 4, 8, 1);
    windows.invalidate(0);
    CHECK(refused(0, 5, 8));
    CHECK(refused(1, 5, 7));
    CHECK(refused(1, 5, 8));
    std::puts("verify windows: ok");
    return 0;
}
