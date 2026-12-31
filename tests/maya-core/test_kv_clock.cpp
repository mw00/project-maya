// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_kv_clock.h"

#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace q4::kv_clock;
    const auto make = [](int ctx, int cells) { return layout::make(ctx, cells, 2, 256, 6, 4, false, false); };
    CHECK(!make(8192, 0).bytes);
    CHECK(make(8192, 4097).capacity == 1025);
    CHECK(make(127, 4096).capacity == 32);
    const auto l = make(262144, 1);
    CHECK(l.capacity == 1024 && l.channels_count == 1024);
    CHECK(l.channel_bytes == 1024 && l.k_bytes == 1600 && l.frame_bytes == 2688);
    std::vector<uint8_t> mem(2 * l.bytes + 1);
    cache c(l, mem.data()), other(l, mem.data() + l.bytes);
    c.begin();
    for (int i = 0; i < l.capacity; ++i) {
        c.request(i * 32);
        c.request(i * 32);
        CHECK(c.lookup(i * 32) == -1);
    }
    CHECK(c.pending_count() == l.capacity);
    for (int i = 0; i < l.capacity; ++i) {
        const int f = c.pending(i);
        CHECK(f == i && c.pool(f) == i * 32 && c.fill_channels(f));
        CHECK(c.rows(f, true) == c.rows(f, false) + l.k_bytes);
        CHECK(c.channels(f, true) + l.channel_bytes <= mem.data() + l.bytes);
        c.channels(f, true)[l.channel_bytes - 1] = 123;
        c.publish(f);
    }
    CHECK(other.lookup(0) < 0);
    c.begin();
    for (int i = 0; i < l.capacity - 1; ++i) {
        c.pin(i * 32);
        c.pin(i * 32);
    }
    c.request(1);
    c.request(2);
    CHECK(c.pending_count() == 1 && !c.fill_channels(c.pending(0)));
    CHECK(c.lookup(2) < 0 && c.lookup((l.capacity - 1) * 32) < 0);
    c.publish(c.pending(0));
    CHECK(c.channels(c.lookup(1), false) == c.channels(c.lookup(0), false));
    c.invalidate_tile(0);
    CHECK(c.lookup(0) < 0 && c.lookup(1) < 0 && c.lookup(32) == 1);
    // Cycle through disjoint full working sets, forcing channel index recycling.
    for (int j = 0; j < 10; ++j) {
        c.begin();
        for (int i = 0; i < l.capacity; ++i) c.request((i + (j % 2) * l.capacity) * 32 + 7);
        CHECK(c.pending_count() == l.capacity);
        std::vector<bool> used(l.capacity);
        for (int i = 0; i < l.capacity; ++i) {
            const int f = c.pending(i);
            auto * p = c.channels(f, false);
            const auto slot = (p - mem.data() - l.payload - l.frame_bytes * l.capacity) / (2 * l.channel_bytes);
            CHECK(slot < used.size() && !used[slot]);
            used[slot] = true;
            c.publish(f);
        }
    }
    c.reset();
    CHECK(c.lookup(32775) < 0 && c.pending_count() == 0);
    const auto s = layout::make(8192, 4096, 2, 256, 0, 0, false, true);
    CHECK(!s.channel_bytes && s.k_bytes == 2176 && s.frame_bytes == 3328);
    std::vector<uint8_t> raw(s.bytes);
    cache standard(s, raw.data());
    standard.begin();
    standard.request(-1);
    standard.request(s.pools);
    standard.request(77);
    CHECK(standard.pending_count() == 1 && !standard.channels(0, false));
    standard.publish(0);
    reinterpret_cast<control *>(raw.data())->epoch = UINT32_MAX;
    standard.begin();
    standard.pin(77);
    CHECK(standard.lookup(77) == 0 && reinterpret_cast<control *>(raw.data())->pinned == 1);
    std::puts("KV CLOCK cache checks passed");
    return 0;
}
