// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_kv_state.h"

#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using F = q4::kv_format;
    for (int n : {0, 1, 127, 128, 129, 255, 256, 511, 512, 513, 6151}) {
        CHECK(q4::kv_plane_bytes(n, 2, 256, 6, 272) == uint64_t(n / 128) * 4 * 13056);
        CHECK(q4::kv_plane_bytes(n, 2, 256, 4, 272) == uint64_t(n / 128) * 4 * 8960);
        CHECK(q4::kv_plane_bytes(n, 2, 256, 0, 144) == uint64_t(n) * 288);
        for (auto k : {F::q8, F::kvarn6}) {
            for (int tail : {0, 128, 256}) {
                const q4::kv_config cfg{k, k == F::q8 ? F::q4_0 : F::kvarn4, tail, 16};
                const int64_t first = q4::kv_saved_first(cfg, n);
                CHECK(first == std::min<int64_t>(n, cfg.tail_start(k == F::q8 ? n - 1 : n)));
                std::vector<int> ring(512, -1), saved, restored(1024, -1);
                for (int t = 0; t < n + 128; ++t) {
                    ring[t % 512] = t; // includes rejected speculative rows
                }
                q4::kv_ring_ranges(first, n, 512, [&](size_t start, size_t count) {
                    saved.insert(saved.end(), ring.begin() + start, ring.begin() + start + count);
                });
                CHECK(saved.size() == size_t(n - first));
                size_t at = 0;
                q4::kv_ring_ranges(first, n, 1024, [&](size_t start, size_t count) {
                    std::copy_n(saved.data() + at, count, restored.data() + start);
                    at += count;
                });
                for (int64_t t = first; t < n; ++t) {
                    CHECK(restored[t % 1024] == t);
                }
            }
        }
    }
    std::puts("KV state spans and tail restoration passed");
    return 0;
}
