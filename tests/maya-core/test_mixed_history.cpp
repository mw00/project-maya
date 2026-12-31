// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_mixed_history.h"

#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    q4::mixed_history h(2);
    std::vector<float> out;
    auto append = [&](int pos, int count, int base) {
        h.append(pos, count, [&](size_t k, float * dst, size_t offset, size_t n) {
            for (size_t j = 0; j < n; ++j) {
                dst[j] = float(base + 10 * (pos + (offset + j) / 2) + 2 * k + (offset + j) % 2);
            }
        });
    };
    append(0, 1500, 0);
    append(1500, 600, 0);
    append(2100, 128, 100000);
    h.truncate(2100);
    CHECK(h.read(52, 2100, out) && out.size() == 20480);
    for (size_t j = 0; j < out.size(); ++j) {
        CHECK(out[j] == float(520 + j));
    }
    CHECK(!h.read(51, 2100, out) && out.empty());
    append(2100, 7, 200000);
    h.truncate(2103);
    append(2103, 1, 300000);
    CHECK(h.read(2102, 2104, out) && out[9] == 221029 && out[10] == 321030);
    h.reset(4192);
    CHECK(!h.read(4191, 4192, out));
    append(4192, 5000, 0);
    CHECK(h.read(7144, 9192, out) && out.front() == 71440 && out.back() == 91919);
    h.truncate(5000);
    CHECK(!h.read(4999, 5000, out));
    h.reset(0);
    CHECK(h.read(0, 0, out) && out.empty());
    std::puts("Mixed HC tap history checks passed");
    return 0;
}
