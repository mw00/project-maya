// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "../../maya-core/gpu/q4k_engram_split.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (false)

enum Mask { absent, all_zero, mixed };

bool keep(int row, Mask mask) {
    return mask == absent || (mask == mixed && (row * 17 + row / 7) % 5 != 0);
}

// A narrow MXFP8 fixture: E8M0 scales 1 and 2, E4M3 values +1 and -1.
// IQ4_NL has already been decoded when the launcher sees mode 0.
void apply_rows(const q4a_ds4 & part) {
    for (int r = 0; r < part.T; ++r) {
        float * dest = part.out + size_t(r) * part.E;
        if (part.x && !part.x[r]) {
            std::fill_n(dest, part.E, 0.0f);
        } else if (part.mode == 1) {
            const uint8_t * block = part.raw_u8 + size_t(r) * (part.E / 32) * 33;
            for (int col = 0; col < part.E; col += 32, block += 33) {
                const float scale = block[0] == 127 ? 1.0f : 2.0f;
                for (int i = 0; i < 32; ++i) dest[col + i] = block[1 + i] == 0x38 ? scale : -scale;
            }
        }
    }
}

void check_rows(int rows, int width, int mode, Mask mask) {
    const size_t stride = size_t(width / 32) * 33;
    constexpr float guard = -98765.0f;
    std::vector<float> out(size_t(rows) * width + 2, guard), valid(rows + 2, guard);
    std::vector<uint8_t> raw((mode ? rows * stride : 0) + 2, 0xa5);
    q4a_ds4 a{};
    a.op = q4_ds4_engram_decode;
    a.T = rows;
    a.E = width;
    a.mode = mode;
    a.out = out.data() + 1;
    a.x = mask == absent ? nullptr : valid.data() + 1;
    a.raw_u8 = mode || mask == mixed ? raw.data() + 1 : nullptr;
    for (int r = 0; r < rows; ++r) {
        valid[r + 1] = keep(r, mask) ? 1.0f : 0.0f;
        if (mode == 0) {
            std::fill_n(a.out + size_t(r) * width, width, float(r + 1));
        } else {
            uint8_t * block = raw.data() + 1 + r * stride;
            for (int b = 0; b < width / 32; ++b, block += 33) {
                block[0] = uint8_t(127 + ((r + b) & 1));
                for (int i = 0; i < 32; ++i) block[1 + i] = (r + i) % 3 ? 0x38 : 0xb8;
            }
        }
    }

    int next = 0, calls = 0;
    q4_for_each_engram_chunk(a, [&](const q4a_ds4 & part) {
        if (part.T > 65535) std::fprintf(stderr, "rows=%d base=%d grid.y=%d\n", rows, next, part.T);
        CHECK(part.T > 0 && part.T <= 65535);
        CHECK(part.T == std::min(65535, rows - next));
        CHECK(part.E == width && part.mode == mode && part.op == q4_ds4_engram_decode);
        CHECK(part.out == out.data() + 1 + size_t(next) * width);
        CHECK(part.x == (mask == absent ? nullptr : valid.data() + 1 + next));
        CHECK(part.raw_u8 == (mode ? raw.data() + 1 + next * stride : a.raw_u8));
        if (rows <= 65535) CHECK(&part == &a);
        apply_rows(part);
        next += part.T;
        ++calls;
    });
    CHECK(next == rows && calls == (rows + 65534) / 65535);
    CHECK(out.front() == guard && out.back() == guard);
    CHECK(valid.front() == guard && valid.back() == guard);
    CHECK(raw.front() == 0xa5 && raw.back() == 0xa5);

    // Compare every output byte to a linear oracle using absolute coordinates.
    std::vector<float> ref(width);
    for (int r = 0; r < rows; ++r) {
        if (!keep(r, mask) || mode == 0) {
            std::fill(ref.begin(), ref.end(), keep(r, mask) ? float(r + 1) : 0.0f);
        } else {
            for (int d = 0; d < width; ++d) {
                const float scale = 1.0f + float((r + d / 32) % 2);
                ref[d] = (r + d % 32) % 3 == 0 ? -scale : scale;
            }
        }
        CHECK(std::memcmp(ref.data(), a.out + size_t(r) * width, width * sizeof(float)) == 0);
    }
}

} // namespace

int main() {
    std::mt19937 rng(0xd54);
    int widths[] = {256, 512, 1024};
    // 4-gram, eight heads: 4096 tokens expand to 98304 rows.
    for (int rows : {0, 1, 65534, 65535, 65536, 4096 * 24, 131070, 131071, 2730 * 24, 2731 * 24}) {
        for (int mode : {0, 1}) {
            std::shuffle(widths, widths + 3, rng);
            for (Mask mask : {absent, all_zero, mixed}) check_rows(rows, widths[mask], mode, mask);
        }
    }
    // The launcher rejects missing MXFP8 input. Planning alone must never offset a null pointer.
    std::vector<float> out(65536 * 32);
    q4a_ds4 missing{};
    missing.T = 65536;
    missing.E = 32;
    missing.mode = 1;
    missing.out = out.data();
    int calls = 0;
    q4_for_each_engram_chunk(missing, [&](const q4a_ds4 & part) {
        CHECK(!part.x && !part.raw_u8);
        ++calls;
    });
    CHECK(calls == 2);

    // Exercise offsets above 4 GiB without allocating or forming out-of-bounds pointers.
    constexpr int32_t base = INT32_MAX - 1, width = INT32_MAX - 31;
    const auto wide = q4_engram_row_offsets(base, width, 1);
    CHECK(wide.out_floats == uint64_t(width) * base);
    CHECK(wide.raw_bytes == wide.out_floats / 32 * 33);
    CHECK(q4_engram_row_offsets(base, width, 0).raw_bytes == 0);
    std::puts("DS4 Engram: 60 row/mode/mask cases and wide offsets passed");
    return 0;
}
