// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4t_kvarn.h"

#include <cstdio>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace q4::kvarn;
    using namespace q4::kvarn::reference;

    matrix x, out;
    uint32_t state = 7;
    double energy = 0;
    for (int i = 0; i < elements; ++i) {
        state = state * 1664525u + 1013904223u;
        x[i] = ((state >> 8) / 8388608.f - 1.f) * (1 + i % 5);
        energy += x[i] * x[i];
    }
    out = x;
    hadamard(out.data());
    hadamard(out.data());
    for (int c = 0; c < width; ++c) {
        CHECK(std::abs(out[c] - x[c]) < 2.e-6f);
    }

    CHECK(!tile_bytes(1) && !tile_bytes(9));
    for (int passes : {8, 16}) {
        double previous = 1;
        for (int bits = 2; bits <= 8; ++bits) {
            const size_t size = 768 + 2048 * bits;
            CHECK((size_t) tile_bytes(bits) == size);
            std::vector<uint8_t> bytes(size + 2, 0xa5);
            uint8_t * tile = bytes.data() + 1;
            CHECK(!encode(x, bits, passes, tile, size - 1));
            CHECK(!encode(x, bits, 9, tile, size));
            CHECK(!decode(tile, size - 1, bits, out));
            CHECK(encode(x, bits, passes, tile, size));
            CHECK(bytes.front() == 0xa5 && bytes.back() == 0xa5);
            CHECK(decode(tile, size, bits, out));
            double squared = 0;
            for (int i = 0; i < elements; ++i) {
                const double diff = x[i] - out[i];
                squared += diff * diff;
            }
            const double error = squared / energy;
            std::printf("passes=%d bits=%d NMSE=%.8f\n", passes, bits, error);
            CHECK(error < previous && error < 5.0 / (1 << (bits * 2)));
            previous = error;
            std::memset(tile, 0, size);
            tile[size - 1] = 0x80;
            CHECK(read_code(tile, bits, 127, 127) == (1 << (bits - 1)));
            CHECK(read_code(tile, bits, 127, 126) == 0);
        }
    }
    std::vector<uint8_t> bytes(tile_bytes(8));
    for (float constant : {0.f, 0x1p-24f, 1.f, -65504.f, 65504.f}) {
        x.fill(constant);
        CHECK(encode(x, 8, 16, bytes.data(), bytes.size()));
        CHECK(decode(bytes.data(), bytes.size(), 8, out));
        for (float value : out) {
            CHECK(std::abs(value - constant) <= 0.01f * std::abs(constant) + 0x1p-24f);
        }
    }
    x.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(!encode(x, 8, 16, bytes.data(), bytes.size()));
    x.back() = std::numeric_limits<float>::infinity();
    CHECK(!encode(x, 8, 16, bytes.data(), bytes.size()));
    std::puts("KVarN codec checks passed");
    return 0;
}
