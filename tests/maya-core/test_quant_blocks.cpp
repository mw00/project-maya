// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Optional argument: directory containing the captured tables/ and vectors/.
// No reference implementation or model weights are linked or read.

#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/quant/iq_tables.h"

#include <bit>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using std::filesystem::path;

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

void check_generated() {
    for (unsigned p = 0; p < 128; ++p) {
        const unsigned bits = mq::signs.evenMask[p];
        require((bits & 127) == p && std::popcount(bits) % 2 == 0, "IQ parity");
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned byte = (mq::signs.laneMask[p] >> (8 * j)) & 255;
            require(byte == (bits & (1u << j) ? 255 : 0), "expanded sign");
        }
    }
    for (unsigned i = 0; i < 2048; ++i) {
        for (unsigned j = 0; j < 8; ++j) {
            const int host = static_cast<int8_t>(mq::books.ternaryRows[i] >> (8 * j));
            const int biased = (mq::packed.ternaryPairs[i] >> (8 * (j % 4) + 4 * (j / 4))) & 15;
            require(host >= -1 && host <= 1 && host + 1 == biased, "IQ1 device nibble");
        }
    }
    constexpr int twice[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int i = 0; i < 16; ++i) {
        require(mq::fp4.twiceE2M1[i] == (i < 8 ? 1 : -1) * twice[i % 8], "E2M1");
    }
}

std::vector<char> read_bytes(const path & file) {
    std::ifstream stream(file, std::ios::binary);
    require(stream.good(), "cannot read " + file.string());
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

template <class T, size_t N>
void check_grid(const path & file, const T (&grid)[N]) {
    const auto bytes = read_bytes(file);
    require(bytes.size() == sizeof(grid) && std::memcmp(bytes.data(), grid, sizeof(grid)) == 0, file.string());
    std::printf("%s: %zu bytes match\n", file.filename().string().c_str(), sizeof(grid));
}

bool is_nan_word(uint32_t word) {
    return (word & 0x7fffffffU) > 0x7f800000U;
}

void check_capture(const path & root) {
    const auto tables = root / "tables";
    check_grid(tables / "iq1s.bin", mq::books.ternaryRows);
    check_grid(tables / "iq2xxs.bin", mq::grids.twoRows256);
    check_grid(tables / "iq2xs.bin", mq::grids.twoRows512);
    check_grid(tables / "iq2s.bin", mq::grids.twoRows1024);
    check_grid(tables / "iq3xxs.bin", mq::grids.threeRows256);
    check_grid(tables / "iq3s.bin", mq::grids.threeRows512);
    check_grid(tables / "iq4nl.bin", mq::grids.curveLevels);

    size_t types = 0, blocks = 0, values = 0, nan_pairs = 0, nan_changes = 0;
    for (uint32_t id = 0; id < q4::T_COUNT; ++id) {
        if (!q4::quant_can_dequantize(id)) continue;
        const auto * info = q4::get_type_info(id);
        std::string stem = info->name;
        for (char & c : stem) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        auto raw = read_bytes(root / "vectors" / (stem + ".bin"));
        const auto expected = read_bytes(root / "vectors" / (stem + ".f32"));
        require(!raw.empty() && raw.size() % info->bytes == 0, stem + " input length");
        const size_t count = raw.size() / info->bytes;
        std::vector<float> actual(count * info->block);
        require(expected.size() == actual.size() * sizeof(float), stem + " output length");
        raw.insert(raw.begin(), 0);  // exercise unaligned reads as well
        q4::dequantize_row(id, raw.data() + 1, actual.data(), actual.size());
        size_t pairs = 0, changes = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            const uint32_t word = std::bit_cast<uint32_t>(actual[i]);
            uint32_t ref;
            std::memcpy(&ref, expected.data() + sizeof(float) * i, sizeof(ref));
            // Invalid products may propagate a different NaN sign or payload.
            // All other words, including signed zeros, must agree bit for bit.
            if (is_nan_word(word) && is_nan_word(ref)) {
                ++pairs;
                changes += word != ref;
            } else if (word != ref) {
                throw std::runtime_error(stem + " differs at block " + std::to_string(i / info->block)
                                         + ", lane " + std::to_string(i % info->block));
            }
        }
        nan_pairs += pairs;
        nan_changes += changes;
        ++types;
        blocks += count;
        values += actual.size();
        std::printf("%s: %zu blocks, %zu exact, %zu NaN pairs (%zu differ)\n", info->name, count,
                    actual.size() - pairs, pairs, changes);
    }
    require(types == 29, "incomplete format coverage");
    std::printf("%zu types, %zu blocks, %zu exact, %zu NaN pairs (%zu differ)\n", types, blocks,
                values - nan_pairs, nan_pairs, nan_changes);
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        require(argc <= 2, "usage: q4_test_quant_blocks [CAPTURE_DIR]");
        check_generated();
        if (argc == 2) check_capture(argv[1]);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
