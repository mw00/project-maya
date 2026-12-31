// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/side_table.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::side;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("side table test failed: ") + what);
}

template<class F>
void refuses(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected refusal");
}

table_desc make_table(row_type type, uint64_t rows, uint32_t values, float scale = 1.0f, uint32_t kind = 1) {
    table_desc t{};
    t.struct_size = sizeof t;
    t.kind = kind;
    t.type = type;
    t.rows = rows;
    t.values = values;
    t.encoded = static_cast<uint32_t>(row_bytes(type, values));
    t.scale = scale;
    return t;
}

void codec_checks() {
    require(row_bytes(row_f32, 8) == 32, "f32 size");
    require(row_bytes(row_f16, 8) == 16, "f16 size");
    require(row_bytes(row_bf16, 8) == 16, "bf16 size");
    require(row_bytes(row_int8, 8) == 8, "int8 size");
    require(row_bytes(row_q8_0, 64) == 68, "q8_0 size");
    require(row_bytes(row_mxfp8, 64) == 66, "mxfp8 size");
    require(row_bytes(row_nvfp4, 32) == 18, "nvfp4 size");
    require(row_bytes(row_q8_0, 33) == 0, "q8_0 geometry refusal");
    require(row_bytes(static_cast<row_type>(99), 32) == 0, "unknown type geometry");
    require(row_bytes(row_nvfp4, 15) == 0, "nvfp4 geometry refusal");

    std::vector<float> src(64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.37f + 0.05f;
    std::vector<float> dst(64);

    for (row_type type : {row_f32, row_f16, row_bf16, row_int8, row_q8_0, row_mxfp8, row_nvfp4}) {
        const float scale = 0.75f;
        std::vector<uint8_t> enc(static_cast<size_t>(row_bytes(type, 64)));
        encode_row(type, 64, src.data(), scale, enc.data());
        decode_row(type, 64, enc.data(), scale, dst.data());
        for (size_t i = 0; i < src.size(); ++i) {
            require(std::isfinite(dst[i]), "finite decode");
            const float want = src[i];
            const float err = std::fabs(dst[i] - want);
            float bound = 0.05f;
            if (type == row_f32) bound = 1e-6f * std::fabs(want) + 1e-7f;
            if (type == row_int8) bound = 0.55f * scale;
            if (type == row_f16) bound = 0.001f * std::fabs(want) + 0.001f;
            if (type == row_bf16) bound = 0.01f * std::fabs(want) + 0.001f;
            if (type == row_q8_0) bound = 0.02f * std::fabs(want) + 0.02f;
            if (type == row_mxfp8) bound = 0.08f * std::fabs(want) + 0.03f;
            if (type == row_nvfp4) bound = 0.35f * std::fabs(want) + 0.15f;
            if (err > bound) {
                std::fprintf(stderr, "type %u value %zu want %g got %g err %g bound %g\n", type, i, want, dst[i], err,
                             bound);
                throw std::runtime_error("decode accuracy");
            }
        }
    }

    // Special FP values survive F32 and become NaN / infinity in F16.
    const float specials[4] = {std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(), -0.0f, 3.5f};
    std::vector<uint8_t> enc(static_cast<size_t>(row_bytes(row_f16, 4)));
    encode_row(row_f16, 4, specials, 1.0f, enc.data());
    decode_row(row_f16, 4, enc.data(), 1.0f, dst.data());
    require(std::isnan(dst[0]) && std::isinf(dst[1]) && dst[1] > 0 && dst[2] == 0.0f &&
                std::signbit(dst[2]) && dst[3] == 3.5f, "f16 specials");

    // Zero blocks encode without NaN.
    std::vector<float> zeros(64, 0.0f);
    for (row_type type : {row_q8_0, row_mxfp8, row_nvfp4}) {
        std::vector<uint8_t> e(static_cast<size_t>(row_bytes(type, 64)));
        encode_row(type, 64, zeros.data(), 1.0f, e.data());
        decode_row(type, 64, e.data(), 1.0f, dst.data());
        for (float v : dst) require(v == 0.0f, "zero block");
    }
    refuses([] {
        std::vector<uint8_t> e(32);
        std::vector<float> z(8, 0.0f);
        encode_row(row_f32, 8, z.data(), 0.0f, e.data());
    });
}

struct Fixture {
    table_desc          table{};
    std::vector<uint8_t> bytes;
    std::vector<float>  rows;  // decoded reference rows
};

Fixture make_fixture() {
    Fixture f;
    f.table = make_table(row_q8_0, 32, 64, 1.25f, 7);
    f.bytes.resize(static_cast<size_t>(f.table.rows) * f.table.encoded);
    f.rows.resize(static_cast<size_t>(f.table.rows) * f.table.values);
    std::vector<float> raw(f.table.values);
    for (uint64_t r = 0; r < f.table.rows; ++r) {
        for (uint32_t i = 0; i < f.table.values; ++i) {
            raw[i] = std::sin(static_cast<float>(r * 31 + i * 7) * 0.13f) * 3.0f;
        }
        encode_row(row_q8_0, f.table.values, raw.data(), f.table.scale,
                   f.bytes.data() + r * f.table.encoded);
        decode_row(row_q8_0, f.table.values, f.bytes.data() + r * f.table.encoded, f.table.scale,
                   f.rows.data() + r * f.table.values);
    }
    return f;
}

void reader_checks() {
    Fixture f = make_fixture();
    const uint32_t ids[8] = {3, 1, 30, 7, 1, 0, 15, 3};
    std::vector<float> decoded(8 * 64);
    for (size_t i = 0; i < 8; ++i) {
        std::memcpy(decoded.data() + i * 64, f.rows.data() + static_cast<size_t>(ids[i]) * 64, 64 * sizeof(float));
    }

    // Direct (uncached) path, batch prefetch and per-row reads give the same bits.
    for (bool prefetch : {true, false}) {
        Reader direct(f.table, memory_source(f.bytes.data(), f.bytes.size()), 0);
        require(direct.capacity() == 0 && direct.resident_bytes() == 0, "zero cache");
        std::vector<float> out(8 * 64);
        direct.gather(ids, 8, out.data(), prefetch);
        require(std::memcmp(out.data(), decoded.data(), decoded.size() * sizeof(float)) == 0, "direct bits");
        require(direct.stats().lookups == 8 && direct.stats().hits == 0, "direct counters");
        require(direct.check().empty(), "direct check");
        if (prefetch) require(direct.source_calls() == 1, "prefetch one source call");
        if (!prefetch) require(direct.source_calls() == 8, "per-row source calls");
    }

    // A bounded cache never holds more than its byte budget and batches reads.
    const uint64_t budget = 6 * f.table.encoded + 5;
    Reader reader(f.table, memory_source(f.bytes.data(), f.bytes.size()), budget);
    require(reader.capacity() == 6, "floor capacity");
    require(reader.resident_bytes() == 0, "empty cache");
    std::vector<float> out(8 * 64);
    reader.gather(ids, 8, out.data(), true);
    require(std::memcmp(out.data(), decoded.data(), decoded.size() * sizeof(float)) == 0, "cached bits");
    require(reader.source_calls() == 1, "batch read");
    require(reader.resident_bytes() <= budget, "resident within budget");
    require(reader.check().empty(), "cache check");
    const auto first = reader.stats();
    require(first.hits == 0 && first.rows_read == 8 && first.bypass == 0, "first counters");
    reader.gather(ids, 8, out.data(), true);
    require(std::memcmp(out.data(), decoded.data(), decoded.size() * sizeof(float)) == 0, "warm bits");
    require(reader.stats().hits >= 6, "warm hits");

    // Pinning protects slots from eviction; all-pinned reads bypass the cache.
    uint32_t pins[6] = {};
    const uint32_t all[6] = {0, 1, 2, 3, 4, 5};
    reader.prefetch(all, 6);
    reader.pin(all, 6, pins, true);
    require(reader.check().empty(), "pin check");
    std::vector<float> single(64);
    const uint32_t other = 20;
    reader.gather(&other, 1, single.data(), true);
    const std::vector<float> want_single(f.rows.begin() + 20 * 64, f.rows.begin() + 21 * 64);
    require(std::memcmp(single.data(), want_single.data(), 64 * sizeof(float)) == 0, "bypass bits");
    for (int i = 0; i < 6; ++i) {
        require(reader.row_data(static_cast<uint32_t>(i), pins[i]) != nullptr, "pinned data");
    }
    const uint8_t * p0 = reader.row_data(0, pins[0]);
    require(std::memcmp(p0, f.bytes.data(), f.table.encoded) == 0, "pinned bytes");
    refuses([&] { reader.clear_cache(); });
    reader.unpin(pins, 6);
    require(reader.check().empty(), "unpin check");
    refuses([&] { reader.unpin(pins, 1); });

    // Pinning with no cache room uses bypass slots and still returns valid data.
    Reader tiny(f.table, memory_source(f.bytes.data(), f.bytes.size()), f.table.encoded);
    uint32_t tpins[3] = {};
    const uint32_t tids[3] = {4, 9, 1};
    tiny.pin(tids, 3, tpins, true);
    require(tiny.check().empty(), "bypass pin check");
    for (int i = 0; i < 3; ++i) {
        const uint8_t * raw = tiny.row_data(tids[i], tpins[i]);
        std::vector<float> v(64);
        decode_row(row_q8_0, 64, raw, f.table.scale, v.data());
        require(std::memcmp(v.data(), f.rows.data() + tids[i] * 64, 64 * sizeof(float)) == 0, "bypass pin bits");
    }
    tiny.unpin(tpins, 3);
    require(tiny.check().empty(), "bypass unpin");

    refuses([&] {
        uint32_t bad = 32;
        reader.gather(&bad, 1, single.data(), true);
    });
    refuses([&] { reader.gather(nullptr, 1, single.data(), true); });

    // Descriptors are checked.
    table_desc bad = f.table;
    bad.encoded += 1;
    refuses([&] { Reader r(bad, memory_source(f.bytes.data(), f.bytes.size()), 0); });
    bad = f.table;
    bad.scale = 0.0f;
    refuses([&] { Reader r(bad, memory_source(f.bytes.data(), f.bytes.size()), 0); });
    bad = f.table;
    bad.rows = 0;
    refuses([&] { Reader r(bad, memory_source(f.bytes.data(), f.bytes.size()), 0); });
    source_v1 empty{};
    empty.struct_size = sizeof empty;
    refuses([&] { Reader r(f.table, empty, 0); });
}

void file_checks(const std::string & dir) {
    Fixture f = make_fixture();
    const std::string path = dir + "/side_table_test.bin";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(f.bytes.data()), static_cast<std::streamsize>(f.bytes.size()));
        require(static_cast<bool>(out), "write fixture");
    }
    std::string err;
    auto reader = open_file(path.c_str(), f.table, 4 * f.table.encoded, false, &err);
    require(reader != nullptr, "open file reader");
    require(reader->check().empty(), "file reader check");
    const uint32_t ids[4] = {31, 0, 12, 5};
    std::vector<float> out(4 * 64);
    reader->gather(ids, 4, out.data(), true);
    for (int i = 0; i < 4; ++i) {
        require(std::memcmp(out.data() + i * 64, f.rows.data() + ids[i] * 64, 64 * sizeof(float)) == 0,
                "file bits");
    }
    require(reader->source_calls() == 1, "file batch read");
    reader->gather(ids, 4, out.data(), true);
    require(reader->source_calls() == 1, "file cache hit");
    (void)reader->direct_io();  // either direct I/O or its buffered fallback is valid
    // A direct request either succeeds directly or falls back safely.
    auto direct = open_file(path.c_str(), f.table, 0, true, &err);
    require(direct != nullptr, "direct open");
    direct->gather(ids, 4, out.data(), true);
    for (int i = 0; i < 4; ++i) {
        require(std::memcmp(out.data() + i * 64, f.rows.data() + ids[i] * 64, 64 * sizeof(float)) == 0,
                "direct file bits");
    }
    // Short file and bad descriptor are refused with messages.
    require(open_file("/no/such/side/table.bin", f.table, 0, false, &err) == nullptr && !err.empty(),
            "missing file refusal");
    const std::string short_path = dir + "/side_table_short.bin";
    {
        std::ofstream out(short_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(f.bytes.data()),
                  static_cast<std::streamsize>(f.bytes.size() - 1));
    }
    require(open_file(short_path.c_str(), f.table, 0, false, &err) == nullptr, "short file refusal");
    std::remove(path.c_str());
    std::remove(short_path.c_str());
}
}  // namespace

int main(int argc, char ** argv) {
    try {
        codec_checks();
        reader_checks();
        file_checks(argc > 1 ? argv[1] : ".");
        std::cout << "Side table checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
