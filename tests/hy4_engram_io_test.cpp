// tests/hy4_engram_io_test.cpp - unit tests for hy4::EngramIo (bounded row LRU cache + Linux O_DIRECT reader).
#include "../src/hy4/hy4_engram_io.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);                     \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

uint8_t row_byte(uint64_t row, size_t j) {
    return static_cast<uint8_t>((row * 131ULL + j * 17ULL + 29ULL) & 0xffULL);
}

uint16_t row_scale(uint64_t row) {
    return static_cast<uint16_t>(0x3c00U + (row & 0x3ffU));
}

std::string temp_path(const char* suffix) {
#if defined(_WIN32)
    const char* tmp = std::getenv("TEMP");
    const std::string dir = (tmp && *tmp) ? std::string(tmp) : std::string(".");
    return dir + "\\hy4_engram_io_test_" + suffix;
#else
    return std::string("/tmp/hy4_engram_io_test_") + std::to_string(static_cast<long long>(::getpid())) + "_" + suffix;
#endif
}

void test_env_parsers() {
    CHECK(hy4::EngramIo::parse_lru_mb(nullptr, 64) == 64, "default lru mb on null");
    CHECK(hy4::EngramIo::parse_lru_mb("", 64) == 64, "default lru mb on empty");
    CHECK(hy4::EngramIo::parse_lru_mb("0", 64) == 0, "zero disables lru");
    CHECK(hy4::EngramIo::parse_lru_mb("-10", 64) == 0, "negative disables lru");
    CHECK(hy4::EngramIo::parse_lru_mb("128", 64) == 128, "explicit lru mb");
    CHECK(hy4::EngramIo::parse_lru_mb("999999", 64) == hy4::EngramIo::kMaxLruMb, "clamped max lru mb");

    CHECK(hy4::EngramIo::parse_bool_env(nullptr, false) == false, "bool default false");
    CHECK(hy4::EngramIo::parse_bool_env(nullptr, true) == true, "bool default true");
    CHECK(hy4::EngramIo::parse_bool_env("0", true) == false, "bool 0");
    CHECK(hy4::EngramIo::parse_bool_env("off", true) == false, "bool off");
    CHECK(hy4::EngramIo::parse_bool_env("1", false) == true, "bool 1");
    CHECK(hy4::EngramIo::parse_bool_env("on", false) == true, "bool on");
}

void test_zero_ram_lru_disabled() {
    constexpr uint64_t kRows = 256;
    constexpr size_t kRowBytes = 96;
    std::vector<uint8_t> table(kRows * kRowBytes);
    std::vector<uint8_t> scales(kRows * 2);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (size_t j = 0; j < kRowBytes; ++j) table[r * kRowBytes + j] = row_byte(r, j);
        const uint16_t s = row_scale(r);
        std::memcpy(scales.data() + r * 2, &s, 2);
    }

    hy4::EngramIo io;
    hy4::EngramIo::Config cfg;
    cfg.mmap_table = table.data();
    cfg.table_bytes = table.size();
    cfg.total_rows = kRows;
    cfg.row_bytes = kRowBytes;
    cfg.mmap_scale = scales.data();
    cfg.scale_bytes = scales.size();
    cfg.request_direct = false;
    cfg.lru_budget_bytes = 0;

    CHECK(io.init(cfg), "init with lru_budget_bytes=0");
    CHECK(!io.lru_enabled(), "lru disabled when budget=0");
    CHECK(io.capacity() == 0, "zero capacity when budget=0");
    CHECK(io.budget_bytes() == 0, "zero bytes allocated when budget=0");

    std::vector<uint8_t> dst(kRowBytes);
    uint16_t sc = 0;
    for (uint64_t r = 0; r < kRows; ++r) {
        CHECK(!io.fetch(r, dst.data(), &sc), "always miss when lru=0");
        CHECK(std::memcmp(dst.data(), table.data() + r * kRowBytes, kRowBytes) == 0, "exact row bytes");
        CHECK(sc == row_scale(r), "exact bf16 scale");
    }
    const auto st = io.stats();
    CHECK(st.lookups == kRows, "lookups count");
    CHECK(st.hits == 0, "zero hits");
    CHECK(st.mmap_reads == kRows, "mmap reads count");
}

void test_bounded_lru_and_eviction() {
    constexpr uint64_t kRows = 512;
    constexpr size_t kRowBytes = 96;
    std::vector<uint8_t> table(kRows * kRowBytes);
    std::vector<uint8_t> scales(kRows * 2);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (size_t j = 0; j < kRowBytes; ++j) table[r * kRowBytes + j] = row_byte(r, j);
        const uint16_t s = row_scale(r);
        std::memcpy(scales.data() + r * 2, &s, 2);
    }

    // Budget sized for exactly 1 set (8 ways): proves exact LRU eviction order.
    const uint64_t one_set_budget = 72ULL + 8ULL * (kRowBytes + 2ULL) + 64ULL;
    hy4::EngramIo io;
    hy4::EngramIo::Config cfg;
    cfg.mmap_table = table.data();
    cfg.table_bytes = table.size();
    cfg.total_rows = kRows;
    cfg.row_bytes = kRowBytes;
    cfg.mmap_scale = scales.data();
    cfg.scale_bytes = scales.size();
    cfg.request_direct = false;
    cfg.lru_budget_bytes = one_set_budget;

    CHECK(io.init(cfg), "init single-set lru");
    CHECK(io.lru_enabled(), "lru enabled");
    CHECK(io.capacity() == hy4::EngramIo::kWays, "exact 8-way capacity");
    CHECK(io.budget_bytes() <= one_set_budget, "strictly respects byte budget");

    std::vector<uint8_t> dst(kRowBytes);
    uint16_t sc = 0;
    // Fill 8 rows [0..7] -> 0 is LRU, 7 is MRU.
    for (uint64_t r = 0; r < 8; ++r) {
        CHECK(!io.fetch(r, dst.data(), &sc), "cold fill miss");
        CHECK(std::memcmp(dst.data(), table.data() + r * kRowBytes, kRowBytes) == 0, "fill bytes match");
        CHECK(sc == row_scale(r), "fill scale match");
    }
    // Touch row 0 -> now row 0 is MRU, row 1 is LRU.
    CHECK(io.fetch(0, dst.data(), &sc), "touch row 0 hits");
    CHECK(std::memcmp(dst.data(), table.data(), kRowBytes) == 0, "hit bytes match");
    CHECK(sc == row_scale(0), "hit scale match");

    // Insert row 8 -> must evict row 1 (not row 0).
    CHECK(!io.fetch(8, dst.data(), &sc), "insert row 8 misses");
    CHECK(io.lookup_cached(0, dst.data(), &sc), "row 0 survived eviction");
    CHECK(!io.lookup_cached(1, dst.data(), &sc), "row 1 was evicted as LRU");

    const auto st = io.stats();
    CHECK(st.evictions == 1, "exactly one eviction");
    CHECK(st.hits >= 2, "at least two hits");
}

void test_odirect_parity_and_threads() {
    // Non-page-aligned base offset (512 + 37) and rows straddling 4096-byte page boundaries,
    // plus both 96B (F8_E4M3) and 192B (BF16) row sizes, and tail rows right at EOF.
    for (size_t row_bytes : {size_t{96}, size_t{192}}) {
        constexpr uint64_t kRows = 600;
        constexpr uint64_t kBaseOff = 549;  // intentionally unaligned
        std::vector<uint8_t> file_buf(static_cast<size_t>(kBaseOff + kRows * row_bytes), 0xA5);
        std::vector<uint8_t> scale_buf(static_cast<size_t>(kRows * 2), 0);

        for (uint64_t r = 0; r < kRows; ++r) {
            uint8_t* p = file_buf.data() + static_cast<size_t>(kBaseOff + r * row_bytes);
            for (size_t j = 0; j < row_bytes; ++j) p[j] = row_byte(r, j);
            const uint16_t s = row_scale(r);
            std::memcpy(scale_buf.data() + r * 2, &s, 2);
        }

        const std::string tpath = temp_path(row_bytes == 96 ? "tbl96.bin" : "tbl192.bin");
        const std::string spath = temp_path(row_bytes == 96 ? "scl96.bin" : "scl192.bin");
        {
            std::ofstream tf(tpath, std::ios::binary | std::ios::trunc);
            tf.write(reinterpret_cast<const char*>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
            std::ofstream sf(spath, std::ios::binary | std::ios::trunc);
            sf.write(reinterpret_cast<const char*>(scale_buf.data()), static_cast<std::streamsize>(scale_buf.size()));
        }

        hy4::EngramIo io;
        hy4::EngramIo::Config cfg;
        cfg.mmap_table = file_buf.data() + kBaseOff;
        cfg.table_bytes = static_cast<size_t>(kRows * row_bytes);
        cfg.total_rows = kRows;
        cfg.row_bytes = row_bytes;
        cfg.table_path = tpath;
        cfg.table_base_off = kBaseOff;
        cfg.mmap_scale = scale_buf.data();
        cfg.scale_bytes = scale_buf.size();
        cfg.scale_path = spath;
        cfg.request_direct = true;
        cfg.request_direct_scales = true;
        cfg.lru_budget_bytes = 32ULL * 1024ULL;  // small bounded cache to exercise evictions + concurrency

        CHECK(io.init(cfg), "init file-backed EngramIo");

        std::atomic<int> bad{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t]() {
                std::vector<uint8_t> dst(row_bytes);
                for (int iter = 0; iter < 4; ++iter) {
                    for (uint64_t i = 0; i < kRows; ++i) {
                        const uint64_t r = (i * 13ULL + static_cast<uint64_t>(t) * 7ULL) % kRows;
                        uint16_t sc = 0;
                        io.fetch(r, dst.data(), &sc);
                        const uint8_t* ref = file_buf.data() + static_cast<size_t>(kBaseOff + r * row_bytes);
                        if (std::memcmp(dst.data(), ref, row_bytes) != 0 || sc != row_scale(r)) {
                            bad.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        CHECK(bad.load() == 0, "concurrent O_DIRECT + LRU reads are 100% bit-exact");
        const auto st = io.stats();
        CHECK(st.lookups == 8ULL * 4ULL * kRows, "total concurrent lookups match");
        CHECK(st.hits > 0, "concurrent LRU cache served hits");

        io.close();
        std::remove(tpath.c_str());
        std::remove(spath.c_str());
    }
}

}  // namespace

int main() {
    test_env_parsers();
    test_zero_ram_lru_disabled();
    test_bounded_lru_and_eviction();
    test_odirect_parity_and_threads();
    if (g_fail != 0) {
        std::fprintf(stderr, "hy4_engram_io_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("hy4_engram_io_test: PASS\n");
    return 0;
}
