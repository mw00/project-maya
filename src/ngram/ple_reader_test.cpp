// src/ngram/ple_reader_test.cpp - plan v0.3 P2: the direct SSD row reader against ground truth.
//
//   ple_reader_test --selftest [--dir D]        synthetic table file; CPU and disk only, no model, no GPU
//   ple_reader_test --gguf SHARD2 [--rows N]    the real table: Direct vs Mmap bytes for N random rows (+ the
//                                               16 rows of every token in --tokens FILE), with read latencies
//
// Every row the synthetic table holds encodes its own index, so a wrong offset, a straddle mishandled or a
// dedup slot mixed up shows as a mismatch rather than as plausible data.
#include "maya/kernels/ngram.hpp"
#include "maya/ngram/ple_reader.hpp"
#include "maya/platform/direct_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ng = maya::ngram;
namespace k = maya::kernels;
using maya::platform::now_us;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                            \
    do {                                                         \
        if (!(c)) {                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                   \
            std::fprintf(stderr, "\n");                          \
            ++g_fail;                                            \
        }                                                        \
    } while (0)

constexpr uint64_t HEADER = 192;   // the real shard's data offset, so rows are misaligned the same way

void expected_row(uint32_t row, uint32_t row_bytes, uint8_t* out) {
    for (uint32_t b = 0; b < row_bytes; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows, uint32_t row_bytes) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(row_bytes);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, row_bytes, r.data());
        f.write((const char*) r.data(), (std::streamsize) row_bytes);
    }
    return (bool) f;
}

bool check_rows(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t row_bytes,
                const char* what) {
    std::vector<uint8_t> out(rows.size() * row_bytes, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) { CHECK(false, "%s: collect failed: %s", what, err.c_str()); return false; }
    std::vector<uint8_t> want(row_bytes);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, want.size());
        else expected_row(rows[i], row_bytes, want.data());
        if (std::memcmp(want.data(), &out[i * row_bytes], row_bytes) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

void selftest_rows(const std::string& dir, uint32_t row_bytes) {
    const uint32_t N = (uint32_t) ((45u * 1024 * 1024) / row_bytes);   // ~45 MB: thousands of distinct pages
    const std::string path = dir + "/ple_reader_selftest_" + std::to_string(row_bytes) + ".bin";
    if (!make_table(path, N, row_bytes)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
    std::mt19937 rng(7);
    for (bool thr : {false, true})
    for (uint64_t cache : {0ull, 4096ull}) {
        for (uint32_t inflight : {1u, 8u, 64u}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path, HEADER, N, row_bytes, inflight, cache, err, thr), "open(%u): %s", row_bytes, err.c_str());
            // decode-shaped tickets: 16 random rows
            for (int t = 0; t < 200; ++t) {
                std::vector<uint32_t> rows(16);
                for (auto& r : rows) r = rng() % N;
                check_rows(rd, rows, N, row_bytes, "decode");
            }
            // rows that straddle a 4 KiB boundary
            std::vector<uint32_t> straddle;
            for (uint32_t r = 0; r < N && straddle.size() < 64; ++r) {
                const uint64_t a = HEADER + (uint64_t) r * row_bytes;
                if (a / 4096 != (a + row_bytes - 1) / 4096) straddle.push_back(r);
            }
            check_rows(rd, straddle, N, row_bytes, "straddle");
            // duplicates, neighbours on one page, the first and last rows, and out-of-range rows
            check_rows(rd, {5, 5, 6, 7, 5, 0, N - 1, N, 0xFFFFFFFFu, 44, 45}, N, row_bytes, "dedup/edges");
            // a prefill-shaped ticket much larger than the in-flight window
            std::vector<uint32_t> bulk(20000);
            for (auto& r : bulk) r = rng() % N;
            check_rows(rd, bulk, N, row_bytes, "bulk");
            // two tickets in flight at once, collected in reverse order
            std::vector<uint32_t> a(16), b(16);
            for (auto& r : a) r = rng() % N;
            for (auto& r : b) r = rng() % N;
            std::vector<uint8_t> oa(16 * row_bytes), ob(16 * row_bytes);
            const auto ta = rd.issue(a.data(), 16, oa.data());
            const auto tb = rd.issue(b.data(), 16, ob.data());
            CHECK(rd.collect(tb, err) && rd.collect(ta, err), "two tickets: %s", err.c_str());
            std::vector<uint8_t> want(row_bytes);
            for (int i = 0; i < 16; ++i) {
                expected_row(a[i], row_bytes, want.data());
                CHECK(!std::memcmp(want.data(), &oa[i * row_bytes], row_bytes), "ticket a row %d", i);
                expected_row(b[i], row_bytes, want.data());
                CHECK(!std::memcmp(want.data(), &ob[i * row_bytes], row_bytes), "ticket b row %d", i);
            }
            if (cache > 0) CHECK(rd.stats().cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }
    // fault injection: a delay must be observed, and must not change the bytes.  glm-dsa B0.6: 100 ms, longer than
    // any read here, so every completion arrives inside it and is held back (a 3 ms delay was shorter than a read
    // under a parallel ctest: nothing was held back and the late_injected check failed)
    const double delay_us = 100000;
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, row_bytes, 16, 0, err, thr), "open delayed(%u): %s", row_bytes, err.c_str());
        rd.set_injected_delay_us(delay_us);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const double t0 = now_us();
        check_rows(rd, rows, N, row_bytes, "delayed");
        CHECK(now_us() - t0 >= delay_us, "injected delay not observed (%.0f us)", now_us() - t0);
        CHECK(rd.stats().late_injected > 0, "no read was held back");
    }
    std::filesystem::remove(path);
}

void put_f16(uint8_t* p, uint16_t bits) {
    p[0] = (uint8_t) (bits & 0xFF);
    p[1] = (uint8_t) (bits >> 8);
}

void dequant_selftest() {
    CHECK(k::ple_row_bytes(k::PleRowFmt::IQ4_NL) == 90, "IQ4_NL row bytes");
    CHECK(k::ple_row_bytes(k::PleRowFmt::Q8_0) == 170, "Q8_0 row bytes");
    CHECK(k::ple_row_bytes(k::PleRowFmt::Q5_0) == 110, "Q5_0 row bytes");
    const int blocks = k::PLE_ROW_BLOCKS;

    // Q8_0: d = 0.5, q_i = (i % 64) - 32
    std::vector<uint8_t> q8(k::ple_row_bytes(k::PleRowFmt::Q8_0), 0);
    for (int b = 0; b < blocks; ++b) {
        uint8_t* blk = &q8[b * 34];
        put_f16(blk, 0x3800);
        for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) ((b * 32 + j) % 64 - 32);
    }
    float got[160], got2[160];
    k::q8_0_dequant_row(q8.data(), got);
    k::ple_dequant_row(k::PleRowFmt::Q8_0, q8.data(), got2);
    for (int i = 0; i < 160; ++i) {
        const float want = 0.5f * (float) (i % 64 - 32);
        CHECK(got[i] == want, "q8_0 dequant %d: %g != %g", i, got[i], want);
        CHECK(got2[i] == want, "q8_0 dispatch %d: %g != %g", i, got2[i], want);
    }

    // Q5_0: d = 0.5, varied high bits and nibbles
    const uint8_t qh_bits[4] = {0x5A, 0xC3, 0x96, 0x2D};
    std::vector<uint8_t> q5(k::ple_row_bytes(k::PleRowFmt::Q5_0), 0);
    for (int b = 0; b < blocks; ++b) {
        uint8_t* blk = &q5[b * 22];
        put_f16(blk, 0x3800);
        std::memcpy(blk + 2, qh_bits, 4);
        for (int j = 0; j < 16; ++j)
            blk[6 + j] = (uint8_t) (((b * 16 + j) & 0x0F) | (((b * 16 + j + 1) & 0x0F) << 4));
    }
    k::q5_0_dequant_row(q5.data(), got);
    k::ple_dequant_row(k::PleRowFmt::Q5_0, q5.data(), got2);
    const uint32_t qh = (uint32_t) qh_bits[0] | ((uint32_t) qh_bits[1] << 8) | ((uint32_t) qh_bits[2] << 16) |
                        ((uint32_t) qh_bits[3] << 24);
    for (int b = 0; b < blocks; ++b) {
        for (int j = 0; j < 16; ++j) {
            const uint8_t qs = q5[b * 22 + 6 + j];
            const int x0 = (qs & 0x0F) | (int) (((qh >> j) & 1u) << 4);
            const int x1 = (qs >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
            const float w0 = (float) (x0 - 16) * 0.5f, w1 = (float) (x1 - 16) * 0.5f;
            const int i = b * 32 + j;
            CHECK(got[i] == w0, "q5_0 dequant %d: %g != %g", i, got[i], w0);
            CHECK(got[i + 16] == w1, "q5_0 dequant %d: %g != %g", i + 16, got[i + 16], w1);
            CHECK(got2[i] == w0 && got2[i + 16] == w1, "q5_0 dispatch %d", i);
        }
    }
}

int selftest(const std::string& dir) {
    for (uint32_t row_bytes : {(uint32_t) ng::ROW_BYTES, (uint32_t) k::ple_row_bytes(k::PleRowFmt::Q8_0),
                               (uint32_t) k::ple_row_bytes(k::PleRowFmt::Q5_0)})
        selftest_rows(dir, row_bytes);
    dequant_selftest();
    for (uint32_t bad : {0u, ng::PAGE + 1}) {
        ng::PleReader rd;
        std::string err;
        CHECK(!rd.open(dir + "/does-not-exist.bin", HEADER, 1, bad, 16, 0, err, false),
              "open accepted row_bytes %u", bad);
        CHECK(err.find("row_bytes") != std::string::npos, "row_bytes %u error: %s", bad, err.c_str());
    }
    std::printf("ple_reader selftest: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

int real(const std::string& gguf, int n_random, const std::string& tokens_path, uint32_t inflight, bool direct_first,
         bool direct_only, bool sync_submit) {
    k::PleTable mm, direct;
    std::string err;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    k::PleIoOptions dopt;
    dopt.cache_rows = 0;                               // measure the SSD, not the cache
    dopt.max_inflight = inflight;
    dopt.io_thread = !sync_submit;
    // `--direct-only` measures the direct path with NO mapping of the file alive anywhere in the process: a
    // live section on the same file forces the file system to keep cached and non-cached views coherent.
    if (!direct_only && !mm.open(gguf, err, mo)) { std::fprintf(stderr, "mmap open: %s\n", err.c_str()); return 2; }
    if (!direct.open(gguf, err, dopt)) { std::fprintf(stderr, "direct open: %s\n", err.c_str()); return 2; }
    std::vector<std::vector<uint32_t>> tickets;
    std::mt19937_64 rng(11);
    for (int t = 0; t < n_random / 16; ++t) {
        std::vector<uint32_t> r(16);
        for (auto& x : r) x = (uint32_t) (rng() % direct.rows());
        tickets.push_back(r);
    }
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const k::PleConsts C = k::ple_artifact_consts();
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            std::vector<uint32_t> r(16);
            k::ngram_rows(&ids[i], prev, 1, C, r.data());
            tickets.push_back(r);
        }
    }
    std::vector<float> a(k::NG_N_EMBD), b(k::NG_N_EMBD);
    double t_mm = 0, t_dir = 0, t_issue = 0;
    for (const auto& r : tickets) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool do_direct = (pass == 0) == direct_first;
            const double t0 = now_us();
            if (!do_direct) {
                if (direct_only) continue;
                mm.gather(r.data(), a.data());
                t_mm += now_us() - t0;
            } else {
                const double ti = now_us();
                const bool issued = direct.issue(r.data());
                t_issue += now_us() - ti;
                if (!issued || !direct.collect(b.data(), err)) {
                    std::fprintf(stderr, "direct: %s\n", err.c_str());
                    return 1;
                }
                t_dir += now_us() - t0;
            }
        }
        if (!direct_only)
            CHECK(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), "token rows differ between mmap and direct");
    }
    std::printf("tokens %zu: mmap %.1f us/token, direct %.1f us/token (issue on this thread %.1f us)\n%s\n",
                tickets.size(), t_mm / (double) tickets.size(), t_dir / (double) tickets.size(),
                t_issue / (double) tickets.size(), direct.io_report().c_str());
    std::printf("ple_reader real-table check: %s\n", g_fail ? "FAILED" : "OK (bit-identical)");
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf, dir = std::filesystem::temp_directory_path().string(), tokens;
    int rows = 20000;
    uint32_t inflight = 64;
    bool direct_first = false;
    bool direct_only = false;
    bool sync_submit = false;
    bool self = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") self = true;
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
        else if (a == "--inflight" && i + 1 < argc) inflight = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--direct-first") direct_first = true;
        else if (a == "--direct-only") direct_only = true;
        else if (a == "--sync") sync_submit = true;
        else { std::fprintf(stderr, "usage: ple_reader_test --selftest [--dir D] | --gguf SHARD2 [--rows N] [--tokens F]\n"); return 2; }
    }
    if (self) return selftest(dir);
    if (!gguf.empty()) return real(gguf, rows, tokens, inflight, direct_first, direct_only, sync_submit);
    std::fprintf(stderr, "nothing to do\n");
    return 2;
}
