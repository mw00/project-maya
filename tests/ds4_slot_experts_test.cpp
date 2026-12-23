// tests/ds4_slot_experts_test.cpp - Unit tests for WS3 .experts sidecar format, resilience, and slot lifecycle.
#include "ds4_slot_experts.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace maya::ds4;
namespace fs = std::filesystem;

static int g_fail = 0;
#define EXPECT(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

static void test_roundtrip_and_resilience(const fs::path& dir) {
    const std::string bin = (dir / "slot-1000-1.bin").string();
    const std::string exp = slot_experts_path(bin);
    EXPECT(exp == (dir / "slot-1000-1.experts").string());

    std::vector<std::pair<int, int>> in = {{0, 12}, {1, 383}, {15, 7}, {39, 100}, {-1, 5}, {40, 2}, {3, 70000}};
    EXPECT(slot_experts_write(exp, 40, 40ull * 384ull, in));
    EXPECT(fs::exists(exp));
    EXPECT(!fs::exists(exp + ".tmp"));

    std::vector<std::pair<int, int>> out;
    EXPECT(slot_experts_read(exp, 40, 40ull * 384ull, out));
    EXPECT(out.size() == 4);
    EXPECT(out[0].first == 0 && out[0].second == 12);
    EXPECT(out[1].first == 1 && out[1].second == 383);
    EXPECT(out[2].first == 15 && out[2].second == 7);
    EXPECT(out[3].first == 39 && out[3].second == 100);

    // Geometry mismatch (different nl or n_exp_sum) must be rejected cleanly
    EXPECT(!slot_experts_read(exp, 41, 40ull * 384ull, out));
    EXPECT(!slot_experts_read(exp, 40, 40ull * 256ull, out));

    // Missing file returns false cleanly
    EXPECT(!slot_experts_read((dir / "does_not_exist.experts").string(), 40, 40ull * 384ull, out));

    // Truncated file rejected
    const std::string trunc = (dir / "slot-1000-2.experts").string();
    {
        std::ifstream src(exp, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
        EXPECT(bytes.size() > 16);
        std::ofstream dst(trunc, std::ios::binary | std::ios::trunc);
        dst.write(bytes.data(), (std::streamsize) (bytes.size() - 5));
    }
    EXPECT(!slot_experts_read(trunc, 40, 40ull * 384ull, out));

    // Bad magic rejected
    const std::string badm = (dir / "slot-1000-3.experts").string();
    {
        std::ifstream src(exp, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
        bytes[0] = 'X';
        std::ofstream dst(badm, std::ios::binary | std::ios::trunc);
        dst.write(bytes.data(), (std::streamsize) bytes.size());
    }
    EXPECT(!slot_experts_read(badm, 40, 40ull * 384ull, out));

    // Trailing garbage rejected
    const std::string garb = (dir / "slot-1000-4.experts").string();
    {
        std::ifstream src(exp, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
        bytes.push_back('Z');
        std::ofstream dst(garb, std::ios::binary | std::ios::trunc);
        dst.write(bytes.data(), (std::streamsize) bytes.size());
    }
    EXPECT(!slot_experts_read(garb, 40, 40ull * 384ull, out));
}

static void test_scanner_retention_and_orphans(const fs::path& dir) {
    // Simulate ds4_main startup scanner semantics: valid .experts kept & loaded, orphan .experts & .tmp removed.
    const fs::path sdir = dir / "scan";
    fs::create_directories(sdir);
    auto touch = [](const fs::path& p) { std::ofstream f(p, std::ios::binary); f << "x"; };

    const fs::path good_bin = sdir / "slot-2000-1.bin";
    const fs::path good_meta = sdir / "slot-2000-1.meta";
    const fs::path good_exp = sdir / "slot-2000-1.experts";
    const fs::path orphan_exp = sdir / "slot-2000-2.experts";
    const fs::path stale_tmp = sdir / "slot-2000-3.experts.tmp";
    touch(good_bin); touch(good_meta);
    EXPECT(slot_experts_write(good_exp.string(), 40, 15360ull, {{2, 55}, {15, 99}}));
    EXPECT(slot_experts_write(orphan_exp.string(), 40, 15360ull, {{0, 1}}));
    touch(stale_tmp);

    std::error_code ec;
    // Pass 1: recognize .bin/.meta/.experts, remove .tmp
    for (const auto& de : fs::directory_iterator(sdir, ec)) {
        const std::string fn = de.path().filename().string();
        if (fn.rfind("slot-", 0) != 0) continue;
        const bool is_bin = fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
        const bool is_meta = fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".meta") == 0;
        const bool is_exp = fn.size() > 13 && fn.compare(fn.size() - 8, 8, ".experts") == 0;
        if (!is_bin && !is_meta && !is_exp) fs::remove(de.path(), ec);
    }
    // Pass 2: remove orphan .experts without matching .meta
    for (const auto& de : fs::directory_iterator(sdir, ec)) {
        const std::string p = de.path().string(), fn = de.path().filename().string();
        if (fn.rfind("slot-", 0) != 0) continue;
        const bool is_exp = fn.size() > 13 && fn.compare(fn.size() - 8, 8, ".experts") == 0;
        if (is_exp && !fs::exists(p.substr(0, p.size() - 8) + ".meta", ec)) fs::remove(de.path(), ec);
    }
    EXPECT(fs::exists(good_exp));
    EXPECT(!fs::exists(orphan_exp));
    EXPECT(!fs::exists(stale_tmp));

    std::vector<std::pair<int, int>> loaded;
    EXPECT(slot_experts_read(good_exp.string(), 40, 15360ull, loaded));
    EXPECT(loaded.size() == 2 && loaded[0].first == 2 && loaded[0].second == 55 && loaded[1].first == 15 && loaded[1].second == 99);
}

int main() {
    const fs::path tmp = fs::temp_directory_path() / "ds4_slot_experts_test_tmp";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    test_roundtrip_and_resilience(tmp);
    test_scanner_retention_and_orphans(tmp);
    fs::remove_all(tmp, ec);
    if (g_fail == 0) std::printf("ds4_slot_experts_test: ALL OK\n");
    else std::printf("ds4_slot_experts_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
