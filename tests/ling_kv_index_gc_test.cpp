// GC test for src/ling/ling_kv_index.hpp: a bad segment expires every checkpoint that
// references it plus all descendants, and orphan .seg/.ckpt files are removed.
// Build: g++ -std=c++20 -I src/ling tests/ling_kv_index_gc_test.cpp -lsqlite3 -o /tmp/kvindex_gc_test
#include "ling_kv_index.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace ling::kv_index;

static std::set<std::string> g_bad;
static bool mock_verify(const std::string&, const std::string& hash, std::string& err) {
    if (g_bad.count(hash)) { err = "mock bad segment"; return false; }
    return true;
}

static std::vector<int32_t> range(int a, int b) {
    std::vector<int32_t> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

static void touch_file(const std::string& p) {
    std::ofstream f(p);
    f << "x";
}

int main() {
    const std::string dir = "/tmp/kvindex_gc_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir + "/segments");
    std::filesystem::create_directories(dir + "/ckpt");
    std::string err;
    Db db;
    if (!db.open(dir, err)) { std::printf("open: %s\n", err.c_str()); return 1; }

    // Tree: A(8) <- B(16) <- D(19).  C is a SEPARATE root (different token prefix),
    // so an s1 failure must not touch it.
    CkptRow A; A.rid = "A"; A.n_tokens = 8;  A.last_used_ms = 100; A.ckpt_bytes = 10; A.tokens = range(0, 8);  A.segs = {{"s1", 100}};
    CkptRow B; B.rid = "B"; B.n_tokens = 16; B.last_used_ms = 200; B.ckpt_bytes = 10; B.tokens = range(0, 16); B.segs = {{"s1", 100}};
    CkptRow D; D.rid = "D"; D.n_tokens = 19; D.last_used_ms = 300; D.ckpt_bytes = 10; D.tokens = range(0, 19); D.segs = {{"s1", 100}, {"s3", 300}};
    CkptRow C; C.rid = "C"; C.n_tokens = 10; C.last_used_ms = 150; C.ckpt_bytes = 10;
    C.tokens = range(200, 210); C.segs = {{"s2", 200}};
    assert(db.upsert_ckpt(A, err));
    assert(db.upsert_ckpt(B, err));
    assert(db.upsert_ckpt(D, err));
    assert(db.upsert_ckpt(C, err));

    for (auto h : {"s1", "s2", "s3"}) touch_file(dir + "/segments/" + h + ".seg");
    for (auto r : {"A", "B", "C", "D"}) touch_file(dir + "/ckpt/" + r + ".ckpt");
    touch_file(dir + "/segments/zzz.seg");   // orphan segment
    touch_file(dir + "/ckpt/zzz.ckpt");      // orphan checkpoint

    // s1 is corrupt -> A, B and D (all reference s1) expire; C (s2) survives.
    g_bad = {"s1"};
    size_t expired = 0, files = 0;
    assert(db.gc(dir, mock_verify, &expired, &files, err));
    assert(expired == 3);

    std::vector<CkptRow> rows;
    assert(db.load_all(rows, err));
    assert(rows.size() == 1 && rows[0].rid == "C");

    assert(!std::filesystem::exists(dir + "/ckpt/A.ckpt"));
    assert(!std::filesystem::exists(dir + "/ckpt/B.ckpt"));
    assert(!std::filesystem::exists(dir + "/ckpt/D.ckpt"));
    assert(!std::filesystem::exists(dir + "/segments/s1.seg"));
    assert(!std::filesystem::exists(dir + "/segments/s3.seg"));   // only D referenced it -> orphan
    assert(!std::filesystem::exists(dir + "/segments/zzz.seg"));
    assert(!std::filesystem::exists(dir + "/ckpt/zzz.ckpt"));
    assert(std::filesystem::exists(dir + "/ckpt/C.ckpt"));
    assert(std::filesystem::exists(dir + "/segments/s2.seg"));

    std::printf("GC TEST OK (expired=%zu files=%zu remaining=C)\n", expired, files);
    return 0;
}
