// Unit test for src/ling/ling_kv_index.hpp: prefix tree, upward-only touch, leaf-first
// LRU eviction, and segment reference counting.  Build: g++ -std=c++20 -I src/ling \
// tests/ling_kv_index_test.cpp -lsqlite3 -o /tmp/kvindex_test
#include "ling_kv_index.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <vector>

using namespace ling::kv_index;

static std::vector<int32_t> range(int a, int b) {
    std::vector<int32_t> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

int main() {
    const std::string dir = "/tmp/kvindex_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir + "/segments");
    std::filesystem::create_directories(dir + "/ckpt");

    std::string err;
    Db db;
    if (!db.open(dir, err)) { std::printf("open failed: %s\n", err.c_str()); return 1; }

    CkptRow A; A.rid = "A"; A.n_tokens = 8;  A.last_used_ms = 100; A.ckpt_bytes = 10; A.tokens = range(0, 8);
    A.segs = {{"s1", 100}};
    CkptRow B; B.rid = "B"; B.n_tokens = 16; B.last_used_ms = 200; B.ckpt_bytes = 10; B.tokens = range(0, 16);
    B.segs = {{"s1", 100}};
    CkptRow C; C.rid = "C"; C.n_tokens = 10; C.last_used_ms = 150; C.ckpt_bytes = 10;
    C.tokens = range(0, 8); C.tokens.push_back(99); C.tokens.push_back(100); C.segs = {{"s2", 200}};
    CkptRow D; D.rid = "D"; D.n_tokens = 17; D.last_used_ms = 300; D.ckpt_bytes = 10;
    D.tokens = range(0, 16); D.tokens.push_back(77); D.segs = {{"s1", 100}, {"s3", 300}};

    assert(db.upsert_ckpt(A, err));
    assert(db.upsert_ckpt(B, err));
    assert(db.upsert_ckpt(C, err));
    assert(db.upsert_ckpt(D, err));

    auto get = [&](const std::string& rid) {
        std::vector<CkptRow> rows;
        assert(db.load_all(rows, err));
        for (auto& r : rows) if (r.rid == rid) return r;
        std::printf("missing %s\n", rid.c_str());
        std::abort();
    };
    assert(get("A").parent.empty());
    assert(get("B").parent == "A");
    assert(get("C").parent == "A");   // C = [0..8,99,100], longest strict prefix A
    assert(get("D").parent == "B");   // D = [0..16,77], longest strict prefix B
    std::printf("tree parents OK: B<-A, C<-A, D<-B\n");

    // touch with a request covering only A -> only A refreshed.
    {
        auto req = range(0, 8);
        for (int i = 50; i < 60; ++i) req.push_back(i);
        size_t n = 0;
        assert(db.touch(req, 999, &n, err));
        assert(n == 1);
        assert(get("A").last_used_ms == 999);
        assert(get("B").last_used_ms == 200);
        assert(get("C").last_used_ms == 150);
        assert(get("D").last_used_ms == 300);
    }
    // touch with [0..16] covers A and B, not C (C diverges at 8) nor D (D is longer).
    {
        auto req = range(0, 16);
        size_t n = 0;
        assert(db.touch(req, 1000, &n, err));
        assert(n == 2);
        assert(get("A").last_used_ms == 1000);
        assert(get("B").last_used_ms == 1000);
        assert(get("C").last_used_ms == 150);
        assert(get("D").last_used_ms == 300);
    }
    // touch with [0..16,77,78] covers A, B, D (D prefix), not C.
    {
        auto req = range(0, 16);
        req.push_back(77);
        req.push_back(78);
        size_t n = 0;
        assert(db.touch(req, 1001, &n, err));
        assert(n == 3);
        assert(get("D").last_used_ms == 1001);
    }
    std::printf("touch upward-only OK\n");

    // total = 40 ckpt + 600 seg = 640.  Cap 450 forces exactly one deletion: C is the
    // oldest leaf (150), so C goes and frees s2 (200).
    {
        size_t ev = 0;
        assert(db.evict(450, 0, "", &ev, err));
        assert(ev == 1);
        std::vector<CkptRow> rows;
        assert(db.load_all(rows, err));
        bool has_c = false, has_a = false, has_b = false, has_d = false;
        for (auto& r : rows) { has_c |= r.rid == "C"; has_a |= r.rid == "A"; has_b |= r.rid == "B"; has_d |= r.rid == "D"; }
        assert(!has_c && has_a && has_b && has_d);   // C evicted as the oldest leaf
    }
    std::printf("leaf-first eviction OK (C gone, A/B/D stay)\n");

    // Cap 15 empties everything; s1 must stay until its last referrer (B) goes.
    {
        size_t ev = 0;
        assert(db.evict(15, 0, "", &ev, err));
        std::vector<CkptRow> rows;
        assert(db.load_all(rows, err));
        assert(rows.empty());
    }
    std::printf("full eviction OK\n");

    std::printf("KV INDEX TEST OK\n");
    return 0;
}
