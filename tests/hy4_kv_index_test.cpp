// CPU-only test for src/hy4/hy4_kv_index.hpp and hy4_kv_codec.hpp:
//   - find_parent: strict token prefix only, equal length never links
//   - touch: refresh covered checkpoints (ancestors), never descendants
//   - evict: oldest leaf first, shared blob/segment kept until last referrer
//   - expire_block / expire_blob: bad payload expires the ckpt and all descendants
//   - gc: bad segment propagates, orphan rows/files reclaimed, holders protected
//   - index.db missing: catalog is empty, never rebuilt from .ckpt files
//   - codec: 128-bit content id is deterministic, segment XXH3 trailer verifies
// Build: g++ -std=c++20 -I src tests/hy4_kv_index_test.cpp -lsqlite3 -o /tmp/hy4_kv_index_test_bin
#include "../src/hy4/hy4_kv_codec.hpp"
#include "../src/hy4/hy4_kv_index.hpp"
#include "../src/hy4/hy4_kv_lock.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

using namespace hy4::kv_index;

static std::vector<int32_t> range(int a, int b) {
    std::vector<int32_t> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

static void touch_file(const std::string& p) {
    std::filesystem::create_directories(std::filesystem::path(p).parent_path());
    std::ofstream f(p, std::ios::binary);
    f << "x";
}

static CkptRow get(Db& db, const std::string& rid, std::string& err) {
    std::vector<CkptRow> rows;
    assert(db.load_all(rows, err));
    for (const auto& r : rows) if (r.rid == rid) return r;
    std::printf("missing ckpt %s\n", rid.c_str());
    std::abort();
}

static void fresh(const std::string& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir + "/segments", ec);
    std::filesystem::create_directories(dir + "/ckpt", ec);
    std::filesystem::create_directories(dir + "/aux", ec);
}

static bool bad_seg(const std::string&, const std::string& hash, std::string& err) {
    static const std::set<std::string> bad = {"s1"};
    if (bad.count(hash)) { err = "mock bad segment"; return false; }
    return true;
}

static void test_tree_touch_evict() {
    const std::string dir = "/tmp/hy4_kv_index_test";
    fresh(dir);
    std::string err;
    Db db;
    assert(db.open(dir, err));

    CkptRow A; A.rid = "A"; A.n_tokens = 8;  A.last_used_ms = 100; A.ckpt_bytes = 10; A.tokens = range(0, 8);
    A.segs = {{"s1", 100}};
    CkptRow B; B.rid = "B"; B.n_tokens = 16; B.last_used_ms = 200; B.ckpt_bytes = 10; B.tokens = range(0, 16);
    B.segs = {{"s1", 100}};
    CkptRow C; C.rid = "C"; C.n_tokens = 10; C.last_used_ms = 150; C.ckpt_bytes = 10;
    C.tokens = range(0, 8); C.tokens.push_back(99); C.tokens.push_back(100); C.segs = {{"s2", 200}};
    CkptRow D; D.rid = "D"; D.n_tokens = 17; D.last_used_ms = 300; D.ckpt_bytes = 10;
    D.tokens = range(0, 16); D.tokens.push_back(77); D.segs = {{"s1", 100}, {"s3", 300}};
    // Equal length to B, same tokens: must NOT become B's child.
    CkptRow E; E.rid = "E"; E.n_tokens = 16; E.last_used_ms = 250; E.ckpt_bytes = 10;
    E.tokens = range(0, 16); E.segs = {{"s1", 100}};

    assert(db.upsert_ckpt(A, err));
    assert(db.upsert_ckpt(B, err));
    assert(db.upsert_ckpt(C, err));
    assert(db.upsert_ckpt(D, err));
    assert(db.upsert_ckpt(E, err));
    assert(get(db, "A", err).parent.empty());
    assert(get(db, "B", err).parent == "A");
    assert(get(db, "C", err).parent == "A");
    assert(get(db, "D", err).parent == "B");
    assert(get(db, "E", err).parent == "A");   // n_tokens < ? excludes equal-length B
    std::printf("strict-prefix parents OK (equal-length E not linked to B)\n");

    // A request covering only A refreshes A, not B/C/D/E.
    {
        auto req = range(0, 8);
        for (int i = 50; i < 60; ++i) req.push_back(i);
        size_t n = 0;
        assert(db.touch(req, 999, &n, err));
        assert(n == 1);
        assert(get(db, "A", err).last_used_ms == 999);
        assert(get(db, "B", err).last_used_ms == 200);
        assert(get(db, "C", err).last_used_ms == 150);
        assert(get(db, "D", err).last_used_ms == 300);
    }
    // [0..16) covers A + B + E (B and E are equal-length duplicates), not C
    // (diverges at 8) nor D (longer).
    {
        size_t n = 0;
        assert(db.touch(range(0, 16), 1000, &n, err));
        assert(n == 3);
        assert(get(db, "A", err).last_used_ms == 1000);
        assert(get(db, "B", err).last_used_ms == 1000);
        assert(get(db, "E", err).last_used_ms == 1000);
        assert(get(db, "C", err).last_used_ms == 150);
        assert(get(db, "D", err).last_used_ms == 300);
    }
    std::printf("touch upward-only OK\n");

    // total = 50 ckpt + 600 seg = 650.  Cap 460 deletes exactly the oldest
    // leaf C (last_used 150) and frees s2 (200) -> 450.
    {
        size_t ev = 0;
        assert(db.evict(460, 0, "", &ev, err));
        assert(ev == 1);
        std::vector<CkptRow> rows;
        assert(db.load_all(rows, err));
        bool c = false, a = false, b = false, d = false, e = false;
        for (const auto& r : rows) {
            c |= r.rid == "C"; a |= r.rid == "A"; b |= r.rid == "B";
            d |= r.rid == "D"; e |= r.rid == "E";
        }
        assert(!c && a && b && d && e);
        assert(!db.seg_exists("s2", err));
        assert(db.seg_exists("s1", err));
    }
    std::printf("leaf-first eviction OK (C gone, A/B/D/E stay)\n");

    // Empty everything: s1 must stay until its last referrer goes.
    {
        size_t ev = 0;
        assert(db.evict(1, 0, "", &ev, err));
        std::vector<CkptRow> rows;
        assert(db.load_all(rows, err));
        assert(rows.empty());
        assert(!db.seg_exists("s1", err));
        assert(!db.seg_exists("s3", err));
    }
    std::printf("full eviction OK\n");
}

static void test_expire_and_gc(const std::string& dir) {
    fresh(dir);
    std::string err;
    Db db;
    assert(db.open(dir, err));

    // A(8) <- B(16) <- D(19), with C as an unrelated root.  B/D share lat b1;
    // D alone has pool b2.  s1 is referenced by the whole A/B/D chain.
    CkptRow A; A.rid = "A"; A.n_tokens = 8;  A.last_used_ms = 100; A.ckpt_bytes = 10; A.tokens = range(0, 8);
    A.segs = {{"s1", 100}};
    CkptRow B; B.rid = "B"; B.n_tokens = 16; B.last_used_ms = 200; B.ckpt_bytes = 10; B.tokens = range(0, 16);
    B.segs = {{"s1", 100}}; B.blobs = {{"lat", "b1", 64}};
    CkptRow D; D.rid = "D"; D.n_tokens = 19; D.last_used_ms = 300; D.ckpt_bytes = 10; D.tokens = range(0, 19);
    D.segs = {{"s1", 100}, {"s3", 300}}; D.blobs = {{"lat", "b1", 64}, {"pool", "b2", 32}};
    CkptRow C; C.rid = "C"; C.n_tokens = 10; C.last_used_ms = 150; C.ckpt_bytes = 10; C.tokens = range(200, 210);
    C.segs = {{"s2", 200}}; C.blobs = {{"lat", "b2", 32}};
    assert(db.upsert_ckpt(A, err));
    assert(db.upsert_ckpt(B, err));
    assert(db.upsert_ckpt(D, err));
    assert(db.upsert_ckpt(C, err));

    for (const char* h : {"s1", "s2", "s3"}) touch_file(dir + "/segments/" + h + ".seg");
    for (const char* r : {"A", "B", "C", "D"}) touch_file(dir + "/ckpt/" + r + ".ckpt");
    touch_file(dir + "/aux/b1.lat");
    touch_file(dir + "/aux/b2.pool");
    touch_file(dir + "/segments/zzz.seg");
    touch_file(dir + "/ckpt/zzz.ckpt");
    touch_file(dir + "/aux/zzz.lat");

    // A live holder protects s1 and lat/b1 even though verification failed.
    RamHolderLedger holders;
    holders.add_seg("s1");
    holders.add_blob("lat", "b1");
    size_t expired = 0, files = 0, rows = 0;
    assert(db.gc(dir, bad_seg, &expired, &files, err, &holders, &rows));
    assert(expired == 3);
    std::vector<CkptRow> rows_out;
    assert(db.load_all(rows_out, err));
    assert(rows_out.size() == 1 && rows_out[0].rid == "C");
    assert(!std::filesystem::exists(dir + "/ckpt/A.ckpt"));
    assert(!std::filesystem::exists(dir + "/ckpt/B.ckpt"));
    assert(!std::filesystem::exists(dir + "/ckpt/D.ckpt"));
    assert(std::filesystem::exists(dir + "/segments/s1.seg"));   // held
    assert(db.seg_exists("s1", err));                              // held row
    assert(!std::filesystem::exists(dir + "/segments/s3.seg"));   // only D
    assert(std::filesystem::exists(dir + "/aux/b1.lat"));         // held
    assert(db.blob_exists("lat", "b1", err));
    assert(!std::filesystem::exists(dir + "/aux/b2.pool"));       // b2.pool orphan; b2.lat is C's
    assert(!db.blob_exists("pool", "b2", err));
    assert(!std::filesystem::exists(dir + "/segments/zzz.seg"));
    assert(!std::filesystem::exists(dir + "/ckpt/zzz.ckpt"));
    assert(!std::filesystem::exists(dir + "/aux/zzz.lat"));
    assert(std::filesystem::exists(dir + "/ckpt/C.ckpt"));
    assert(std::filesystem::exists(dir + "/segments/s2.seg"));
    std::printf("gc bad-segment propagation + holder protection OK\n");

    // Once the holders go away, GC reclaims the leftover rows and files.
    holders.clear();
    assert(db.gc(dir, bad_seg, &expired, &files, err, &holders, &rows));
    assert(!db.seg_exists("s1", err));
    assert(!db.blob_exists("lat", "b1", err));
    assert(!std::filesystem::exists(dir + "/segments/s1.seg"));
    assert(!std::filesystem::exists(dir + "/aux/b1.lat"));

    // expire_block: direct bad-block expiry also kills descendants.
    const std::string dir2 = "/tmp/hy4_kv_index_expire_test";
    fresh(dir2);
    Db db2;
    assert(db2.open(dir2, err));
    CkptRow X; X.rid = "X"; X.n_tokens = 8;  X.ckpt_bytes = 1; X.tokens = range(0, 8);  X.segs = {{"s1", 10}};
    CkptRow Y; Y.rid = "Y"; Y.n_tokens = 16; Y.ckpt_bytes = 1; Y.tokens = range(0, 16); Y.segs = {{"s1", 10}};
    CkptRow Z; Z.rid = "Z"; Z.n_tokens = 19; Z.ckpt_bytes = 1; Z.tokens = range(0, 19); Z.segs = {{"s1", 10}};
    CkptRow W; W.rid = "W"; W.n_tokens = 8;  W.ckpt_bytes = 1; W.tokens = range(500, 508); W.segs = {{"s9", 10}};
    assert(db2.upsert_ckpt(X, err));
    assert(db2.upsert_ckpt(Y, err));
    assert(db2.upsert_ckpt(Z, err));
    assert(db2.upsert_ckpt(W, err));
    assert(db2.expire_block("s1", err));
    std::vector<CkptRow> left;
    assert(db2.load_all(left, err));
    assert(left.size() == 1 && left[0].rid == "W");
    assert(!db2.seg_exists("s1", err));
    std::printf("expire_block descendant propagation OK (X/Y/Z gone, W kept)\n");

    // expire_blob: same propagation for an aux kind, ancestors/unrelated kept.
    const std::string dir3 = "/tmp/hy4_kv_index_expire_blob_test";
    fresh(dir3);
    Db db3;
    assert(db3.open(dir3, err));
    CkptRow P; P.rid = "P"; P.n_tokens = 8;  P.ckpt_bytes = 1; P.tokens = range(0, 8);  P.blobs = {{"lat", "b1", 64}};
    CkptRow Q; Q.rid = "Q"; Q.n_tokens = 16; Q.ckpt_bytes = 1; Q.tokens = range(0, 16); Q.blobs = {{"lat", "b1", 64}};
    CkptRow R; R.rid = "R"; R.n_tokens = 8;  R.ckpt_bytes = 1; R.tokens = range(900, 908); R.blobs = {{"pool", "b2", 32}};
    assert(db3.upsert_ckpt(P, err));
    assert(db3.upsert_ckpt(Q, err));
    assert(db3.upsert_ckpt(R, err));
    touch_file(dir3 + "/aux/b1.lat");
    assert(db3.expire_blob("lat", "b1", err));
    std::vector<CkptRow> left3;
    assert(db3.load_all(left3, err));
    assert(left3.size() == 1 && left3[0].rid == "R");
    assert(!db3.blob_exists("lat", "b1", err));
    assert(db3.blob_exists("pool", "b2", err));
    assert(!std::filesystem::exists(dir3 + "/aux/b1.lat"));
    std::printf("expire_blob descendant propagation OK\n");
}

static void test_missing_index() {
    const std::string dir = "/tmp/hy4_kv_index_missing_test";
    fresh(dir);
    std::string err;
    {
        Db db;
        assert(db.open(dir, err));
        CkptRow A; A.rid = "A"; A.n_tokens = 8; A.ckpt_bytes = 10; A.tokens = range(0, 8); A.segs = {{"s1", 100}};
        assert(db.upsert_ckpt(A, err));
        touch_file(dir + "/ckpt/A.ckpt");
        touch_file(dir + "/segments/s1.seg");
    }
    std::filesystem::remove(dir + "/index.db");
    std::filesystem::remove(dir + "/index.db-wal");
    std::filesystem::remove(dir + "/index.db-shm");
    Db db;
    assert(db.open(dir, err));
    std::vector<CkptRow> rows;
    assert(db.load_all(rows, err));
    assert(rows.empty());   // .ckpt files exist but are never rebuilt into rows
    assert(std::filesystem::exists(dir + "/ckpt/A.ckpt"));
    std::printf("missing index.db = all checkpoints expired OK\n");
}

static void test_codec() {
    using namespace hy4::kv_codec;
    SegmentCodec codec;
    Hy4Expect ex;
    ex.identity = "hy4-pack-test";
    ex.n_layer = 32; ex.kv_lora = 512; ex.rope = 64; ex.ix_dim = 128;
    ex.ix_kpool = 4; ex.n_swa = 8; ex.max_ctx = 1048576; ex.kv_fmt = 1;
    ex.kv_rb = 2912; ex.pool_b = 2; ex.ring = 8; ex.hring_bytes = 8192;
    const std::vector<uint8_t> payload = {1, 2, 3, 4, 5};
    const std::string id = codec.identity(ex, Kind::Lat, 16384, payload);
    assert(id.size() == 32);
    assert(id == codec.identity(ex, Kind::Lat, 16384, payload));
    Hy4Expect other = ex;
    other.format_version = ex.format_version + 1;
    assert(id != codec.identity(other, Kind::Lat, 16384, payload));
    assert(id != codec.identity(ex, Kind::Pool, 16384, payload));
    assert(codec.reserve_bytes(ex, Kind::Lat, 16) == 16 * ex.kv_rb);
    assert(codec.reserve_bytes(ex, Kind::Hring, 16) == ex.hring_bytes);

    const std::string dir = "/tmp/hy4_kv_codec_test";
    fresh(dir);
    std::vector<uint8_t> body(kSegMagic, kSegMagic + 8);
    body.insert(body.end(), payload.begin(), payload.end());
    const auto sealed = seal(body);
    const std::string hash = "0123456789abcdef0123456789abcdef";
    {
        std::ofstream f(dir + "/segments/" + hash + ".seg", std::ios::binary);
        f.write((const char*) sealed.data(), (std::streamsize) sealed.size());
    }
    std::string err;
    assert(codec.verify(dir, hash, err));
    {
        auto broken = sealed;
        broken[9] ^= 0x01;
        std::ofstream f(dir + "/segments/" + hash + ".seg", std::ios::binary);
        f.write((const char*) broken.data(), (std::streamsize) broken.size());
    }
    assert(!codec.verify(dir, hash, err));
    std::printf("codec identity + XXH3 segment verify OK\n");
}

static void test_lock() {
    const std::string root = "/tmp/hy4_kv_lock_test";
    std::error_code ec;
    std::filesystem::remove_all(root + ".engine.lock", ec);
    std::string err;
    hy4::KvDirLock first;
    assert(first.acquire(root, err));
    hy4::KvDirLock second;
    assert(!second.acquire(root, err));
    first.release();
    assert(second.acquire(root, err));
    second.release();
    std::printf("KV directory lock OK\n");
}

static void test_load_meta_and_fastpath() {
    const std::string dir = "/tmp/hy4_kv_index_fastpath_test";
    fresh(dir);
    std::string err;
    Db db;
    assert(db.open(dir, err));
    CkptRow A;
    A.rid = "A"; A.n_tokens = 8; A.ckpt_bytes = 10; A.tokens = range(0, 8);
    A.segs = {{"s1", 100}};
    assert(db.upsert_ckpt(A, err));

    auto add_seg = [&](const char* h) {
        sqlite3_stmt* st = nullptr;
        assert(db.prepare_stmt("INSERT OR REPLACE INTO kv_seg(hash,bytes) VALUES(?,100)", &st, err));
        sqlite3_bind_text(st, 1, h, -1, SQLITE_TRANSIENT);
        assert(sqlite3_step(st) == SQLITE_DONE);
        sqlite3_finalize(st);
    };
    auto has_seg = [&](const char* h) {
        sqlite3_stmt* st = nullptr;
        assert(db.prepare_stmt("SELECT 1 FROM kv_seg WHERE hash=?", &st, err));
        sqlite3_bind_text(st, 1, h, -1, SQLITE_TRANSIENT);
        const bool yes = sqlite3_step(st) == SQLITE_ROW;
        sqlite3_finalize(st);
        return yes;
    };
    add_seg("s1"); add_seg("orphan");

    std::vector<CkptRow> meta;
    assert(db.load_meta(meta, err));
    assert(meta.size() == 1 && meta[0].rid == "A" && meta[0].tokens.empty());
    assert(meta[0].segs.size() == 1 && meta[0].segs[0].hash == "s1");

    // Under cap, a protected orphan must be left alone.
    std::unordered_set<std::string> protected_orphan{"orphan"};
    size_t evicted = 99;
    assert(db.evict(1 << 30, 0, "", &evicted, err, &protected_orphan));
    assert(evicted == 0 && has_seg("orphan") && has_seg("s1"));
    // An unprotected orphan is reclaimed even though the store is under cap.
    assert(db.evict(1 << 30, 0, "", &evicted, err));
    assert(evicted == 0);                          // evicted_out counts ckpt rows only
    assert(!has_seg("orphan") && has_seg("s1"));
    std::printf("load_meta + no-op evict fast path: PASS\n");
}


int main() {
    test_tree_touch_evict();
    test_load_meta_and_fastpath();
    test_expire_and_gc("/tmp/hy4_kv_index_gc_test");
    test_missing_index();
    test_codec();
    test_lock();
    std::printf("HY4 KV INDEX TEST OK\n");
    return 0;
}
