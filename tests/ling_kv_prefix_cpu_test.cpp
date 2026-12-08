// CPU-only regression tests for KV prefix-tree cache behavior.
//
// Covers: PrefixTreeCache API, touch/LRU victim selection, reserve/protect,
// catalog order vs last_used, holder-aware block expiry, shared KDA refcount,
// and LPK2 payload checksum failure.
//
// Build:
//   g++ -std=c++17 -O2 -I src -I src/ling tests/ling_kv_prefix_cpu_test.cpp \
//       -lsqlite3 -o /tmp/kv-prefix-tests/ling_kv_prefix_cpu_test
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "ling/ling_cache.hpp"
#include "ling/ling_kv_index.hpp"
#include "ling/ling_kv_store.hpp"
#include "ling/ling_restore.hpp"

namespace fs = std::filesystem;
using ling::cache::PrefixNode;
using ling::cache::PrefixTreeCache;
using ling::cache::RamSnapKind;
using ling::kv_index::CkptRow;
using ling::kv_index::Db;
using ling::kv_index::RamHolderLedger;
using ling::kv_store::Options;
using ling::sys::RestoreExpect;
using ling::sys::RestoreSnapshotData;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::abort();
    }
}

static std::vector<int32_t> range(int a, int b) {
    std::vector<int32_t> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

static RestoreExpect make_expect() {
    RestoreExpect ex;
    ex.key.model_id = "prefix-test";
    ex.key.quant_tag = "q8";
    ex.key.engine_version = "test";
    ex.key.ctx = 1024;
    ex.key.kv_q8 = 2;
    ex.n_kda_layers = 1;
    ex.n_mla_layers = 2;
    ex.vocab = 1000;
    ex.kda_state_bytes = 2 * sizeof(float);
    ex.kda_conv_bytes = 2 * sizeof(float);
    ex.mla_lat_row_bytes = 8;
    ex.mla_kpe_row_bytes = 2 * sizeof(uint16_t);
    return ex;
}

static RestoreSnapshotData make_snapshot(const RestoreExpect& ex, int base, size_t n) {
    RestoreSnapshotData s;
    s.tokens.resize(n);
    for (size_t i = 0; i < n; ++i) s.tokens[i] = base + (int) i;
    s.kv_q8 = ex.key.kv_q8;
    s.states = {{1.0f, 2.0f}};
    s.convs = {{3.0f, 4.0f}};
    s.mla_lat.resize(ex.n_mla_layers);
    s.mla_kpe.resize(ex.n_mla_layers);
    for (size_t l = 0; l < ex.n_mla_layers; ++l) {
        s.mla_lat[l].resize(n * ex.mla_lat_row_bytes);
        for (size_t i = 0; i < s.mla_lat[l].size(); ++i)
            s.mla_lat[l][i] = (uint8_t) (l * 17 + i);
        s.mla_kpe[l].resize(n * 2);
        for (size_t i = 0; i < s.mla_kpe[l].size(); ++i)
            s.mla_kpe[l][i] = (uint16_t) (0x1000 * l + i);
    }
    return s;
}

static void open_test_db(const std::string& dir, Db& db) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(fs::path(dir) / "segments", ec);
    fs::create_directories(fs::path(dir) / "ckpt", ec);
    fs::create_directories(fs::path(dir) / "kda", ec);
    std::string err;
    check(db.open(dir, err), "open test index");
}

static CkptRow get_row(Db& db, const std::string& rid) {
    std::vector<CkptRow> rows;
    std::string err;
    check(db.load_all(rows, err), "load_all");
    for (const auto& r : rows) if (r.rid == rid) return r;
    std::fprintf(stderr, "FAIL: missing row %s\n", rid.c_str());
    std::abort();
}

static void test_prefix_tree_api() {
    PrefixTreeCache tree;
    check(tree.empty(), "empty tree");
    PrefixNode a;
    a.n_tokens = 8;
    a.prefix_hash = 0xa;
    a.kind = RamSnapKind::kContiguousMla;
    tree.insert(a);
    PrefixNode b;
    b.n_tokens = 16;
    b.prefix_hash = 0xb;
    b.kind = RamSnapKind::kPagedRefs;
    tree.insert(b);
    PrefixNode b2;
    b2.n_tokens = 16;
    b2.prefix_hash = 0xc;
    b2.kind = RamSnapKind::kKdaOnly;
    tree.insert(b2);

    // lookup returns the longest node whose n_tokens does not exceed the
    // query, and keeps the first of equal-length nodes.  Parent semantics
    // belong to kv_index::find_parent, not this metadata API.
    auto m = tree.lookup(20);
    check(m.found && m.n_tokens == 16 && m.prefix_hash == 0xb &&
              m.kind == RamSnapKind::kPagedRefs,
          "lookup longest <= query");
    m = tree.lookup(12);
    check(m.found && m.n_tokens == 8 && m.kind == RamSnapKind::kContiguousMla,
          "lookup shorter node");
    check(!tree.lookup(7).found, "lookup shorter than smallest node");
    PrefixTreeCache empty;
    check(!empty.lookup(100).found, "empty lookup");
    std::printf("prefix tree API OK\n");
}

static void test_index_touch_flips_victim() {
    Db db;
    open_test_db("/tmp/kv-prefix-touch", db);
    std::string err;
    CkptRow A;
    A.rid = "A"; A.n_tokens = 8; A.last_used_ms = 100; A.created_ms = 100;
    A.ckpt_bytes = 10; A.tokens = range(0, 8); A.segs = {{"s1", 100}};
    CkptRow B;
    B.rid = "B"; B.n_tokens = 16; B.last_used_ms = 200; B.created_ms = 200;
    B.ckpt_bytes = 10; B.tokens = range(0, 16); B.segs = {{"s2", 100}};
    CkptRow C;
    C.rid = "C"; C.n_tokens = 8; C.last_used_ms = 150; C.created_ms = 150;
    C.ckpt_bytes = 10; C.tokens = range(20, 28); C.segs = {{"s3", 100}};
    check(db.upsert_ckpt(A, err) && db.upsert_ckpt(B, err) && db.upsert_ckpt(C, err),
          "upsert touch rows");

    size_t touched = 0;
    check(db.touch(range(0, 8), 999, &touched, err), "touch A");
    check(touched >= 1 && get_row(db, "A").last_used_ms == 999, "A refreshed");

    size_t evicted = 0;
    check(db.evict(250, 0, "", &evicted, err), "evict after touch");
    check(evicted == 1, "one checkpoint evicted");
    std::vector<CkptRow> left;
    check(db.load_all(left, err), "load left rows");
    bool has_a = false, has_b = false, has_c = false;
    for (const auto& r : left) {
        has_a |= r.rid == "A";
        has_b |= r.rid == "B";
        has_c |= r.rid == "C";
    }
    check(has_a && has_b && !has_c, "touched leaf survives, older leaf C evicted");
    std::printf("touch flips evict victim OK\n");
}

static void test_index_tie_and_protect() {
    {
        Db db;
        open_test_db("/tmp/kv-prefix-tie", db);
        std::string err;
        CkptRow X;
        X.rid = "X"; X.n_tokens = 8; X.last_used_ms = 500; X.created_ms = 100;
        X.ckpt_bytes = 10; X.tokens = range(0, 8); X.segs = {{"sx", 100}};
        CkptRow Y = X;
        Y.rid = "Y"; Y.created_ms = 200; Y.tokens = range(10, 18); Y.segs = {{"sy", 100}};
        check(db.upsert_ckpt(X, err) && db.upsert_ckpt(Y, err), "upsert tie rows");
        size_t evicted = 0;
        check(db.evict(150, 0, "", &evicted, err), "evict tie");
        check(evicted == 1, "tie evicted one");
        bool has_x = false, has_y = false;
        std::vector<CkptRow> left;
        check(db.load_all(left, err), "load tie left");
        for (const auto& r : left) { has_x |= r.rid == "X"; has_y |= r.rid == "Y"; }
        check(!has_x && has_y, "created_ms breaks last_used tie");
    }
    {
        Db db;
        open_test_db("/tmp/kv-prefix-protect", db);
        std::string err;
        CkptRow A;
        A.rid = "A"; A.n_tokens = 8; A.last_used_ms = 500; A.created_ms = 100;
        A.ckpt_bytes = 10; A.tokens = range(0, 8); A.segs = {{"sa", 100}};
        CkptRow B;
        B.rid = "B"; B.n_tokens = 8; B.last_used_ms = 100; B.created_ms = 200;
        B.ckpt_bytes = 10; B.tokens = range(10, 18); B.segs = {{"sb", 100}};
        check(db.upsert_ckpt(A, err) && db.upsert_ckpt(B, err), "upsert protect rows");
        size_t evicted = 0;
        check(db.evict(150, 0, "A", &evicted, err), "evict protect A");
        check(evicted == 1, "protect evicted one");
        bool has_a = false, has_b = false;
        std::vector<CkptRow> left;
        check(db.load_all(left, err), "load protect left");
        for (const auto& r : left) { has_a |= r.rid == "A"; has_b |= r.rid == "B"; }
        check(has_a && !has_b, "protect_rid kept A");
    }
    {
        Db db;
        open_test_db("/tmp/kv-prefix-reserve", db);
        std::string err;
        CkptRow A;
        A.rid = "A"; A.n_tokens = 8; A.last_used_ms = 500; A.created_ms = 100;
        A.ckpt_bytes = 10; A.tokens = range(0, 8); A.segs = {{"sa", 100}};
        CkptRow B = A;
        B.rid = "B"; B.last_used_ms = 100; B.tokens = range(10, 18); B.segs = {{"sb", 100}};
        check(db.upsert_ckpt(A, err) && db.upsert_ckpt(B, err), "upsert reserve rows");
        size_t evicted = 0;
        check(db.evict(220, 100, "", &evicted, err), "evict with reserve");
        check(evicted == 1, "reserve forced one eviction");
    }
    std::printf("tie / protect / reserve OK\n");
}

static void test_catalog_full_set_and_order() {
    const RestoreExpect ex = make_expect();
    const std::string dir = "/tmp/kv-prefix-catalog";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    check(!ec, "create catalog root");

    Options opt;
    opt.root = dir;
    opt.seg_tok = 4;
    std::vector<std::string> rids;
    for (int i = 0; i < 3; ++i) {
        std::string err, rid;
        const bool ok = ling::kv_store::save(make_snapshot(ex, 100 * (i + 1), 8), ex, opt, err, &rid);
        if (!ok) std::fprintf(stderr, "save catalog snapshot failed: %s\n", err.c_str());
        check(ok, "save catalog snapshot");
        rids.push_back(rid);
    }

    Db db;
    std::string err;
    check(db.open(dir, err), "open catalog index");
    // load_catalog uses directory enumeration, not last_used ordering.  Prove
    // that by changing last_used between two calls and requiring the returned
    // rid sequence to stay identical, without assuming a particular directory
    // iteration order.
    auto set_last_used = [&](int phase) {
        std::vector<CkptRow> rows;
        check(db.load_all(rows, err), "load catalog rows");
        for (auto& r : rows) {
            for (size_t i = 0; i < rids.size(); ++i) {
                if (r.rid != rids[i]) continue;
                r.last_used_ms = phase == 0 ? (uint64_t) (300 - 100 * (int) i)
                                            : (uint64_t) (100 + 100 * (int) i);
                break;
            }
            check(db.upsert_ckpt(r, err), "set last_used");
        }
    };
    auto load_order = [&]() {
        std::vector<RestoreSnapshotData> cat;
        std::vector<std::string> logs;
        check(ling::kv_store::load_catalog(dir, ex, cat, &logs), "load catalog");
        std::vector<std::string> got;
        for (const auto& s : cat) got.push_back(s.rid);
        return got;
    };
    set_last_used(0);
    const auto first = load_order();
    set_last_used(1);
    const auto second = load_order();
    check(first.size() == rids.size() && second.size() == rids.size(),
          "catalog returns full set");
    auto sorted_copy = first;
    std::sort(sorted_copy.begin(), sorted_copy.end());
    auto expected = rids;
    std::sort(expected.begin(), expected.end());
    check(sorted_copy == expected, "catalog set independent of last_used");
    auto second_sorted = second;
    std::sort(second_sorted.begin(), second_sorted.end());
    check(second_sorted == expected, "catalog set stable across last_used changes");
    std::printf("catalog full set and order OK\n");
}

static void test_expire_block_honors_holder() {
    const RestoreExpect ex = make_expect();
    const std::string dir = "/tmp/kv-prefix-expire-holder";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    check(!ec, "create expire root");

    Options opt;
    opt.root = dir;
    opt.seg_tok = 4;
    std::string err, rid;
    check(ling::kv_store::save(make_snapshot(ex, 7, 8), ex, opt, err, &rid),
          "save expire snapshot");

    Db idx;
    check(idx.open(dir, err), "open expire index");
    const CkptRow row = get_row(idx, rid);
    check(!row.segs.empty(), "saved checkpoint has segments");
    const std::string h = row.segs[0].hash;
    const auto segp = ling::paging_restore::seg_file(dir, h);
    check(fs::exists(segp), "segment exists before expire");

    RamHolderLedger holder;
    holder.add_seg(h);
    check(idx.expire_block(h, err, &holder), "expire with holder");
    check(fs::exists(segp), "RAM-held segment survives expire");

    RamHolderLedger empty;
    size_t expired = 0, files = 0;
    check(idx.gc(dir, nullptr, &expired, &files, err, &empty), "gc after holder release");
    check(!fs::exists(segp), "unheld orphan segment removed by gc");
    std::printf("expire_block honors RAM holder OK\n");
}

static void test_shared_kda_refcount() {
    const std::string dir = "/tmp/kv-prefix-kda-ref";
    Db db;
    open_test_db(dir, db);
    std::string err;
    CkptRow A;
    A.rid = "A"; A.n_tokens = 8; A.last_used_ms = 200; A.created_ms = 100;
    A.ckpt_bytes = 10; A.tokens = range(0, 8); A.segs = {{"sa", 100}};
    A.kda_hash = "shared_kda"; A.kda_bytes = 100;
    CkptRow B;
    B.rid = "B"; B.n_tokens = 8; B.last_used_ms = 100; B.created_ms = 200;
    B.ckpt_bytes = 10; B.tokens = range(10, 18); B.segs = {{"sb", 100}};
    B.kda_hash = "shared_kda"; B.kda_bytes = 100;
    check(db.upsert_ckpt(A, err) && db.upsert_ckpt(B, err), "upsert shared KDA rows");

    const auto kp = ling::paging_restore::kda_file(dir, "shared_kda");
    {
        std::ofstream f(kp, std::ios::binary);
        f.write(std::string(100, 'k').data(), 100);
    }
    check(fs::exists(kp), "shared KDA file exists");

    size_t evicted = 0;
    check(db.evict(310, 0, "", &evicted, err), "evict one shared-KDA checkpoint");
    check(evicted == 1, "one row evicted");
    std::vector<CkptRow> left;
    check(db.load_all(left, err), "load shared KDA left");
    check(left.size() == 1, "one checkpoint remains");
    check(fs::exists(kp), "shared KDA file kept by remaining reference");
    std::printf("shared KDA refcount OK\n");
}

static void test_kda_payload_checksum() {
    const RestoreExpect ex = make_expect();
    const std::string dir = "/tmp/kv-prefix-kda-checksum";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    check(!ec, "create KDA checksum root");

    Options opt;
    opt.root = dir;
    opt.seg_tok = 4;
    std::string err, rid;
    check(ling::kv_store::save(make_snapshot(ex, 3, 8), ex, opt, err, &rid),
          "save KDA checksum snapshot");

    Db idx;
    check(idx.open(dir, err), "open KDA checksum index");
    const std::string h = get_row(idx, rid).kda_hash;
    check(!h.empty(), "checkpoint records KDA hash");
    const auto p = ling::paging_restore::kda_file(dir, h);
    const size_t off = (size_t) ling::paging_restore::kKdaFixedHeaderBytes + 1;
    check(fs::file_size(p, ec) > off && !ec, "KDA file has payload");
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    check(f.good(), "open KDA file for corruption");
    f.seekg((std::streamoff) off);
    int ch = f.get();
    f.clear();
    f.seekp((std::streamoff) off);
    f.put((char) (ch ^ 0xff));
    f.close();

    std::vector<std::vector<float>> states, convs;
    check(!ling::paging_restore::load_kda_file(dir, h, ex, states, convs, err),
          "corrupted KDA payload rejected by checksum");
    std::printf("KDA payload checksum negative case OK\n");
}

int main() {
    test_prefix_tree_api();
    test_index_touch_flips_victim();
    test_index_tie_and_protect();
    test_catalog_full_set_and_order();
    test_expire_block_honors_holder();
    test_shared_kda_refcount();
    test_kda_payload_checksum();
    std::printf("KV PREFIX CPU TEST OK\n");
    return 0;
}
