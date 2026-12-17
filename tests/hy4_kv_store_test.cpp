// CPU-only test for src/hy4/hy4_kv_store.hpp (no CUDA, no model).
//
//   g++ -std=c++20 -I src tests/hy4_kv_store_test.cpp -lsqlite3 -o /tmp/hy4_kv_store_test
//   /tmp/hy4_kv_store_test
//
// Covers: save -> load_catalog -> materialize round-trip, shared-block reuse,
// strict 16K alignment, bad shard expiring its checkpoint chain (ancestors and
// unrelated roots survive), missing index.db meaning "empty, never rebuilt",
// reserve protecting the hashes of the snapshot being written, cap-too-small
// rejection, and checkpoint-only cold flush (save_checkpoint_refs).
#include "../src/hy4/hy4_kv_codec.hpp"
#include "../src/hy4/hy4_kv_index.hpp"
#include "../src/hy4/hy4_kv_store.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace hy4;
using namespace hy4::kv_index;
using namespace hy4::kv_store;

namespace fs = std::filesystem;

static const std::string kRoot = "/tmp/hy4_kv_store_test_root";
static const std::string kSeg = "segments";
static const std::string kAux = "aux";
static const size_t kSegTok = 4;

static kv_codec::Hy4Expect make_expect() {
    kv_codec::Hy4Expect ex;
    ex.identity = "unit-test-identity";
    ex.n_layer = 1;
    ex.kv_lora = 8;
    ex.rope = 4;
    ex.ix_dim = 4;
    ex.ix_kpool = 2;
    ex.n_swa = 4;
    ex.max_ctx = 1024;
    ex.kv_fmt = 1;
    ex.kv_rb = 16;
    ex.pool_b = 2;
    ex.ring = 4;
    ex.hring_bytes = 16;
    ex.format_version = 1;
    return ex;
}

// One lat/pool/ivg/hring set per block plus a pics aux blob in block 0.  Seed
// only changes block 1, so a second snapshot with a different seed still
// shares all of block 0's shards.
static Blobs make_blobs(size_t n_blocks, uint8_t seed = 0, bool seed_block0 = false) {
    Blobs b;
    for (size_t k = 0; k < n_blocks; ++k) {
        const uint8_t s = (k == 0) ? (seed_block0 ? seed : 0) : (uint8_t) (0x11 + seed);
        std::vector<uint8_t> lat(kSegTok * 16);
        for (size_t i = 0; i < lat.size(); ++i) lat[i] = (uint8_t) (k * 40 + i + s);
        std::vector<uint8_t> pool((kSegTok / 2) * 4 * 2);
        for (size_t i = 0; i < pool.size(); ++i) pool[i] = (uint8_t) (0x40 + i + s);
        std::vector<uint8_t> ivg(4 * 2 * 4 * 2);
        for (size_t i = 0; i < ivg.size(); ++i) ivg[i] = (uint8_t) (0x80 + i + s);
        std::vector<uint8_t> hring(16);
        for (size_t i = 0; i < hring.size(); ++i) hring[i] = (uint8_t) (0xc0 + i + s);
        b.push_back({kv_codec::Kind::Lat, (uint32_t) k, std::move(lat)});
        b.push_back({kv_codec::Kind::Pool, (uint32_t) k, std::move(pool)});
        b.push_back({kv_codec::Kind::Ivg, (uint32_t) k, std::move(ivg)});
        b.push_back({kv_codec::Kind::Hring, (uint32_t) k, std::move(hring)});
        if (k == 0) b.push_back({kv_codec::Kind::Pics, 0, {1, 2, 3, 4}});
    }
    return b;
}

static std::vector<int32_t> range(int a, int b) {
    std::vector<int32_t> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

static void fresh(const std::string& dir) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(fs::path(dir) / kSeg, ec);
    fs::create_directories(fs::path(dir) / "ckpt", ec);
    fs::create_directories(fs::path(dir) / kAux, ec);
    assert(!ec);
}

static void copy_store(const std::string& src, const std::string& dst) {
    std::error_code ec;
    fs::remove_all(dst, ec);
    fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    assert(!ec);
}

static size_t count_files(const fs::path& dir, const std::string& ext) {
    size_t n = 0;
    if (!fs::is_directory(dir)) return 0;
    for (const auto& de : fs::directory_iterator(dir))
        if (de.is_regular_file() && de.path().extension() == ext) ++n;
    return n;
}

static std::string find_shard(const std::string& root, const std::string& hash) {
    const fs::path p = fs::path(root) / kSeg / (hash + ".seg");
    assert(fs::is_regular_file(p));
    return p.string();
}

static void corrupt_last_byte(const std::string& path) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    assert(f.good());
    f.seekg(-1, std::ios::end);
    char c = 0;
    f.read(&c, 1);
    c ^= 0x5a;
    f.clear();
    f.seekp(-1, std::ios::end);
    f.write(&c, 1);
    f.close();
}

static bool is_aux_kind(kv_codec::Kind k) {
    return k == kv_codec::Kind::Pics || k == kv_codec::Kind::Tokens;
}

// Pics/Tokens are checkpoint metadata and come back in Materialized::aux, so
// compare only the per-block shard blobs here.
static bool blob_eq(const Blobs& a, const Blobs& b) {
    size_t na = 0, nb = 0;
    for (const auto& x : a) if (!is_aux_kind(x.kind)) ++na;
    for (const auto& y : b) if (!is_aux_kind(y.kind)) ++nb;
    if (na != nb) return false;
    for (const auto& x : a) {
        if (is_aux_kind(x.kind)) continue;
        bool found = false;
        for (const auto& y : b)
            if (!is_aux_kind(y.kind) && y.kind == x.kind && y.block == x.block &&
                y.bytes == x.bytes) { found = true; break; }
        if (!found) return false;
    }
    return true;
}

static std::vector<std::string> rids(const std::string& root) {
    Db db;
    std::string err;
    assert(db.open(root, err));
    std::vector<std::string> out;
    assert(db.list_rids(out, err));
    return out;
}

static void test_roundtrip() {
    fresh(kRoot);
    const auto ex = make_expect();
    const auto tokens1 = range(0, 8);
    const auto blobs1 = make_blobs(2);
    const std::vector<Pic> pics = {{2, 0xabc}};

    Db idx;
    std::string err;
    assert(idx.open(kRoot, err));
    std::string rid1;
    assert(save(kRoot, ex, tokens1, pics, blobs1, idx, kSeg, kAux, 4, err, &rid1, kSegTok, 0));
    assert(!rid1.empty());
    assert(fs::exists(fs::path(kRoot) / "index.db"));
    assert(count_files(fs::path(kRoot) / kSeg, ".seg") == 8);  // 2 blocks x 4 kinds
    assert(count_files(fs::path(kRoot) / kAux, ".pics") == 1);

    std::vector<CatalogEntry> cat;
    std::vector<std::string> logs;
    assert(load_catalog(kRoot, cat, &logs));
    assert(cat.size() == 1);
    assert(cat[0].rid == rid1);
    assert(cat[0].tokens == tokens1);
    assert(cat[0].pics == pics);
    assert(cat[0].n_tokens == tokens1.size());
    Materialized mat;
    assert(materialize(kRoot, ex, rid1, idx, mat, err));
    assert(mat.tokens == tokens1 && mat.pics == pics);
    assert(blob_eq(mat.blobs, blobs1));
    assert(mat.aux.size() == 1 && mat.aux[0].bytes.size() == 4);

    // Re-saving a snapshot that shares the first 16K block must not rewrite it.
    std::map<std::string, fs::file_time_type> before;
    for (const auto& de : fs::directory_iterator(fs::path(kRoot) / kSeg))
        before[de.path().filename().string()] = de.last_write_time();
    auto tokens2 = range(0, 4);
    tokens2.insert(tokens2.end(), {8, 9, 10, 11});
    const auto blobs2 = make_blobs(2, 0x5a);
    std::string rid2;
    assert(save(kRoot, ex, tokens2, pics, blobs2, idx, kSeg, kAux, 4, err, &rid2, kSegTok, 0));
    assert(!rid2.empty() && rid2 != rid1);
    assert(count_files(fs::path(kRoot) / kSeg, ".seg") == 12);  // 4 shared + 4 new
    for (const auto& kv : before) {
        const auto p = fs::path(kRoot) / kSeg / kv.first;
        assert(fs::exists(p));
        assert(fs::last_write_time(p) == kv.second);
    }
    cat.clear();
    assert(load_catalog(kRoot, cat, &logs) && cat.size() == 2);
    Materialized m1, m2;
    assert(materialize(kRoot, ex, rid1, idx, m1, err) && blob_eq(m1.blobs, blobs1));
    assert(materialize(kRoot, ex, rid2, idx, m2, err) && blob_eq(m2.blobs, blobs2));

    // Strict alignment: the disk ledger only takes aligned snapshots.
    std::string aerr;
    assert(!save(kRoot, ex, {0, 1, 2}, pics, make_blobs(1), idx, kSeg, kAux, 1, aerr,
                 nullptr, kSegTok, 0));
    assert(aerr.find("segment boundary") != std::string::npos);
    idx.close();
    std::printf("roundtrip + shared-block reuse + strict alignment: PASS\n");
}

static void test_bad_segment_chain() {
    const auto ex = make_expect();
    const std::string src = kRoot + "-chain-src";
    fresh(src);
    const std::vector<Pic> pics = {{1, 0x11}};
    std::string ra, rb, rc;
    {
        Db idx;
        std::string err;
        assert(idx.open(src, err));
        assert(save(src, ex, range(0, 4), pics, make_blobs(1), idx, kSeg, kAux, 4, err, &ra, kSegTok, 0));
        assert(save(src, ex, range(0, 8), pics, make_blobs(2), idx, kSeg, kAux, 4, err, &rb, kSegTok, 0));
        // Unrelated root: a different prefix at position 0, with its own shards.
        assert(save(src, ex, {100, 101, 102, 103}, pics, make_blobs(1, 0x33, true), idx,
                    kSeg, kAux, 4, err, &rc, kSegTok, 0));
    }
    // Discover the shared block (A and B) and B's unique block from the index.
    Db probe;
    std::string err;
    assert(probe.open(src, err));
    std::vector<CkptRow> rows;
    assert(probe.load_all(rows, err) && rows.size() == 3);
    std::set<std::string> sa, sb;
    for (const auto& r : rows) {
        if (r.rid == ra) for (const auto& s : r.segs) sa.insert(s.hash);
        if (r.rid == rb) for (const auto& s : r.segs) sb.insert(s.hash);
    }
    std::string shared, unique;
    for (const auto& h : sa) if (sb.count(h)) shared = h;
    for (const auto& h : sb) if (!sa.count(h)) unique = h;
    assert(!shared.empty() && !unique.empty());
    probe.close();

    // Corrupt the SHARED block: A and B both expire, unrelated C survives.
    {
        const std::string bad = kRoot + "-chain-shared";
        copy_store(src, bad);
        corrupt_last_byte(find_shard(bad, shared));
        Db idx;
        std::string ierr;
        assert(idx.open(bad, ierr));
        std::vector<CatalogEntry> cat;
        assert(load_catalog(bad, cat, nullptr) && cat.size() == 3);
        Materialized mat;
        assert(!materialize(bad, ex, rb, idx, mat, ierr));
        assert(ierr.find("trailer") != std::string::npos ||
               ierr.find("content id") != std::string::npos);
        const auto left = rids(bad);
        assert(left.size() == 1 && left[0] == rc);
        idx.close();
    }
    // Corrupt B's UNIQUE block: B expires, ancestor A and unrelated C survive.
    {
        const std::string bad = kRoot + "-chain-unique";
        copy_store(src, bad);
        corrupt_last_byte(find_shard(bad, unique));
        Db idx;
        std::string ierr;
        assert(idx.open(bad, ierr));
        Materialized mat;
        assert(!materialize(bad, ex, rb, idx, mat, ierr));
        const auto left = rids(bad);
        assert(left.size() == 2);
        assert(std::set<std::string>(left.begin(), left.end()) ==
               std::set<std::string>({ra, rc}));
        idx.close();
    }
    std::printf("bad shard expires chain, ancestors/unrelated survive: PASS\n");
}

static void test_missing_index() {
    const auto ex = make_expect();
    const std::string src = kRoot + "-idx-src";
    fresh(src);
    {
        Db idx;
        std::string err;
        assert(idx.open(src, err));
        assert(save(src, ex, range(0, 4), {}, make_blobs(1), idx, kSeg, kAux, 4, err,
                    nullptr, kSegTok, 0));
    }
    const std::string dst = kRoot + "-idx-gone";
    copy_store(src, dst);
    std::error_code ec;
    fs::remove(fs::path(dst) / "index.db", ec);
    assert(!ec);
    std::vector<CatalogEntry> cat;
    assert(!load_catalog(dst, cat, nullptr));
    assert(cat.empty());
    assert(!fs::exists(fs::path(dst) / "index.db"));  // never rebuilt
    std::printf("missing index.db => empty catalog, never rebuilt: PASS\n");
}

static void test_reserve_protect_and_cap() {
    const auto ex = make_expect();
    const std::string root = kRoot + "-cap";
    fresh(root);
    Db idx;
    std::string err;
    assert(idx.open(root, err));
    // cap is chosen so evict() must drop A to make room for B.  B's first block
    // is shared with A; without inflight protection evict would delete it and
    // B's shard would be missing right after the save.
    const uint64_t cap = 1300;
    std::string ra;
    assert(save(root, ex, range(0, 4), {}, make_blobs(1), idx, kSeg, kAux, 4,
                err, &ra, kSegTok, cap));
    std::string rb;
    assert(save(root, ex, range(0, 8), {}, make_blobs(2), idx, kSeg, kAux, 4,
                err, &rb, kSegTok, cap));
    // Eviction really ran (A was the oldest leaf) but B's shared block survived.
    const auto left = rids(root);
    assert(left.size() == 1 && left[0] == rb);
    Materialized mat;
    assert(materialize(root, ex, rb, idx, mat, err));
    assert(mat.blobs.size() == 8);
    idx.close();

    // A cap smaller than one snapshot fails before leaving a checkpoint file.
    const std::string tiny = kRoot + "-tiny";
    fresh(tiny);
    Db tidx;
    assert(tidx.open(tiny, err));
    std::string terr;
    assert(!save(tiny, ex, range(0, 4), {}, make_blobs(1), tidx, kSeg, kAux, 4,
                 terr, nullptr, kSegTok, 8));
    assert(terr.find("reservation") != std::string::npos ||
           terr.find("reserve") != std::string::npos);
    assert(count_files(fs::path(tiny) / "ckpt", ".ckpt") == 0);
    tidx.close();
    std::printf("reserve protects in-flight hashes + tiny cap rejection: PASS\n");
}

static void test_checkpoint_refs_only() {
    const auto ex = make_expect();
    const std::string root = kRoot + "-refs";
    fresh(root);
    const auto tokens = range(0, 4);
    const auto blobs = make_blobs(1);
    const kv_codec::SegmentCodec codec;
    std::vector<SegEntry> segs;
    std::string err;
    for (const auto& b : blobs) {
        if (b.kind == kv_codec::Kind::Pics || b.kind == kv_codec::Kind::Tokens) continue;
        const std::string h = codec.identity(ex, b.kind, kSegTok, b.bytes);
        const std::string p = seg_path(root, kSeg, h);
        assert(write_shard(p, b.bytes, err));
        segs.push_back({b.kind, b.block, kSegTok, h,
                        8 + b.bytes.size() + kv_codec::kTrailerBytes});
    }
    Db idx;
    assert(idx.open(root, err));
    std::string rid;
    assert(save_checkpoint_refs(root, ex, tokens, {{2, 0xabc}}, segs, {}, idx, err,
                                &rid, kSegTok, 0, kSeg, kAux, nullptr));
    assert(!rid.empty());
    assert(fs::exists(ckpt_path(root, rid)));
    std::vector<CatalogEntry> cat;
    assert(load_catalog(root, cat, nullptr) && cat.size() == 1);
    Materialized mat;
    assert(materialize(root, ex, rid, idx, mat, err));
    assert(blob_eq(mat.blobs, blobs));
    idx.close();
    std::printf("save_checkpoint_refs (cold flush, no payload rewrite): PASS\n");
}

static Blobs make_block(size_t block, uint8_t seed) {
    Blobs b;
    std::vector<uint8_t> lat(kSegTok * 16);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = (uint8_t) (block * 40 + i + seed);
    std::vector<uint8_t> pool((kSegTok / 2) * 4 * 2);
    for (size_t i = 0; i < pool.size(); ++i) pool[i] = (uint8_t) (0x40 + i + seed);
    std::vector<uint8_t> ivg(4 * 2 * 4 * 2);
    for (size_t i = 0; i < ivg.size(); ++i) ivg[i] = (uint8_t) (0x80 + i + seed);
    std::vector<uint8_t> hring(16);
    for (size_t i = 0; i < hring.size(); ++i) hring[i] = (uint8_t) (0xc0 + i + seed);
    b.push_back({kv_codec::Kind::Lat, (uint32_t) block, std::move(lat)});
    b.push_back({kv_codec::Kind::Pool, (uint32_t) block, std::move(pool)});
    b.push_back({kv_codec::Kind::Ivg, (uint32_t) block, std::move(ivg)});
    b.push_back({kv_codec::Kind::Hring, (uint32_t) block, std::move(hring)});
    return b;
}

static void test_save_append() {
    const std::string root = kRoot + "-append-chain";
    fresh(root);
    const auto ex = make_expect();
    const auto t1 = range(0, 8);
    const auto b1 = make_blobs(2);
    const std::vector<Pic> pics = {{2, 0xabc}};
    Db idx;
    std::string err;
    assert(idx.open(root, err));
    std::string rid1;
    assert(save(root, ex, t1, pics, b1, idx, kSeg, kAux, 4, err, &rid1, kSegTok, 0));
    const size_t segs1 = count_files(fs::path(root) / kSeg, ".seg");
    assert(segs1 == 8);

    const auto t2 = range(0, 12);
    const auto b2 = make_block(2, 0x77);
    std::string rid2;
    assert(save_append(root, ex, t2, pics, b2, rid1, idx, kSeg, kAux, 4, err,
                       &rid2, kSegTok, 0));
    assert(!rid2.empty() && rid2 != rid1);
    // Old blocks were reused by content id: only the new block's four shards
    // were written, not a second full copy of the eight earlier shards.
    assert(count_files(fs::path(root) / kSeg, ".seg") == segs1 + 4);
    std::vector<CatalogEntry> cat;
    assert(load_catalog(root, cat, nullptr) && cat.size() == 2);
    Materialized mat;
    assert(materialize(root, ex, rid2, idx, mat, err));
    // save_append reuses only parent Lat/Pool shards; earlier Ivg/Hring rows are
    // the discarded SWA tail and are not part of an appended indexed prefix.
    Blobs expected;
    for (const auto& x : b1)
        if (x.kind == kv_codec::Kind::Lat || x.kind == kv_codec::Kind::Pool) expected.push_back(x);
    for (const auto& x : b2) expected.push_back(x);
    assert(blob_eq(mat.blobs, expected));

    std::string bad;
    const auto not_prefix = range(1, 12);
    assert(!save_append(root, ex, not_prefix, pics, b2, rid1, idx, kSeg, kAux, 4, err,
                        &bad, kSegTok, 0));
    assert(bad.empty() && !err.empty());
    // Cheap negative cases: empty parent, wrong new-block number and a parent
    // written under a different identity must all fail before any write.
    err.clear();
    assert(!save_append(root, ex, t2, pics, b2, "", idx, kSeg, kAux, 4, err,
                        &bad, kSegTok, 0));
    assert(bad.empty() && !err.empty());
    err.clear();
    assert(!save_append(root, ex, t2, pics, make_block(1, 0x77), rid1, idx, kSeg, kAux, 4, err,
                        &bad, kSegTok, 0));
    assert(bad.empty() && !err.empty());
    err.clear();
    auto ex_other = ex;
    ex_other.identity = "another-pack";
    assert(!save_append(root, ex_other, t2, pics, b2, rid1, idx, kSeg, kAux, 4, err,
                        &bad, kSegTok, 0));
    assert(bad.empty() && !err.empty());
    std::printf("save_append chain + content reuse + bad parent: PASS\n");
}


int main() {
    unsetenv("MAYA_HY4_KV_RAM_GB");   // (otherwise the RAM cache skips the disk re-verify the bad-segment test asserts on)
    std::error_code ec;
    test_roundtrip();
    test_bad_segment_chain();
    test_missing_index();
    test_reserve_protect_and_cap();
    test_save_append();
    test_checkpoint_refs_only();
    for (const auto& p : {kRoot, kRoot + "-chain-src", kRoot + "-chain-shared",
                          kRoot + "-chain-unique", kRoot + "-idx-src", kRoot + "-idx-gone",
                          kRoot + "-cap", kRoot + "-tiny", kRoot + "-refs",
                          kRoot + "-append-chain"})
        fs::remove_all(p, ec);
    std::printf("hy4_kv_store_test: PASS\n");
    return 0;
}
