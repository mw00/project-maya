// CPU-only test for SharedCatalogDb self-heal and index_db_identity:
//   1. index_db_identity reflects (dev,ino).
//   2. shared_catalog_conn reuses the handle while index.db is untouched.
//   3. after external unlink+recreate of index.db (cache clear), the shared
//      connection detects the new identity and reopens instead of reading the
//      orphaned inode holding the old checkpoint.
// Build: g++ -std=c++20 -I src <this> -lsqlite3 -o /tmp/hy4_selfheal
#include "../src/hy4/hy4_kv_codec.hpp"
#include "../src/hy4/hy4_kv_index.hpp"
#include "../src/hy4/hy4_kv_store.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace hy4;
namespace fs = std::filesystem;

static const std::string ROOT = "/tmp/hy4_selfheal_root";

static kv_codec::Hy4Expect make_expect() {
    kv_codec::Hy4Expect ex;
    ex.identity = "selfheal-test"; ex.n_layer = 1; ex.kv_lora = 8; ex.rope = 4;
    ex.ix_dim = 4; ex.ix_kpool = 2; ex.n_swa = 4; ex.max_ctx = 1024;
    ex.kv_fmt = 1; ex.kv_rb = 16; ex.pool_b = 2; ex.ring = 4;
    ex.hring_bytes = 16; ex.format_version = 1;
    return ex;
}

int main() {
    fs::remove_all(ROOT);
    fs::create_directories(fs::path(ROOT) / "ckpt");
    fs::create_directories(fs::path(ROOT) / "segments");

    const auto ex = make_expect();
    std::vector<int32_t> tok(8, 7);              // 2 blocks of 4 tokens
    kv_store::Blobs blobs;
    for (uint32_t k = 0; k < 2; ++k) {
        blobs.push_back({kv_codec::Kind::Lat,  k, std::vector<uint8_t>(64, (uint8_t) k)});
        blobs.push_back({kv_codec::Kind::Pool, k, std::vector<uint8_t>(16, (uint8_t) k)});
    }
    kv_index::Db seed; std::string e;
    assert(seed.open(ROOT, e));
    std::string rid;
    assert(kv_store::save(ROOT, ex, tok, {}, blobs, seed, "segments", "aux",
                          1, e, &rid, 4, 0, nullptr));
    seed.close();
    assert(!rid.empty());
    std::printf("seeded ckpt %s\n", rid.c_str());

    const uint64_t id0 = kv_store::index_db_identity(ROOT);
    assert(id0 != 0);

    std::vector<kv_store::CatalogEntry> cat;
    assert(kv_store::load_catalog(ROOT, cat, nullptr));
    assert(cat.size() == 1);
    std::printf("load_catalog 1st: entries=%zu\n", cat.size());

    cat.clear();
    assert(kv_store::load_catalog(ROOT, cat, nullptr));
    assert(cat.size() == 1);
    assert(kv_store::index_db_identity(ROOT) == id0);
    std::printf("identity stable on unchanged db: OK\n");

    // External cache clear: unlink index.db (+ sidecars), recreate empty DB.
    fs::remove(ROOT + "/index.db");
    fs::remove(ROOT + "/index.db-wal");
    fs::remove(ROOT + "/index.db-shm");
    kv_index::Db fresh; assert(fresh.open(ROOT, e)); fresh.close();
    const uint64_t id2 = kv_store::index_db_identity(ROOT);
    assert(id2 != 0 && id2 != id0);
    std::printf("identity after external clear changed: %llu -> %llu\n",
                (unsigned long long) id0, (unsigned long long) id2);

    // Must see the recreated empty catalog, not the orphaned old checkpoint.
    cat.clear();
    bool ok = kv_store::load_catalog(ROOT, cat, nullptr);
    std::printf("load_catalog after clear: ok=%d entries=%zu\n", ok ? 1 : 0, cat.size());
    assert(!ok && cat.empty());

    std::printf("HY4 SELF-HEAL TEST OK\n");
    return 0;
}
