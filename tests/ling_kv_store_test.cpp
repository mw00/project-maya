// Unit test for the content-addressed KV store (no CUDA, no model).
//
//   g++ -std=c++17 -O2 -I src tests/ling_kv_store_test.cpp -lsqlite3 -o /tmp/ling_kv_store_test
//
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "ling/ling_kv_store.hpp"

using ling::kv_store::Options;
using ling::kv_store::save;
using ling::kv_store::load;
using ling::kv_store::touch;
using ling::paging_restore::SegCheckpoint;
using ling::sys::RestoreExpect;
using ling::sys::RestoreSnapshotData;

static RestoreExpect make_expect() {
    RestoreExpect ex;
    ex.key.model_id = "unit-test";
    ex.key.quant_tag = "q8";
    ex.key.engine_version = "test";
    ex.key.ctx = 1024;
    ex.key.kv_q8 = 2;
    ex.n_kda_layers = 1;
    ex.n_mla_layers = 2;
    ex.vocab = 100;
    ex.kda_state_bytes = 2 * sizeof(float);
    ex.kda_conv_bytes = 2 * sizeof(float);
    ex.mla_lat_row_bytes = 8;
    ex.mla_kpe_row_bytes = 2 * sizeof(uint16_t);
    return ex;
}

static RestoreSnapshotData make_snapshot() {
    RestoreSnapshotData s;
    s.tokens = {1, 2, 3, 4, 5, 6};
    s.pics = {{2, 0xabc}};
    s.rope_delta = 3;
    s.kv_q8 = 2;
    s.states = {{1.0f, 2.0f}};
    s.convs = {{3.0f, 4.0f}};
    s.mla_lat.resize(2);
    s.mla_kpe.resize(2);
    for (int l = 0; l < 2; ++l) {
        s.mla_lat[(size_t) l].resize(s.tokens.size() * 8);
        for (size_t i = 0; i < s.mla_lat[(size_t) l].size(); ++i)
            s.mla_lat[(size_t) l][i] = (uint8_t) (l * 17 + i);
        s.mla_kpe[(size_t) l].resize(s.tokens.size() * 2);
        for (size_t i = 0; i < s.mla_kpe[(size_t) l].size(); ++i)
            s.mla_kpe[(size_t) l][i] = (uint16_t) (0x1000 * l + i);
    }
    return s;
}

int main() {
    const auto root = std::filesystem::temp_directory_path() / "ling-kv-store-test";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root, ec);
    assert(!ec);

    const RestoreExpect ex = make_expect();
    const RestoreSnapshotData snap = make_snapshot();
    Options opt;
    opt.root = root.string();
    opt.cap_bytes = 1ULL << 20;
    opt.seg_tok = 2;   // 6 tokens -> 3 blocks (2, 2, 2) at a KDA boundary

    std::string err;
    if (!save(snap, ex, opt, err)) {
        std::cerr << "save failed: " << err << "\n";
        return 1;
    }
    assert(std::filesystem::exists(root / "index.db"));
    size_t segs = 0;
    for (const auto& de : std::filesystem::directory_iterator(root / "segments"))
        if (de.path().extension() == ".seg") ++segs;
    assert(segs == 6);  // 3 blocks x 2 MLA layers

    std::vector<RestoreSnapshotData> out;
    std::vector<std::string> logs;
    if (!load(opt.root, ex, opt.cap_bytes, out, &logs)) {
        std::cerr << "load failed\n";
        for (const auto& l : logs) std::cerr << "  " << l << "\n";
        return 1;
    }
    assert(out.size() == 1);
    const auto& r = out[0];
    assert(r.tokens == snap.tokens);
    assert(r.pics == snap.pics);
    assert(r.rope_delta == snap.rope_delta);
    assert(r.kv_q8 == snap.kv_q8);
    assert(r.states == snap.states);
    assert(r.convs == snap.convs);
    assert(r.mla_lat == snap.mla_lat);
    assert(r.mla_kpe == snap.mla_kpe);

    // Lazy catalog: metadata only, then materialize on demand.
    {
        std::vector<RestoreSnapshotData> cat;
        if (!ling::kv_store::load_catalog(opt.root, ex, cat, &logs) || cat.size() != 1) {
            std::cerr << "load_catalog failed\n";
            return 1;
        }
        assert(cat[0].tokens == snap.tokens);
        assert(cat[0].mla_lat.empty() && cat[0].states.empty());
        RestoreSnapshotData mat;
        if (!ling::kv_store::materialize(opt.root, ex, cat[0], mat, err)) {
            std::cerr << "materialize failed: " << err << "\n";
            return 1;
        }
        assert(mat.mla_lat == snap.mla_lat && mat.states == snap.states);
    }

    // Re-saving a snapshot that shares the first two 2-token blocks must not
    // rewrite those shards.  Only the changed last block gets new files.
    std::map<std::string, std::filesystem::file_time_type> before_mtime;
    for (const auto& de : std::filesystem::directory_iterator(root / "segments"))
        if (de.path().extension() == ".seg")
            before_mtime[de.path().filename().string()] = de.last_write_time();
    {
        auto snap2 = snap;
        snap2.tokens[4] = 9;
        // Same KDA at the same 16K boundary: the two checkpoints must share
        // one kda/<hash>.kda block even though their last MLA shard changes.
        for (int l = 0; l < 2; ++l) {
            auto& lat = snap2.mla_lat[(size_t) l];
            for (size_t i = 32; i < lat.size(); ++i) lat[i] = (uint8_t) (lat[i] ^ 0x5a);
            auto& kpe = snap2.mla_kpe[(size_t) l];
            for (size_t i = 8; i < kpe.size(); ++i) kpe[i] = (uint16_t) (kpe[i] + 1);
        }
        std::string e2;
        if (!save(snap2, ex, opt, e2)) {
            std::cerr << "second save failed: " << e2 << "\n";
            return 1;
        }
        size_t segs2 = 0;
        for (const auto& de : std::filesystem::directory_iterator(root / "segments"))
            if (de.path().extension() == ".seg") ++segs2;
        assert(segs2 == 8);  // 4 reused shards + 2 new shards for the changed last block
        size_t kdas = 0;
        for (const auto& de : std::filesystem::directory_iterator(root / "kda"))
            if (de.path().extension() == ".kda") ++kdas;
        assert(kdas == 1);   // both checkpoints share the same KDA block
        for (const auto& kv : before_mtime) {
            const auto p = root / "segments" / kv.first;
            assert(std::filesystem::exists(p));
            assert(std::filesystem::last_write_time(p) == kv.second);  // not rewritten
        }
        std::vector<RestoreSnapshotData> out2;
        if (!load(opt.root, ex, opt.cap_bytes, out2, &logs) || out2.size() != 2) {
            std::cerr << "load after second save failed\n";
            return 1;
        }
        for (const auto& r : out2) {
            if (r.tokens == snap.tokens) {
                assert(r.mla_lat == snap.mla_lat && r.mla_kpe == snap.mla_kpe);
                assert(r.states == snap.states && r.convs == snap.convs);
            } else if (r.tokens == snap2.tokens) {
                assert(r.mla_lat == snap2.mla_lat && r.mla_kpe == snap2.mla_kpe);
                assert(r.states == snap.states && r.convs == snap.convs);
            } else {
                std::cerr << "unexpected snapshot in load result\n";
                return 1;
            }
        }
    }

    if (!touch(opt.root, snap.tokens, err)) {
        std::cerr << "touch failed: " << err << "\n";
        return 1;
    }

    // A corrupted block must fail while reading and expire the checkpoint chain.
    {
        const auto bad_root = std::filesystem::temp_directory_path() / "ling-kv-store-bad";
        std::filesystem::remove_all(bad_root, ec);
        std::filesystem::copy(root, bad_root,
                              std::filesystem::copy_options::recursive |
                              std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) std::cerr << "copy failed: " << ec.message() << "\n";
        assert(!ec);
        ling::kv_index::Db idx;
        std::string ierr0;
        assert(idx.open(root.string(), ierr0));
        std::vector<ling::kv_index::CkptRow> rows;
        assert(idx.load_all(rows, ierr0) && rows.size() == 2);
        std::set<std::string> shared;
        for (const auto& s : rows[0].segs)
            for (const auto& t : rows[1].segs)
                if (s.hash == t.hash) shared.insert(s.hash);
        assert(!shared.empty());
        std::filesystem::path victim;
        for (const auto& de : std::filesystem::directory_iterator(bad_root / "segments")) {
            const auto stem = de.path().stem().string();
            if (de.path().extension() == ".seg" && shared.count(stem)) {
                victim = de.path(); break;  // corrupt a shard shared by both checkpoints
            }
        }
        assert(!victim.empty());
        {
            std::fstream f(victim, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(-1, std::ios::end);
            char c = 0;
            f.read(&c, 1);
            c ^= 0x5a;
            f.clear();
            f.seekp(-1, std::ios::end);
            f.write(&c, 1);
        }
        std::vector<RestoreSnapshotData> bad_cat;
        assert(ling::kv_store::load_catalog(bad_root.string(), ex, bad_cat, &logs) && bad_cat.size() == 2);
        RestoreSnapshotData bad_mat;
        assert(!ling::kv_store::materialize(bad_root.string(), ex, bad_cat[0], bad_mat, err));
        ling::kv_index::Db db;
        std::string ierr;
        assert(db.open(bad_root.string(), ierr));
        std::vector<std::string> rids;
        assert(db.list_rids(rids, ierr));
        assert(rids.empty());
        assert(!std::filesystem::exists(victim));
        size_t ckpts = 0;
        for (const auto& de : std::filesystem::directory_iterator(bad_root / "ckpt"))
            if (de.path().extension() == ".ckpt") ++ckpts;
        assert(ckpts == 0);
    }

    // Flat v3 checkpoint (one packed segment per block) must still load: this is
    // the compatibility path used by old paging writers and by tests.
    {
        const auto flat_root = root / "flat";
        std::filesystem::create_directories(flat_root, ec);
        std::vector<uint8_t> payload;
        if (!ling::paging_restore::pack_segment_payload(ex, snap.mla_lat, snap.mla_kpe, 6, payload, err)) {
            std::cerr << "flat pack failed: " << err << "\n";
            return 1;
        }
        const std::string h = ling::kv_store::content_segment_id(payload, ex, 6);
        if (!ling::paging_restore::save_segment_file(flat_root.string(), h, ex, 6, payload, err, 1ULL << 20)) {
            std::cerr << "flat segment save failed: " << err << "\n";
            return 1;
        }
        const std::string kda_id = ling::paging_restore::content_kda_id(snap.states, snap.convs, ex);
        if (!ling::paging_restore::save_kda_file(flat_root.string(), kda_id, ex, 6,
                                                snap.states, snap.convs, err)) {
            std::cerr << "flat KDA save failed: " << err << "\n";
            return 1;
        }
        SegCheckpoint flat;
        flat.tokens = snap.tokens;
        flat.pics = snap.pics;
        flat.rope_delta = snap.rope_delta;
        flat.kv_q8 = snap.kv_q8;
        flat.kda_hash = kda_id;
        flat.kda_n_tokens = 6;
        flat.n_kv = 6;
        flat.segs.push_back({h, 6});
        if (!ling::paging_restore::save_checkpoint_file(flat_root.string(), flat, ex, err, 1ULL << 20)) {
            std::cerr << "flat checkpoint save failed: " << err << "\n";
            return 1;
        }
        std::vector<SegCheckpoint> flat_out;
        if (!ling::paging_restore::load_checkpoint_dir(flat_root.string(), ex, flat_out, &logs, 0)) {
            std::cerr << "flat checkpoint load failed\n";
            return 1;
        }
        assert(flat_out.size() == 1 && flat_out[0].segs.size() == 1 && flat_out[0].layer_segs.empty());
    }

    // KDA files carry an XXH3 over everything except the checksum field.
    // Corrupting a payload byte must fail verification, not silently restore
    // garbage states/convs.
    {
        const auto kda_bad_root = std::filesystem::temp_directory_path() / "ling-kv-store-kda-bad";
        std::filesystem::remove_all(kda_bad_root, ec);
        std::filesystem::copy(root, kda_bad_root,
                              std::filesystem::copy_options::recursive |
                              std::filesystem::copy_options::overwrite_existing, ec);
        assert(!ec);
        const std::string kda_id = ling::paging_restore::content_kda_id(snap.states, snap.convs, ex);
        const auto kp = kda_bad_root / "kda" / (kda_id + ".kda");
        assert(std::filesystem::is_regular_file(kp));
        {
            std::fstream f(kp, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(120);  // payload, not the checksum field at offset 76
            char c = 0;
            f.read(&c, 1);
            c ^= 0x5a;
            f.clear();
            f.seekp(120);
            f.write(&c, 1);
        }
        std::vector<std::vector<float>> st, cv;
        std::string kerr;
        const bool ok = ling::paging_restore::load_kda_file(
            kda_bad_root.string(), kda_id, ex, st, cv, kerr);
        assert(!ok);
        assert(kerr.find("checksum mismatch") != std::string::npos);
        std::filesystem::remove_all(kda_bad_root, ec);
    }

    // A stale LPK1 file with the same content id must be replaced by an LPK2
    // write, not silently deduped into a permanently unreadable checkpoint.
    {
        const auto stale_root = std::filesystem::temp_directory_path() / "ling-kv-store-stale-kda";
        std::filesystem::remove_all(stale_root, ec);
        std::filesystem::create_directories(stale_root / "kda", ec);
        const std::string kda_id = ling::paging_restore::content_kda_id(snap.states, snap.convs, ex);
        const auto kp = stale_root / "kda" / (kda_id + ".kda");
        {
            std::ofstream f(kp, std::ios::binary);
            f.write("LPK1", 4);
            const uint32_t old_ver = 1;
            f.write((const char*) &old_ver, 4);
        }
        std::string serr;
        assert(ling::paging_restore::save_kda_file(
            stale_root.string(), kda_id, ex, 6, snap.states, snap.convs, serr));
        std::vector<std::vector<float>> st, cv;
        std::string lerr;
        assert(ling::paging_restore::load_kda_file(stale_root.string(), kda_id, ex, st, cv, lerr));
        assert(st == snap.states && cv == snap.convs);
        std::filesystem::remove_all(stale_root, ec);
    }

    // A cap smaller than one segment must fail, not leave a half-written checkpoint.
    Options tiny = opt;
    tiny.root = (root / "tiny").string();
    tiny.cap_bytes = 8;
    std::filesystem::create_directories(tiny.root, ec);
    if (save(snap, ex, tiny, err)) {
        std::cerr << "save with tiny cap unexpectedly succeeded\n";
        return 1;
    }

    // Segment size has exactly one name; legacy aliases are gone, so RAM and
    // disk can never split their boundaries through a stale env alias.
    setenv("MAYA_LING_KV_SEG_TOK", "32768", 1);
    assert(ling::kv_store::segment_tokens_from_env() == 32768);
    unsetenv("MAYA_LING_KV_SEG_TOK");
    assert(ling::kv_store::segment_tokens_from_env() == 16384);

    std::filesystem::remove_all(root, ec);
    std::filesystem::remove_all(std::filesystem::temp_directory_path() / "ling-kv-store-bad", ec);
    std::cout << "ling_kv_store_test: PASS\n";
    return 0;
}
