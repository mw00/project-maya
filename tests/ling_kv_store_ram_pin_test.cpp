// CPU-only regression test for the stale disk_id / orphan segment bug.
//
// It reproduces the full chain without CUDA or a model:
//   1. checkpoint A writes segment h;
//   2. cap pressure evicts A (the checkpoint row ages out);
//   3. a later checkpoint still references h, which must not vanish merely
//      because a RAM-side holder owns the payload but the index does not.
//
// Build:
//   g++ -std=c++17 -O2 -I src tests/ling_kv_store_ram_pin_test.cpp \
//       -lsqlite3 -pthread -o /tmp/ling_kv_store_ram_pin_test
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "ling/ling_kv_index.hpp"
#include "ling/ling_kv_store.hpp"

using ling::kv_store::Options;
using ling::kv_store::save_checkpoint_refs;
using ling::paging_restore::SegRef;
using ling::sys::RestoreExpect;
using ling::sys::RestoreSnapshotData;

namespace {

RestoreExpect make_expect() {
    RestoreExpect ex;
    ex.key.model_id = "ram-pin-test";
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

RestoreSnapshotData make_snapshot(const std::vector<int>& toks) {
    RestoreSnapshotData s;
    s.tokens = toks;
    s.kv_q8 = 2;
    s.states = {{1.0f, 2.0f}};
    s.convs = {{3.0f, 4.0f}};
    s.mla_lat.resize(2);
    s.mla_kpe.resize(2);
    for (int l = 0; l < 2; ++l) {
        s.mla_lat[(size_t) l].resize(toks.size() * 8);
        s.mla_kpe[(size_t) l].resize(toks.size() * 2);
        for (size_t i = 0; i < toks.size(); ++i) {
            for (size_t b = 0; b < 8; ++b)
                s.mla_lat[(size_t) l][i * 8 + b] =
                    (uint8_t) (toks[i] + (int) l * 17 + (int) i + (int) b);
            for (size_t b = 0; b < 2; ++b)
                s.mla_kpe[(size_t) l][i * 2 + b] =
                    (uint16_t) (toks[i] + (int) l * 100 + (int) i + (int) b);
        }
    }
    return s;
}

std::vector<std::string> first_checkpoint_segs(const std::filesystem::path& root,
                                                std::string& err) {
    ling::kv_index::Db db;
    if (!db.open(root.string(), err)) return {};
    std::vector<ling::kv_index::CkptRow> rows;
    if (!db.load_all(rows, err) || rows.empty() || rows[0].segs.empty()) return {};
    std::vector<std::string> out;
    for (const auto& s : rows[0].segs) out.push_back(s.hash);
    return out;
}

uint64_t index_bytes(const std::filesystem::path& root, std::string& err) {
    ling::kv_index::Db db;
    uint64_t n = 0;
    if (!db.open(root.string(), err)) return 0;
    (void) db.total_bytes(n, err);
    return n;
}

bool seg_file_exists(const std::filesystem::path& root, const std::string& h) {
    std::error_code ec;
    return std::filesystem::exists(root / "segments" / (h + ".seg"), ec) && !ec;
}

}  // namespace

int main() {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "ling-kv-store-ram-pin-test";
    const RestoreExpect ex = make_expect();
    const RestoreSnapshotData a = make_snapshot({10, 11});
    const RestoreSnapshotData b = make_snapshot({20, 21});
    std::string err;

    auto reset = [&]() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
        std::filesystem::create_directories(root, ec);
        assert(!ec);
    };
    auto base_options = [&]() {
        Options o;
        o.root = root.string();
        o.seg_tok = 2;
        return o;
    };

    // ---- Phase 1: no protection.  The old behavior must still be visible:
    // evicting checkpoint A deletes the segment a later ref needs. ----
    reset();
    {
        Options o = base_options();
        o.cap_bytes = 0;
        if (!ling::kv_store::save(a, ex, o, err)) {
            std::cerr << "phase1 save A: " << err << "\n";
            return 1;
        }
    }
    const auto hashes = first_checkpoint_segs(root, err);
    assert(hashes.size() == 2);
    const uint64_t cap_a = index_bytes(root, err);
    assert(cap_a > 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));

    {
        Options o = base_options();
        o.cap_bytes = cap_a + cap_a / 2;   // forces A to be evicted
        if (!ling::kv_store::save(b, ex, o, err)) {
            std::cerr << "phase1 save B: " << err << "\n";
            return 1;
        }
    }
    if (seg_file_exists(root, hashes[0])) {
        std::cerr << "phase1 expected A's segment to be evicted\n";
        return 1;
    }
    std::vector<std::vector<SegRef>> refs(1);
    refs[0].push_back({hashes[0], 2});
    refs[0].push_back({hashes[1], 2});
    {
        Options o = base_options();
        o.cap_bytes = 0;
        if (save_checkpoint_refs(a, refs, ex, o, err)) {
            std::cerr << "phase1 expected missing-block failure\n";
            return 1;
        }
        if (err.find("missing block") == std::string::npos) {
            std::cerr << "phase1 wrong error: " << err << "\n";
            return 1;
        }
    }
    std::cout << "phase1 ok: unprotected segment was evicted, later ref failed as expected\n";

    // ---- Phase 2: protect_segs.  A's checkpoint row still ages out, but the
    // segment file survives and the later checkpoint can reference it. ----
    reset();
    {
        Options o = base_options();
        o.cap_bytes = 0;
        if (!ling::kv_store::save(a, ex, o, err)) {
            std::cerr << "phase2 save A: " << err << "\n";
            return 1;
        }
    }
    const auto hashes2 = first_checkpoint_segs(root, err);
    assert(hashes2.size() == 2 && hashes2 == hashes);
    const uint64_t cap_a2 = index_bytes(root, err);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));

    {
        ling::kv_index::RamHolderLedger holder;
        for (const auto& h : hashes2) holder.add_seg(h);
        Options o = base_options();
        o.cap_bytes = cap_a2 + cap_a2 / 2;
        o.holders = &holder;
        if (!ling::kv_store::save(b, ex, o, err)) {
            std::cerr << "phase2 save B: " << err << "\n";
            return 1;
        }
    }
    if (!seg_file_exists(root, hashes2[0]) || !seg_file_exists(root, hashes2[1])) {
        std::cerr << "phase2 held segment was deleted\n";
        return 1;
    }
    if (index_bytes(root, err) < cap_a2) {
        std::cerr << "phase2 cap undercounted held blobs\n";
        return 1;
    }
    std::vector<std::vector<SegRef>> refs2(1);
    refs2[0].push_back({hashes2[0], 2});
    refs2[0].push_back({hashes2[1], 2});
    {
        Options o = base_options();
        o.cap_bytes = 0;
        if (!save_checkpoint_refs(a, refs2, ex, o, err)) {
            std::cerr << "phase2 later checkpoint ref failed: " << err << "\n";
            return 1;
        }
    }
    std::cout << "phase2 ok: held segment survived, cap kept the bytes, later ref succeeded\n";

    // ---- Phase 3: GC honors the volatile ledger.  A holder keeps an orphan
    // .seg alive; once the RAM holder is gone the same GC pass removes it. ----
    reset();
    const std::string orphan = "11111111111111111111111111111111";
    std::filesystem::create_directories(root / "segments");
    {
        std::ofstream f(root / "segments" / (orphan + ".seg"), std::ios::binary);
        f << "orphan";
    }
    if (!seg_file_exists(root, orphan)) return 1;
    {
        ling::kv_index::RamHolderLedger holder;
        holder.add_seg(orphan);
        ling::kv_index::Db idx;
        size_t expired = 0, files = 0;
        if (!idx.open(root.string(), err) ||
            !idx.gc(root.string(), nullptr, &expired, &files, err, &holder)) {
            std::cerr << "phase3 held gc failed: " << err << "\n";
            return 1;
        }
    }
    if (!seg_file_exists(root, orphan)) {
        std::cerr << "phase3 GC deleted a RAM-held orphan\n";
        return 1;
    }
    {
        ling::kv_index::RamHolderLedger empty;
        ling::kv_index::Db idx;
        size_t expired = 0, files = 0;
        if (!idx.open(root.string(), err) ||
            !idx.gc(root.string(), nullptr, &expired, &files, err, &empty)) {
            std::cerr << "phase3 unheld gc failed: " << err << "\n";
            return 1;
        }
    }
    if (seg_file_exists(root, orphan)) {
        std::cerr << "phase3 GC kept an unheld orphan\n";
        return 1;
    }

    // An orphan index row with no file at all must be reclaimed too, or its
    // bytes stay in the cap forever.  A live holder keeps the row.
    const std::string orphan_row = "22222222222222222222222222222222";
    if (!ling::kv_store::note_spilled_segment(root.string(), orphan_row, 123, err)) {
        std::cerr << "phase3 orphan row insert failed: " << err << "\n";
        return 1;
    }
    if (index_bytes(root, err) == 0) {
        std::cerr << "phase3 orphan row was not counted\n";
        return 1;
    }
    {
        ling::kv_index::RamHolderLedger holder;
        holder.add_seg(orphan_row);
        ling::kv_index::Db idx;
        size_t expired = 0, files = 0;
        if (!idx.open(root.string(), err) ||
            !idx.gc(root.string(), nullptr, &expired, &files, err, &holder)) {
            std::cerr << "phase3 held row gc failed: " << err << "\n";
            return 1;
        }
    }
    if (index_bytes(root, err) == 0) {
        std::cerr << "phase3 GC deleted a RAM-held orphan row\n";
        return 1;
    }
    {
        ling::kv_index::RamHolderLedger empty;
        ling::kv_index::Db idx;
        size_t expired = 0, files = 0;
        if (!idx.open(root.string(), err) ||
            !idx.gc(root.string(), nullptr, &expired, &files, err, &empty)) {
            std::cerr << "phase3 unheld row gc failed: " << err << "\n";
            return 1;
        }
    }
    if (index_bytes(root, err) != 0) {
        std::cerr << "phase3 GC kept an unheld orphan row\n";
        return 1;
    }

    // Same contract for kv_kda rows.
    const std::string orphan_kda = "33333333333333333333333333333333";
    {
        ling::kv_index::Db idx;
        if (!idx.open(root.string(), err) || !idx.upsert_kda(orphan_kda, 77, err)) {
            std::cerr << "phase3 orphan KDA row insert failed: " << err << "\n";
            return 1;
        }
    }
    if (index_bytes(root, err) == 0) {
        std::cerr << "phase3 orphan KDA row was not counted\n";
        return 1;
    }
    {
        ling::kv_index::RamHolderLedger holder;
        holder.add_kda(orphan_kda);
        ling::kv_index::Db idx;
        size_t expired = 0, files = 0;
        if (!idx.open(root.string(), err) ||
            !idx.gc(root.string(), nullptr, &expired, &files, err, &holder)) {
            std::cerr << "phase3 held KDA gc failed: " << err << "\n";
            return 1;
        }
    }
    if (index_bytes(root, err) == 0) {
        std::cerr << "phase3 GC deleted a RAM-held orphan KDA row\n";
        return 1;
    }
    {
        ling::kv_index::RamHolderLedger empty;
        ling::kv_index::Db idx;
        size_t expired = 0, files = 0;
        if (!idx.open(root.string(), err) ||
            !idx.gc(root.string(), nullptr, &expired, &files, err, &empty)) {
            std::cerr << "phase3 unheld KDA gc failed: " << err << "\n";
            return 1;
        }
    }
    if (index_bytes(root, err) != 0) {
        std::cerr << "phase3 GC kept an unheld orphan KDA row\n";
        return 1;
    }
    std::cout << "phase3 ok: GC honors the volatile holder ledger for seg and KDA rows\n";
    return 0;
}
