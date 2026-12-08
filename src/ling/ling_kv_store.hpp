// Content-addressed KV snapshot store.
//
// Phase 1 of the KV unification: disk layout no longer depends on whether the
// live KV cache uses paging.  A snapshot is written as 16K-token segments (one
// packed payload per segment, all MLA layers), a self-contained checkpoint and
// a SQLite prefix/usage index.  paging still decides how the *live* KV is
// addressed; it no longer decides how snapshots are persisted.
//
// The old self-contained .lingrp format is intentionally not read here.  Callers
// that still want a transition can add their own fallback outside this store.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "ling_cache.hpp"
#include "ling_hash.hpp"
#include "ling_kv_index.hpp"
#include "ling_restore.hpp"

namespace ling::kv_store {

// Deterministic content id for a packed segment.  The id is two seeded XXH3
// digests (128-bit) over the payload plus the layout that produced it, so an
// unchanged prefix block resolves to the same .seg file.  The segment header
// checksum remains the integrity check on read.
inline std::string content_segment_id(const std::vector<uint8_t>& payload,
                                      const sys::RestoreExpect& ex,
                                      uint32_t n_tokens) {
    ling::hash::Xxh3 h1(0x9e3779b97f4a7c15ULL);
    ling::hash::Xxh3 h2(0xbf58476d1ce4e5b9ULL);
    auto mix = [&](const void* p, size_t n) { h1.update(p, n); h2.update(p, n); };
    const uint32_t ver = paging_restore::kSegFormatVersion;
    mix(&ver, sizeof ver);
    mix(&n_tokens, sizeof n_tokens);
    mix(&ex.mla_lat_row_bytes, sizeof ex.mla_lat_row_bytes);
    mix(&ex.mla_kpe_row_bytes, sizeof ex.mla_kpe_row_bytes);
    mix(&ex.key.kv_q8, sizeof ex.key.kv_q8);
    mix(ex.key.model_id.data(), ex.key.model_id.size());
    mix(ex.key.quant_tag.data(), ex.key.quant_tag.size());
    mix(ex.key.engine_version.data(), ex.key.engine_version.size());
    mix(&ex.key.gguf_fingerprint, sizeof ex.key.gguf_fingerprint);
    mix(payload.data(), payload.size());
    char b[33] = {};
    std::snprintf(b, sizeof b, "%016llx%016llx",
                  (unsigned long long) h1.digest(), (unsigned long long) h2.digest());
    return std::string(b, 32);
}

struct Options {
    std::string root;                 // segments/, ckpt/, index.db live here
    uint64_t cap_bytes = 0;           // 0 = unlimited
    size_t seg_tok = 16384;           // logical tokens per segment
    // Volatile RAM-side holders of content-addressed blobs.  This is built from
    // live RAM state on demand; it is never persisted in index.db, so a killed
    // engine cannot leave stale holders behind.
    const kv_index::RamHolderLedger* holders = nullptr;
};

// One logical segment size controls RAM shards, disk segments and live paging.
// MAYA_LING_KV_SEG_TOK is the only accepted name; no legacy aliases remain.
inline size_t segment_tokens_from_env(size_t def = 16384) {
    const char* v = std::getenv("MAYA_LING_KV_SEG_TOK");
    if (v && *v) {
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (end != v && x >= 1024 && x <= 1048576) return (size_t) x;
    }
    return def;
}

inline bool snapshot_has_mla(const sys::RestoreSnapshotData& snap, const sys::RestoreExpect& ex) {
    if (ex.n_mla_layers == 0) return false;
    if (snap.mla_lat.size() != ex.n_mla_layers || snap.mla_kpe.size() != ex.n_mla_layers) return false;
    return !snap.mla_lat.empty();
}

// Writer threads for the per-(block, layer) shard fan-out.  The shards are
// independent files, so the CPU-side packing and the write syscalls can run in
// parallel.  Set MAYA_LING_KV_WRITE_THREADS=1 to keep the old serial order.
inline int write_threads_from_env(int def = 4) {
    const char* v = std::getenv("MAYA_LING_KV_WRITE_THREADS");
    if (!v || !*v) return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v) return def;
    if (x < 1) return 1;
    if (x > 32) return 32;
    return (int) x;
}

// Index a checkpoint that is already on disk.  Kept separate from save() so a
// RAM block spill can write only the checkpoint after its shards already exist.
inline void upsert_index(const std::string& root, const paging_restore::SegCheckpoint& ck,
                         const std::string& rid, const Options& opt) {
    kv_index::CkptRow row;
    row.rid = rid;
    row.n_tokens = (uint32_t) ck.tokens.size();
    const uint64_t now_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    row.last_used_ms = now_ms;
    row.created_ms = now_ms;
    row.kda_hash = ck.kda_hash;
    row.tokens.assign(ck.tokens.begin(), ck.tokens.end());
    std::error_code ec;
    if (!row.kda_hash.empty()) {
        const auto kp = paging_restore::kda_file(root, row.kda_hash);
        row.kda_bytes = (uint64_t) std::filesystem::file_size(kp, ec);
        if (ec) row.kda_bytes = 0;
        ec.clear();
    }
    const auto ckpt_p = std::filesystem::path(root) / "ckpt" / (rid + ".ckpt");
    const uint64_t cb = (uint64_t) std::filesystem::file_size(ckpt_p, ec);
    row.ckpt_bytes = ec ? 0 : cb;
    for (const auto& block : ck.layer_segs) {
        for (const auto& sr : block) {
            std::error_code sec;
            const auto sp = paging_restore::seg_file(root, sr.hash16);
            const uint64_t sb = (uint64_t) std::filesystem::file_size(sp, sec);
            row.segs.push_back({sr.hash16, sec ? 0 : sb});
        }
    }
    for (const auto& sr : ck.segs) {
        std::error_code sec;
        const auto sp = paging_restore::seg_file(root, sr.hash16);
        const uint64_t sb = (uint64_t) std::filesystem::file_size(sp, sec);
        row.segs.push_back({sr.hash16, sec ? 0 : sb});
    }
    kv_index::Db idx;
    std::string ierr;
    if (idx.open(root, ierr)) {
        if (!idx.upsert_ckpt(std::move(row), ierr)) {
            std::fprintf(stderr, "ling kv-store: index upsert skipped: %s\n", ierr.c_str());
        } else if (!idx.evict(opt.cap_bytes, 0, rid, nullptr, ierr,
                              nullptr, nullptr, opt.holders)) {
            std::fprintf(stderr, "ling kv-store: index evict skipped: %s\n", ierr.c_str());
        }
    }
}

// Ask the SQLite index to make room for `reserve` bytes before new shards are
// written.  This is the only cap path used by kv_store: it deletes whole old
// checkpoints and their unreferenced shards, so it cannot leave stale refs.
inline bool reserve_index_cap(const std::string& root, uint64_t cap_bytes,
                              uint64_t reserve,
                              const std::unordered_set<std::string>& inflight_segs,
                              const std::unordered_set<std::string>& inflight_kdas,
                              const kv_index::RamHolderLedger* holders,
                              std::string& err) {
    if (cap_bytes == 0 || reserve == 0) return true;
    kv_index::Db idx;
    if (!idx.open(root, err)) return false;
    return idx.evict(cap_bytes, reserve, std::string(), nullptr, err,
                     &inflight_segs, &inflight_kdas, holders);
}

// Conservative ckpt-file size estimate used for cap reservation only; the real
// size is recorded from the file by upsert_index().
inline uint64_t checkpoint_reserve_bytes(const sys::RestoreSnapshotData& snap,
                                         const std::vector<std::vector<paging_restore::SegRef>>& refs,
                                         const sys::RestoreExpect& ex) {
    uint64_t b = paging_restore::kCkptFixedHeaderBytes;
    auto add = [&](uint64_t x) { if (!sys::checked_add_u64(b, x, b)) b = UINT64_MAX; };
    add((uint64_t) snap.tokens.size() * sizeof(int32_t));
    add((uint64_t) snap.pics.size() * (sizeof(int64_t) + sizeof(uint64_t)));
    for (const auto& v : snap.states) add((uint64_t) v.size() * sizeof(float));
    for (const auto& v : snap.convs) add((uint64_t) v.size() * sizeof(float));
    for (const auto& block : refs)
        for (const auto& r : block) add(r.hash16.size() + sizeof(int32_t));
    add(ex.key.model_id.size() + ex.key.quant_tag.size() + ex.key.engine_version.size());
    return b;
}

// Register a segment that was spilled from RAM before its checkpoint exists.
// Without this row the cap cannot see the file and may over-evict other blobs.
inline bool note_spilled_segment(const std::string& root, const std::string& hash,
                                 uint64_t bytes, std::string& err,
                                 bool* inserted = nullptr) {
    kv_index::Db idx;
    if (!idx.open(root, err)) return false;
    const bool existed = idx.seg_exists(hash, err);
    if (!err.empty()) return false;
    if (inserted) *inserted = !existed;
    return idx.upsert_seg(hash, bytes, err);
}

inline bool forget_spilled_segment(const std::string& root, const std::string& hash,
                                   std::string& err) {
    kv_index::Db idx;
    if (!idx.open(root, err)) return false;
    return idx.delete_seg(hash, err);
}


inline bool ckpt_file_exists(const std::string& root, const std::string& rid) {
    std::error_code ec;
    return std::filesystem::exists(std::filesystem::path(root) / "ckpt" / (rid + ".ckpt"), ec) && !ec;
}

inline void remove_ckpt_file(const std::string& root, const std::string& rid) {
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(root) / "ckpt" / (rid + ".ckpt"), ec);
}

// Writes a snapshot.  The caller still owns the live KV; this only reads host
// bytes, so it is safe to call while the engine is serving (it is synchronous).
inline bool save(const sys::RestoreSnapshotData& snap, const sys::RestoreExpect& ex,
                 const Options& opt, std::string& err, std::string* rid_out = nullptr) {
    err.clear();
    if (rid_out) rid_out->clear();
    if (opt.root.empty()) { err = "kv-store root is empty"; return false; }
    if (snap.tokens.empty()) { err = "kv-store snapshot has no tokens"; return false; }
    if (!snapshot_has_mla(snap, ex)) { err = "kv-store snapshot has no MLA payload"; return false; }
    if (opt.seg_tok == 0) { err = "kv-store segment size is zero"; return false; }
    if (ex.mla_lat_row_bytes == 0 || ex.mla_kpe_row_bytes == 0) {
        err = "kv-store MLA row size is zero";
        return false;
    }
    if (ex.mla_kpe_row_bytes % sizeof(uint16_t) != 0) {
        err = "kv-store k_pe row size is not uint16-aligned";
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const uint32_t n_mla = ex.n_mla_layers;
    const size_t n_tok = snap.tokens.size();
    const size_t lrow = (size_t) ex.mla_lat_row_bytes;
    const size_t kpe_elems = (size_t) (ex.mla_kpe_row_bytes / sizeof(uint16_t));

    // Validate the whole snapshot once, before writing any segment.  A partial
    // write followed by a late size error would leave orphan segments behind.
    for (uint32_t l = 0; l < n_mla; ++l) {
        if (snap.mla_lat[(size_t) l].size() < n_tok * lrow ||
            snap.mla_kpe[(size_t) l].size() < n_tok * kpe_elems) {
            err = "kv-store MLA buffer is shorter than the token count";
            return false;
        }
    }

    // v7: disk checkpoints only exist at 16K KDA block boundaries.  The KDA is
    // written once per block and shared by every checkpoint at that boundary.
    if (opt.seg_tok == 0 || n_tok % opt.seg_tok != 0) {
        err = "kv-store snapshot is not at a KDA block boundary";
        return false;
    }
    const std::string kda_id = paging_restore::content_kda_id(snap.states, snap.convs, ex);
    uint64_t kda_reserve = 0;
    if (!sys::checked_add_u64(paging_restore::kKdaFixedHeaderBytes,
                              (uint64_t) ex.key.model_id.size() + ex.key.quant_tag.size() +
                              ex.key.engine_version.size(), kda_reserve) ||
        !sys::checked_add_u64(kda_reserve,
                              (uint64_t) ex.n_kda_layers *
                              (16ULL + ex.kda_state_bytes + ex.kda_conv_bytes), kda_reserve)) {
        err = "kv-store KDA reserve size overflow";
        return false;
    }
    if (!paging_restore::save_kda_file(opt.root, kda_id, ex, (uint32_t) n_tok,
                                       snap.states, snap.convs, err)) return false;

    const size_t n_blocks = (n_tok + opt.seg_tok - 1) / opt.seg_tok;
    std::vector<std::vector<paging_restore::SegRef>> layer_segs(n_blocks);

    // Build checkpoint refs and discover which shards are genuinely new.
    // Segment ids are content-derived, so an unchanged prefix block resolves to
    // an existing .seg file and is referenced, never rewritten.
    auto pack_one = [&](size_t off, uint32_t cnt, uint32_t l,
                        std::vector<uint8_t>& payload) -> bool {
        sys::RestoreExpect one = ex;
        one.n_mla_layers = 1;
        const uint8_t* lp = snap.mla_lat[(size_t) l].data() + off * lrow;
        const uint16_t* kp = snap.mla_kpe[(size_t) l].data() + off * kpe_elems;
        std::vector<std::vector<uint8_t>> lat(1);
        std::vector<std::vector<uint16_t>> kpe(1);
        lat[0].assign(lp, lp + (size_t) cnt * lrow);
        kpe[0].assign(kp, kp + (size_t) cnt * kpe_elems);
        std::string lerr;
        return paging_restore::pack_segment_payload(one, lat, kpe, cnt, payload, lerr);
    };

    std::vector<std::pair<size_t, uint32_t>> pending;  // (block, layer)
    std::unordered_set<std::string> protect;
    uint64_t all_bytes = 0;
    for (size_t bi = 0; bi < n_blocks; ++bi) {
        const size_t off = bi * opt.seg_tok;
        const uint32_t cnt = (uint32_t) std::min<size_t>(opt.seg_tok, n_tok - off);
        auto& refs = layer_segs[bi];
        refs.resize(n_mla);
        for (uint32_t l = 0; l < n_mla; ++l) {
            std::vector<uint8_t> payload;
            if (!pack_one(off, cnt, l, payload)) {
                err = "kv-store segment pack failed";
                return false;
            }
            const std::string h = content_segment_id(payload, ex, cnt);
            refs[(size_t) l] = {h, (int) cnt};
            protect.insert(h);
            uint64_t sb = 0;
            if (!sys::checked_add_u64((uint64_t) payload.size(),
                                      paging_restore::kSegFixedHeaderBytes, sb) ||
                !sys::checked_add_u64(all_bytes, sb, all_bytes)) {
                err = "kv-store segment reserve size overflow";
                return false;
            }
            std::error_code ec;
            if (!std::filesystem::exists(paging_restore::seg_file(opt.root, h), ec) || ec)
                pending.emplace_back(bi, l);
        }
    }

    // The SQLite index is the single eviction authority.  Never delete files
    // behind its back here: that is what left stale refs and missing-block
    // cold-flush failures.  Make room by evicting whole old checkpoints first,
    // then index the new checkpoint and evict again with it protected.
    uint64_t reserve = all_bytes;
    if (!sys::checked_add_u64(reserve, kda_reserve, reserve) ||
        !sys::checked_add_u64(reserve, checkpoint_reserve_bytes(snap, layer_segs, ex), reserve)) {
        err = "kv-store checkpoint reserve size overflow";
        return false;
    }
    std::unordered_set<std::string> protect_kda{kda_id};
    if (!reserve_index_cap(opt.root, opt.cap_bytes, reserve,
                           protect, protect_kda, opt.holders, err)) return false;

    std::atomic<size_t> next_pending{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    auto write_pending = [&]() {
        for (;;) {
            const size_t k = next_pending.fetch_add(1, std::memory_order_relaxed);
            if (k >= pending.size() || failed.load(std::memory_order_relaxed)) return;
            const size_t bi = pending[k].first;
            const uint32_t l = pending[k].second;
            const size_t off = bi * opt.seg_tok;
            const uint32_t cnt = (uint32_t) std::min<size_t>(opt.seg_tok, n_tok - off);
            std::vector<uint8_t> payload;
            std::string lerr;
            if (!pack_one(off, cnt, l, payload)) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (first_err.empty()) first_err = "kv-store segment pack failed";
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            sys::RestoreExpect one = ex;
            one.n_mla_layers = 1;
            const std::string h = content_segment_id(payload, ex, cnt);
            std::error_code already;
            if (std::filesystem::exists(paging_restore::seg_file(opt.root, h), already) && !already)
                continue;
            if (!paging_restore::save_segment_file(opt.root, h, one, cnt, payload, lerr, 0)) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (first_err.empty()) first_err = lerr;
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };

    const int threads = std::max(1, std::min<int>(write_threads_from_env(), (int) pending.size()));
    if (threads <= 1 || pending.empty()) {
        write_pending();
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t) threads);
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&]() { write_pending(); });
        }
        for (auto& th : pool) th.join();
    }
    if (failed.load()) { err = first_err.empty() ? "kv-store shard write failed" : first_err; return false; }

    paging_restore::SegCheckpoint ck;
    ck.tokens = snap.tokens;
    ck.pics = snap.pics;
    ck.rope_delta = snap.rope_delta;
    ck.kv_q8 = snap.kv_q8;
    ck.kda_hash = kda_id;
    ck.kda_n_tokens = (uint32_t) n_tok;
    // v7: states/convs live in kda/<kda_id>.kda, not inline.
    ck.n_kv = (int) n_tok;
    ck.layer_segs = std::move(layer_segs);

    const std::string rid = paging_restore::detail::checkpoint_hash(ck, ex);
    const bool ckpt_existed = ckpt_file_exists(opt.root, rid);
    if (!paging_restore::save_checkpoint_file(opt.root, ck, ex, err, 0)) {
        if (!ckpt_existed) remove_ckpt_file(opt.root, rid);
        return false;
    }

    // A cap that is smaller than one snapshot can evict the shards we just
    // wrote.  Detect that here instead of leaving an unrecoverable checkpoint.
    for (const auto& block : ck.layer_segs) {
        for (const auto& sr : block) {
            std::error_code ec;
            if (!std::filesystem::exists(paging_restore::seg_file(opt.root, sr.hash16), ec) || ec) {
                err = "kv-store cap is smaller than the snapshot being written";
                if (!ckpt_existed) remove_ckpt_file(opt.root, rid);
                return false;
            }
        }
    }

    // The index is best-effort: a broken index must not lose the snapshot bytes.
    if (rid_out) *rid_out = rid;
    upsert_index(opt.root, ck, rid, opt);
    if (std::getenv("MAYA_LING_KV_TIMING")) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(stderr, "ling kv-store: save tokens=%zu blocks=%zu shards=%zu threads=%d ms=%.1f\n",
                     n_tok, n_blocks, n_blocks * (size_t) n_mla, threads, ms);
    }
    return true;
}

// Write a checkpoint for RAM blocks that have already been flushed as
// per-(block, layer) shards.  This does not rewrite the payloads; it only
// persists the KDA/metadata and the shard references, which is what makes a
// cold RAM snapshot restartable after its payload has been dropped.
inline bool save_checkpoint_refs(const sys::RestoreSnapshotData& snap,
                                 const std::vector<std::vector<paging_restore::SegRef>>& layer_segs,
                                 const sys::RestoreExpect& ex, const Options& opt,
                                 std::string& err, std::string* rid_out = nullptr) {
    err.clear();
    if (rid_out) rid_out->clear();
    if (opt.root.empty()) { err = "kv-store root is empty"; return false; }
    if (snap.tokens.empty()) { err = "kv-store snapshot has no tokens"; return false; }
    const uint32_t n_mla = ex.n_mla_layers;
    if (n_mla == 0 || layer_segs.empty()) { err = "kv-store checkpoint has no layer refs"; return false; }
    if (opt.seg_tok == 0 || snap.tokens.size() % opt.seg_tok != 0) {
        err = "kv-store checkpoint is not at a KDA block boundary";
        return false;
    }
    const std::string kda_id = paging_restore::content_kda_id(snap.states, snap.convs, ex);
    uint64_t kda_reserve = 0;
    if (!sys::checked_add_u64(paging_restore::kKdaFixedHeaderBytes,
                              (uint64_t) ex.key.model_id.size() + ex.key.quant_tag.size() +
                              ex.key.engine_version.size(), kda_reserve) ||
        !sys::checked_add_u64(kda_reserve,
                              (uint64_t) ex.n_kda_layers *
                              (16ULL + ex.kda_state_bytes + ex.kda_conv_bytes), kda_reserve)) {
        err = "kv-store KDA reserve size overflow";
        return false;
    }
    if (!paging_restore::save_kda_file(opt.root, kda_id, ex, (uint32_t) snap.tokens.size(),
                                       snap.states, snap.convs, err)) return false;

    paging_restore::SegCheckpoint ck;
    ck.tokens = snap.tokens;
    ck.pics = snap.pics;
    ck.rope_delta = snap.rope_delta;
    ck.kv_q8 = snap.kv_q8;
    ck.kda_hash = kda_id;
    ck.kda_n_tokens = (uint32_t) snap.tokens.size();
    ck.n_kv = (int) snap.tokens.size();
    ck.layer_segs = layer_segs;

    for (const auto& block : ck.layer_segs) {
        if (block.size() != n_mla) { err = "kv-store checkpoint block has wrong layer count"; return false; }
        for (const auto& sr : block) {
            std::error_code ec;
            if (!std::filesystem::exists(paging_restore::seg_file(opt.root, sr.hash16), ec) || ec) {
                err = "kv-store checkpoint references a missing block " + sr.hash16;
                return false;
            }
        }
    }

    std::unordered_set<std::string> protect;
    uint64_t reserve = 0;
    for (const auto& block : ck.layer_segs) {
        for (const auto& sr : block) {
            protect.insert(sr.hash16);
            std::error_code sec;
            const uint64_t sz = std::filesystem::file_size(
                paging_restore::seg_file(opt.root, sr.hash16), sec);
            if (sec) { err = "kv-store cannot size referenced block " + sr.hash16; return false; }
            if (!sys::checked_add_u64(reserve, sz, reserve)) {
                err = "kv-store checkpoint reserve size overflow";
                return false;
            }
        }
    }
    if (!sys::checked_add_u64(reserve, kda_reserve, reserve) ||
        !sys::checked_add_u64(reserve, checkpoint_reserve_bytes(snap, layer_segs, ex), reserve)) {
        err = "kv-store checkpoint reserve size overflow";
        return false;
    }
    std::unordered_set<std::string> protect_kda{kda_id};
    if (!reserve_index_cap(opt.root, opt.cap_bytes, reserve,
                           protect, protect_kda, opt.holders, err)) return false;

    const std::string rid = paging_restore::detail::checkpoint_hash(ck, ex);
    const bool ckpt_existed = ckpt_file_exists(opt.root, rid);
    if (!paging_restore::save_checkpoint_file(opt.root, ck, ex, err, 0)) {
        if (!ckpt_existed) remove_ckpt_file(opt.root, rid);
        return false;
    }
    for (const auto& block : ck.layer_segs) {
        for (const auto& sr : block) {
            std::error_code ec;
            if (!std::filesystem::exists(paging_restore::seg_file(opt.root, sr.hash16), ec) || ec) {
                err = "kv-store checkpoint refs were evicted by the cap";
                if (!ckpt_existed) remove_ckpt_file(opt.root, rid);
                return false;
            }
        }
    }
    if (rid_out) *rid_out = rid;
    upsert_index(opt.root, ck, rid, opt);
    return true;
}

// Startup catalog: tokens/pictures/block refs only; no KDA and no block payload.
// This is what multi-serve should read at boot; materialize() fills a selected
// checkpoint when admit() chooses it.
inline bool load_catalog(const std::string& root, const sys::RestoreExpect& ex,
                         std::vector<sys::RestoreSnapshotData>& out,
                         std::vector<std::string>* logs = nullptr) {
    out.clear();
    if (root.empty()) return false;
    const auto root_p = std::filesystem::path(root);
    std::error_code ec;
    if (!std::filesystem::exists(root_p / "index.db", ec) ||
        !std::filesystem::exists(root_p / "ckpt", ec)) {
        return false;
    }
    kv_index::Db idx;
    std::string ierr;
    if (!idx.open(root, ierr)) {
        if (logs) logs->push_back("ling kv-store: index.db unavailable (" + ierr + ")");
        return false;
    }
    std::vector<std::string> rids;
    if (!idx.list_rids(rids, ierr) || rids.empty()) return false;
    std::vector<paging_restore::SegCheckpoint> cks;
    if (!paging_restore::load_checkpoint_catalog(root, ex, cks, logs, &rids)) return false;
    for (auto& ck : cks) {
        sys::RestoreSnapshotData snap;
        snap.rid = std::move(ck.rid);
        snap.tokens = std::move(ck.tokens);
        snap.pics = std::move(ck.pics);
        snap.rope_delta = ck.rope_delta;
        snap.kv_q8 = ck.kv_q8;
        out.push_back(std::move(snap));
    }
    return !out.empty();
}

// Materialize one catalog entry: read its checkpoint (KDA + refs), then every
// referenced block, verifying each block's checksum while reading.  A bad block
// expires the block's whole checkpoint chain in SQLite and returns false.
inline bool materialize(const std::string& root, const sys::RestoreExpect& ex,
                        const sys::RestoreSnapshotData& catalog,
                        sys::RestoreSnapshotData& out, std::string& err,
                        const kv_index::RamHolderLedger* holders = nullptr) {
    err.clear();
    if (root.empty() || catalog.rid.empty()) { err = "kv-store catalog entry has no rid"; return false; }
    const auto path = std::filesystem::path(root) / "ckpt" / (catalog.rid + ".ckpt");
    paging_restore::SegCheckpoint ck;
    std::string reason;
    if (!paging_restore::detail::load_checkpoint_file(path, ex, ck, reason)) {
        err = "kv-store checkpoint " + catalog.rid + ": " + reason;
        return false;
    }
    out = sys::RestoreSnapshotData{};
    out.rid = catalog.rid;
    out.tokens = std::move(ck.tokens);
    out.pics = std::move(ck.pics);
    out.rope_delta = ck.rope_delta;
    out.kv_q8 = ck.kv_q8;
    if (!paging_restore::load_kda_file(root, ck.kda_hash, ex,
                                       out.states, out.convs, err)) {
        err = "kv-store checkpoint " + catalog.rid + " KDA: " + err;
        return false;
    }
    const uint32_t n_mla = ex.n_mla_layers;
    out.mla_lat.assign(n_mla, {});
    out.mla_kpe.assign(n_mla, {});

    auto expire = [&](const std::string& block_id) {
        kv_index::Db idx;
        std::string ierr;
        if (idx.open(root, ierr)) (void) idx.expire_block(block_id, ierr, holders);
    };
    sys::RestoreExpect one = ex;
    one.n_mla_layers = 1;
    bool ok = true;
    if (!ck.layer_segs.empty()) {
        for (const auto& block : ck.layer_segs) {
            if (block.size() != n_mla) { err = "kv-store block layer count mismatch"; ok = false; break; }
            for (uint32_t l = 0; l < n_mla; ++l) {
                const auto& sr = block[(size_t) l];
                std::vector<std::vector<uint8_t>> lat;
                std::vector<std::vector<uint16_t>> kpe;
                std::vector<uint8_t> raw;
                std::string lerr;
                if (!paging_restore::load_segment_file(root, sr.hash16, raw, lerr) ||
                    !paging_restore::unpack_segment_payload(one, raw, (uint32_t) sr.n_tokens, lat, kpe, lerr)) {
                    err = "kv-store block " + sr.hash16 + ": " + lerr;
                    expire(sr.hash16);
                    ok = false;
                    break;
                }
                if (lat.size() != 1 || kpe.size() != 1) {
                    err = "kv-store layer block count mismatch";
                    expire(sr.hash16);
                    ok = false;
                    break;
                }
                out.mla_lat[(size_t) l].insert(out.mla_lat[(size_t) l].end(), lat[0].begin(), lat[0].end());
                out.mla_kpe[(size_t) l].insert(out.mla_kpe[(size_t) l].end(), kpe[0].begin(), kpe[0].end());
            }
            if (!ok) break;
        }
    } else {
        for (const auto& sr : ck.segs) {
            std::vector<std::vector<uint8_t>> lat;
            std::vector<std::vector<uint16_t>> kpe;
            std::vector<uint8_t> raw;
            std::string lerr;
            if (!paging_restore::load_segment_file(root, sr.hash16, raw, lerr) ||
                !paging_restore::unpack_segment_payload(ex, raw, (uint32_t) sr.n_tokens, lat, kpe, lerr)) {
                err = "kv-store block " + sr.hash16 + ": " + lerr;
                expire(sr.hash16);
                ok = false;
                break;
            }
            if (lat.size() != n_mla || kpe.size() != n_mla) {
                err = "kv-store block layer count mismatch";
                expire(sr.hash16);
                ok = false;
                break;
            }
            for (uint32_t l = 0; l < n_mla; ++l) {
                out.mla_lat[(size_t) l].insert(out.mla_lat[(size_t) l].end(), lat[(size_t) l].begin(), lat[(size_t) l].end());
                out.mla_kpe[(size_t) l].insert(out.mla_kpe[(size_t) l].end(), kpe[(size_t) l].begin(), kpe[(size_t) l].end());
            }
        }
    }
    return ok;
}

// Reads every checkpoint the index still considers valid and reassembles the
// contiguous per-layer MLA buffers expected by Model::restore_kda_snapshot.
inline bool load(const std::string& root, const sys::RestoreExpect& ex, uint64_t cap_bytes,
                 std::vector<sys::RestoreSnapshotData>& out, std::vector<std::string>* logs = nullptr) {
    out.clear();
    if (root.empty()) return false;
    const auto root_p = std::filesystem::path(root);
    std::error_code ec;
    // Do not create an index.db for an old .lingrp-only directory.
    if (!std::filesystem::exists(root_p / "index.db", ec) &&
        !std::filesystem::exists(root_p / "segments", ec) &&
        !std::filesystem::exists(root_p / "ckpt", ec)) {
        return false;
    }

    kv_index::Db idx;
    std::string ierr;
    if (!idx.open(root, ierr)) {
        if (logs) logs->push_back("ling kv-store: index.db unavailable (" + ierr + "); all checkpoints expired");
        return false;
    }

    // Lazy integrity: do NOT scan/hash every segment at startup.  A block is
    // verified by load_segment_file() when a checkpoint is actually read; a
    // bad checksum makes that checkpoint fail and (Phase 2a) expires its chain.
    std::vector<kv_index::CkptRow> rows;
    if (!idx.load_all(rows, ierr)) {
        if (logs) logs->push_back("ling kv-store: index read failed: " + ierr);
        return false;
    }
    if (rows.empty()) return false;
    // The caller keeps only the newest N catalog entries.  load_all() returns
    // database order, so make recency explicit before truncation.
    std::sort(rows.begin(), rows.end(), [](const kv_index::CkptRow& a, const kv_index::CkptRow& b) {
        return a.last_used_ms > b.last_used_ms;
    });
    std::vector<std::string> allowed;
    allowed.reserve(rows.size());
    for (const auto& r : rows) allowed.push_back(r.rid);

    std::vector<paging_restore::SegCheckpoint> cks;
    if (!paging_restore::load_checkpoint_dir(root, ex, cks, logs, /*max_dir_bytes=*/0, &allowed)) return false;

    const uint32_t n_mla = ex.n_mla_layers;
    for (auto& ck : cks) {
        sys::RestoreSnapshotData snap;
        snap.tokens = std::move(ck.tokens);
        snap.pics = std::move(ck.pics);
        snap.rope_delta = ck.rope_delta;
        snap.kv_q8 = ck.kv_q8;
        snap.mla_lat.assign(n_mla, {});
        snap.mla_kpe.assign(n_mla, {});
        bool complete = true;
        {
            std::string kerr;
            if (!paging_restore::load_kda_file(root, ck.kda_hash, ex,
                                               snap.states, snap.convs, kerr)) {
                if (logs) logs->push_back("ling kv-store: " + kerr);
                complete = false;
            }
        }
        sys::RestoreExpect one = ex;
        one.n_mla_layers = 1;
        if (!ck.layer_segs.empty()) {
            for (const auto& block : ck.layer_segs) {
                if (block.size() != n_mla) {
                    if (logs) logs->push_back("ling kv-store: block layer count mismatch");
                    complete = false;
                    break;
                }
                for (uint32_t l = 0; l < n_mla; ++l) {
                    const auto& sr = block[(size_t) l];
                    std::vector<std::vector<uint8_t>> lat;
                    std::vector<std::vector<uint16_t>> kpe;
                    std::vector<uint8_t> raw;
                    std::string err;
                    if (!paging_restore::load_segment_file(root, sr.hash16, raw, err) ||
                        !paging_restore::unpack_segment_payload(one, raw, (uint32_t) sr.n_tokens, lat, kpe, err)) {
                        if (logs) logs->push_back("ling kv-store: " + err);
                        complete = false;
                        break;
                    }
                    if (lat.size() != 1 || kpe.size() != 1) {
                        if (logs) logs->push_back("ling kv-store: layer shard count mismatch");
                        complete = false;
                        break;
                    }
                    snap.mla_lat[(size_t) l].insert(snap.mla_lat[(size_t) l].end(),
                                                   lat[0].begin(), lat[0].end());
                    snap.mla_kpe[(size_t) l].insert(snap.mla_kpe[(size_t) l].end(),
                                                   kpe[0].begin(), kpe[0].end());
                }
                if (!complete) break;
            }
        } else {
            for (const auto& sr : ck.segs) {
                std::vector<std::vector<uint8_t>> lat;
                std::vector<std::vector<uint16_t>> kpe;
                std::vector<uint8_t> raw;
                std::string err;
                if (!paging_restore::load_segment_file(root, sr.hash16, raw, err) ||
                    !paging_restore::unpack_segment_payload(ex, raw, (uint32_t) sr.n_tokens, lat, kpe, err)) {
                    if (logs) logs->push_back("ling kv-store: " + err);
                    complete = false;
                    break;
                }
                if (lat.size() != n_mla || kpe.size() != n_mla) {
                    if (logs) logs->push_back("ling kv-store: segment layer count mismatch");
                    complete = false;
                    break;
                }
                for (uint32_t l = 0; l < n_mla; ++l) {
                    snap.mla_lat[(size_t) l].insert(snap.mla_lat[(size_t) l].end(),
                                                   lat[(size_t) l].begin(), lat[(size_t) l].end());
                    snap.mla_kpe[(size_t) l].insert(snap.mla_kpe[(size_t) l].end(),
                                                   kpe[(size_t) l].begin(), kpe[(size_t) l].end());
                }
            }
        }
        if (complete) out.push_back(std::move(snap));
    }
    return !out.empty();
}

// Refresh last_used for every checkpoint whose token prefix is covered by tokens.
// No index.db means an old directory: do not create one just to touch it.
inline bool touch(const std::string& root, const std::vector<int>& tokens, std::string& err) {
    err.clear();
    if (root.empty() || tokens.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::path(root) / "index.db", ec) || ec) return false;
    kv_index::Db idx;
    if (!idx.open(root, err)) return false;
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    const uint64_t now_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    size_t touched = 0;
    const bool ok = idx.touch(ids, now_ms, &touched, err);
    if (ling::cache::cache_dbg_enabled()) {
        std::fprintf(stderr, "ling dbg kv: touch n=%zu touched=%zu\n", ids.size(), touched);
    }
    return ok;
}

}  // namespace ling::kv_store
