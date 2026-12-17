// SQLite-backed index for Hy4's content-addressed KV snapshot store.
//
// Generalized from maya-ling-alt:src/ling/ling_kv_index.hpp.  The prefix-tree,
// usage and eviction algorithms are unchanged; the only schema change is that
// Ling's single `kv_kda` column/table became a typed blob table:
//
//   <dir>/index.db             this index (prefix tree + usage + blob refs)
//   <dir>/segments/<hash>.seg  segment payload (content-addressed, shared)
//   <dir>/ckpt/<rid>.ckpt      checkpoint metadata (tokens + blob refs)
//   <dir>/aux/<hash>.<kind>    aux blobs: lat / pool / ivg / hring / pics / tokens
//
// `kv_ckpt.parent` points at the closest checkpoint whose token sequence is a
// STRICT prefix of this one.  Equal lengths never form a parent link.  A
// checkpoint with no children is a leaf; eviction only removes leaves, so a
// still-referenced prefix is never orphaned.  This tree is the DISK LEDGER
// (eviction / GC / upward touch), not the runtime admit LCP arbiter.
//
// All writes run inside BEGIN IMMEDIATE / COMMIT; WAL + synchronous=FULL keeps a
// crash from leaving a torn index.  Files are deleted after the commit, so the
// worst a crash can leave is an orphan file for the next gc().
#pragma once

#include <sqlite3.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hy4::kv_index {

struct SegRef {
    std::string hash;
    uint64_t bytes = 0;
};

// One aux blob referenced by a checkpoint.  `kind` is one of the names in
// hy4_kv_codec.hpp (lat/pool/ivg/hring/pics/tokens); `hash` is a 32-hex
// content id, `bytes` its on-disk size.
struct BlobRef {
    std::string kind;
    std::string hash;
    uint64_t bytes = 0;
};

struct CkptRow {
    std::string rid;                  // hex id
    uint32_t n_tokens = 0;
    std::string parent;               // empty = root
    uint64_t last_used_ms = 0;
    uint64_t ckpt_bytes = 0;
    uint64_t created_ms = 0;
    std::vector<int32_t> tokens;
    std::vector<SegRef> segs;
    std::vector<BlobRef> blobs;
};

inline std::string blob_key(const std::string& kind, const std::string& hash);

// Volatile RAM-side references to content-addressed disk blobs.  Process-local
// fact: the RAM cache is empty at startup, so the ledger is rebuilt from live
// RAM state and never persisted in index.db.  A crashed process cannot leave
// stale holders behind.  Blob keys are blob_key(kind, hash).
struct RamHolderLedger {
    std::unordered_map<std::string, uint32_t> segs;
    std::unordered_map<std::string, uint32_t> blobs;

    void clear() { segs.clear(); blobs.clear(); }
    void add_seg(const std::string& h) { if (!h.empty()) ++segs[h]; }
    void add_blob(const std::string& kind, const std::string& h) {
        if (!kind.empty() && !h.empty()) ++blobs[blob_key(kind, h)];
    }
    uint32_t seg(const std::string& h) const {
        auto it = segs.find(h);
        return it == segs.end() ? 0 : it->second;
    }
    uint32_t blob(const std::string& kind, const std::string& h) const {
        auto it = blobs.find(blob_key(kind, h));
        return it == blobs.end() ? 0 : it->second;
    }
};

inline std::string blob_key(const std::string& kind, const std::string& hash) {
    return kind + '\x1f' + hash;
}
inline std::filesystem::path aux_path(const std::string& dir, const std::string& kind,
                                      const std::string& hash) {
    return std::filesystem::path(dir) / "aux" / (hash + "." + kind);
}

inline const char* kSchema = R"sql(
CREATE TABLE IF NOT EXISTS kv_ckpt (
  rid        TEXT PRIMARY KEY,
  n_tokens   INTEGER NOT NULL,
  parent     TEXT,
  last_used  INTEGER NOT NULL,
  ckpt_bytes INTEGER NOT NULL,
  created_ms INTEGER NOT NULL,
  tokens     BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS kv_ckpt_last_used ON kv_ckpt(last_used);
CREATE INDEX IF NOT EXISTS kv_ckpt_parent   ON kv_ckpt(parent);
CREATE INDEX IF NOT EXISTS kv_ckpt_n_tokens ON kv_ckpt(n_tokens);
CREATE TABLE IF NOT EXISTS kv_seg (
  hash  TEXT PRIMARY KEY,
  bytes INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS kv_blob (
  kind  TEXT NOT NULL,
  hash  TEXT NOT NULL,
  bytes INTEGER NOT NULL,
  PRIMARY KEY (kind, hash)
);
CREATE TABLE IF NOT EXISTS kv_ckpt_seg (
  rid      TEXT NOT NULL,
  seg_hash TEXT NOT NULL,
  PRIMARY KEY (rid, seg_hash)
);
CREATE INDEX IF NOT EXISTS kv_ckpt_seg_hash ON kv_ckpt_seg(seg_hash);
CREATE TABLE IF NOT EXISTS kv_ckpt_blob (
  rid      TEXT NOT NULL,
  kind     TEXT NOT NULL,
  hash     TEXT NOT NULL,
  PRIMARY KEY (rid, kind, hash)
);
CREATE INDEX IF NOT EXISTS kv_ckpt_blob_hash ON kv_ckpt_blob(kind, hash);
)sql";

class Db {
public:
    Db() = default;
    ~Db() { close(); }
    Db(const Db&) = delete;
    Db& operator=(const Db&) = delete;

    bool open(const std::string& dir, std::string& err) {
        close();
        if (dir.empty()) { err = "index dir is empty"; return false; }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) { err = "cannot create index dir: " + ec.message(); return false; }
        const std::string path = (std::filesystem::path(dir) / "index.db").string();
        if (sqlite3_open_v2(path.c_str(), &db_,
                            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr) != SQLITE_OK) {
            err = db_ ? sqlite3_errmsg(db_) : "sqlite3_open_v2 failed";
            close();
            return false;
        }
        sqlite3_busy_timeout(db_, 5000);
        if (!exec("PRAGMA journal_mode=WAL;", err) ||
            !exec("PRAGMA synchronous=FULL;", err) ||
            !exec("PRAGMA foreign_keys=ON;", err) ||
            !exec(kSchema, err)) {
            close();
            return false;
        }
        // A DB written by an older/other layout (Ling's kda_hash schema, or a
        // kv_blob table without `kind`) is not migrated row by row: clear the
        // catalog so a stale blob id can never be mistaken for a Hy4 payload.
        if (!has_column("kv_blob", "kind") || has_column("kv_ckpt", "kda_hash")) {
            if (!exec("DELETE FROM kv_ckpt; DELETE FROM kv_seg; DELETE FROM kv_blob; "
                      "DELETE FROM kv_ckpt_seg; DELETE FROM kv_ckpt_blob;", err)) {
                close();
                return false;
            }
        }
        dir_ = dir;
        return true;
    }

    void close() {
        if (db_) { sqlite3_close(db_); db_ = nullptr; }
        dir_.clear();
    }
    bool is_open() const { return db_ != nullptr; }
    const std::string& dir() const { return dir_; }

    // ---- read helpers -------------------------------------------------------
    bool load_all(std::vector<CkptRow>& out, std::string& err) {
        out.clear();
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT rid,n_tokens,parent,last_used,ckpt_bytes,created_ms,tokens "
                     "FROM kv_ckpt", &st, err)) return false;
        while (sqlite3_step(st) == SQLITE_ROW) {
            CkptRow r;
            r.rid = text_col(st, 0);
            r.n_tokens = (uint32_t) sqlite3_column_int(st, 1);
            r.parent = sqlite3_column_type(st, 2) == SQLITE_NULL ? std::string() : text_col(st, 2);
            r.last_used_ms = (uint64_t) sqlite3_column_int64(st, 3);
            r.ckpt_bytes = (uint64_t) sqlite3_column_int64(st, 4);
            r.created_ms = (uint64_t) sqlite3_column_int64(st, 5);
            const void* blob = sqlite3_column_blob(st, 6);
            const int nb = sqlite3_column_bytes(st, 6);
            if (blob && nb > 0) {
                const int32_t* p = (const int32_t*) blob;
                r.tokens.assign(p, p + (size_t) nb / sizeof(int32_t));
            }
            // Refs are needed by evict()/gc() for reference counts and byte accounting.
            sqlite3_stmt* ss = nullptr;
            if (sqlite3_prepare_v2(db_,
                    "SELECT ks.seg_hash, sg.bytes FROM kv_ckpt_seg ks "
                    "JOIN kv_seg sg ON sg.hash = ks.seg_hash WHERE ks.rid = ?",
                    -1, &ss, nullptr) == SQLITE_OK) {
                sqlite3_bind_text(ss, 1, r.rid.c_str(), -1, SQLITE_TRANSIENT);
                while (sqlite3_step(ss) == SQLITE_ROW) {
                    SegRef sr;
                    sr.hash = text_col(ss, 0);
                    sr.bytes = (uint64_t) sqlite3_column_int64(ss, 1);
                    r.segs.push_back(std::move(sr));
                }
                sqlite3_finalize(ss);
            }
            sqlite3_stmt* bs = nullptr;
            if (sqlite3_prepare_v2(db_,
                    "SELECT cb.kind, cb.hash, bl.bytes FROM kv_ckpt_blob cb "
                    "JOIN kv_blob bl ON bl.kind = cb.kind AND bl.hash = cb.hash "
                    "WHERE cb.rid = ?",
                    -1, &bs, nullptr) == SQLITE_OK) {
                sqlite3_bind_text(bs, 1, r.rid.c_str(), -1, SQLITE_TRANSIENT);
                while (sqlite3_step(bs) == SQLITE_ROW) {
                    BlobRef br;
                    br.kind = text_col(bs, 0);
                    br.hash = text_col(bs, 1);
                    br.bytes = (uint64_t) sqlite3_column_int64(bs, 2);
                    r.blobs.push_back(std::move(br));
                }
                sqlite3_finalize(bs);
            }
            out.push_back(std::move(r));
        }
        sqlite3_finalize(st);
        return true;
    }
    // Same rows as load_all() but WITHOUT the tokens BLOB.  evict()/gc() only
    // need lengths, parents, LRU stamps and ref lists; reading every checkpoint's
    // token payload on each save was the 120G catalog stall.  Callers that need
    // the token sequence must keep using load_all().
    bool load_meta(std::vector<CkptRow>& out, std::string& err) {
        out.clear();
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT rid,n_tokens,parent,last_used,ckpt_bytes,created_ms "
                     "FROM kv_ckpt", &st, err)) return false;
        while (sqlite3_step(st) == SQLITE_ROW) {
            CkptRow r;
            r.rid = text_col(st, 0);
            r.n_tokens = (uint32_t) sqlite3_column_int(st, 1);
            r.parent = sqlite3_column_type(st, 2) == SQLITE_NULL ? std::string() : text_col(st, 2);
            r.last_used_ms = (uint64_t) sqlite3_column_int64(st, 3);
            r.ckpt_bytes = (uint64_t) sqlite3_column_int64(st, 4);
            r.created_ms = (uint64_t) sqlite3_column_int64(st, 5);
            sqlite3_stmt* ss = nullptr;
            if (sqlite3_prepare_v2(db_,
                    "SELECT ks.seg_hash, sg.bytes FROM kv_ckpt_seg ks "
                    "JOIN kv_seg sg ON sg.hash = ks.seg_hash WHERE ks.rid = ?",
                    -1, &ss, nullptr) == SQLITE_OK) {
                sqlite3_bind_text(ss, 1, r.rid.c_str(), -1, SQLITE_TRANSIENT);
                while (sqlite3_step(ss) == SQLITE_ROW) {
                    SegRef sr;
                    sr.hash = text_col(ss, 0);
                    sr.bytes = (uint64_t) sqlite3_column_int64(ss, 1);
                    r.segs.push_back(std::move(sr));
                }
                sqlite3_finalize(ss);
            }
            sqlite3_stmt* bs = nullptr;
            if (sqlite3_prepare_v2(db_,
                    "SELECT cb.kind, cb.hash, bl.bytes FROM kv_ckpt_blob cb "
                    "JOIN kv_blob bl ON bl.kind = cb.kind AND bl.hash = cb.hash "
                    "WHERE cb.rid = ?",
                    -1, &bs, nullptr) == SQLITE_OK) {
                sqlite3_bind_text(bs, 1, r.rid.c_str(), -1, SQLITE_TRANSIENT);
                while (sqlite3_step(bs) == SQLITE_ROW) {
                    BlobRef br;
                    br.kind = text_col(bs, 0);
                    br.hash = text_col(bs, 1);
                    br.bytes = (uint64_t) sqlite3_column_int64(bs, 2);
                    r.blobs.push_back(std::move(br));
                }
                sqlite3_finalize(bs);
            }
            out.push_back(std::move(r));
        }
        sqlite3_finalize(st);
        return true;
    }



    bool list_rids(std::vector<std::string>& out, std::string& err) {
        out.clear();
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT rid FROM kv_ckpt", &st, err)) return false;
        while (sqlite3_step(st) == SQLITE_ROW) out.push_back(text_col(st, 0));
        sqlite3_finalize(st);
        return true;
    }

    // A segment failed its read-time checksum: every checkpoint that references
    // it is unusable, and so is every descendant whose prefix contains it.
    // Ancestors stay valid.  Rows go in one transaction; files are left for
    // gc()/manual cleanup (except an unreferenced, unheld orphan).
    bool expire_block(const std::string& block_id, std::string& err,
                      const RamHolderLedger* holders = nullptr) {
        return expire_by_hash(block_id, true, "", holders, err);
    }
    // Same rule for an aux blob (lat/pool/ivg/hring/pics/tokens).  Needed
    // because a weak/full Hy4 checkpoint can reference several aux kinds.
    bool expire_blob(const std::string& kind, const std::string& hash, std::string& err,
                     const RamHolderLedger* holders = nullptr) {
        return expire_by_hash(hash, false, kind, holders, err);
    }

    bool total_bytes(uint64_t& out, std::string& err) {
        out = 0;
        for (const char* table : {"kv_ckpt", "kv_seg", "kv_blob"}) {
            const char* col = std::strcmp(table, "kv_ckpt") == 0 ? "ckpt_bytes" : "bytes";
            std::string sql = std::string("SELECT COALESCE(SUM(") + col + "),0) FROM " + table;
            sqlite3_stmt* st = nullptr;
            if (!prepare(sql.c_str(), &st, err)) return false;
            if (sqlite3_step(st) == SQLITE_ROW) out += (uint64_t) sqlite3_column_int64(st, 0);
            sqlite3_finalize(st);
        }
        return true;
    }

    // Register a payload that has been written to disk but has no checkpoint
    // row yet (a spilled block).  Without this the cap cannot see the file
    // until upsert_ckpt() runs.
    bool upsert_seg(const std::string& hash, uint64_t bytes, std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        if (hash.empty()) { err = "segment hash is empty"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        sqlite3_stmt* st = nullptr;
        bool ok = prepare("INSERT INTO kv_seg(hash,bytes) VALUES(?,?) "
                          "ON CONFLICT(hash) DO UPDATE SET bytes=excluded.bytes", &st, err);
        if (ok) {
            sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 2, (sqlite3_int64) bytes);
            ok = sqlite3_step(st) == SQLITE_DONE;
            if (!ok) err = sqlite3_errmsg(db_);
            sqlite3_finalize(st);
        }
        if (!ok) { rollback(); return false; }
        return commit(err);
    }
    bool delete_seg(const std::string& hash, std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        sqlite3_stmt* st = nullptr;
        bool ok = prepare("DELETE FROM kv_seg WHERE hash=?", &st, err);
        if (ok) {
            sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_TRANSIENT);
            ok = sqlite3_step(st) == SQLITE_DONE;
            if (!ok) err = sqlite3_errmsg(db_);
            sqlite3_finalize(st);
        }
        if (!ok) { rollback(); return false; }
        return commit(err);
    }
    bool seg_exists(const std::string& hash, std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT 1 FROM kv_seg WHERE hash=?", &st, err)) return false;
        sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_TRANSIENT);
        const bool found = sqlite3_step(st) == SQLITE_ROW;
        sqlite3_finalize(st);
        return found;
    }

    bool upsert_blob(const std::string& kind, const std::string& hash, uint64_t bytes,
                     std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        if (kind.empty() || hash.empty()) { err = "blob kind/hash is empty"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        sqlite3_stmt* st = nullptr;
        bool ok = prepare("INSERT INTO kv_blob(kind,hash,bytes) VALUES(?,?,?) "
                          "ON CONFLICT(kind,hash) DO UPDATE SET bytes=excluded.bytes", &st, err);
        if (ok) {
            sqlite3_bind_text(st, 1, kind.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 2, hash.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 3, (sqlite3_int64) bytes);
            ok = sqlite3_step(st) == SQLITE_DONE;
            if (!ok) err = sqlite3_errmsg(db_);
            sqlite3_finalize(st);
        }
        if (!ok) { rollback(); return false; }
        return commit(err);
    }
    bool delete_blob(const std::string& kind, const std::string& hash, std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        sqlite3_stmt* st = nullptr;
        bool ok = prepare("DELETE FROM kv_blob WHERE kind=? AND hash=?", &st, err);
        if (ok) {
            sqlite3_bind_text(st, 1, kind.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 2, hash.c_str(), -1, SQLITE_TRANSIENT);
            ok = sqlite3_step(st) == SQLITE_DONE;
            if (!ok) err = sqlite3_errmsg(db_);
            sqlite3_finalize(st);
        }
        if (!ok) { rollback(); return false; }
        return commit(err);
    }
    bool blob_exists(const std::string& kind, const std::string& hash, std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT 1 FROM kv_blob WHERE kind=? AND hash=?", &st, err)) return false;
        sqlite3_bind_text(st, 1, kind.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(st, 2, hash.c_str(), -1, SQLITE_TRANSIENT);
        const bool found = sqlite3_step(st) == SQLITE_ROW;
        sqlite3_finalize(st);
        return found;
    }

    // ---- writes -------------------------------------------------------------
    // Insert/refresh one checkpoint.  The parent is recomputed as the longest
    // existing checkpoint whose tokens are a strict prefix of `row.tokens`.
    bool upsert_ckpt(CkptRow row, std::string& err) {
        if (!db_) { err = "index not open"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        bool ok = true;
        row.parent.clear();
        if (!find_parent(row, err)) { ok = false; }
        if (ok) {
            sqlite3_stmt* st = nullptr;
            const char* sql =
                "INSERT INTO kv_ckpt(rid,n_tokens,parent,last_used,ckpt_bytes,created_ms,tokens) "
                "VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(rid) DO UPDATE SET "
                " n_tokens=excluded.n_tokens, parent=excluded.parent, last_used=excluded.last_used,"
                " ckpt_bytes=excluded.ckpt_bytes, created_ms=excluded.created_ms,"
                " tokens=excluded.tokens";
            if (!prepare(sql, &st, err)) {
                ok = false;
            } else {
                sqlite3_bind_text(st, 1, row.rid.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int(st, 2, (int) row.n_tokens);
                if (row.parent.empty()) sqlite3_bind_null(st, 3);
                else sqlite3_bind_text(st, 3, row.parent.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st, 4, (sqlite3_int64) row.last_used_ms);
                sqlite3_bind_int64(st, 5, (sqlite3_int64) row.ckpt_bytes);
                sqlite3_bind_int64(st, 6, (sqlite3_int64) row.created_ms);
                sqlite3_bind_blob(st, 7, row.tokens.data(),
                                  (int) (row.tokens.size() * sizeof(int32_t)), SQLITE_TRANSIENT);
                ok = sqlite3_step(st) == SQLITE_DONE;
                if (!ok) err = sqlite3_errmsg(db_);
                sqlite3_finalize(st);
            }
        }
        if (ok && !replace_seg_refs(row, err)) ok = false;
        if (ok && !replace_blob_refs(row, err)) ok = false;
        if (!ok) { rollback(); return false; }
        return commit(err);
    }

    // Refresh last_used of every checkpoint whose token prefix is covered by
    // `req`: ancestors are covered automatically, descendants are not.
    bool touch(const std::vector<int32_t>& req, uint64_t now_ms, size_t* touched_out,
               std::string& err) {
        if (touched_out) *touched_out = 0;
        if (!db_) { err = "index not open"; return false; }
        // Compare the request prefix inside SQLite instead of loading every
        // token BLOB into C++; n_tokens*4 is the byte length of the int32 tokens.
        std::vector<std::string> hit;
        sqlite3_stmt* sel = nullptr;
        const char* sql =
            "SELECT rid FROM kv_ckpt WHERE n_tokens <= ? "
            "AND substr(tokens,1,n_tokens*4) = substr(?,1,n_tokens*4)";
        if (!prepare(sql, &sel, err)) return false;
        sqlite3_bind_int(sel, 1, (int) req.size());
        sqlite3_bind_blob(sel, 2, req.data(), (int) (req.size() * sizeof(int32_t)), SQLITE_TRANSIENT);
        while (sqlite3_step(sel) == SQLITE_ROW) hit.push_back(text_col(sel, 0));
        sqlite3_finalize(sel);
        if (hit.empty()) return true;
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        sqlite3_stmt* st = nullptr;
        if (!prepare("UPDATE kv_ckpt SET last_used=? WHERE rid=?", &st, err)) { rollback(); return false; }
        for (const auto& rid : hit) {
            sqlite3_reset(st);
            sqlite3_clear_bindings(st);
            sqlite3_bind_int64(st, 1, (sqlite3_int64) now_ms);
            sqlite3_bind_text(st, 2, rid.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(st) != SQLITE_DONE) {
                err = sqlite3_errmsg(db_); sqlite3_finalize(st); rollback(); return false;
            }
        }
        sqlite3_finalize(st);
        if (!commit(err)) return false;
        if (touched_out) *touched_out = hit.size();
        return true;
    }

    // ---- garbage collection -------------------------------------------------
    // Stream-verify every segment the index references.  A missing/corrupt
    // segment expires every checkpoint that references it and, transitively,
    // all descendants.  Aux blobs are not verified here (SegVerifyFn is the
    // segment codec's callback); they are reclaimed when their last ckpt goes.
    // Then delete .seg/.ckpt/.aux files the index no longer lists.
    using SegVerifyFn = bool (*)(const std::string& dir, const std::string& hash, std::string& err);
    bool gc(const std::string& root, SegVerifyFn verify,
            size_t* expired_out, size_t* files_out, std::string& err,
            const RamHolderLedger* holders = nullptr, size_t* rows_out = nullptr) {
        if (expired_out) *expired_out = 0;
        if (files_out) *files_out = 0;
        if (rows_out) *rows_out = 0;
        if (!db_) { err = "index not open"; return false; }
        std::vector<CkptRow> rows;
        if (!load_meta(rows, err)) return false;

        std::unordered_set<std::string> bad_segs;
        for (const auto& r : rows) {
            for (const auto& s : r.segs) {
                if (bad_segs.count(s.hash)) continue;
                if (!verify) break;  // orphan-only pass, no payload reads
                std::string verr;
                if (!verify(root, s.hash, verr)) bad_segs.insert(s.hash);
            }
        }
        std::unordered_set<std::string> bad;
        for (const auto& r : rows) {
            for (const auto& s : r.segs) {
                if (bad_segs.count(s.hash)) { bad.insert(r.rid); break; }
            }
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& r : rows) {
                if (bad.count(r.rid)) continue;
                if (!r.parent.empty() && bad.count(r.parent)) { bad.insert(r.rid); changed = true; }
            }
        }
        if (!bad.empty() || !bad_segs.empty()) {
            if (!exec("BEGIN IMMEDIATE", err)) return false;
            sqlite3_stmt* dc = nullptr;
            sqlite3_stmt* dcs = nullptr;
            sqlite3_stmt* dcb = nullptr;
            sqlite3_stmt* ds = nullptr;
            bool ok = prepare("DELETE FROM kv_ckpt WHERE rid=?", &dc, err) &&
                      prepare("DELETE FROM kv_ckpt_seg WHERE rid=?", &dcs, err) &&
                      prepare("DELETE FROM kv_ckpt_blob WHERE rid=?", &dcb, err) &&
                      prepare("DELETE FROM kv_seg WHERE hash=?", &ds, err);
            if (ok) {
                for (const auto& rid : bad) {
                    sqlite3_reset(dcs); sqlite3_clear_bindings(dcs);
                    sqlite3_bind_text(dcs, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(dcs) != SQLITE_DONE) { ok = false; break; }
                    sqlite3_reset(dcb); sqlite3_clear_bindings(dcb);
                    sqlite3_bind_text(dcb, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(dcb) != SQLITE_DONE) { ok = false; break; }
                    sqlite3_reset(dc); sqlite3_clear_bindings(dc);
                    sqlite3_bind_text(dc, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(dc) != SQLITE_DONE) { ok = false; break; }
                }
                for (const auto& h : bad_segs) {
                    if (!ok) break;
                    // A live RAM holder keeps the row and the file, even when
                    // the segment failed verification.
                    if (holders && holders->seg(h) > 0) continue;
                    sqlite3_reset(ds); sqlite3_clear_bindings(ds);
                    sqlite3_bind_text(ds, 1, h.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(ds) != SQLITE_DONE) { ok = false; break; }
                }
            }
            if (dc) sqlite3_finalize(dc);
            if (dcs) sqlite3_finalize(dcs);
            if (dcb) sqlite3_finalize(dcb);
            if (ds) sqlite3_finalize(ds);
            if (!ok) { err = err.empty() ? sqlite3_errmsg(db_) : err; rollback(); return false; }
            if (!commit(err)) return false;
        }

        std::unordered_set<std::string> live_ckpts, live_segs, live_blobs;
        for (const auto& r : rows) {
            if (bad.count(r.rid)) continue;
            live_ckpts.insert(r.rid);
            for (const auto& s : r.segs) {
                if (!bad_segs.count(s.hash)) live_segs.insert(s.hash);
            }
            for (const auto& b : r.blobs) live_blobs.insert(blob_key(b.kind, b.hash));
        }
        // Rows whose last checkpoint reference is gone must be reclaimed too,
        // otherwise their bytes stay in the cap forever.  A live holder keeps
        // a row exactly like it keeps the file.  SELECT and DELETE run in one
        // transaction so a concurrent write cannot slip in between.
        std::vector<std::string> orphan_segs;
        std::vector<std::pair<std::string, std::string>> orphan_blobs;
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        {
            sqlite3_stmt* st = nullptr;
            bool ok = prepare("SELECT hash FROM kv_seg WHERE hash NOT IN "
                              "(SELECT seg_hash FROM kv_ckpt_seg)", &st, err);
            if (ok) {
                while (sqlite3_step(st) == SQLITE_ROW) {
                    const std::string h = text_col(st, 0);
                    if (!holders || holders->seg(h) == 0) orphan_segs.push_back(h);
                }
            }
            sqlite3_finalize(st);
            st = nullptr;
            if (ok)
                ok = prepare("SELECT kind,hash FROM kv_blob bl WHERE NOT EXISTS "
                             "(SELECT 1 FROM kv_ckpt_blob cb WHERE cb.kind=bl.kind AND cb.hash=bl.hash)",
                             &st, err);
            if (ok) {
                while (sqlite3_step(st) == SQLITE_ROW) {
                    const std::string k = text_col(st, 0), h = text_col(st, 1);
                    if (!holders || holders->blob(k, h) == 0) orphan_blobs.emplace_back(k, h);
                }
            }
            sqlite3_finalize(st);
            if (!ok) { rollback(); return false; }
        }
        if (!orphan_segs.empty() || !orphan_blobs.empty()) {
            sqlite3_stmt* ss = nullptr;
            sqlite3_stmt* sb = nullptr;
            bool ok = true;
            if (!orphan_segs.empty())
                ok = prepare("DELETE FROM kv_seg WHERE hash=?", &ss, err);
            if (ok && !orphan_blobs.empty())
                ok = prepare("DELETE FROM kv_blob WHERE kind=? AND hash=?", &sb, err);
            if (ok) {
                for (const auto& h : orphan_segs) {
                    sqlite3_reset(ss); sqlite3_clear_bindings(ss);
                    sqlite3_bind_text(ss, 1, h.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(ss) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
                }
            }
            if (ok) {
                for (const auto& kv : orphan_blobs) {
                    sqlite3_reset(sb); sqlite3_clear_bindings(sb);
                    sqlite3_bind_text(sb, 1, kv.first.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_text(sb, 2, kv.second.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(sb) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
                }
            }
            if (ss) sqlite3_finalize(ss);
            if (sb) sqlite3_finalize(sb);
            if (!ok) { rollback(); return false; }
        }
        if (!commit(err)) return false;
        if (rows_out) *rows_out = orphan_segs.size() + orphan_blobs.size();

        size_t files = 0;
        std::error_code ec;
        for (const char* sub : {"segments", "ckpt", "aux"}) {
            const auto d = std::filesystem::path(root) / sub;
            if (!std::filesystem::is_directory(d, ec)) { ec.clear(); continue; }
            for (const auto& de : std::filesystem::directory_iterator(d, ec)) {
                if (ec) break;
                if (!de.is_regular_file(ec) || ec) { ec.clear(); continue; }
                const std::string ext = de.path().extension().string();
                const std::string stem = de.path().stem().string();
                bool live = false;
                if (ext == ".seg") {
                    live = live_segs.count(stem) > 0 || (holders && holders->seg(stem) > 0);
                } else if (ext == ".ckpt") {
                    live = live_ckpts.count(stem) > 0;
                } else if (ext.size() > 1) {
                    // aux/<hash>.<kind>
                    const std::string kind = ext.substr(1);
                    live = live_blobs.count(blob_key(kind, stem)) > 0 ||
                           (holders && holders->blob(kind, stem) > 0);
                } else continue;
                if (!live) {
                    std::error_code rc;
                    if (std::filesystem::remove(de.path(), rc) && !rc) ++files;
                }
            }
            ec.clear();
        }
        if (expired_out) *expired_out = bad.size();
        if (files_out) *files_out = files;
        return true;
    }

    // Leaf-first LRU eviction until total + reserve <= max_bytes.  `protect_rid`
    // (the checkpoint just written) is never chosen.  A blob is deleted only
    // when its last checkpoint, in-flight write, or live RAM holder is gone.
    // inflight_blobs holds blob_key(kind, hash) strings.
    bool evict(uint64_t max_bytes, uint64_t reserve_bytes, const std::string& protect_rid,
               size_t* evicted_out, std::string& err,
               const std::unordered_set<std::string>* inflight_segs = nullptr,
               const std::unordered_set<std::string>* inflight_blobs = nullptr,
               const RamHolderLedger* holders = nullptr) {
        if (evicted_out) *evicted_out = 0;
        if (max_bytes == 0) return true;
        if (reserve_bytes > max_bytes) { err = "reservation exceeds index cap"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        // Fast path: when the ledger is comfortably below cap and has no
        // unprotected orphan rows, skip the row-by-row load + ref accounting.
        // This removes the per-save full BLOB scan from every prefill boundary.
        // The slow path below remains authoritative for cap pressure/orphans.
        {
            bool ok = true;
            uint64_t total = 0;
            sqlite3_stmt* st = nullptr;
            if (ok) {
                ok = prepare("SELECT COALESCE((SELECT SUM(bytes) FROM kv_seg),0) + "
                             "COALESCE((SELECT SUM(bytes) FROM kv_blob),0) + "
                             "COALESCE((SELECT SUM(ckpt_bytes) FROM kv_ckpt),0)", &st, err);
                if (ok && sqlite3_step(st) == SQLITE_ROW)
                    total = (uint64_t) sqlite3_column_int64(st, 0);
                else if (ok) ok = false;
                sqlite3_finalize(st); st = nullptr;
            }
            bool orphan = false;
            if (ok) {
                ok = prepare("SELECT s.hash FROM kv_seg s LEFT JOIN kv_ckpt_seg ks "
                             "ON ks.seg_hash = s.hash WHERE ks.rid IS NULL", &st, err);
                while (ok) {
                    const int rc = sqlite3_step(st);
                    if (rc == SQLITE_ROW) {
                        const std::string h = text_col(st, 0);
                        const bool prot = (inflight_segs && inflight_segs->count(h) > 0) ||
                                          (holders && holders->seg(h) > 0);
                        if (!prot) { orphan = true; break; }
                        continue;
                    }
                    if (rc != SQLITE_DONE) ok = false;
                    break;
                }
                sqlite3_finalize(st); st = nullptr;
            }
            if (ok && !orphan) {
                ok = prepare("SELECT b.kind, b.hash FROM kv_blob b LEFT JOIN kv_ckpt_blob cb "
                             "ON cb.kind = b.kind AND cb.hash = b.hash WHERE cb.rid IS NULL",
                             &st, err);
                while (ok) {
                    const int rc = sqlite3_step(st);
                    if (rc == SQLITE_ROW) {
                        const std::string kind = text_col(st, 0);
                        const std::string hash = text_col(st, 1);
                        const std::string k = blob_key(kind, hash);
                        const bool prot = (inflight_blobs && inflight_blobs->count(k) > 0) ||
                                          (holders && holders->blob(kind, hash) > 0);
                        if (!prot) { orphan = true; break; }
                        continue;
                    }
                    if (rc != SQLITE_DONE) ok = false;
                    break;
                }
                sqlite3_finalize(st); st = nullptr;
            }
            if (ok && !orphan && total + reserve_bytes <= max_bytes) {
                if (!commit(err)) return false;
                if (evicted_out) *evicted_out = 0;
                return true;
            }
            // Any fast-path SQL issue is non-fatal: fall through to the
            // authoritative slow scan, which reports its own errors.
            err.clear();
        }

        std::vector<CkptRow> rows;
        if (!load_meta(rows, err)) { rollback(); return false; }

        std::unordered_map<std::string, std::vector<std::string>> children;
        std::unordered_map<std::string, uint64_t> seg_bytes, blob_bytes;
        std::unordered_map<std::string, int> seg_refs, blob_refs;
        uint64_t total = 0;

        // Account for every indexed blob, including RAM-held orphans whose
        // checkpoint row already aged out.
        {
            sqlite3_stmt* ss = nullptr;
            if (!prepare("SELECT hash,bytes FROM kv_seg", &ss, err)) { rollback(); return false; }
            while (sqlite3_step(ss) == SQLITE_ROW) {
                const std::string h = text_col(ss, 0);
                seg_bytes[h] = (uint64_t) sqlite3_column_int64(ss, 1);
                seg_refs[h] = 0;
                total += seg_bytes[h];
            }
            sqlite3_finalize(ss);
            ss = nullptr;
            if (!prepare("SELECT kind,hash,bytes FROM kv_blob", &ss, err)) { rollback(); return false; }
            while (sqlite3_step(ss) == SQLITE_ROW) {
                const std::string k = blob_key(text_col(ss, 0), text_col(ss, 1));
                blob_bytes[k] = (uint64_t) sqlite3_column_int64(ss, 2);
                blob_refs[k] = 0;
                total += blob_bytes[k];
            }
            sqlite3_finalize(ss);
        }
        for (const auto& r : rows) {
            total += r.ckpt_bytes;
            if (!r.parent.empty()) children[r.parent].push_back(r.rid);
            for (const auto& s : r.segs) {
                auto it = seg_refs.find(s.hash);
                if (it == seg_refs.end()) it = seg_refs.emplace(s.hash, 0).first;
                ++it->second;
            }
            for (const auto& b : r.blobs) {
                const std::string k = blob_key(b.kind, b.hash);
                auto it = blob_refs.find(k);
                if (it == blob_refs.end()) it = blob_refs.emplace(k, 0).first;
                ++it->second;
            }
        }
        if (inflight_segs) {
            for (const auto& h : *inflight_segs) {
                auto it = seg_refs.find(h);
                if (it == seg_refs.end()) it = seg_refs.emplace(h, 0).first;
                ++it->second;
            }
        }
        if (inflight_blobs) {
            for (const auto& k : *inflight_blobs) {
                auto it = blob_refs.find(k);
                if (it == blob_refs.end()) it = blob_refs.emplace(k, 0).first;
                ++it->second;
            }
        }
        if (holders) {
            for (const auto& kv : holders->segs) {
                auto it = seg_refs.find(kv.first);
                if (it == seg_refs.end()) it = seg_refs.emplace(kv.first, 0).first;
                it->second += (int) kv.second;
            }
            for (const auto& kv : holders->blobs) {
                auto it = blob_refs.find(kv.first);
                if (it == blob_refs.end()) it = blob_refs.emplace(kv.first, 0).first;
                it->second += (int) kv.second;
            }
        }

        std::vector<std::string> del_ckpts, del_segs;
        std::vector<std::pair<std::string, std::string>> del_blobs;
        // Zero-reference rows are true orphans: no checkpoint, in-flight write
        // or live RAM holder needs them.  Reclaim them here too.
        for (const auto& kv : seg_bytes) {
            auto it = seg_refs.find(kv.first);
            if (it != seg_refs.end() && it->second == 0) {
                del_segs.push_back(kv.first);
                total -= kv.second;
            }
        }
        for (const auto& kv : blob_bytes) {
            auto it = blob_refs.find(kv.first);
            if (it != blob_refs.end() && it->second == 0) {
                const std::size_t sep = kv.first.find('\x1f');
                if (sep != std::string::npos)
                    del_blobs.emplace_back(kv.first.substr(0, sep), kv.first.substr(sep + 1));
                total -= kv.second;
            }
        }

        std::unordered_set<std::string> alive, leaf;
        for (const auto& r : rows) {
            alive.insert(r.rid);
            if (children.find(r.rid) == children.end() || children[r.rid].empty()) leaf.insert(r.rid);
        }
        while (total + reserve_bytes > max_bytes) {
            const CkptRow* best = nullptr;
            for (const auto& r : rows) {
                if (r.rid == protect_rid) continue;
                if (!alive.count(r.rid) || !leaf.count(r.rid)) continue;
                if (!best || r.last_used_ms < best->last_used_ms ||
                    (r.last_used_ms == best->last_used_ms && r.created_ms < best->created_ms)) best = &r;
            }
            if (!best) break;   // only protected nodes remain (or none)
            del_ckpts.push_back(best->rid);
            total -= best->ckpt_bytes;
            alive.erase(best->rid);
            leaf.erase(best->rid);
            for (const auto& seg : best->segs) {
                auto it = seg_refs.find(seg.hash);
                if (it == seg_refs.end()) continue;
                if (--it->second > 0) continue;
                auto bit = seg_bytes.find(seg.hash);
                if (bit != seg_bytes.end()) {
                    del_segs.push_back(seg.hash);
                    total -= bit->second;
                }
            }
            for (const auto& b : best->blobs) {
                const std::string k = blob_key(b.kind, b.hash);
                auto it = blob_refs.find(k);
                if (it == blob_refs.end()) continue;
                if (--it->second > 0) continue;
                auto bit = blob_bytes.find(k);
                if (bit != blob_bytes.end()) {
                    const std::size_t sep = k.find('\x1f');
                    if (sep != std::string::npos)
                        del_blobs.emplace_back(k.substr(0, sep), k.substr(sep + 1));
                    total -= bit->second;
                }
            }
            if (!best->parent.empty() && alive.count(best->parent)) {
                bool any_child = false;
                for (const auto& c : children[best->parent]) {
                    if (alive.count(c)) { any_child = true; break; }
                }
                if (!any_child) leaf.insert(best->parent);
            }
        }
        if (del_ckpts.empty() && del_segs.empty() && del_blobs.empty()) {
            if (!commit(err)) return false;
            return true;
        }

        sqlite3_stmt* dc = nullptr;
        sqlite3_stmt* dcs = nullptr;
        sqlite3_stmt* dcb = nullptr;
        sqlite3_stmt* ds = nullptr;
        sqlite3_stmt* db = nullptr;
        bool ok = prepare("DELETE FROM kv_ckpt WHERE rid=?", &dc, err) &&
                  prepare("DELETE FROM kv_ckpt_seg WHERE rid=?", &dcs, err) &&
                  prepare("DELETE FROM kv_ckpt_blob WHERE rid=?", &dcb, err) &&
                  prepare("DELETE FROM kv_seg WHERE hash=?", &ds, err) &&
                  prepare("DELETE FROM kv_blob WHERE kind=? AND hash=?", &db, err);
        if (ok) {
            for (const auto& rid : del_ckpts) {
                sqlite3_reset(dcs); sqlite3_clear_bindings(dcs);
                sqlite3_bind_text(dcs, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(dcs) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
                sqlite3_reset(dcb); sqlite3_clear_bindings(dcb);
                sqlite3_bind_text(dcb, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(dcb) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
                sqlite3_reset(dc); sqlite3_clear_bindings(dc);
                sqlite3_bind_text(dc, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(dc) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
            }
            for (const auto& h : del_segs) {
                if (!ok) break;
                sqlite3_reset(ds); sqlite3_clear_bindings(ds);
                sqlite3_bind_text(ds, 1, h.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(ds) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
            }
            for (const auto& kv : del_blobs) {
                if (!ok) break;
                sqlite3_reset(db); sqlite3_clear_bindings(db);
                sqlite3_bind_text(db, 1, kv.first.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(db, 2, kv.second.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(db) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
            }
        }
        if (dc) sqlite3_finalize(dc);
        if (dcs) sqlite3_finalize(dcs);
        if (dcb) sqlite3_finalize(dcb);
        if (ds) sqlite3_finalize(ds);
        if (db) sqlite3_finalize(db);
        if (!ok) { rollback(); return false; }
        if (!commit(err)) return false;

        // File deletes after the commit: a crash leaves at most an orphan file.
        std::error_code ec;
        for (const auto& h : del_segs) {
            std::filesystem::remove(std::filesystem::path(dir_) / "segments" / (h + ".seg"), ec);
            ec.clear();
        }
        for (const auto& rid : del_ckpts) {
            std::filesystem::remove(std::filesystem::path(dir_) / "ckpt" / (rid + ".ckpt"), ec);
            ec.clear();
        }
        for (const auto& kv : del_blobs) {
            std::filesystem::remove(aux_path(dir_, kv.first, kv.second), ec);
            ec.clear();
        }
        if (evicted_out) *evicted_out = del_ckpts.size();
        return true;
    }

    // Read-only helper for lightweight callers (catalog stamp): prepare a
    // statement on this connection without changing the schema or ledger.
    bool prepare_stmt(const char* sql, sqlite3_stmt** st, std::string& err) {
        return prepare(sql, st, err);
    }


private:
    bool exec(const char* sql, std::string& err) {
        char* e = nullptr;
        if (sqlite3_exec(db_, sql, nullptr, nullptr, &e) != SQLITE_OK) {
            err = e ? e : sqlite3_errmsg(db_);
            if (e) sqlite3_free(e);
            return false;
        }
        return true;
    }
    bool prepare(const char* sql, sqlite3_stmt** st, std::string& err) {
        if (sqlite3_prepare_v2(db_, sql, -1, st, nullptr) != SQLITE_OK) {
            err = sqlite3_errmsg(db_);
            return false;
        }
        return true;
    }
    bool has_column(const char* table, const char* col) {
        sqlite3_stmt* st = nullptr;
        bool found = false;
        std::string err;
        if (sqlite3_prepare_v2(db_, (std::string("PRAGMA table_info(") + table + ")").c_str(),
                               -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const unsigned char* name = sqlite3_column_text(st, 1);
                if (name && std::string((const char*) name) == col) { found = true; break; }
            }
            sqlite3_finalize(st);
        }
        return found;
    }
    bool commit(std::string& err) { return exec("COMMIT", err); }
    void rollback() { (void) sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr); }
    static std::string text_col(sqlite3_stmt* st, int i) {
        const auto* t = sqlite3_column_text(st, i);
        const int n = sqlite3_column_bytes(st, i);
        return t ? std::string((const char*) t, (size_t) n) : std::string();
    }

    bool find_parent(CkptRow& row, std::string& err) {
        sqlite3_stmt* st = nullptr;
        // Compare the prefix inside SQLite so no shorter checkpoint's tokens
        // BLOB is copied into C++ (the same substr trick touch() uses).  The
        // n_tokens*4 byte prefix, the strict `<`, ORDER BY DESC and LIMIT 1
        // select exactly the longest checkpoint whose tokens are a strict
        // prefix of row.tokens - identical to the old read-and-compare loop.
        // length(tokens)=n_tokens*4 skips a damaged row whose n_tokens column
        // disagrees with the blob.  Such rows are never a valid prefix; skipping
        // them matches the old loop, which derived n from the blob itself.
        const char* sql =
            "SELECT rid FROM kv_ckpt WHERE n_tokens < ? AND length(tokens)=n_tokens*4 "
            "AND substr(tokens,1,n_tokens*4) = substr(?,1,n_tokens*4) "
            "ORDER BY n_tokens DESC LIMIT 1";
        if (!prepare(sql, &st, err)) return false;
        sqlite3_bind_int(st, 1, (int) row.n_tokens);
        sqlite3_bind_blob(st, 2, row.tokens.data(),
                          (int) (row.tokens.size() * sizeof(int32_t)), SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_ROW) row.parent = text_col(st, 0);
        else row.parent.clear();
        sqlite3_finalize(st);
        return true;
    }

    bool replace_seg_refs(const CkptRow& row, std::string& err) {
        sqlite3_stmt* del = nullptr;
        if (!prepare("DELETE FROM kv_ckpt_seg WHERE rid=?", &del, err)) return false;
        sqlite3_bind_text(del, 1, row.rid.c_str(), -1, SQLITE_TRANSIENT);
        bool ok = sqlite3_step(del) == SQLITE_DONE;
        if (!ok) err = sqlite3_errmsg(db_);
        sqlite3_finalize(del);
        if (!ok) return false;

        sqlite3_stmt* useg = nullptr;
        sqlite3_stmt* uref = nullptr;
        ok = prepare("INSERT INTO kv_seg(hash,bytes) VALUES(?,?) ON CONFLICT(hash) DO NOTHING", &useg, err) &&
             prepare("INSERT OR IGNORE INTO kv_ckpt_seg(rid,seg_hash) VALUES(?,?)", &uref, err);
        if (ok) {
            for (const auto& s : row.segs) {
                sqlite3_reset(useg); sqlite3_clear_bindings(useg);
                sqlite3_bind_text(useg, 1, s.hash.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(useg, 2, (sqlite3_int64) s.bytes);
                if (sqlite3_step(useg) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
                sqlite3_reset(uref); sqlite3_clear_bindings(uref);
                sqlite3_bind_text(uref, 1, row.rid.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(uref, 2, s.hash.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(uref) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
            }
        }
        if (useg) sqlite3_finalize(useg);
        if (uref) sqlite3_finalize(uref);
        return ok;
    }

    bool replace_blob_refs(const CkptRow& row, std::string& err) {
        sqlite3_stmt* del = nullptr;
        if (!prepare("DELETE FROM kv_ckpt_blob WHERE rid=?", &del, err)) return false;
        sqlite3_bind_text(del, 1, row.rid.c_str(), -1, SQLITE_TRANSIENT);
        bool ok = sqlite3_step(del) == SQLITE_DONE;
        if (!ok) err = sqlite3_errmsg(db_);
        sqlite3_finalize(del);
        if (!ok) return false;

        sqlite3_stmt* ublob = nullptr;
        sqlite3_stmt* uref = nullptr;
        ok = prepare("INSERT INTO kv_blob(kind,hash,bytes) VALUES(?,?,?) "
                     "ON CONFLICT(kind,hash) DO NOTHING", &ublob, err) &&
             prepare("INSERT OR IGNORE INTO kv_ckpt_blob(rid,kind,hash) VALUES(?,?,?)", &uref, err);
        if (ok) {
            for (const auto& b : row.blobs) {
                sqlite3_reset(ublob); sqlite3_clear_bindings(ublob);
                sqlite3_bind_text(ublob, 1, b.kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(ublob, 2, b.hash.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(ublob, 3, (sqlite3_int64) b.bytes);
                if (sqlite3_step(ublob) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
                sqlite3_reset(uref); sqlite3_clear_bindings(uref);
                sqlite3_bind_text(uref, 1, row.rid.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(uref, 2, b.kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(uref, 3, b.hash.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(uref) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
            }
        }
        if (ublob) sqlite3_finalize(ublob);
        if (uref) sqlite3_finalize(uref);
        return ok;
    }

    // Shared bad-segment / bad-blob expiry.  For a segment the ref table is
    // kv_ckpt_seg(seg_hash); for a blob it is kv_ckpt_blob(kind, hash).
    bool expire_by_hash(const std::string& hash, bool is_seg, const std::string& kind,
                        const RamHolderLedger* holders, std::string& err) {
        err.clear();
        if (!db_) { err = "index not open"; return false; }
        std::vector<std::string> bad;
        std::unordered_set<std::string> seen;
        {
            sqlite3_stmt* st = nullptr;
            if (is_seg) {
                if (!prepare("SELECT DISTINCT rid FROM kv_ckpt_seg WHERE seg_hash = ?", &st, err)) return false;
                sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_TRANSIENT);
            } else {
                if (!prepare("SELECT DISTINCT rid FROM kv_ckpt_blob WHERE kind = ? AND hash = ?", &st, err)) return false;
                sqlite3_bind_text(st, 1, kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 2, hash.c_str(), -1, SQLITE_TRANSIENT);
            }
            while (sqlite3_step(st) == SQLITE_ROW) {
                std::string rid = text_col(st, 0);
                if (seen.insert(rid).second) bad.push_back(std::move(rid));
            }
            sqlite3_finalize(st);
        }
        for (size_t i = 0; i < bad.size(); ++i) {
            sqlite3_stmt* st = nullptr;
            if (!prepare("SELECT rid FROM kv_ckpt WHERE parent = ?", &st, err)) return false;
            sqlite3_bind_text(st, 1, bad[i].c_str(), -1, SQLITE_TRANSIENT);
            while (sqlite3_step(st) == SQLITE_ROW) {
                std::string rid = text_col(st, 0);
                if (seen.insert(rid).second) bad.push_back(std::move(rid));
            }
            sqlite3_finalize(st);
        }
        if (bad.empty()) return true;

        if (!exec("BEGIN IMMEDIATE", err)) return false;
        sqlite3_stmt* dcs = nullptr;
        sqlite3_stmt* dcb = nullptr;
        sqlite3_stmt* dc = nullptr;
        if (!prepare("DELETE FROM kv_ckpt_seg WHERE rid = ?", &dcs, err) ||
            !prepare("DELETE FROM kv_ckpt_blob WHERE rid = ?", &dcb, err) ||
            !prepare("DELETE FROM kv_ckpt WHERE rid = ?", &dc, err)) {
            if (dcs) sqlite3_finalize(dcs);
            if (dcb) sqlite3_finalize(dcb);
            if (dc) sqlite3_finalize(dc);
            rollback();
            return false;
        }
        for (const auto& rid : bad) {
            sqlite3_reset(dcs); sqlite3_clear_bindings(dcs);
            sqlite3_bind_text(dcs, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(dcs) != SQLITE_DONE) { err = sqlite3_errmsg(db_); break; }
            sqlite3_reset(dcb); sqlite3_clear_bindings(dcb);
            sqlite3_bind_text(dcb, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(dcb) != SQLITE_DONE) { err = sqlite3_errmsg(db_); break; }
            sqlite3_reset(dc); sqlite3_clear_bindings(dc);
            sqlite3_bind_text(dc, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(dc) != SQLITE_DONE) { err = sqlite3_errmsg(db_); break; }
        }
        sqlite3_finalize(dcs);
        sqlite3_finalize(dcb);
        sqlite3_finalize(dc);
        if (!err.empty()) { rollback(); return false; }

        // Drop the blob row only when no checkpoint and no live RAM holder
        // references it any more.
        bool unreferenced = false;
        sqlite3_stmt* cnt = nullptr;
        if (is_seg) {
            if (!prepare("SELECT COUNT(*) FROM kv_ckpt_seg WHERE seg_hash = ?", &cnt, err)) {
                rollback(); return false;
            }
            sqlite3_bind_text(cnt, 1, hash.c_str(), -1, SQLITE_TRANSIENT);
        } else {
            if (!prepare("SELECT COUNT(*) FROM kv_ckpt_blob WHERE kind = ? AND hash = ?", &cnt, err)) {
                rollback(); return false;
            }
            sqlite3_bind_text(cnt, 1, kind.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(cnt, 2, hash.c_str(), -1, SQLITE_TRANSIENT);
        }
        unreferenced = (sqlite3_step(cnt) == SQLITE_ROW && sqlite3_column_int64(cnt, 0) == 0);
        sqlite3_finalize(cnt);
        const bool held = is_seg ? (holders && holders->seg(hash) > 0)
                                 : (holders && holders->blob(kind, hash) > 0);
        const bool orphan = unreferenced && !held;
        if (orphan) {
            sqlite3_stmt* ds = nullptr;
            if (is_seg) {
                if (!prepare("DELETE FROM kv_seg WHERE hash = ?", &ds, err)) { rollback(); return false; }
                sqlite3_bind_text(ds, 1, hash.c_str(), -1, SQLITE_TRANSIENT);
            } else {
                if (!prepare("DELETE FROM kv_blob WHERE kind = ? AND hash = ?", &ds, err)) { rollback(); return false; }
                sqlite3_bind_text(ds, 1, kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(ds, 2, hash.c_str(), -1, SQLITE_TRANSIENT);
            }
            if (sqlite3_step(ds) != SQLITE_DONE) err = sqlite3_errmsg(db_);
            sqlite3_finalize(ds);
            if (!err.empty()) { rollback(); return false; }
        }
        if (!commit(err)) return false;

        std::error_code ec;
        for (const auto& rid : bad) {
            std::filesystem::remove(std::filesystem::path(dir_) / "ckpt" / (rid + ".ckpt"), ec);
            ec.clear();
        }
        if (orphan) {
            if (is_seg) {
                std::filesystem::remove(std::filesystem::path(dir_) / "segments" / (hash + ".seg"), ec);
            } else {
                std::filesystem::remove(aux_path(dir_, kind, hash), ec);
            }
            ec.clear();
        }
        return true;
    }

    sqlite3* db_ = nullptr;
    std::string dir_;
};

}  // namespace hy4::kv_index
