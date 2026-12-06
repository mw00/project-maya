// SQLite-backed index for content-addressed KV snapshots.
//
// The paging root holds three kinds of state:
//   <dir>/index.db        this index (prefix tree + usage + segment refs)
//   <dir>/segments/*.seg  payload (content-addressed, shared by many checkpoints)
//   <dir>/ckpt/*.ckpt     checkpoint metadata (tokens, KDA, segment refs)
//
// The tree: kv_ckpt.parent points at the closest checkpoint whose token sequence is a
// STRICT prefix of this one.  A checkpoint with no children is a leaf.  Eviction only
// ever removes leaves, so a still-referenced prefix is never orphaned.
//
// Usage: a request whose token stream covers a checkpoint prefix refreshes that
// checkpoint's last_used.  Ancestors are covered automatically (their prefix is
// shorter); descendants are not (the request stops at its own length).  This is the
// "refresh up the parent chain, never down the child branches" rule.
//
// All writes run inside BEGIN IMMEDIATE / COMMIT; WAL + synchronous=FULL makes a
// crash leave either the old or the new index, never a torn one.  File deletes happen
// after the commit, so a crash can at worst leave an orphan file for the next GC.
#pragma once

#include <sqlite3.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ling::kv_index {

struct SegRef {
    std::string hash;
    uint64_t bytes = 0;
};

struct CkptRow {
    std::string rid;                 // 16 hex chars
    uint32_t n_tokens = 0;
    std::string parent;              // empty = root
    uint64_t last_used_ms = 0;
    uint64_t ckpt_bytes = 0;
    uint64_t created_ms = 0;
    std::vector<int32_t> tokens;
    std::vector<SegRef> segs;
};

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
CREATE TABLE IF NOT EXISTS kv_ckpt_seg (
  rid      TEXT NOT NULL,
  seg_hash TEXT NOT NULL,
  PRIMARY KEY (rid, seg_hash)
);
CREATE INDEX IF NOT EXISTS kv_ckpt_seg_hash ON kv_ckpt_seg(seg_hash);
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
        if (!prepare("SELECT rid,n_tokens,parent,last_used,ckpt_bytes,created_ms,tokens FROM kv_ckpt", &st, err))
            return false;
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
            // Segment refs are needed by evict() for reference counts and byte accounting.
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

    // A block failed its read-time checksum.  Every checkpoint that references
    // it is unusable, and so is every descendant whose prefix contains it.  The
    // ancestors stay valid (their shorter prefix does not contain the block).
    // Rows are removed in one transaction; files are left for gc()/manual cleanup.
    bool expire_block(const std::string& block_id, std::string& err) {
        err.clear();
        if (!db_) { err = "index not open"; return false; }
        std::vector<std::string> bad;
        std::unordered_set<std::string> seen;
        {
            sqlite3_stmt* st = nullptr;
            if (!prepare("SELECT DISTINCT rid FROM kv_ckpt_seg WHERE seg_hash = ?", &st, err)) return false;
            sqlite3_bind_text(st, 1, block_id.c_str(), -1, SQLITE_TRANSIENT);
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
        sqlite3_stmt* dc = nullptr;
        if (!prepare("DELETE FROM kv_ckpt_seg WHERE rid = ?", &dcs, err) ||
            !prepare("DELETE FROM kv_ckpt WHERE rid = ?", &dc, err)) {
            if (dcs) sqlite3_finalize(dcs);
            if (dc) sqlite3_finalize(dc);
            rollback();
            return false;
        }
        for (const auto& rid : bad) {
            sqlite3_reset(dcs); sqlite3_clear_bindings(dcs);
            sqlite3_bind_text(dcs, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(dcs) != SQLITE_DONE) { err = sqlite3_errmsg(db_); break; }
            sqlite3_reset(dc); sqlite3_clear_bindings(dc);
            sqlite3_bind_text(dc, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(dc) != SQLITE_DONE) { err = sqlite3_errmsg(db_); break; }
        }
        sqlite3_finalize(dcs);
        sqlite3_finalize(dc);
        if (!err.empty()) { rollback(); return false; }

        // Drop the block row only when no checkpoint references it any more.
        sqlite3_stmt* cnt = nullptr;
        if (!prepare("SELECT COUNT(*) FROM kv_ckpt_seg WHERE seg_hash = ?", &cnt, err)) {
            rollback();
            return false;
        }
        sqlite3_bind_text(cnt, 1, block_id.c_str(), -1, SQLITE_TRANSIENT);
        bool orphan = (sqlite3_step(cnt) == SQLITE_ROW && sqlite3_column_int64(cnt, 0) == 0);
        sqlite3_finalize(cnt);
        if (orphan) {
            sqlite3_stmt* ds = nullptr;
            if (!prepare("DELETE FROM kv_seg WHERE hash = ?", &ds, err)) { rollback(); return false; }
            sqlite3_bind_text(ds, 1, block_id.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(ds) != SQLITE_DONE) err = sqlite3_errmsg(db_);
            sqlite3_finalize(ds);
            if (!err.empty()) { rollback(); return false; }
        }
        if (!commit(err)) return false;
        // DB rows are gone; now remove the files they named.  Removing after
        // COMMIT keeps a crash from leaving a row that points at a missing file.
        std::error_code ec;
        for (const auto& rid : bad) {
            std::filesystem::remove(std::filesystem::path(dir_) / "ckpt" / (rid + ".ckpt"), ec);
            ec.clear();
        }
        if (orphan) {
            std::filesystem::remove(std::filesystem::path(dir_) / "segments" / (block_id + ".seg"), ec);
            ec.clear();
        }
        return true;
    }

    bool total_bytes(uint64_t& out, std::string& err) {
        out = 0;
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT COALESCE(SUM(ckpt_bytes),0) FROM kv_ckpt", &st, err)) return false;
        if (sqlite3_step(st) == SQLITE_ROW) out += (uint64_t) sqlite3_column_int64(st, 0);
        sqlite3_finalize(st);
        st = nullptr;
        if (!prepare("SELECT COALESCE(SUM(bytes),0) FROM kv_seg", &st, err)) return false;
        if (sqlite3_step(st) == SQLITE_ROW) out += (uint64_t) sqlite3_column_int64(st, 0);
        sqlite3_finalize(st);
        return true;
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
                " ckpt_bytes=excluded.ckpt_bytes, tokens=excluded.tokens";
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
        if (!ok) { rollback(); return false; }
        return commit(err);
    }

    // Refresh last_used of every checkpoint whose token prefix is covered by `req`.
    bool touch(const std::vector<int32_t>& req, uint64_t now_ms, size_t* touched_out, std::string& err) {
        if (touched_out) *touched_out = 0;
        if (!db_) { err = "index not open"; return false; }
        // Compare the request prefix inside SQLite instead of loading every
        // token BLOB into C++.  n_tokens*4 is the byte length of the int32
        // little-endian token array stored in kv_ckpt.tokens.
        std::vector<std::string> hit;
        sqlite3_stmt* sel = nullptr;
        const char* sql =
            "SELECT rid FROM kv_ckpt WHERE n_tokens <= ? "
            "AND substr(tokens,1,n_tokens*4) = substr(?,1,n_tokens*4)";
        if (!prepare(sql, &sel, err)) return false;
        sqlite3_bind_int(sel, 1, (int) req.size());
        sqlite3_bind_blob(sel, 2, req.data(), (int) (req.size() * sizeof(int32_t)), SQLITE_TRANSIENT);
        sqlite3_bind_blob(sel, 3, req.data(), (int) (req.size() * sizeof(int32_t)), SQLITE_TRANSIENT);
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
            if (sqlite3_step(st) != SQLITE_DONE) { err = sqlite3_errmsg(db_); sqlite3_finalize(st); rollback(); return false; }
        }
        sqlite3_finalize(st);
        if (!commit(err)) return false;
        if (touched_out) *touched_out = hit.size();
        return true;
    }

    // ---- garbage collection -------------------------------------------------
    // Stream-verify every segment the index references.  A missing/corrupt segment
    // expires every checkpoint that references it, and transitively all of its
    // descendants (their prefix would be incomplete).  Then delete .seg/.ckpt files
    // the index no longer lists.  `verify` is supplied by the caller so this header
    // stays independent of the segment format.
    using SegVerifyFn = bool (*)(const std::string& dir, const std::string& hash, std::string& err);
    bool gc(const std::string& root, SegVerifyFn verify,
            size_t* expired_out, size_t* files_out, std::string& err) {
        if (expired_out) *expired_out = 0;
        if (files_out) *files_out = 0;
        if (!db_) { err = "index not open"; return false; }
        std::vector<CkptRow> rows;
        if (!load_all(rows, err)) return false;

        std::unordered_set<std::string> bad_segs;
        for (const auto& r : rows) {
            for (const auto& s : r.segs) {
                if (bad_segs.count(s.hash)) continue;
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
            sqlite3_stmt* ds = nullptr;
            bool ok = prepare("DELETE FROM kv_ckpt WHERE rid=?", &dc, err) &&
                      prepare("DELETE FROM kv_ckpt_seg WHERE rid=?", &dcs, err) &&
                      prepare("DELETE FROM kv_seg WHERE hash=?", &ds, err);
            if (ok) {
                for (const auto& rid : bad) {
                    sqlite3_reset(dcs); sqlite3_clear_bindings(dcs);
                    sqlite3_bind_text(dcs, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(dcs) != SQLITE_DONE) { ok = false; break; }
                    sqlite3_reset(dc); sqlite3_clear_bindings(dc);
                    sqlite3_bind_text(dc, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(dc) != SQLITE_DONE) { ok = false; break; }
                }
                for (const auto& h : bad_segs) {
                    if (!ok) break;
                    sqlite3_reset(ds); sqlite3_clear_bindings(ds);
                    sqlite3_bind_text(ds, 1, h.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(ds) != SQLITE_DONE) { ok = false; break; }
                }
            }
            if (dc) sqlite3_finalize(dc);
            if (dcs) sqlite3_finalize(dcs);
            if (ds) sqlite3_finalize(ds);
            if (!ok) { err = err.empty() ? sqlite3_errmsg(db_) : err; rollback(); return false; }
            if (!commit(err)) return false;
        }

        std::unordered_set<std::string> live_ckpts, live_segs;
        for (const auto& r : rows) {
            if (bad.count(r.rid)) continue;
            live_ckpts.insert(r.rid);
            for (const auto& s : r.segs) {
                if (!bad_segs.count(s.hash)) live_segs.insert(s.hash);
            }
        }
        size_t files = 0;
        std::error_code ec;
        for (const char* sub : {"segments", "ckpt"}) {
            const auto d = std::filesystem::path(root) / sub;
            if (!std::filesystem::is_directory(d, ec)) { ec.clear(); continue; }
            for (const auto& de : std::filesystem::directory_iterator(d, ec)) {
                if (ec) break;
                if (!de.is_regular_file(ec) || ec) { ec.clear(); continue; }
                const std::string ext = de.path().extension().string();
                const std::string stem = de.path().stem().string();
                bool live = false;
                if (ext == ".seg") live = live_segs.count(stem) > 0;
                else if (ext == ".ckpt") live = live_ckpts.count(stem) > 0;
                else continue;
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
    // (the checkpoint just written) is never chosen.  Segments are deleted only when
    // their last referencing checkpoint goes away.
    bool evict(uint64_t max_bytes, uint64_t reserve_bytes, const std::string& protect_rid,
               size_t* evicted_out, std::string& err,
               const std::unordered_set<std::string>* protect_segs = nullptr) {
        if (evicted_out) *evicted_out = 0;
        if (max_bytes == 0) return true;
        if (reserve_bytes > max_bytes) { err = "reservation exceeds index cap"; return false; }
        if (!exec("BEGIN IMMEDIATE", err)) return false;
        std::vector<CkptRow> rows;
        if (!load_all(rows, err)) { rollback(); return false; }
        if (rows.empty()) { if (!commit(err)) return false; return true; }

        std::unordered_map<std::string, const CkptRow*> by_rid;
        std::unordered_map<std::string, std::vector<std::string>> children;
        std::unordered_map<std::string, uint64_t> seg_bytes;
        std::unordered_map<std::string, int> seg_refs;
        uint64_t total = 0;
        for (const auto& r : rows) {
            by_rid[r.rid] = &r;
            total += r.ckpt_bytes;
            if (!r.parent.empty()) children[r.parent].push_back(r.rid);
            for (const auto& s : r.segs) {
                if (seg_refs[s.hash]++ == 0) seg_bytes[s.hash] = s.bytes;
            }
        }
        for (const auto& kv : seg_bytes) total += kv.second;

        std::unordered_set<std::string> alive, leaf;
        for (const auto& r : rows) {
            alive.insert(r.rid);
            if (children.find(r.rid) == children.end() || children[r.rid].empty()) leaf.insert(r.rid);
        }

        std::vector<std::string> del_ckpts, del_segs;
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
                if (it != seg_refs.end() && --it->second == 0) {
                    // An incoming checkpoint may already reference this hash.
                    // Keep the file (and its kv_seg row) but stop counting it
                    // here: reserve_bytes accounts for the incoming reference.
                    if (!protect_segs || !protect_segs->count(seg.hash)) del_segs.push_back(seg.hash);
                    total -= seg_bytes[seg.hash];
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
        if (del_ckpts.empty()) { if (!commit(err)) return false; return true; }

        sqlite3_stmt* dc = nullptr;
        sqlite3_stmt* dcs = nullptr;
        sqlite3_stmt* ds = nullptr;
        bool ok = prepare("DELETE FROM kv_ckpt WHERE rid=?", &dc, err) &&
                  prepare("DELETE FROM kv_ckpt_seg WHERE rid=?", &dcs, err) &&
                  prepare("DELETE FROM kv_seg WHERE hash=?", &ds, err);
        if (ok) {
            for (const auto& rid : del_ckpts) {
                sqlite3_reset(dcs); sqlite3_clear_bindings(dcs);
                sqlite3_bind_text(dcs, 1, rid.c_str(), -1, SQLITE_TRANSIENT);
                if (sqlite3_step(dcs) != SQLITE_DONE) { ok = false; err = sqlite3_errmsg(db_); break; }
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
        }
        if (dc) sqlite3_finalize(dc);
        if (dcs) sqlite3_finalize(dcs);
        if (ds) sqlite3_finalize(ds);
        if (!ok) { rollback(); return false; }
        if (!commit(err)) return false;

        // File deletes after the commit: a crash leaves at worst an orphan file.
        for (const auto& h : del_segs) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::path(dir_) / "segments" / (h + ".seg"), ec);
        }
        for (const auto& rid : del_ckpts) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::path(dir_) / "ckpt" / (rid + ".ckpt"), ec);
        }
        if (evicted_out) *evicted_out = del_ckpts.size();
        return true;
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
    bool commit(std::string& err) { return exec("COMMIT", err); }
    void rollback() { (void) sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr); }
    static std::string text_col(sqlite3_stmt* st, int i) {
        const auto* t = sqlite3_column_text(st, i);
        const int n = sqlite3_column_bytes(st, i);
        return t ? std::string((const char*) t, (size_t) n) : std::string();
    }

    bool find_parent(CkptRow& row, std::string& err) {
        sqlite3_stmt* st = nullptr;
        if (!prepare("SELECT rid,tokens FROM kv_ckpt WHERE n_tokens < ? ORDER BY n_tokens DESC", &st, err))
            return false;
        sqlite3_bind_int(st, 1, (int) row.n_tokens);
        while (sqlite3_step(st) == SQLITE_ROW) {
            const void* blob = sqlite3_column_blob(st, 1);
            const int nb = sqlite3_column_bytes(st, 1);
            if (!blob || nb <= 0) continue;
            const int32_t* p = (const int32_t*) blob;
            const size_t n = (size_t) nb / sizeof(int32_t);
            if (n < row.tokens.size() &&
                std::equal(p, p + n, row.tokens.begin())) {
                row.parent = text_col(st, 0);
                break;
            }
        }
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

    sqlite3* db_ = nullptr;
    std::string dir_;
};

}  // namespace ling::kv_index
