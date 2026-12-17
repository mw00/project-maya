// src/hy4/hy4_kv_store.hpp - content-addressed segment persistence / materialization.
//
// Phase B2 of the Hy4 prefix-tree cache.  This is a CPU-only, header-only layer
// that sits *above* hy4_kv_index.hpp (SQLite ledger) and hy4_kv_codec.hpp
// (identity / XXH3 integrity).  It deliberately knows nothing about Hy4's live
// KV geometry: `pack`/`unpack` stay TODO in the codec, and the caller hands this
// layer already-packed bytes.  Model-side integration (stream_rows semantics,
// slot/epoch lineage, admit arbitration) is a later stage.
//
// On-disk layout (mirrors the index schema in hy4_kv_index.hpp):
//   <root>/index.db              prefix tree + usage + blob refs (the cap authority)
//   <root>/<seg_dir>/<hash>.seg  "HY4SEG1" + payload + XXH3-128 trailer
//   <root>/<aux_dir>/<hash>.<k>  "HY4AUX1" + payload + XXH3-128 trailer
//   <root>/ckpt/<rid>.ckpt       "HY4CKPT1" + tokens/pics/refs + XXH3-128 trailer
//
// Every file is written to a unique tmp sibling and atomically renamed; a
// content-addressed shard is never truncated in place.  The cap is decided only
// by SQLite evict(): reserve covers every hash this snapshot references (so an
// evict inside the same save cannot delete a file just written), and the new
// checkpoint is protected in the post-upsert pass.  A cap smaller than the
// snapshot fails the save before a checkpoint is left behind.
//
// The index's evict()/gc() use the literal subdirs "segments", "ckpt", "aux"
// when deleting files, so seg_dir/aux_dir should normally be left at those
// defaults; a custom name still writes correctly but leaves cleanup to the
// caller.  Nothing here is included by the engine yet.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sys/stat.h>

#include "hy4_kv_codec.hpp"
#include "hy4_kv_index.hpp"

namespace hy4::kv_store {

// Checkpoint picture fingerprint: (token start, FNV-1a hash).  Same shape as
// the Ling checkpoint's pics list; the runtime admit arbiter clamps a prefix
// match to the start of the first picture that differs.
using Pic = std::pair<int64_t, uint64_t>;

// One already-packed blob for a (16K block, kind) pair.  `block` is 0-based;
// `bytes` is the raw payload whose content id comes from SegmentCodec::identity.
// pack/unpack live in the payload/model layer (TODO in hy4_kv_codec.hpp).
struct Blob {
    kv_codec::Kind kind = kv_codec::Kind::Lat;
    uint32_t block = 0;
    std::vector<uint8_t> bytes;
};
using Blobs = std::vector<Blob>;

// On-disk reference to one shard.  `kind` is kept so materialize() can rebuild
// a Blob without guessing; `n_tokens` is the logical length of that block.
struct SegEntry {
    kv_codec::Kind kind = kv_codec::Kind::Lat;
    uint32_t block = 0;
    uint32_t n_tokens = 0;
    std::string hash;    // 32-hex content id
    uint64_t bytes = 0;  // file size on disk (for cap accounting)
};

struct AuxEntry {
    kv_codec::Kind kind = kv_codec::Kind::Pics;
    std::string hash;
    uint64_t bytes = 0;
};

// metadata-only startup entry: no payload, no KDA equivalent in Hy4.
struct CatalogEntry {
    std::string rid;
    uint32_t n_tokens = 0;
    std::vector<int32_t> tokens;
    std::vector<Pic> pics;
    uint32_t format_version = 0;
    std::string identity;
};

struct AuxBlob {
    AuxEntry ref;
    std::vector<uint8_t> bytes;
};

// Fully materialized payload; the model layer feeds `blobs` into unpack().
struct Materialized {
    std::string rid;
    std::vector<int32_t> tokens;
    std::vector<Pic> pics;
    Blobs blobs;
    std::vector<AuxBlob> aux;
};

// ---- environment knobs -----------------------------------------------------

// 0 means env/default; callers can pass explicit values to save() for tests.
inline size_t segment_tokens_from_env(size_t def = 16384) {
    const char* v = std::getenv("MAYA_HY4_KV_SEG_TOK");
    if (v && *v) {
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (end != v && x >= 1024 && x <= 1048576) return (size_t) x;
    }
    return def;
}

inline int write_threads_from_env(int def = 4) {
    const char* v = std::getenv("MAYA_HY4_KV_WRITE_THREADS");
    if (!v || !*v) return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v) return def;
    if (x < 1) return 1;
    if (x > 32) return 32;
    return (int) x;
}

inline uint64_t cap_bytes_from_env(uint64_t def = 0) {
    const char* v = std::getenv("MAYA_HY4_KV_STORE_GB");
    if (!v || !*v) return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || x < 0) return def;
    return (uint64_t) x * (uint64_t) 1024 * 1024 * 1024;
}

// One process-wide write lock: the async per-slot writers and a main-thread
// full save all open their own SQLite connection, and cap eviction must not
// delete a shard another save is about to reuse.  Shard writes are short and
// already parallel inside one save; serialising saves keeps inflight refs safe.
inline std::mutex& write_mutex() {
    static std::mutex m;
    return m;
}

// ---- binary helpers --------------------------------------------------------

inline constexpr char kCkptMagic[8] = {'H','Y','4','C','K','P','T','1'};
inline constexpr char kAuxMagic[8]  = {'H','Y','4','A','U','X','1','\0'};

inline void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}
inline void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}
inline bool get_u32(const uint8_t*& p, const uint8_t* e, uint32_t& v) {
    if (e - p < 4) return false;
    v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t) p[i] << (8 * i);
    p += 4;
    return true;
}
inline bool get_u64(const uint8_t*& p, const uint8_t* e, uint64_t& v) {
    if (e - p < 8) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    p += 8;
    return true;
}

inline bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (f.bad()) { err = "cannot read " + path; return false; }
    return true;
}

// Strip and verify the XXH3-128 trailer produced by kv_codec::seal().
inline bool unseal(const std::vector<uint8_t>& file, std::vector<uint8_t>& body, std::string& err) {
    if (file.size() < kv_codec::kTrailerBytes) { err = "sealed file too short"; return false; }
    const size_t n = file.size() - kv_codec::kTrailerBytes;
    const XXH128_hash_t d = XXH3_128bits_withSeed(file.data(), n, (XXH64_hash_t) kv_codec::kVerifySeed);
    const uint8_t* t = file.data() + n;
    if (kv_codec::load_be64(t) != (uint64_t) d.low64 ||
        kv_codec::load_be64(t + 8) != (uint64_t) d.high64) {
        err = "XXH3 trailer mismatch";
        return false;
    }
    body.assign(file.begin(), file.begin() + (std::ptrdiff_t) n);
    return true;
}

// tmp + atomic rename; a unique suffix makes concurrent writers of the same
// content id harmless (they converge on identical bytes).
inline bool atomic_write(const std::string& path, const std::vector<uint8_t>& bytes,
                         std::string& err) {
    std::error_code ec;
    const auto pp = std::filesystem::path(path);
    std::filesystem::create_directories(pp.parent_path(), ec);
    if (ec) { err = "cannot create dir for " + path + ": " + ec.message(); return false; }
    static std::atomic<uint64_t> seq{0};
    const std::string tmp = path + ".tmp." +
        std::to_string((long long) ::getpid()) + "." +
        std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { err = "cannot create tmp " + tmp; return false; }
        if (!bytes.empty()) f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
        f.flush();
        if (!f) { err = "cannot write tmp " + tmp; f.close(); std::filesystem::remove(tmp, ec); return false; }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        err = "cannot rename " + tmp + " -> " + path + ": " + ec.message();
        std::error_code rc;
        std::filesystem::remove(tmp, rc);
        return false;
    }
    return true;
}

inline bool write_shard(const std::string& path, const std::vector<uint8_t>& payload,
                        std::string& err) {
    std::vector<uint8_t> body;
    body.reserve(8 + payload.size());
    body.insert(body.end(), kv_codec::kSegMagic, kv_codec::kSegMagic + 8);
    body.insert(body.end(), payload.begin(), payload.end());
    return atomic_write(path, kv_codec::seal(std::move(body)), err);
}

inline bool read_shard(const std::string& path, std::vector<uint8_t>& payload, std::string& err) {
    std::vector<uint8_t> file, body;
    if (!read_file(path, file, err)) return false;
    if (!unseal(file, body, err)) { err = path + ": " + err; return false; }
    if (body.size() < 8 || std::memcmp(body.data(), kv_codec::kSegMagic, 8) != 0) {
        err = path + ": segment magic mismatch";
        return false;
    }
    payload.assign(body.begin() + 8, body.end());
    return true;
}

inline bool write_aux(const std::string& path, const std::vector<uint8_t>& payload,
                      std::string& err) {
    std::vector<uint8_t> body;
    body.reserve(8 + payload.size());
    body.insert(body.end(), kAuxMagic, kAuxMagic + 8);
    body.insert(body.end(), payload.begin(), payload.end());
    return atomic_write(path, kv_codec::seal(std::move(body)), err);
}

inline bool read_aux(const std::string& path, std::vector<uint8_t>& payload, std::string& err) {
    std::vector<uint8_t> file, body;
    if (!read_file(path, file, err)) return false;
    if (!unseal(file, body, err)) { err = path + ": " + err; return false; }
    if (body.size() < 8 || std::memcmp(body.data(), kAuxMagic, 8) != 0) {
        err = path + ": aux magic mismatch";
        return false;
    }
    payload.assign(body.begin() + 8, body.end());
    return true;
}

// ---- checkpoint file -------------------------------------------------------

inline std::string checkpoint_id(const kv_codec::Hy4Expect& ex,
                                 const std::vector<int32_t>& tokens,
                                 const std::vector<Pic>& pics,
                                 const std::vector<SegEntry>& segs,
                                 const std::vector<AuxEntry>& aux) {
    kv_codec::hash::Xxh3 h1(kv_codec::SegmentCodec::kSeed1), h2(kv_codec::SegmentCodec::kSeed2);
    auto mix = [&](const void* p, size_t n) { if (p && n) { h1.update(p, n); h2.update(p, n); } };
    mix(&ex.format_version, sizeof ex.format_version);
    mix(ex.identity.data(), ex.identity.size());
    const uint32_t nt = (uint32_t) tokens.size();
    mix(&nt, sizeof nt);
    mix(tokens.data(), tokens.size() * sizeof(int32_t));
    for (const auto& pic : pics) { mix(&pic.first, sizeof pic.first); mix(&pic.second, sizeof pic.second); }
    for (const auto& s : segs) {
        const uint8_t k = (uint8_t) s.kind;
        mix(&k, sizeof k); mix(&s.block, sizeof s.block); mix(&s.n_tokens, sizeof s.n_tokens);
        mix(s.hash.data(), s.hash.size());
    }
    for (const auto& a : aux) {
        const uint8_t k = (uint8_t) a.kind;
        mix(&k, sizeof k); mix(a.hash.data(), a.hash.size());
    }
    char b[33] = {};
    std::snprintf(b, sizeof b, "%016llx%016llx",
                  (unsigned long long) h1.digest(), (unsigned long long) h2.digest());
    return std::string(b, 32);
}

inline uint64_t checkpoint_reserve_bytes(const kv_codec::Hy4Expect& ex,
                                         const std::vector<int32_t>& tokens,
                                         const std::vector<Pic>& pics,
                                         const std::vector<SegEntry>& segs,
                                         const std::vector<AuxEntry>& aux) {
    const uint64_t fixed = 8 + 7 * 4 + ex.identity.size() + kv_codec::kTrailerBytes;
    uint64_t b = fixed;
    b += (uint64_t) tokens.size() * sizeof(int32_t);
    b += (uint64_t) pics.size() * (sizeof(int64_t) + sizeof(uint64_t));
    b += (uint64_t) segs.size() * (4 + 1 + 3 + 4 + 4 + 32 + 8);
    b += (uint64_t) aux.size() * (4 + 1 + 3 + 32 + 8);
    return b;
}

inline bool serialize_ckpt(const kv_codec::Hy4Expect& ex,
                           const std::vector<int32_t>& tokens,
                           const std::vector<Pic>& pics,
                           const std::vector<SegEntry>& segs,
                           const std::vector<AuxEntry>& aux,
                           std::vector<uint8_t>& body) {
    body.clear();
    body.insert(body.end(), kCkptMagic, kCkptMagic + 8);
    put_u32(body, ex.format_version);
    put_u32(body, (uint32_t) tokens.size());
    put_u32(body, (uint32_t) pics.size());
    put_u32(body, (uint32_t) segs.size());
    put_u32(body, (uint32_t) aux.size());
    put_u32(body, (uint32_t) ex.identity.size());
    put_u32(body, 0);  // reserved
    body.insert(body.end(), ex.identity.begin(), ex.identity.end());
    for (int32_t t : tokens) put_u32(body, (uint32_t) t);
    for (const auto& pic : pics) { put_u64(body, (uint64_t) pic.first); put_u64(body, pic.second); }
    for (const auto& s : segs) {
        body.push_back((uint8_t) s.kind); body.push_back(0); body.push_back(0); body.push_back(0);
        put_u32(body, s.block);
        put_u32(body, s.n_tokens);
        if (s.hash.size() != 32) return false;
        body.insert(body.end(), s.hash.begin(), s.hash.end());
        put_u64(body, s.bytes);
    }
    for (const auto& a : aux) {
        body.push_back((uint8_t) a.kind); body.push_back(0); body.push_back(0); body.push_back(0);
        if (a.hash.size() != 32) return false;
        body.insert(body.end(), a.hash.begin(), a.hash.end());
        put_u64(body, a.bytes);
    }
    return true;
}

inline bool parse_ckpt(const std::vector<uint8_t>& body,
                       uint32_t& fmt, std::string& identity,
                       std::vector<int32_t>& tokens, std::vector<Pic>& pics,
                       std::vector<SegEntry>& segs, std::vector<AuxEntry>& aux,
                       std::string& err) {
    const uint8_t* p = body.data();
    const uint8_t* e = p + body.size();
    if ((size_t) (e - p) < 8 || std::memcmp(p, kCkptMagic, 8) != 0) {
        err = "checkpoint magic mismatch"; return false;
    }
    p += 8;
    uint32_t n_tok = 0, n_pic = 0, n_seg = 0, n_aux = 0, id_len = 0, reserved = 0;
    if (!get_u32(p, e, fmt) || !get_u32(p, e, n_tok) || !get_u32(p, e, n_pic) ||
        !get_u32(p, e, n_seg) || !get_u32(p, e, n_aux) || !get_u32(p, e, id_len) ||
        !get_u32(p, e, reserved)) { err = "checkpoint header truncated"; return false; }
    if ((size_t) (e - p) < id_len) { err = "checkpoint identity truncated"; return false; }
    identity.assign((const char*) p, id_len); p += id_len;
    if ((size_t) (e - p) < (size_t) n_tok * 4) { err = "checkpoint tokens truncated"; return false; }
    tokens.resize(n_tok);
    for (uint32_t i = 0; i < n_tok; ++i) { uint32_t t; get_u32(p, e, t); tokens[(size_t) i] = (int32_t) t; }
    if ((size_t) (e - p) < (size_t) n_pic * 16) { err = "checkpoint pics truncated"; return false; }
    pics.resize(n_pic);
    for (uint32_t i = 0; i < n_pic; ++i) {
        uint64_t a, h; get_u64(p, e, a); get_u64(p, e, h);
        pics[(size_t) i] = {(int64_t) a, h};
    }
    segs.clear(); segs.reserve(n_seg);
    for (uint32_t i = 0; i < n_seg; ++i) {
        if (e - p < 4 + 4 + 4 + 32 + 8) { err = "checkpoint seg ref truncated"; return false; }
        const uint8_t k = *p++; p += 3;
        if (k > (uint8_t) kv_codec::Kind::Tokens) { err = "checkpoint seg kind invalid"; return false; }
        uint32_t block = 0, nt = 0; uint64_t bytes = 0;
        get_u32(p, e, block); get_u32(p, e, nt);
        const std::string hash((const char*) p, 32); p += 32;
        get_u64(p, e, bytes);
        segs.push_back({(kv_codec::Kind) k, block, nt, hash, bytes});
    }
    aux.clear(); aux.reserve(n_aux);
    for (uint32_t i = 0; i < n_aux; ++i) {
        if (e - p < 4 + 32 + 8) { err = "checkpoint aux ref truncated"; return false; }
        const uint8_t k = *p++; p += 3;
        if (k > (uint8_t) kv_codec::Kind::Tokens) { err = "checkpoint aux kind invalid"; return false; }
        const std::string hash((const char*) p, 32); p += 32;
        uint64_t bytes = 0; get_u64(p, e, bytes);
        aux.push_back({(kv_codec::Kind) k, hash, bytes});
    }
    if (p != e) { err = "checkpoint trailing bytes"; return false; }
    return true;
}

// ---- index helpers ---------------------------------------------------------

// Make room BEFORE writing new shards.  Every hash referenced by this snapshot
// must be listed in inflight_* ; otherwise evict() can delete a file that this
// same save is about to reference, leaving a checkpoint with a missing block.
inline bool reserve_index_cap(kv_index::Db& index, uint64_t cap_bytes, uint64_t reserve,
                              const std::unordered_set<std::string>& inflight_segs,
                              const std::unordered_set<std::string>& inflight_blobs,
                              const kv_index::RamHolderLedger* holders, std::string& err,
                              const std::string& protect_rid = std::string()) {
    if (cap_bytes == 0 || reserve == 0) return true;
    return index.evict(cap_bytes, reserve, protect_rid, nullptr, err,
                       &inflight_segs, &inflight_blobs, holders);
}

// Index a checkpoint whose file is already on disk.  Kept separate from save()
// so a RAM cold flush can register only metadata after its shards exist.
inline bool upsert_index(kv_index::Db& index, const std::string& root,
                         const std::string& rid, const kv_codec::Hy4Expect& ex,
                         const std::vector<int32_t>& tokens,
                         const std::vector<SegEntry>& segs,
                         const std::vector<AuxEntry>& aux,
                         uint64_t cap_bytes, std::string& err) {
    kv_index::CkptRow row;
    row.rid = rid;
    row.n_tokens = (uint32_t) tokens.size();
    row.tokens = tokens;
    const uint64_t now_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    row.last_used_ms = now_ms;
    row.created_ms = now_ms;
    std::error_code ec;
    row.ckpt_bytes = (uint64_t) std::filesystem::file_size(
        std::filesystem::path(root) / "ckpt" / (rid + ".ckpt"), ec);
    if (ec) { row.ckpt_bytes = 0; ec.clear(); }  // best-effort cap accounting
    for (const auto& s : segs) row.segs.push_back({s.hash, s.bytes});
    for (const auto& a : aux) row.blobs.push_back({kv_codec::kind_name(a.kind), a.hash, a.bytes});
    (void) ex;
    if (!index.upsert_ckpt(std::move(row), err)) return false;
    if (cap_bytes) return index.evict(cap_bytes, 0, rid, nullptr, err, nullptr, nullptr, nullptr);
    return true;
}

inline std::string seg_path(const std::string& root, const std::string& seg_dir,
                            const std::string& hash) {
    return (std::filesystem::path(root) / seg_dir / (hash + ".seg")).string();
}
inline std::string aux_path(const std::string& root, const std::string& aux_dir,
                            const AuxEntry& a) {
    return (std::filesystem::path(root) / aux_dir /
            (a.hash + "." + kv_codec::kind_name(a.kind))).string();
}
inline std::string ckpt_path(const std::string& root, const std::string& rid) {
    return (std::filesystem::path(root) / "ckpt" / (rid + ".ckpt")).string();
}

// ---- save ------------------------------------------------------------------

// Write a 16K-aligned snapshot.  `blobs` already contains packed bytes; this
// layer only computes content ids, writes shards in parallel, and registers the
// checkpoint.  Strict n_tokens % seg_tok == 0 is a hard precondition: the disk
// ledger only accepts aligned snapshots (a non-aligned prompt tail is rejected
// explicitly rather than silently persisted).
inline bool save(const std::string& root,
                 const kv_codec::Hy4Expect& ex,
                 const std::vector<int32_t>& tokens,
                 const std::vector<Pic>& pics,
                 const Blobs& blobs,
                 kv_index::Db& index,
                 const std::string& seg_dir,
                 const std::string& aux_dir,
                 int threads,
                 std::string& err,
                 std::string* rid_out = nullptr,
                 size_t seg_tok = 0,
                 uint64_t cap_bytes = 0,
                 const kv_index::RamHolderLedger* holders = nullptr) {
    std::lock_guard<std::mutex> write_lock(write_mutex());
    err.clear();
    if (rid_out) rid_out->clear();
    if (root.empty()) { err = "kv-store root is empty"; return false; }
    if (!index.is_open()) { err = "kv-store index is not open"; return false; }
    if (tokens.empty()) { err = "kv-store snapshot has no tokens"; return false; }
    if (seg_tok == 0) seg_tok = segment_tokens_from_env();
    if (seg_tok == 0 || tokens.size() % seg_tok != 0) {
        err = "kv-store snapshot is not at a segment boundary";
        return false;
    }
    if (cap_bytes == 0) cap_bytes = cap_bytes_from_env();
    if (threads <= 0) threads = write_threads_from_env();
    const kv_codec::SegmentCodec codec;

    const size_t n_blocks = tokens.size() / seg_tok;
    std::vector<SegEntry> segs;
    std::vector<AuxEntry> aux;
    segs.reserve(blobs.size());
    struct Pending { std::string path; std::vector<uint8_t> payload; };
    std::vector<Pending> pending;
    std::unordered_set<std::string> inflight_segs, inflight_blobs;

    const uint32_t n_tok = (uint32_t) tokens.size();
    for (const auto& b : blobs) {
        if (b.block >= n_blocks) { err = "kv-store blob block index out of range"; return false; }
        const uint32_t cnt = (uint32_t) seg_tok;
        const bool is_aux = b.kind == kv_codec::Kind::Pics || b.kind == kv_codec::Kind::Tokens;
        // Pics/tokens are checkpoint-level metadata: their id is bound to the
        // whole token count, which is also what materialize() recomputes.
        const std::string h = codec.identity(ex, b.kind, is_aux ? n_tok : cnt, b.bytes);
        std::error_code ec;
        const std::string p = is_aux ? aux_path(root, aux_dir, {b.kind, h, 0})
                                     : seg_path(root, seg_dir, h);
        if (is_aux) {
            aux.push_back({b.kind, h, 8 + b.bytes.size() + kv_codec::kTrailerBytes});
            inflight_blobs.insert(kv_index::blob_key(kv_codec::kind_name(b.kind), h));
        } else {
            segs.push_back({b.kind, b.block, cnt, h, 8 + b.bytes.size() + kv_codec::kTrailerBytes});
            inflight_segs.insert(h);
        }
        if (!std::filesystem::exists(p, ec) || ec) pending.push_back({p, b.bytes});
    }
    // de-dup identical (kind,block,hash) shards from parallel workers writing
    // the same bytes is harmless: identity makes them byte-identical.

    const std::string rid = checkpoint_id(ex, tokens, pics, segs, aux);
    uint64_t reserve = checkpoint_reserve_bytes(ex, tokens, pics, segs, aux);
    for (const auto& s : segs) reserve += s.bytes;
    for (const auto& a : aux) reserve += a.bytes;
    if (!reserve_index_cap(index, cap_bytes, reserve, inflight_segs, inflight_blobs, holders, err))
        return false;

    // Parallel shard fan-out.  Each file is independent; worker failures are
    // recorded once and the save aborts before a checkpoint is written.
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    auto worker = [&]() {
        try {
            for (;;) {
                const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= pending.size() || failed.load(std::memory_order_relaxed)) return;
                const auto& job = pending[k];
                std::string perr;
                // Decide by the file extension: aux files carry .pics/.tokens, shards .seg.
                const std::string ext = std::filesystem::path(job.path).extension().string();
                const bool ok = (ext == ".seg") ? write_shard(job.path, job.payload, perr)
                                                : write_aux(job.path, job.payload, perr);
                if (!ok) {
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (first_err.empty()) first_err = perr;
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err.empty()) first_err = e.what();
            failed.store(true, std::memory_order_relaxed);
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err.empty()) first_err = "kv-store shard worker failed";
            failed.store(true, std::memory_order_relaxed);
        }
    };
    const int nthreads = std::max(1, std::min<int>(threads, (int) pending.size()));
    if (pending.empty() || nthreads == 1) worker();
    else {
        std::vector<std::thread> pool;
        pool.reserve((size_t) nthreads);
        try {
            for (int i = 0; i < nthreads; ++i) pool.emplace_back(worker);
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err.empty()) first_err = e.what();
            failed.store(true, std::memory_order_relaxed);
        }
        for (auto& t : pool) t.join();
    }
    if (failed.load()) { err = first_err.empty() ? "kv-store shard write failed" : first_err; return false; }

    std::vector<uint8_t> body;
    if (!serialize_ckpt(ex, tokens, pics, segs, aux, body)) { err = "kv-store checkpoint serialize failed"; return false; }
    const std::string cp = ckpt_path(root, rid);
    if (!atomic_write(cp, kv_codec::seal(std::move(body)), err)) return false;

    // Only after every byte is on disk do we touch the index.
    if (!upsert_index(index, root, rid, ex, tokens, segs, aux, cap_bytes, err)) return false;

    // A cap smaller than one snapshot can evict shards we just wrote.  Detect
    // that here instead of leaving an unrecoverable checkpoint behind.
    for (const auto& s : segs) {
        std::error_code ec;
        if (!std::filesystem::exists(seg_path(root, seg_dir, s.hash), ec) || ec) {
            err = "kv-store cap is smaller than the snapshot being written";
            std::error_code rc;
            std::filesystem::remove(cp, rc);
            return false;
        }
    }
    for (const auto& a : aux) {
        std::error_code ec;
        if (!std::filesystem::exists(aux_path(root, aux_dir, a), ec) || ec) {
            err = "kv-store cap is smaller than the snapshot being written";
            std::error_code rc;
            std::filesystem::remove(cp, rc);
            return false;
        }
    }
    if (rid_out) *rid_out = rid;
    return true;
}
// Append one new block to a parent checkpoint.  The parent's Lat/Pool shards
// for blocks before blobs[0].block are reused verbatim by content id; only the
// new block's shards and the checkpoint file are written.  This is the
// boundary-save fast path: the model gathers one 16K block instead of the
// whole conversation.  A missing parent/shard fails before any write; the
// caller may fall back to save().
inline bool save_append(const std::string& root,
                        const kv_codec::Hy4Expect& ex,
                        const std::vector<int32_t>& tokens,
                        const std::vector<Pic>& pics,
                        const Blobs& blobs,
                        const std::string& parent_rid,
                        kv_index::Db& index,
                        const std::string& seg_dir,
                        const std::string& aux_dir,
                        int threads,
                        std::string& err,
                        std::string* rid_out = nullptr,
                        size_t seg_tok = 0,
                        uint64_t cap_bytes = 0,
                        const kv_index::RamHolderLedger* holders = nullptr) {
    std::lock_guard<std::mutex> write_lock(write_mutex());
    (void) aux_dir;
    err.clear();
    if (rid_out) rid_out->clear();
    if (parent_rid.empty()) { err = "kv-store append needs a parent checkpoint"; return false; }
    if (root.empty() || !index.is_open()) { err = "kv-store root/index is not open"; return false; }
    if (seg_tok == 0) seg_tok = segment_tokens_from_env();
    if (seg_tok == 0 || tokens.empty() || tokens.size() % seg_tok != 0) {
        err = "kv-store snapshot is not at a segment boundary";
        return false;
    }
    if (cap_bytes == 0) cap_bytes = cap_bytes_from_env();
    if (threads <= 0) threads = write_threads_from_env();

    std::vector<uint8_t> file, body;
    if (!read_file(ckpt_path(root, parent_rid), file, err)) return false;
    if (!unseal(file, body, err)) { err = "parent " + parent_rid + ": " + err; return false; }
    uint32_t fmt = 0;
    std::string identity;
    std::vector<int32_t> ptokens;
    std::vector<Pic> ppics;
    std::vector<SegEntry> psegs;
    std::vector<AuxEntry> paux;
    if (!parse_ckpt(body, fmt, identity, ptokens, ppics, psegs, paux, err)) return false;
    if (fmt != ex.format_version || identity != ex.identity) {
        err = "parent checkpoint belongs to a different engine";
        return false;
    }
    if (ptokens.size() >= tokens.size() ||
        !std::equal(ptokens.begin(), ptokens.end(), tokens.begin())) {
        err = "parent tokens are not a strict prefix of the new checkpoint (parent=" +
              std::to_string(ptokens.size()) + " new=" + std::to_string(tokens.size()) + ")";
        return false;
    }
    if (ptokens.size() % seg_tok != 0) { err = "parent is not block aligned"; return false; }

    if (blobs.empty()) { err = "kv-store append has no new blobs"; return false; }
    const uint32_t nb = blobs[0].block;
    for (const auto& b : blobs)
        if (b.block != nb) { err = "kv-store append mixes block numbers"; return false; }
    if ((size_t) nb * seg_tok != ptokens.size() ||
        (size_t) (nb + 1) * seg_tok != tokens.size()) {
        err = "kv-store append block does not follow the parent";
        return false;
    }

    std::vector<SegEntry> segs;
    segs.reserve(psegs.size() + blobs.size());
    std::unordered_set<std::string> old_hashes;
    for (const auto& s : psegs) {
        if (s.block >= nb) continue;
        if (s.kind != kv_codec::Kind::Lat && s.kind != kv_codec::Kind::Pool) continue;
        segs.push_back(s);
        old_hashes.insert(s.hash);
    }
    if (segs.size() != (size_t) nb * 2) {
        err = "parent checkpoint is missing block references";
        return false;
    }

    const kv_codec::SegmentCodec codec;
    struct Pending { std::string path; std::vector<uint8_t> payload; };
    std::vector<Pending> pending;
    std::unordered_set<std::string> inflight_segs;
    std::error_code ec;
    for (const auto& s : segs) {
        inflight_segs.insert(s.hash);
        if (!std::filesystem::exists(seg_path(root, seg_dir, s.hash), ec) || ec) {
            err = "parent shard " + s.hash + " is missing";
            return false;
        }
    }
    for (const auto& b : blobs) {
        if (b.kind == kv_codec::Kind::Pics || b.kind == kv_codec::Kind::Tokens) {
            err = "kv-store append expects block payloads, not metadata";
            return false;
        }
        const uint32_t cnt = (uint32_t) seg_tok;
        const std::string h = codec.identity(ex, b.kind, cnt, b.bytes);
        segs.push_back({b.kind, nb, cnt, h, 8 + b.bytes.size() + kv_codec::kTrailerBytes});
        inflight_segs.insert(h);
        const std::string p = seg_path(root, seg_dir, h);
        if (!std::filesystem::exists(p, ec) || ec) pending.push_back({p, b.bytes});
    }
    // Hy4 writes tokens/pics inline in the checkpoint body; no aux blobs exist
    // today.  If one is ever added, append must merge the parent's aux refs.
    const std::vector<AuxEntry> aux;
    const std::unordered_set<std::string> inflight_blobs;
    const std::string rid = checkpoint_id(ex, tokens, pics, segs, aux);
    uint64_t reserve = checkpoint_reserve_bytes(ex, tokens, pics, segs, aux);
    for (const auto& s : segs)
        if (!old_hashes.count(s.hash)) reserve += s.bytes;
    if (!reserve_index_cap(index, cap_bytes, reserve, inflight_segs, inflight_blobs, holders, err,
                           parent_rid))
        return false;

    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    auto worker = [&]() {
        try {
            for (;;) {
                const size_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= pending.size() || failed.load(std::memory_order_relaxed)) return;
                std::string perr;
                if (!write_shard(pending[k].path, pending[k].payload, perr)) {
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (first_err.empty()) first_err = perr;
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err.empty()) first_err = e.what();
            failed.store(true, std::memory_order_relaxed);
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err.empty()) first_err = "kv-store shard worker failed";
            failed.store(true, std::memory_order_relaxed);
        }
    };
    const int nthreads = std::max(1, std::min<int>(threads, (int) pending.size()));
    if (pending.empty() || nthreads == 1) worker();
    else {
        std::vector<std::thread> pool;
        pool.reserve((size_t) nthreads);
        try {
            for (int i = 0; i < nthreads; ++i) pool.emplace_back(worker);
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err.empty()) first_err = e.what();
            failed.store(true, std::memory_order_relaxed);
        }
        for (auto& t : pool) t.join();
    }
    if (failed.load()) { err = first_err.empty() ? "kv-store shard write failed" : first_err; return false; }

    std::vector<uint8_t> out;
    if (!serialize_ckpt(ex, tokens, pics, segs, aux, out)) { err = "kv-store checkpoint serialize failed"; return false; }
    const std::string cp = ckpt_path(root, rid);
    if (!atomic_write(cp, kv_codec::seal(std::move(out)), err)) return false;
    if (!upsert_index(index, root, rid, ex, tokens, segs, aux, cap_bytes, err)) return false;
    for (const auto& s : segs) {
        std::error_code sec;
        if (!std::filesystem::exists(seg_path(root, seg_dir, s.hash), sec) || sec) {
            err = "kv-store cap is smaller than the snapshot being written";
            std::error_code rc;
            std::filesystem::remove(cp, rc);
            return false;
        }
    }
    if (rid_out) *rid_out = rid;
    return true;
}



// Checkpoint-only variant for a RAM cold flush: the shards already exist on
// disk; this writes/upserts just the ckpt metadata and its refs, with the same
// reserve/protect discipline.  It never rewrites any payload.
inline bool save_checkpoint_refs(const std::string& root,
                                 const kv_codec::Hy4Expect& ex,
                                 const std::vector<int32_t>& tokens,
                                 const std::vector<Pic>& pics,
                                 const std::vector<SegEntry>& segs,
                                 const std::vector<AuxEntry>& aux,
                                 kv_index::Db& index,
                                 std::string& err,
                                 std::string* rid_out = nullptr,
                                 size_t seg_tok = 0,
                                 uint64_t cap_bytes = 0,
                                 const std::string& seg_dir = "segments",
                                 const std::string& aux_dir = "aux",
                                 const kv_index::RamHolderLedger* holders = nullptr) {
    std::lock_guard<std::mutex> write_lock(write_mutex());
    err.clear();
    if (rid_out) rid_out->clear();
    if (root.empty() || !index.is_open()) { err = "kv-store root/index not ready"; return false; }
    if (tokens.empty()) { err = "kv-store snapshot has no tokens"; return false; }
    if (seg_tok == 0) seg_tok = segment_tokens_from_env();
    if (seg_tok == 0 || tokens.size() % seg_tok != 0) {
        err = "kv-store checkpoint is not at a segment boundary";
        return false;
    }
    if (cap_bytes == 0) cap_bytes = cap_bytes_from_env();

    std::unordered_set<std::string> inflight_segs, inflight_blobs;
    uint64_t reserve = checkpoint_reserve_bytes(ex, tokens, pics, segs, aux);
    for (const auto& s : segs) {
        std::error_code ec;
        if (s.hash.size() != 32 || !std::filesystem::exists(seg_path(root, seg_dir, s.hash), ec) || ec) {
            err = "kv-store checkpoint refs a missing block " + s.hash;
            return false;
        }
        inflight_segs.insert(s.hash);
        reserve += s.bytes;
    }
    for (const auto& a : aux) {
        std::error_code ec;
        if (a.hash.size() != 32 || !std::filesystem::exists(aux_path(root, aux_dir, a), ec) || ec) {
            err = "kv-store checkpoint refs a missing aux blob " + a.hash;
            return false;
        }
        inflight_blobs.insert(kv_index::blob_key(kv_codec::kind_name(a.kind), a.hash));
        reserve += a.bytes;
    }
    if (!reserve_index_cap(index, cap_bytes, reserve, inflight_segs, inflight_blobs, holders, err))
        return false;

    const std::string rid = checkpoint_id(ex, tokens, pics, segs, aux);
    const std::string cp = ckpt_path(root, rid);
    const bool existed = std::filesystem::exists(cp);
    std::vector<uint8_t> body;
    if (!serialize_ckpt(ex, tokens, pics, segs, aux, body)) { err = "kv-store checkpoint serialize failed"; return false; }
    if (!atomic_write(cp, kv_codec::seal(std::move(body)), err)) return false;
    if (!upsert_index(index, root, rid, ex, tokens, segs, aux, cap_bytes, err)) {
        if (!existed) { std::error_code rc; std::filesystem::remove(cp, rc); }
        return false;
    }
    for (const auto& s : segs) {
        std::error_code ec;
        if (!std::filesystem::exists(seg_path(root, seg_dir, s.hash), ec) || ec) {
            err = "kv-store checkpoint refs were evicted by the cap";
            if (!existed) { std::error_code rc; std::filesystem::remove(cp, rc); }
            return false;
        }
    }
    if (rid_out) *rid_out = rid;
    return true;
}

// ---- opt-in RAM read-cache for materialize() --------------------------------
//
// MAYA_HY4_KV_RAM_GB: keep the shard payloads a restore reads in host RAM, keyed by content
// id, so a cross-slot / next-round restore is served from RAM instead of re-reading the disk.
// The disk (index.db + .seg + .ckpt) stays the authority; this is a pure accelerator and holds
// nothing a restart must preserve.  A hit skips both the disk read and the re-hash (the payload
// was verified before it was cached).  Content ids make identical 16K shards shared by many
// checkpoints occupy one entry, so the pool grows with the *distinct* prefix bytes, not
// N x full-snapshot.  0 = off: materialize() returns the same bytes as the old path
// (the only extra cost is an uncontended lock + an empty-map find per shard).
class RamSegCache {
public:
    static RamSegCache& instance() {
        static RamSegCache c;
        return c;
    }
    bool enabled() const { return cap_ != 0; }
    bool get(const std::string& h, std::vector<uint8_t>& out) {
        std::lock_guard<std::mutex> g(mu_);
        auto it = map_.find(h);
        if (it == map_.end()) { ++miss_; return false; }
        out = it->second.payload;
        ++hit_;
        lru_.splice(lru_.begin(), lru_, it->second.pos);
        return true;
    }
    void put(const std::string& h, const std::vector<uint8_t>& payload) {
        std::lock_guard<std::mutex> g(mu_);
        if (cap_ == 0 || payload.size() > cap_) return;
        auto it = map_.find(h);
        if (it != map_.end()) { lru_.splice(lru_.begin(), lru_, it->second.pos); return; }
        Entry e;
        e.payload = payload;
        e.bytes = payload.size() + h.size();
        auto ins = map_.emplace(h, std::move(e));
        if (!ins.second) return;                    // (another put stored it meanwhile - keep the first)
        lru_.push_front(h);
        ins.first->second.pos = lru_.begin();
        used_ += ins.first->second.bytes;           // account only after the insert landed (bad_alloc-safe)
        trim_locked();
    }
    void stats(uint64_t& hit, uint64_t& miss, size_t& bytes, size_t& entries) {
        std::lock_guard<std::mutex> g(mu_);
        hit = hit_; miss = miss_; bytes = used_; entries = map_.size();
    }
private:
    RamSegCache() {
        if (const char* v = std::getenv("MAYA_HY4_KV_RAM_GB")) {
            char* end = nullptr;
            const long g = std::strtol(v, &end, 10);
            if (end != v && g > 0) {
                cap_ = (size_t) g << 30;
                std::fprintf(stderr, "INFO kv ram-cache: %ld G (materialize host-RAM read-cache, content-id keyed, LRU)\n", g);
            }
        }
    }
    struct Entry {
        std::vector<uint8_t> payload;
        std::list<std::string>::iterator pos;
        size_t bytes = 0;
    };
    void trim_locked() {
        while (used_ > cap_ && !lru_.empty()) {
            const std::string h = lru_.back();
            lru_.pop_back();
            auto it = map_.find(h);
            if (it != map_.end()) { used_ -= it->second.bytes; map_.erase(it); }
        }
    }
    mutable std::mutex mu_;
    size_t cap_ = 0;         // 0 = off
    size_t used_ = 0;
    uint64_t hit_ = 0, miss_ = 0;
    std::unordered_map<std::string, Entry> map_;
    std::list<std::string> lru_;   // front = most recently used
};

// Process-local catalog cache.  The SQLite count/max stamp changes on insert,
// delete and expire but NOT on touch() (which only refreshes last_used), so a
// hit can reuse the already-parsed checkpoint headers instead of re-opening
// every .ckpt on every request.  External edits that keep the stamp unchanged
// still require a restart - same limitation as the index writer's long connection.
struct CatalogCache {
    std::mutex mu;
    std::string root;
    std::string stamp;
    std::vector<CatalogEntry> entries;
    bool valid = false;
};
inline CatalogCache& catalog_cache() {
    static CatalogCache c;
    return c;
}

// Identity of <root>/index.db: (device, inode).  SQLite connections hold an
// open file handle, so unlink+recreate of the DB (an external cache clear) keeps
// a long-lived Db pointing at the orphaned inode.  Remembering the identity at
// open time lets readers and the boundary writer detect that and reopen.
// Returns 0 when the file is absent or stat fails.
inline std::uint64_t index_db_identity(const std::string& root) {
    if (root.empty()) return 0;
    const std::string p = (std::filesystem::path(root) / "index.db").string();
    struct stat st;
    if (::stat(p.c_str(), &st) != 0) return 0;
    return (static_cast<std::uint64_t>(static_cast<unsigned long long>(st.st_dev)) << 32) |
           static_cast<std::uint64_t>(static_cast<unsigned long long>(st.st_ino) & 0xffffffffULL);
}

// One process-local connection reused by load_catalog() and touch_catalog().
// CONTRACT: both are called only from the single admit thread (serve /
// multi-serve choose one main loop; kv_store_restore's fallback is unreachable
// because callers pass a catalog).  The mutex guards open/reopen; the returned
// Db must likewise be used on that one admit thread only - do not call these
// helpers from the BoundaryWriter worker or any other thread.  If the DB's
// identity changes (external clear) or the root differs, it is reopened, so a
// recreated index.db self-heals without a restart.
struct SharedCatalogDb {
    std::mutex mu;
    kv_index::Db db;
    std::string root;
    std::uint64_t identity = 0;
};
inline SharedCatalogDb& shared_catalog_db() {
    static SharedCatalogDb s;
    return s;
}
// Returns the shared connection for `root`, reopening when needed.  `err` is
// filled on open failure; nullptr means the DB is unavailable.
inline kv_index::Db* shared_catalog_conn(const std::string& root, std::string& err) {
    auto& s = shared_catalog_db();
    std::lock_guard<std::mutex> lk(s.mu);
    const std::uint64_t id = index_db_identity(root);
    if (!id) { err = "index.db missing"; return nullptr; }
    if (s.db.is_open() && s.root == root && s.identity == id) return &s.db;
    if (!s.db.open(root, err)) return nullptr;
    s.root = root;
    s.identity = id;
    return &s.db;
}

inline bool catalog_stamp_from(kv_index::Db& idx, std::string& stamp, std::string& err) {
    sqlite3_stmt* st = nullptr;
    if (!idx.prepare_stmt("SELECT COUNT(*), COALESCE(MAX(created_ms),0), COALESCE(MAX(rid),'') "
                          "FROM kv_ckpt", &st, err)) return false;
    std::string s;
    if (sqlite3_step(st) == SQLITE_ROW) {
        s = std::to_string((uint64_t) sqlite3_column_int64(st, 0)) + ":" +
            std::to_string((uint64_t) sqlite3_column_int64(st, 1)) + ":" +
            (sqlite3_column_type(st, 2) == SQLITE_NULL ? std::string() :
             std::string((const char*) sqlite3_column_text(st, 2)));
    } else {
        err = "catalog stamp query failed";
        sqlite3_finalize(st);
        return false;
    }
    sqlite3_finalize(st);
    stamp = std::move(s);
    return true;
}

// ---- catalog / materialize -------------------------------------------------

// Startup catalog: index.db + ckpt headers only.  No payload is read and no
// file is created.  A missing index.db means "everything is obsolete"; we do
// NOT rebuild it from .ckpt files.
inline bool load_catalog(const std::string& root, std::vector<CatalogEntry>& out,
                         std::vector<std::string>* logs = nullptr) {
    out.clear();
    if (root.empty()) return false;
    // Reuse the process-local connection.  Unlike per-call open() this keeps a
    // single handle (no repeated PRAGMA/schema setup), and self-heals if the DB
    // was unlinked/recreated between requests (see shared_catalog_conn).
    std::string ierr;
    kv_index::Db* idxp = shared_catalog_conn(root, ierr);
    if (!idxp) {
        if (logs) logs->push_back("hy4 kv-store: index.db unavailable (" + ierr + ")");
        return false;
    }
    kv_index::Db& idx = *idxp;
    std::string stamp, serr;
    if (!catalog_stamp_from(idx, stamp, serr)) {
        if (logs) logs->push_back("hy4 kv-store: index.db unavailable (" + serr + ")");
        return false;
    }
    auto& cache = catalog_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        if (cache.valid && cache.root == root && cache.stamp == stamp) {
            out = cache.entries;
            return !out.empty();
        }
    }
    std::vector<std::string> rids;
    if (!idx.list_rids(rids, ierr) || rids.empty()) {
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.valid = true; cache.root = root; cache.stamp = stamp; cache.entries.clear();
        return false;
    }
    std::vector<CatalogEntry> built;
    built.reserve(rids.size());
    for (const auto& rid : rids) {
        std::vector<uint8_t> file, body;
        std::string err;
        if (!read_file(ckpt_path(root, rid), file, err) || !unseal(file, body, err)) {
            if (logs) logs->push_back("hy4 kv-store: skip ckpt " + rid + " (" + err + ")");
            continue;
        }
        uint32_t fmt = 0; std::string identity;
        std::vector<int32_t> tokens; std::vector<Pic> pics;
        std::vector<SegEntry> segs; std::vector<AuxEntry> aux;
        if (!parse_ckpt(body, fmt, identity, tokens, pics, segs, aux, err) || tokens.empty()) {
            if (logs) logs->push_back("hy4 kv-store: skip ckpt " + rid + " (" + err + ")");
            continue;
        }
        built.push_back({rid, (uint32_t) tokens.size(), std::move(tokens), std::move(pics), fmt,
                         std::move(identity)});
    }
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.valid = true; cache.root = root; cache.stamp = stamp; cache.entries = built;
    }
    out = std::move(built);
    return !out.empty();
}

// Refresh last_used of every checkpoint whose token prefix is covered by `req`
// (ancestors included, descendants not) after a disk hit.  Cheap: the prefix
// compare and the updates run inside SQLite; no token blobs are loaded into C++.
// On by default when the KV store is on; MAYA_HY4_KV_TOUCH=0 disables it (byte-level fallback).
inline bool touch_catalog(const std::string& root, const int32_t* req, size_t n,
                          std::vector<std::string>* logs = nullptr) {
    if (root.empty() || n == 0 || !req) return true;
    if (const char* e = std::getenv("MAYA_HY4_KV_TOUCH"))
        if (std::atoi(e) == 0) return true;
    try {
        std::string ierr;
        kv_index::Db* idxp = shared_catalog_conn(root, ierr);
        if (!idxp) {
            if (logs) logs->push_back("hy4 kv-store: touch: index unavailable (" + ierr + ")");
            return false;
        }
        kv_index::Db& idx = *idxp;
        std::string terr;
        size_t touched = 0;
        const uint64_t stamp = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        if (!idx.touch(std::vector<int32_t>(req, req + n), stamp, &touched, terr)) {
            if (logs) logs->push_back("hy4 kv-store: touch: " + terr);
            return false;
        }
        if (logs) logs->push_back("hy4 kv-store: touched " + std::to_string(touched) + " checkpoints");
        return true;
    } catch (const std::exception& e) {
        if (logs) logs->push_back(std::string("hy4 kv-store: touch exception: ") + e.what());
        return false;
    } catch (...) {
        if (logs) logs->push_back("hy4 kv-store: touch unknown exception");
        return false;
    }
}


// Read one catalog entry's payload.  A shard is verified when it is first read:
// by its XXH3 trailer and by recomputing its content id from the bytes (so a
// re-sealed but altered shard is caught).  A shard served from the RAM cache was
// already verified when it was cached, so a hit skips the re-verify - the disk
// stays the authority (a corrupt-on-disk shard is caught on the first miss).  A
// bad shard/blob expires the whole checkpoint chain in SQLite (ancestors stay
// valid) and fails the read.
inline bool materialize(const std::string& root,
                        const kv_codec::Hy4Expect& ex,
                        const std::string& rid,
                        kv_index::Db& index,
                        Materialized& out,
                        std::string& err,
                        const std::string& seg_dir = "segments",
                        const std::string& aux_dir = "aux",
                        const kv_index::RamHolderLedger* holders = nullptr) {
    std::lock_guard<std::mutex> write_lock(write_mutex());
    err.clear();
    out = Materialized{};
    if (root.empty() || rid.empty()) { err = "kv-store catalog entry has no rid"; return false; }
    std::vector<uint8_t> file, body;
    if (!read_file(ckpt_path(root, rid), file, err) || !unseal(file, body, err)) {
        err = "kv-store checkpoint " + rid + ": " + err;
        return false;
    }
    uint32_t fmt = 0; std::string identity;
    std::vector<Pic> pics; std::vector<SegEntry> segs; std::vector<AuxEntry> aux;
    if (!parse_ckpt(body, fmt, identity, out.tokens, pics, segs, aux, err) || out.tokens.empty()) {
        err = "kv-store checkpoint " + rid + ": " + err;
        return false;
    }
    (void) fmt; (void) identity;
    out.rid = rid;
    out.pics = std::move(pics);
    const kv_codec::SegmentCodec codec;

    auto expire_seg = [&](const std::string& h) {
        std::string ierr;
        if (!index.expire_block(h, ierr, holders) && !ierr.empty())
            err += "; expire_block: " + ierr;
    };
    auto expire_aux = [&](const AuxEntry& a) {
        std::string ierr;
        if (!index.expire_blob(kv_codec::kind_name(a.kind), a.hash, ierr, holders) && !ierr.empty())
            err += "; expire_blob: " + ierr;
    };

    RamSegCache& ram = RamSegCache::instance();
    for (const auto& s : segs) {
        std::vector<uint8_t> payload;
        if (!ram.get(s.hash, payload)) {
            std::string perr;
            if (!read_shard(seg_path(root, seg_dir, s.hash), payload, perr) ||
                codec.identity(ex, s.kind, s.n_tokens, payload) != s.hash) {
                err = "kv-store block " + s.hash + ": " + (perr.empty() ? "content id mismatch" : perr);
                expire_seg(s.hash);
                return false;
            }
            ram.put(s.hash, payload);
        }
        out.blobs.push_back({s.kind, s.block, std::move(payload)});
    }
    for (const auto& a : aux) {
        std::vector<uint8_t> payload;
        std::string perr;
        if (!read_aux(aux_path(root, aux_dir, a), payload, perr) ||
            codec.identity(ex, a.kind, (uint32_t) out.tokens.size(), payload) != a.hash) {
            err = "kv-store aux " + a.hash + ": " + (perr.empty() ? "content id mismatch" : perr);
            expire_aux(a);
            return false;
        }
        out.aux.push_back({a, std::move(payload)});
    }
    return true;
}

}  // namespace hy4::kv_store
