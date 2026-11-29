// include/maya/core/slot_pieces.hpp - kept conversations that share a start store it once.
//
// A kept conversation (a slot) is one buffer with its whole state from token 0, and a newer one replaces an older
// one in the folder only when it continues it exactly.  Every branch - a fork, a retried message, a side request, a
// turn that goes back to a checkpoint - is another whole file, most of it the bytes of the one it left.  This store
// writes a buffer in pieces instead.  The caller says which byte ranges of the buffer are a piece (what never changes
// once it is written: a model's rows of a run of positions, a checkpoint); each piece is a file of its own, named by
// the hash of its bytes and written once however many slots hold it; the slot's own file keeps the rest.  Reading puts
// the buffer together again byte for byte, so what the model loads is what it saved.
//
// Files, in the slots' folder: slot-<16 hex>-<bytes>.piece - kPieceMagic, a piece's bytes (its ranges in order), the
// magic again; the 16 hex digits are piece_hash() of the piece's bytes (FNV-1a 64), <bytes> their count.  It is
// written under a .tmp name and renamed, and only when no whole file of that name is there (its size, and the magic
// at both ends).  The slot's file is the buffer without its pieces' bytes: with no pieces it is the whole buffer, the
// file a slot was before this store.  The piece list (name and ranges) is the caller's to keep beside it (maya-ds4:
// the slot's .meta).
//
// A piece stays while a slot lists it: list() / write() count a slot's pieces, drop() takes them away and removes the
// file of a piece no slot lists any more.  (A list need not be a file slot's: maya-ds4's slot in RAM that supersedes
// one in the folder keeps that one's list until it is written itself, so what the two share is not removed and
// written again.)  bytes() is every listed piece's file size, once - what the pieces add to the folder.  sweep(), at
// start once every kept slot is listed, removes the piece files no slot lists and the .tmp of an interrupted write.
//
// What is checked is what a slot file's own magics and counts check: every file's size, and a piece's magic at both
// ends, so a piece whose bytes never reached the disk (a power loss that left a file of the right size) is not a
// piece - a slot that lists it does not read (the caller drops it and reads its prompt again, as it does for a
// damaged slot file), and the next slot with those bytes writes it again.  At start a slot that lists a piece which
// is not there with its size is no slot (missing(): the caller removes it, as it removes one whose own file is not
// of its size), so the pieces listed are the pieces the folder holds.  The bytes between the magics are not
// hashed again on reading: a whole piece is trusted by its name.
//
// Plain C++17 (std::filesystem), no CUDA, knows nothing of a model.  tests/slot_pieces_test.cpp tests it with fake
// buffers; src/ds4/ds4_slot_pieces.hpp says where a DeepSeek slot's pieces are.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace maya::core {

/// Byte ranges of a buffer: (offset, bytes) each.
using PieceRanges = std::vector<std::pair<uint64_t, uint64_t>>;

constexpr uint64_t kPieceMagic = 0x434549504159414dull;   // "MAYAPIEC" (little endian): a piece file's ends
constexpr uint64_t kPieceEnds = 16;                       // ... their bytes: what a piece file holds besides the piece

/// A piece of a buffer: where its bytes are, and - once written - their hash and count, which name its file.
struct Piece {
    uint64_t hash = 0, bytes = 0;
    PieceRanges at;
};

/// FNV-1a 64 (the repo's hash: fnv1a64, hash_tokens); `h` continues an earlier call's.
inline uint64_t piece_hash(const uint8_t* p, uint64_t n, uint64_t h = 1469598103934665603ull) {
    for (uint64_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
/// "slot-<16 hex digits>-<bytes>.piece".
inline std::string piece_name(const Piece& p) {
    char s[64];
    std::snprintf(s, sizeof s, "slot-%016llx-%llu.piece", (unsigned long long) p.hash, (unsigned long long) p.bytes);
    return s;
}
/// Whether a file of the folder is this store's (a piece, or the .tmp of one): not a slot's, nor a leftover of one.
inline bool is_piece_file(const std::string& fn) {
    const auto ends = [&](const char* e) {
        const size_t n = std::char_traits<char>::length(e);
        return fn.size() > n && fn.compare(fn.size() - n, n, e) == 0;
    };
    return fn.rfind("slot-", 0) == 0 && (ends(".piece") || ends(".piece.tmp"));
}
/// What a buffer of `bytes` keeps once its pieces are taken out: the ranges between them, in order.  false: this is
/// not a piece list of such a buffer (a range is empty or leaves the buffer, or two overlap).
inline bool piece_rest(uint64_t bytes, const std::vector<Piece>& pieces, PieceRanges& rest) {
    PieceRanges all;
    for (const Piece& p : pieces) {
        for (const auto& r : p.at)
            if (r.second == 0 || r.first > bytes || r.second > bytes - r.first) return false;
        all.insert(all.end(), p.at.begin(), p.at.end());
    }
    std::sort(all.begin(), all.end());
    rest.clear();
    uint64_t off = 0;
    for (const auto& r : all) {
        if (r.first < off) return false;
        if (r.first > off) rest.push_back({off, r.first - off});
        off = r.first + r.second;
    }
    if (off < bytes) rest.push_back({off, bytes - off});
    return true;
}
/// The size of a slot's own file (piece_rest's bytes); 0: not a piece list of such a buffer.
inline uint64_t piece_rest_bytes(uint64_t bytes, const std::vector<Piece>& pieces) {
    PieceRanges rest;
    if (!piece_rest(bytes, pieces, rest)) return 0;
    uint64_t n = 0;
    for (const auto& r : rest) n += r.second;
    return n;
}

class PieceStore {
public:
    /// The folder the pieces are in (the slots' own).  Nothing is listed yet.
    void open(const std::filesystem::path& dir) {
        dir_ = dir;
        listed_.clear();
        bytes_ = 0;
    }
    /// A buffer into the folder: each piece (`at`: its ranges; `hash` and `bytes` are set here) into its file unless
    /// that is there whole already, the rest into `path` - and the pieces are listed.  Ranges that are not a piece
    /// list of this buffer (piece_rest) are no pieces: the buffer is written whole and `pieces` comes back empty.
    /// false: something could not be written; `path` is not there and nothing of this buffer stays listed.
    bool write(const std::string& path, const uint8_t* data, uint64_t bytes, std::vector<Piece>& pieces) {
        for (Piece& p : pieces) {
            p.hash = piece_hash(nullptr, 0);
            p.bytes = 0;
            for (const auto& r : p.at) p.bytes += r.second;
        }
        PieceRanges rest;
        if (!piece_rest(bytes, pieces, rest)) {
            pieces.clear();
            rest = {{0, bytes}};
        }
        size_t done = 0;
        for (; done < pieces.size(); ++done) {
            Piece& p = pieces[done];
            for (const auto& r : p.at) p.hash = piece_hash(data + r.first, r.second, p.hash);
            const std::string file = (dir_ / piece_name(p)).string();
            if (!whole(file, p.bytes) && !put(file, data, p.at, kPieceMagic)) break;
            add(p);
        }
        if (done == pieces.size() && put(path, data, rest, 0)) return true;
        drop(std::vector<Piece>(pieces.begin(), pieces.begin() + (std::ptrdiff_t) done));
        return false;
    }
    /// The buffer of `bytes` back from `path` and its pieces, as write() took it.  false and `err`: the file or a
    /// piece is missing, not of its size or (a piece) without its magic at both ends, or the list is not this
    /// buffer's.  Every size is looked at before `out` is given its room.
    bool read(const std::string& path, uint64_t bytes, const std::vector<Piece>& pieces, std::vector<uint8_t>& out,
              std::string& err) const {
        PieceRanges rest;
        if (!piece_rest(bytes, pieces, rest)) {
            err = path + "'s pieces are not its buffer's";
            return false;
        }
        uint64_t rest_bytes = 0;
        for (const auto& r : rest) rest_bytes += r.second;
        if (!sized(path, rest_bytes, 0)) {
            err = "cannot read " + path + " whole";
            return false;
        }
        if (const Piece* p = missing(pieces)) {
            err = "cannot read " + piece_name(*p) + " whole (a piece of " + path + ")";
            return false;
        }
        out.resize((size_t) bytes);
        if (!get(path, out.data(), rest, 0)) {
            err = "cannot read " + path + " whole";
            return false;
        }
        for (const Piece& p : pieces)
            if (!get((dir_ / piece_name(p)).string(), out.data(), p.at, kPieceMagic)) {
                err = "cannot read " + piece_name(p) + " whole (a piece of " + path + ")";
                return false;
            }
        return true;
    }
    /// The first of `pieces` whose file is not there with its size (null: every one is).  A slot that lists it cannot
    /// be read, and what it lists is not what the folder holds: at start such a slot is not kept (list() counts a
    /// piece's bytes from its list, so only pieces that are there may be listed).
    const Piece* missing(const std::vector<Piece>& pieces) const {
        for (const Piece& p : pieces)
            if (!sized((dir_ / piece_name(p)).string(), p.bytes, kPieceEnds)) return &p;
        return nullptr;
    }
    /// A slot of the folder lists these pieces (one found at start; write() lists its own).
    void list(const std::vector<Piece>& pieces) {
        for (const Piece& p : pieces) add(p);
    }
    /// A slot of the folder is gone: its pieces are listed once less, and a piece no slot lists is removed.
    void drop(const std::vector<Piece>& pieces) {
        for (const Piece& p : pieces) {
            const auto it = listed_.find(piece_name(p));
            if (it == listed_.end() || --it->second > 0) continue;
            std::error_code ec;
            std::filesystem::remove(dir_ / it->first, ec);
            listed_.erase(it);
            bytes_ -= p.bytes + kPieceEnds;
        }
    }
    /// At start, once every kept slot's pieces are listed: the piece files no slot lists, and the .tmp an
    /// interrupted write left, are removed.  How many.
    size_t sweep() {
        size_t n = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            const std::string fn = de.path().filename().string();
            if (!is_piece_file(fn) || listed_.count(fn) != 0) continue;
            std::filesystem::remove(de.path(), ec);
            ++n;
        }
        return n;
    }
    /// The listed pieces' files' bytes, each piece once.
    uint64_t bytes() const { return bytes_; }

private:
    void add(const Piece& p) {
        if (listed_[piece_name(p)]++ == 0) bytes_ += p.bytes + kPieceEnds;
    }
    // `file` is there and holds `bytes` and `ends` more (no sum of the two: a list may claim any count)
    static bool sized(const std::string& file, uint64_t bytes, uint64_t ends) {
        std::error_code ec;
        const uint64_t n = (uint64_t) std::filesystem::file_size(file, ec);
        return !ec && n >= ends && n - ends == bytes;
    }
    // a piece's file is there whole: its size, and the magic at both ends
    static bool whole(const std::string& file, uint64_t bytes) {
        if (!sized(file, bytes, kPieceEnds)) return false;
        std::ifstream f(file, std::ios::binary);
        uint64_t m0 = 0, m1 = 0;
        f.read((char*) &m0, 8);
        f.seekg(-8, std::ios::end);
        f.read((char*) &m1, 8);
        return f && m0 == kPieceMagic && m1 == kPieceMagic;
    }
    // `at` of `data` into `file`, between `magic` and `magic` when there is one, under a .tmp name first
    static bool put(const std::string& file, const uint8_t* data, const PieceRanges& at, uint64_t magic) {
        std::error_code ec;
        {
            std::ofstream f(file + ".tmp", std::ios::binary | std::ios::trunc);
            if (magic != 0) f.write((const char*) &magic, 8);
            for (const auto& r : at) f.write((const char*) data + r.first, (std::streamsize) r.second);
            if (magic != 0) f.write((const char*) &magic, 8);
            f.flush();
            if (!f) ec = std::make_error_code(std::errc::io_error);
        }
        if (!ec) std::filesystem::rename(file + ".tmp", file, ec);
        if (!ec) return true;
        std::error_code ec2;
        std::filesystem::remove(file + ".tmp", ec2);
        return false;
    }
    // `file` (its size is the caller's to check) into `at` of `data`: all of it, between `magic` and `magic` when
    // there is one
    static bool get(const std::string& file, uint8_t* data, const PieceRanges& at, uint64_t magic) {
        std::ifstream f(file, std::ios::binary);
        uint64_t m0 = magic, m1 = magic;
        if (magic != 0) f.read((char*) &m0, 8);
        for (const auto& r : at) f.read((char*) data + r.first, (std::streamsize) r.second);
        if (magic != 0) f.read((char*) &m1, 8);
        return f && m0 == magic && m1 == magic;
    }

    std::filesystem::path dir_;
    std::map<std::string, uint64_t> listed_;   // a piece's file name -> the slots that list it
    uint64_t bytes_ = 0;
};

}  // namespace maya::core
