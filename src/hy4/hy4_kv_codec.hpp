// src/hy4/hy4_kv_codec.hpp - Hy4 KV-store identity / reserve / verify skeleton.
//
// CPU-only, header-only, no GPU dependency.  This is the foundation stage: the
// identity and file-integrity pieces are implemented; pack/unpack stay TODO
// because their inputs are the four Hy4 payload families (lat / pool / ivg /
// hring) and the layer views of hy4_model.cu, which the store layer will wire
// later.  Nothing here is included by the engine yet.
//
// Hash口径: XXH_INLINE_ALL embeds <xxhash.h> (system header); identity is two
// seeded XXH3-64 digests concatenated into 32 hex chars (128 bits), exactly the
// structure of ling_kv_store.hpp's content_segment_id.  The segment-file
// checksum is XXH3-128 (never FNV-1a).
#pragma once

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace hy4::kv_codec {

// The blob kinds referenced by a checkpoint.  Segment payloads always live in
// kv_seg; aux blobs (kv_blob / kv_ckpt_blob) use these names as their `kind`.
enum class Kind : uint8_t {
    Lat = 0,    // indexed-layer latent row: normed kv_cmpr + rotated k_pe
    Pool = 1,   // indexer pooled keys, [n/ix_kpool][ix_dim] * pool_b
    Ivg = 2,    // indexer value|gate ring rows, [keep][2*ix_dim] * pool_b
    Hring = 3,  // head / MTP first-input state, one [1][n_embd] float row
    Pics = 4,   // checkpoint picture fingerprints (start, FNV-1a hash)
    Tokens = 5, // checkpoint int32 token sequence
};

inline const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Lat:    return "lat";
        case Kind::Pool:   return "pool";
        case Kind::Ivg:    return "ivg";
        case Kind::Hring:  return "hring";
        case Kind::Pics:   return "pics";
        case Kind::Tokens: return "tokens";
    }
    return "";
}

inline bool kind_from_name(const std::string& s, Kind& out) {
    for (int i = 0; i <= (int) Kind::Tokens; ++i) {
        const Kind k = (Kind) i;
        if (s == kind_name(k)) { out = k; return true; }
    }
    return false;
}

// Replaces ling_restore.hpp's RestoreExpect.  `ring` is the number of kept rows
// (the SWA / value-gate window); `hring_bytes` is the byte size of one head
// state row.  `hring_bytes` is an addition over the minimal field list: the
// payload layer fills it when it starts emitting hring blobs (0 = unknown),
// and reserve_bytes(Hring) returns 0 until then.
struct Hy4Expect {
    std::string identity;      // Model::slot_identity() verbatim (includes model fingerprint)
    uint32_t n_layer = 0;
    uint32_t kv_lora = 0;
    uint32_t rope = 0;
    uint32_t ix_dim = 0;
    uint32_t ix_kpool = 0;
    uint32_t n_swa = 0;
    uint32_t max_ctx = 0;
    uint32_t kv_fmt = 0;       // hy4::kv_quant::KvFmt: 0 f16, 1 q8, 2 nvfp4, 3 rq4
    size_t kv_rb = 0;          // bytes per latent row at kv_fmt
    size_t pool_b = 0;         // bytes per indexer pooled/ivg element (ix_f16 ? 2 : 4)
    size_t ring = 0;           // kept ring rows (SWA tail / value-gate)
    size_t hring_bytes = 0;    // one hring row in bytes (0 until payload layer wires it)
    uint32_t format_version = 1; // Hy4 store v1; bump = entire catalog obsolete
};

// A lightweight, NON-OWNING view of the host-readable rows that make up one
// (16K block, kind) payload.  Model builds it from the live Impl; it owns no
// memory and never addresses VRAM.  `data` is the source for pack() and the
// destination for unpack(); `layer` is an opaque Impl::Layer* kept only as a
// diagnostic reference (pack/unpack never dereference it); `p0` is the first
// position the run covers, carried so a restore can unwrap a ring correctly.
//
// The four payload families are laid out in a fixed layer order (trunk layers
// in index order, then the MTP block; SWA layers are kept in `swa`, separate
// from the indexed layers in `lat`/`pool`/`ivg`):
//   lat   - one kv_rb() row per position of the block, for every indexed layer
//   swa   - the tail rows of each sliding-window layer (last block only)
//   pool  - complete kpool groups, one run per indexed layer
//   ivg   - the tail value|gate rows, one run per indexed layer (last block)
//   hring - one [1][n_embd] float row, the MTP first input (last block)
// `tokens`/`pics` are the checkpoint-level metadata; store::save() takes them
// directly, but they are expressible here so pack/unpack can round-trip them.
struct LayerViews {
    struct Run {
        uint8_t* data = nullptr;   // pack: read; unpack: write
        size_t rows = 0;           // number of rows in the run
        size_t rb = 0;             // bytes per row (kv_rb / D*pool_b / 2D*pool_b / hring_bytes)
        const void* layer = nullptr;  // opaque Impl::Layer* (never dereferenced here)
        int64_t p0 = 0;            // first position (ring metadata for restore)
    };
    std::vector<Run> lat;    // indexed trunk layers + MTP: full block rows
    std::vector<Run> swa;    // sliding-window layers: tail rows
    std::vector<Run> pool;   // one per indexed layer: complete groups
    std::vector<Run> ivg;    // one per indexed layer: tail rows
    Run hring;               // one float row
    const int32_t* tokens = nullptr;
    size_t n_tokens = 0;
    const std::pair<int64_t, uint64_t>* pics = nullptr;
    size_t n_pics = 0;
};

// kv_gather / kv_pick move rows as uint4: every packed row and every boundary
// between rows must be 16B aligned.  All geometry in Hy4Expect is already a
// multiple of 16 (kv_q8_row_bytes rounds up), but a bad caller must be refused
// rather than silently producing a blob the kernels cannot read.
inline bool is_16b_aligned(size_t n) { return (n & (size_t) 15) == 0; }

namespace hash {

inline uint64_t xxh3(const void* data, size_t len, uint64_t seed = 0) {
    return (uint64_t) XXH3_64bits_withSeed(data, len, (XXH64_hash_t) seed);
}

// Incremental XXH3-64, owned state (mirrors ling_hash.hpp's Xxh3).
class Xxh3 {
public:
    explicit Xxh3(uint64_t seed = 0) {
        state_ = XXH3_createState();
        reset(seed);
    }
    ~Xxh3() { if (state_) XXH3_freeState(state_); }
    Xxh3(const Xxh3&) = delete;
    Xxh3& operator=(const Xxh3&) = delete;

    void reset(uint64_t seed = 0) {
        seed_ = seed;
        if (state_) XXH3_64bits_reset_withSeed(state_, (XXH64_hash_t) seed);
    }
    void update(const void* data, size_t len) {
        if (state_ && data && len) XXH3_64bits_update(state_, data, len);
    }
    uint64_t digest() const {
        return state_ ? (uint64_t) XXH3_64bits_digest(state_) : 0;
    }
private:
    XXH3_state_t* state_ = nullptr;
    uint64_t seed_ = 0;
};

}  // namespace hash

// Segment file layout (written by the future store layer, checked here):
//   "HY4SEG1" (8 bytes) | header/payload bytes | XXH3-128 trailer (16 bytes)
// Trailer = low64 big-endian then high64 big-endian of XXH3_128bits(body, seed).
inline constexpr char kSegMagic[8] = {'H','Y','4','S','E','G','1','\0'};
inline constexpr uint64_t kVerifySeed = 0x85ebca6b7f4a7c15ULL;

inline void store_be64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t) (v >> (56 - 8 * i));
}
inline uint64_t load_be64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | p[i];
    return v;
}
inline constexpr size_t kTrailerBytes = 16;

// Append the integrity trailer to a complete (magic + header + payload) body.
inline std::vector<uint8_t> seal(std::vector<uint8_t> body) {
    const XXH128_hash_t d = XXH3_128bits_withSeed(body.data(), body.size(), (XXH64_hash_t) kVerifySeed);
    uint8_t t[kTrailerBytes];
    store_be64(t, (uint64_t) d.low64);
    store_be64(t + 8, (uint64_t) d.high64);
    body.insert(body.end(), t, t + kTrailerBytes);
    return body;
}

struct SegmentCodec {
    static constexpr uint64_t kSeed1 = 0x9e3779b97f4a7c15ULL;
    static constexpr uint64_t kSeed2 = 0xbf58476d1ce4e5b9ULL;

    // 128-bit content id (32 hex) = two seeded XXH3-64 digests over the layout
    // and the payload.  Same model / format / kind / n_tokens / bytes always
    // resolve to the same file; a fingerprint change never aliases old data.
    std::string identity(const Hy4Expect& ex, Kind kind, uint32_t n_tokens,
                         const std::vector<uint8_t>& payload) const {
        hash::Xxh3 h1(kSeed1), h2(kSeed2);
        auto mix = [&](const void* p, size_t n) {
            if (p && n) { h1.update(p, n); h2.update(p, n); }
        };
        mix(&ex.format_version, sizeof ex.format_version);
        mix(&n_tokens, sizeof n_tokens);
        mix(&ex.n_layer, sizeof ex.n_layer);
        mix(&ex.kv_lora, sizeof ex.kv_lora);
        mix(&ex.rope, sizeof ex.rope);
        mix(&ex.ix_dim, sizeof ex.ix_dim);
        mix(&ex.ix_kpool, sizeof ex.ix_kpool);
        mix(&ex.n_swa, sizeof ex.n_swa);
        mix(&ex.max_ctx, sizeof ex.max_ctx);
        mix(&ex.kv_fmt, sizeof ex.kv_fmt);
        mix(&ex.kv_rb, sizeof ex.kv_rb);
        mix(&ex.pool_b, sizeof ex.pool_b);
        mix(&ex.ring, sizeof ex.ring);
        mix(&ex.hring_bytes, sizeof ex.hring_bytes);
        const std::string kn = kind_name(kind);
        mix(kn.data(), kn.size());
        mix(ex.identity.data(), ex.identity.size());
        mix(payload.data(), payload.size());
        char b[33] = {};
        std::snprintf(b, sizeof b, "%016llx%016llx",
                      (unsigned long long) h1.digest(), (unsigned long long) h2.digest());
        return std::string(b, 32);
    }

    // Reserve must cover ALL blobs a checkpoint references, otherwise evict()
    // can delete a file that was just written in this same snapshot.
    uint64_t reserve_bytes(const Hy4Expect& ex, Kind kind, uint32_t n_tokens) const {
        switch (kind) {
            case Kind::Lat:
                return (uint64_t) n_tokens * ex.kv_rb;
            case Kind::Pool:
                return ex.ix_kpool ? (uint64_t) (n_tokens / ex.ix_kpool) * ex.ix_dim * ex.pool_b : 0;
            case Kind::Ivg:
                return (uint64_t) ex.ring * 2 * ex.ix_dim * ex.pool_b;
            case Kind::Hring:
                return ex.hring_bytes;
            default:
                // pics / tokens are checkpoint metadata, not per-segment blobs.
                return 0;
        }
    }

    // Expected row stride for one payload kind, straight from the geometry.
    // 0 = a metadata kind with its own (self-describing) layout.
    static size_t wanted_row_bytes(const Hy4Expect& ex, Kind k) {
        switch (k) {
            case Kind::Lat:   return ex.kv_rb;
            case Kind::Pool:  return (size_t) ex.ix_dim * (size_t) ex.pool_b;
            case Kind::Ivg:   return (size_t) 2 * ex.ix_dim * (size_t) ex.pool_b;
            case Kind::Hring: return ex.hring_bytes;
            default:          return 0;
        }
    }

    // Visit every row run of a kind in payload order (lat: indexed layers
    // first, then SWA tails).  pack copies out of a run, unpack copies into it.
    template <class F>
    static bool walk(Kind k, const LayerViews& v, F&& fn) {
        switch (k) {
            case Kind::Lat:
                for (const auto& r : v.lat) if (!fn(r)) return false;
                for (const auto& r : v.swa) if (!fn(r)) return false;
                return true;
            case Kind::Pool:
                for (const auto& r : v.pool) if (!fn(r)) return false;
                return true;
            case Kind::Ivg:
                for (const auto& r : v.ivg) if (!fn(r)) return false;
                return true;
            case Kind::Hring:
                return fn(v.hring);
            default:
                return false;
        }
    }

    // Check one run against geometry / uint4 alignment and add it to `total`.
    static bool add_run(size_t& total, const LayerViews::Run& r, size_t want, std::string& err) {
        if (!r.data || !r.rows || !r.rb) {
            err = "hy4 kv codec: an empty row run";
            return false;
        }
        if (want && r.rb != want) {
            err = "hy4 kv codec: a row stride does not match the model geometry";
            return false;
        }
        if (!is_16b_aligned(r.rb) || r.rows > std::numeric_limits<size_t>::max() / r.rb ||
            !is_16b_aligned(r.rows * r.rb)) {
            err = "hy4 kv codec: a row run is not 16B aligned";
            return false;
        }
        const size_t b = r.rows * r.rb;
        if (b > std::numeric_limits<size_t>::max() - total) {
            err = "hy4 kv codec: payload size overflow";
            return false;
        }
        total += b;
        return true;
    }

    static bool row_layout(const Hy4Expect& ex, Kind k, const LayerViews& v,
                           size_t& total, std::string& err) {
        total = 0;
        const size_t want = wanted_row_bytes(ex, k);
        if (k == Kind::Hring && v.hring.rows != 1) {
            err = "hy4 kv codec: hring is one [1][n_embd] row";
            return false;
        }
        return walk(k, v, [&](const LayerViews::Run& r) { return add_run(total, r, want, err); });
    }

    // pics / tokens are checkpoint-level aux blobs, not per-segment shards.
    // Layout: [0..8) uint64 count, [8..16) zero (16B), then count * (16B pair |
    // 4B token) padded to a 16B boundary.  The count makes a blob self-checking.
    static bool pack_meta(Kind k, const LayerViews& v, std::vector<uint8_t>& out, std::string& err) {
        const bool pics = k == Kind::Pics;
        const size_t n = pics ? v.n_pics : v.n_tokens;
        if ((pics && !v.pics) || (!pics && !v.tokens)) {
            err = "hy4 kv codec: metadata view has no buffer";
            return false;
        }
        const size_t esz = pics ? sizeof(std::pair<int64_t, uint64_t>) : sizeof(int32_t);
        const size_t raw = n * esz;
        if (raw > std::numeric_limits<size_t>::max() - 16 - 15) {
            err = "hy4 kv codec: metadata size overflow";
            return false;
        }
        out.assign(16 + ((raw + 15) & ~(size_t) 15), 0);
        const uint64_t cnt = (uint64_t) n;
        std::memcpy(out.data(), &cnt, 8);
        for (size_t i = 0; i < n; ++i)
            std::memcpy(out.data() + 16 + i * esz,
                        pics ? (const void*) &v.pics[i] : (const void*) &v.tokens[i], esz);
        return true;
    }
    static bool unpack_meta(Kind k, const std::vector<uint8_t>& in, LayerViews& v, std::string& err) {
        const bool pics = k == Kind::Pics;
        if (in.size() < 16) { err = "hy4 kv codec: metadata blob cut short"; return false; }
        uint64_t cnt = 0;
        std::memcpy(&cnt, in.data(), 8);
        const size_t esz = pics ? sizeof(std::pair<int64_t, uint64_t>) : sizeof(int32_t);
        if (cnt > (std::numeric_limits<size_t>::max() - 31) / esz) {
            err = "hy4 kv codec: metadata count too large";
            return false;
        }
        const size_t raw = (size_t) cnt * esz;
        if (in.size() != 16 + ((raw + 15) & ~(size_t) 15)) {
            err = "hy4 kv codec: metadata blob size mismatch";
            return false;
        }
        if (cnt != (uint64_t) (pics ? v.n_pics : v.n_tokens) ||
            (pics ? v.pics == nullptr : v.tokens == nullptr)) {
            err = "hy4 kv codec: metadata count/buffer mismatch";
            return false;
        }
        for (size_t i = 0; i < (size_t) cnt; ++i)
            std::memcpy(pics ? (void*) &v.pics[i] : (void*) &v.tokens[i],
                        in.data() + 16 + i * esz, esz);
        return true;
    }

    // Concatenate the runs of one kind, in order, into a 16B-aligned blob.
    // A ring's wraparound has already been resolved by Model when it builds the
    // views (slot_save's get_rows / host_rows order), so these are plain rows.
    bool pack(const Hy4Expect& ex, Kind k, const LayerViews& v,
              std::vector<uint8_t>& out, std::string& err) const {
        err.clear();
        out.clear();
        if (k == Kind::Pics || k == Kind::Tokens) return pack_meta(k, v, out, err);
        size_t total = 0;
        if (!row_layout(ex, k, v, total, err)) return false;
        if (!is_16b_aligned(total)) {
            err = "hy4 kv codec: packed blob is not 16B aligned";
            return false;
        }
        out.reserve(total);
        const bool ok = walk(k, v, [&](const LayerViews::Run& r) {
            const size_t b = r.rows * r.rb;
            out.insert(out.end(), r.data, r.data + b);
            return true;
        });
        if (!ok || out.size() != total) {
            err = "hy4 kv codec: pack did not produce the planned bytes";
            out.clear();
            return false;
        }
        return true;
    }

    // Split a blob back into the caller's row runs.  The caller pre-fills the
    // views' strides/counts from the model geometry (the same shape pack used),
    // so unpack is a pure byte copy with no allocation and no VRAM access.  Ring
    // unwrap and the scatter into live caches stay in Model::slot_load's
    // stream_rows / put_rows path.  On failure the caller expires the blob.
    bool unpack(const Hy4Expect& ex, Kind k, const std::vector<uint8_t>& in,
                LayerViews& v, std::string& err) const {
        err.clear();
        if (k == Kind::Pics || k == Kind::Tokens) return unpack_meta(k, in, v, err);
        size_t total = 0;
        if (!row_layout(ex, k, v, total, err)) return false;
        if (in.size() != total) {
            err = "hy4 kv codec: blob size does not match the layer views";
            return false;
        }
        size_t off = 0;
        const bool ok = walk(k, v, [&](const LayerViews::Run& r) {
            const size_t b = r.rows * r.rb;
            std::memcpy(r.data, in.data() + off, b);
            off += b;
            return true;
        });
        if (!ok || off != in.size()) {
            err = "hy4 kv codec: unpack did not consume the blob";
            return false;
        }
        return true;
    }

    // Unpack the first `total` bytes of a blob and ignore any trailing bytes.
    // Used by restore when an appended checkpoint reused the parent's last Lat
    // shard as a non-last block: that shard still carries the parent's SWA tail.
    bool unpack_prefix(const Hy4Expect& ex, Kind k, const uint8_t* in, size_t in_size,
                       LayerViews& v, std::string& err) const {
        err.clear();
        if (k == Kind::Pics || k == Kind::Tokens) {
            err = "hy4 kv codec: metadata has no prefix form";
            return false;
        }
        size_t total = 0;
        if (!row_layout(ex, k, v, total, err)) return false;
        if (!in || in_size < total) {
            err = "hy4 kv codec: blob cut short for the prefix view";
            return false;
        }
        size_t off = 0;
        const bool ok = walk(k, v, [&](const LayerViews::Run& r) {
            const size_t b = r.rows * r.rb;
            std::memcpy(r.data, in + off, b);
            off += b;
            return true;
        });
        if (!ok || off != total) {
            err = "hy4 kv codec: prefix unpack did not consume the planned bytes";
            return false;
        }
        return true;
    }

    // Db::gc's SegVerifyFn callback.  Static so it can be passed directly.
    static bool verify_file(const std::string& root, const std::string& hash, std::string& err) {
        err.clear();
        const auto p = std::filesystem::path(root) / "segments" / (hash + ".seg");
        std::ifstream f(p, std::ios::binary);
        if (!f) { err = "cannot open segment " + p.string(); return false; }
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (b.size() < 8 + kTrailerBytes) { err = "segment too short: " + p.string(); return false; }
        if (std::memcmp(b.data(), kSegMagic, 8) != 0) {
            err = "segment magic mismatch: " + p.string();
            return false;
        }
        const size_t n = b.size() - kTrailerBytes;
        const XXH128_hash_t d = XXH3_128bits_withSeed(b.data(), n, (XXH64_hash_t) kVerifySeed);
        const uint8_t* t = b.data() + n;
        if (load_be64(t) != (uint64_t) d.low64 || load_be64(t + 8) != (uint64_t) d.high64) {
            err = "segment checksum mismatch: " + p.string();
            return false;
        }
        return true;
    }
    bool verify(const std::string& root, const std::string& hash, std::string& err) const {
        return verify_file(root, hash, err);
    }
};

}  // namespace hy4::kv_codec
