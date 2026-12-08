// src/ling/ling_restore.hpp - Validated, model-keyed, size-capped disk restore points (".lingrp" v2).
// Pure C++20 header (zero CUDA dependency) so every validation, model-key, and cap-eviction path is unit-tested
// directly without a GPU or GGUF model file.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "ling_hash.hpp"

namespace ling::sys {

static constexpr char kRestoreMagic[4] = {'L', 'R', 'P', '2'};
static constexpr uint32_t kRestoreFormatVersion = 3;
static constexpr const char* kRestoreEngineVersion = "maya-ling-v2";

// KV storage format code persisted in snapshots.  Independent of Model::KvFmt so this
// low-level header stays free of any dependency on the model layer.
enum class KvFormatCode : uint32_t { F16 = 0, Q8 = 1, NVFP4 = 2, RK4V4 = 3 };
inline const char* kv_format_code_name(uint32_t c) {
    switch (c) {
        case 1: return "q8";
        case 2: return "nvfp4";
        case 3: return "rk4v4";
        default: return "f16";
    }
}
static constexpr uint32_t kRestoreMaxStrLen = 256;
static constexpr uint32_t kRestoreMaxPics = 4096;

struct RestoreKey {
    std::string model_id;           // GGUF basename / model identifier
    std::string quant_tag;          // tensor quant signature (e.g. "etg=12,etd=12,emb=8,out=8")
    std::string engine_version;     // engine/format compatibility tag
    uint64_t gguf_fingerprint = 0;  // FNV-1a of every shard's size + first/last 64 KiB + 128 spaced 4 KiB samples, then
                                    // the tensor table (names, types, offsets, sizes - mix_tensor_table)
    uint32_t ctx = 0;               // configured max context length
    uint32_t kv_q8 = 0;             // KV format code: 0=f16, 1=q8, 2=nvfp4, 3=rk4v4
};

struct RestoreExpect {
    RestoreKey key;
    uint32_t n_kda_layers = 0;
    uint32_t n_mla_layers = 0;
    uint32_t vocab = 0;
    uint64_t kda_state_bytes = 0;
    uint64_t kda_conv_bytes = 0;
    uint64_t mla_lat_row_bytes = 0;
    uint64_t mla_kpe_row_bytes = 0;
};

struct RestoreSnapshotData {
    std::string rid;                 // disk checkpoint id (empty for RAM/GPU snapshots)
    std::vector<int> tokens;
    std::vector<std::pair<int64_t, uint64_t>> pics;
    int rope_delta = 0;
    uint32_t kv_q8 = 0;              // KV format code (see KvFormatCode)
    std::vector<std::vector<float>> states;
    std::vector<std::vector<float>> convs;
    std::vector<std::vector<uint8_t>> mla_lat;
    std::vector<std::vector<uint16_t>> mla_kpe;
};

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

// What a shard's fingerprint reads: its size, the first and last 64 KiB, and kFpSamples windows of kFpSample bytes
// spread evenly over the file (two quants of one model with the same size and the same first 64 KiB differ in
// the tensors' bytes).  A file of at most kFpWhole bytes is read whole.  About 1 MiB a shard, 130 reads.
static constexpr size_t kFpEdge = 65536, kFpSample = 4096, kFpSamples = 128;
static constexpr uint64_t kFpWhole = 1ULL << 20;

inline uint64_t compute_gguf_set_fingerprint(const std::vector<std::string>& paths) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void* p, size_t n) {
        const auto* b = (const uint8_t*) p;
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    };
    const uint64_t nfiles = (uint64_t) paths.size();
    mix(&nfiles, sizeof nfiles);
    std::vector<uint8_t> buf(kFpEdge);
    for (const std::string& path : paths) {
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(path, ec);
        if (!ec) mix(&fsz, sizeof fsz);
        std::ifstream f(path, std::ios::binary);
        if (!f) continue;
        auto window = [&](uint64_t off, size_t n) {   // (the offset is mixed in too: a window moved is another file)
            f.clear();
            f.seekg((std::streamoff) off);
            if (!f) return;
            f.read((char*) buf.data(), (std::streamsize) n);
            const auto got = (size_t) std::max<std::streamsize>(0, f.gcount());
            mix(&off, sizeof off);
            if (got > 0) mix(buf.data(), got);
        };
        if (ec || fsz <= kFpWhole) {                  // (small, or of unknown size: from the start, as before)
            window(0, kFpEdge);
            if (!ec)
                for (uint64_t off = kFpEdge; off < fsz; off += kFpEdge) window(off, kFpEdge);
            continue;
        }
        window(0, kFpEdge);
        window(fsz - kFpEdge, kFpEdge);
        const uint64_t step = (fsz - kFpSample) / (kFpSamples - 1);
        for (size_t i = 0; i < kFpSamples; ++i) window(step * i, kFpSample);
    }
    return h;
}

// One tensor of a GGUF set as the fingerprint reads it.
struct FingerprintTensor {
    std::string name;
    uint32_t type = 0;
    uint64_t offset = 0;      // in its shard's data section
    uint64_t elements = 0;
    uint32_t shard = 0;
};

/// The file fingerprint mixed with the tensor table (names, types, offsets, element counts, shards): two files that
/// differ in a tensor's quant, or in where it sits, never share a fingerprint.  Sorted by name, so the order the
/// shards were read in does not matter.
inline uint64_t mix_tensor_table(uint64_t fp, std::vector<FingerprintTensor> tensors) {
    std::sort(tensors.begin(), tensors.end(),
              [](const FingerprintTensor& a, const FingerprintTensor& b) { return a.name < b.name; });
    uint64_t h = fp ^ 0x9e3779b97f4a7c15ULL;
    auto mix = [&](const void* p, size_t n) {
        const auto* b = (const uint8_t*) p;
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    };
    const uint64_t n = (uint64_t) tensors.size();
    mix(&n, sizeof n);
    for (const FingerprintTensor& t : tensors) {
        const uint64_t len = (uint64_t) t.name.size();
        mix(&len, sizeof len);
        mix(t.name.data(), t.name.size());
        mix(&t.type, sizeof t.type);
        mix(&t.offset, sizeof t.offset);
        mix(&t.elements, sizeof t.elements);
        mix(&t.shard, sizeof t.shard);
    }
    return h;
}

inline uint64_t compute_gguf_fingerprint(const std::string& path) {
    return compute_gguf_set_fingerprint(std::vector<std::string>{path});
}

inline uint64_t restore_snapshot_hash(const RestoreSnapshotData& snap, const RestoreKey& key) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void* p, size_t n) {
        const auto* b = (const uint8_t*) p;
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    };
    mix(key.model_id.data(), key.model_id.size());
    mix(key.quant_tag.data(), key.quant_tag.size());
    mix(key.engine_version.data(), key.engine_version.size());
    mix(&key.gguf_fingerprint, sizeof key.gguf_fingerprint);
    mix(&key.ctx, sizeof key.ctx);
    mix(&key.kv_q8, sizeof key.kv_q8);
    if (!snap.tokens.empty()) mix(snap.tokens.data(), snap.tokens.size() * sizeof(int));
    for (const auto& pr : snap.pics) {
        mix(&pr.first, sizeof pr.first);
        mix(&pr.second, sizeof pr.second);
    }
    return h;
}

// Fixed binary header size before variable-length key strings:
//   magic(4) + ver(4) + gguf_fp(8) + ctx(4) + kv_q8(4) + rope_delta(4) +
//   nt(4) + np(4) + nk(4) + nm(4) + len_model(4) + len_quant(4) + len_eng(4) = 56 bytes.
static constexpr uint64_t kRestoreFixedHeaderBytes = 56;

inline bool compute_restore_file_bytes(const RestoreExpect& ex, uint32_t nt, uint32_t np, uint64_t key_str_bytes,
                                       uint64_t& total_out) {
    uint64_t total = 0;
    if (!checked_add_u64(kRestoreFixedHeaderBytes, key_str_bytes, total)) return false;

    uint64_t tok_b = 0, pic_b = 0;
    if (!checked_mul_u64((uint64_t) nt, (uint64_t) sizeof(int32_t), tok_b)) return false;
    if (!checked_mul_u64((uint64_t) np, (uint64_t) (sizeof(int64_t) + sizeof(uint64_t)), pic_b)) return false;
    if (!checked_add_u64(total, tok_b, total)) return false;
    if (!checked_add_u64(total, pic_b, total)) return false;

    uint64_t kda_one = 0, kda_all = 0;
    if (!checked_add_u64(16ULL, ex.kda_state_bytes, kda_one)) return false;
    if (!checked_add_u64(kda_one, ex.kda_conv_bytes, kda_one)) return false;
    if (!checked_mul_u64((uint64_t) ex.n_kda_layers, kda_one, kda_all)) return false;
    if (!checked_add_u64(total, kda_all, total)) return false;

    uint64_t lat_b = 0, kpe_b = 0, mla_one = 0, mla_all = 0;
    if (!checked_mul_u64((uint64_t) nt, ex.mla_lat_row_bytes, lat_b)) return false;
    if (!checked_mul_u64((uint64_t) nt, ex.mla_kpe_row_bytes, kpe_b)) return false;
    if (!checked_add_u64(16ULL, lat_b, mla_one)) return false;
    if (!checked_add_u64(mla_one, kpe_b, mla_one)) return false;
    if (!checked_mul_u64((uint64_t) ex.n_mla_layers, mla_one, mla_all)) return false;
    if (!checked_add_u64(total, mla_all, total)) return false;

    total_out = total;
    return true;
}

inline bool validate_snapshot_against_expect(const RestoreSnapshotData& snap, const RestoreExpect& ex,
                                             std::string& reason) {
    if (snap.tokens.empty() || snap.tokens.size() >= (size_t) ex.key.ctx) {
        reason = "token count " + std::to_string(snap.tokens.size()) + " out of range (0, " +
                 std::to_string(ex.key.ctx) + ")";
        return false;
    }
    if (snap.kv_q8 != ex.key.kv_q8) {
        reason = "kv format mismatch";
        return false;
    }
    if (snap.pics.size() > snap.tokens.size() || snap.pics.size() > kRestoreMaxPics) {
        reason = "picture count out of range";
        return false;
    }
    for (size_t i = 0; i < snap.tokens.size(); ++i) {
        if (snap.tokens[i] < 0 || (uint32_t) snap.tokens[i] >= ex.vocab) {
            reason = "token id out of range [0, " + std::to_string(ex.vocab) + ")";
            return false;
        }
    }
    for (const auto& pr : snap.pics) {
        if (pr.first < 0 || (uint64_t) pr.first >= snap.tokens.size()) {
            reason = "picture offset out of token range";
            return false;
        }
    }
    if (snap.states.size() != ex.n_kda_layers || snap.convs.size() != ex.n_kda_layers) {
        reason = "KDA layer count mismatch";
        return false;
    }
    for (uint32_t i = 0; i < ex.n_kda_layers; ++i) {
        if ((uint64_t) snap.states[i].size() * sizeof(float) != ex.kda_state_bytes ||
            (uint64_t) snap.convs[i].size() * sizeof(float) != ex.kda_conv_bytes) {
            reason = "KDA layer " + std::to_string(i) + " buffer size mismatch";
            return false;
        }
    }
    if (snap.mla_lat.size() != ex.n_mla_layers || snap.mla_kpe.size() != ex.n_mla_layers) {
        reason = "MLA layer count mismatch";
        return false;
    }
    uint64_t exp_lat = 0, exp_kpe = 0;
    if (!checked_mul_u64((uint64_t) snap.tokens.size(), ex.mla_lat_row_bytes, exp_lat) ||
        !checked_mul_u64((uint64_t) snap.tokens.size(), ex.mla_kpe_row_bytes, exp_kpe)) {
        reason = "MLA byte size overflow";
        return false;
    }
    for (uint32_t i = 0; i < ex.n_mla_layers; ++i) {
        if ((uint64_t) snap.mla_lat[i].size() != exp_lat ||
            (uint64_t) snap.mla_kpe[i].size() * sizeof(uint16_t) != exp_kpe) {
            reason = "MLA layer " + std::to_string(i) + " buffer size mismatch";
            return false;
        }
    }
    return true;
}

inline bool enforce_restore_dir_cap(const std::string& dir, uint64_t max_bytes, uint64_t reserve_bytes,
                                    size_t* evicted_out = nullptr, std::string* err = nullptr) {
    if (evicted_out) *evicted_out = 0;
    if (dir.empty()) return false;
    if (max_bytes == 0 || reserve_bytes > max_bytes) {
        if (err) {
            *err = "snapshot size (" + std::to_string(reserve_bytes >> 20) + " MiB) exceeds restore-dir cap (" +
                   std::to_string(max_bytes >> 20) + " MiB)";
        }
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return true;

    struct Entry {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
        uint64_t size = 0;
    };
    std::vector<Entry> files;
    uint64_t total = 0;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec) || ec) continue;
        if (de.path().extension() != ".lingrp") continue;
        const uint64_t sz = de.file_size(ec);
        if (ec) continue;
        const auto mt = de.last_write_time(ec);
        if (ec) continue;
        files.push_back({de.path(), mt, sz});
        total += sz;
    }
    if (total + reserve_bytes <= max_bytes) return true;

    std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) {
        if (a.mtime != b.mtime) return a.mtime < b.mtime;
        return a.path.filename().string() < b.path.filename().string();
    });
    size_t evicted = 0;
    for (const auto& fe : files) {
        if (total + reserve_bytes <= max_bytes) break;
        std::error_code rec;
        if (std::filesystem::remove(fe.path, rec) && !rec) {
            total = (total >= fe.size) ? (total - fe.size) : 0;
            ++evicted;
        }
    }
    if (evicted_out) *evicted_out = evicted;
    if (total + reserve_bytes > max_bytes) {
        if (err) *err = "unable to free enough room under restore-dir cap";
        return false;
    }
    return true;
}

inline bool save_restore_file(const RestoreSnapshotData& snap, const RestoreExpect& ex, const std::string& dir,
                              uint64_t max_dir_bytes, std::string& err) {
    if (dir.empty()) {
        err = "restore directory not configured";
        return false;
    }
    if (ex.key.model_id.size() > kRestoreMaxStrLen || ex.key.quant_tag.size() > kRestoreMaxStrLen ||
        ex.key.engine_version.size() > kRestoreMaxStrLen) {
        err = "restore model key string too long";
        return false;
    }
    if (!validate_snapshot_against_expect(snap, ex, err)) return false;

    const uint32_t nt = (uint32_t) snap.tokens.size();
    const uint32_t np = (uint32_t) snap.pics.size();
    const uint64_t key_str_b = (uint64_t) ex.key.model_id.size() + (uint64_t) ex.key.quant_tag.size() +
                               (uint64_t) ex.key.engine_version.size();
    uint64_t out_bytes = 0;
    if (!compute_restore_file_bytes(ex, nt, np, key_str_b, out_bytes)) {
        err = "restore snapshot byte size overflow";
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err = "cannot create restore directory " + dir + ": " + ec.message();
        return false;
    }

    size_t evicted = 0;
    if (!enforce_restore_dir_cap(dir, max_dir_bytes, out_bytes, &evicted, &err)) return false;

    char fname[64];
    std::snprintf(fname, sizeof fname, "%016llx.lingrp", (unsigned long long) restore_snapshot_hash(snap, ex.key));
    const std::string final_p = (std::filesystem::path(dir) / fname).string();
    const std::string tmp_p = final_p + ".tmp";

    std::ofstream f(tmp_p, std::ios::binary);
    if (!f) {
        err = "cannot open restore point file " + tmp_p;
        return false;
    }
    const uint32_t ver = kRestoreFormatVersion;
    const uint32_t len_m = (uint32_t) ex.key.model_id.size();
    const uint32_t len_q = (uint32_t) ex.key.quant_tag.size();
    const uint32_t len_e = (uint32_t) ex.key.engine_version.size();
    const int32_t rdelta = (int32_t) snap.rope_delta;
    const uint32_t nk = ex.n_kda_layers;
    const uint32_t nm = ex.n_mla_layers;

    f.write(kRestoreMagic, 4);
    f.write((const char*) &ver, 4);
    f.write((const char*) &ex.key.gguf_fingerprint, 8);
    f.write((const char*) &ex.key.ctx, 4);
    f.write((const char*) &ex.key.kv_q8, 4);
    f.write((const char*) &rdelta, 4);
    f.write((const char*) &nt, 4);
    f.write((const char*) &np, 4);
    f.write((const char*) &nk, 4);
    f.write((const char*) &nm, 4);
    f.write((const char*) &len_m, 4);
    f.write((const char*) &len_q, 4);
    f.write((const char*) &len_e, 4);
    if (len_m) f.write(ex.key.model_id.data(), (std::streamsize) len_m);
    if (len_q) f.write(ex.key.quant_tag.data(), (std::streamsize) len_q);
    if (len_e) f.write(ex.key.engine_version.data(), (std::streamsize) len_e);

    for (uint32_t i = 0; i < nt; ++i) {
        const int32_t tok = (int32_t) snap.tokens[i];
        f.write((const char*) &tok, 4);
    }
    for (const auto& pr : snap.pics) {
        f.write((const char*) &pr.first, sizeof pr.first);
        f.write((const char*) &pr.second, sizeof pr.second);
    }
    for (uint32_t i = 0; i < nk; ++i) {
        const uint64_t sb = (uint64_t) snap.states[i].size() * sizeof(float);
        const uint64_t cb = (uint64_t) snap.convs[i].size() * sizeof(float);
        f.write((const char*) &sb, 8);
        if (sb) f.write((const char*) snap.states[i].data(), (std::streamsize) sb);
        f.write((const char*) &cb, 8);
        if (cb) f.write((const char*) snap.convs[i].data(), (std::streamsize) cb);
    }
    for (uint32_t i = 0; i < nm; ++i) {
        const uint64_t lb = (uint64_t) snap.mla_lat[i].size();
        const uint64_t kb = (uint64_t) snap.mla_kpe[i].size() * sizeof(uint16_t);
        f.write((const char*) &lb, 8);
        if (lb) f.write((const char*) snap.mla_lat[i].data(), (std::streamsize) lb);
        f.write((const char*) &kb, 8);
        if (kb) f.write((const char*) snap.mla_kpe[i].data(), (std::streamsize) kb);
    }
    f.close();
    if (!f) {
        std::filesystem::remove(tmp_p, ec);
        err = "write failed on " + tmp_p;
        return false;
    }
    std::filesystem::rename(tmp_p, final_p, ec);
    if (ec) {
        std::filesystem::remove(tmp_p, ec);
        err = "rename failed on " + final_p + ": " + ec.message();
        return false;
    }
    (void) enforce_restore_dir_cap(dir, max_dir_bytes, 0, nullptr, nullptr);
    return true;
}

inline bool load_restore_file(const std::filesystem::path& path, const RestoreExpect& ex, RestoreSnapshotData& out,
                              std::string& reason) {
    out = RestoreSnapshotData{};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        reason = "not a regular file";
        return false;
    }
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size < kRestoreFixedHeaderBytes) {
        reason = "truncated header (" + std::to_string(file_size) + " B)";
        return false;
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        reason = "cannot open file";
        return false;
    }

    char magic[4] = {};
    uint32_t ver = 0, ctx = 0, kvq8 = 0, nt = 0, np = 0, nk = 0, nm = 0;
    uint32_t len_m = 0, len_q = 0, len_e = 0;
    uint64_t fp = 0;
    int32_t rdelta = 0;
    f.read(magic, 4);
    f.read((char*) &ver, 4);
    f.read((char*) &fp, 8);
    f.read((char*) &ctx, 4);
    f.read((char*) &kvq8, 4);
    f.read((char*) &rdelta, 4);
    f.read((char*) &nt, 4);
    f.read((char*) &np, 4);
    f.read((char*) &nk, 4);
    f.read((char*) &nm, 4);
    f.read((char*) &len_m, 4);
    f.read((char*) &len_q, 4);
    f.read((char*) &len_e, 4);
    if (!f) {
        reason = "short header read";
        return false;
    }
    if (std::memcmp(magic, kRestoreMagic, 4) != 0) {
        reason = "bad magic (expected LRP2)";
        return false;
    }
    if (ver != kRestoreFormatVersion) {
        reason = "format version " + std::to_string(ver) + " != " + std::to_string(kRestoreFormatVersion);
        return false;
    }
    if (len_m > kRestoreMaxStrLen || len_q > kRestoreMaxStrLen || len_e > kRestoreMaxStrLen) {
        reason = "oversized model-key string length";
        return false;
    }
    const uint64_t key_str_b = (uint64_t) len_m + (uint64_t) len_q + (uint64_t) len_e;
    if (kRestoreFixedHeaderBytes + key_str_b > file_size) {
        reason = "truncated model key";
        return false;
    }

    std::string f_model(len_m, '\0'), f_quant(len_q, '\0'), f_eng(len_e, '\0');
    if (len_m) f.read(&f_model[0], (std::streamsize) len_m);
    if (len_q) f.read(&f_quant[0], (std::streamsize) len_q);
    if (len_e) f.read(&f_eng[0], (std::streamsize) len_e);
    if (!f) {
        reason = "short model-key read";
        return false;
    }

    if (f_eng != ex.key.engine_version) {
        reason = "engine version mismatch (" + f_eng + " != " + ex.key.engine_version + ")";
        return false;
    }
    if (f_model != ex.key.model_id) {
        reason = "model mismatch (" + f_model + " != " + ex.key.model_id + ")";
        return false;
    }
    if (f_quant != ex.key.quant_tag) {
        reason = "quant mismatch (" + f_quant + " != " + ex.key.quant_tag + ")";
        return false;
    }
    if (fp != ex.key.gguf_fingerprint) {
        reason = "GGUF fingerprint mismatch";
        return false;
    }
    if (kvq8 > 3 || kvq8 != ex.key.kv_q8) {
        reason = std::string("KV format mismatch (file=") + kv_format_code_name(kvq8) + " live=" +
                 kv_format_code_name(ex.key.kv_q8) + ")";
        return false;
    }
    if (ctx != ex.key.ctx) {
        reason = "context mismatch (file=" + std::to_string(ctx) + " live=" + std::to_string(ex.key.ctx) + ")";
        return false;
    }

    if (nk != ex.n_kda_layers) {
        reason = "KDA layer count mismatch (file=" + std::to_string(nk) + " live=" +
                 std::to_string(ex.n_kda_layers) + ")";
        return false;
    }
    if (nm != ex.n_mla_layers) {
        reason = "MLA layer count mismatch (file=" + std::to_string(nm) + " live=" +
                 std::to_string(ex.n_mla_layers) + ")";
        return false;
    }
    if (nt == 0 || nt >= ex.key.ctx) {
        reason = "token count " + std::to_string(nt) + " out of range (0, " + std::to_string(ex.key.ctx) + ")";
        return false;
    }
    if (np > nt || np > kRestoreMaxPics) {
        reason = "picture count " + std::to_string(np) + " out of range";
        return false;
    }

    uint64_t expected_file_bytes = 0;
    if (!compute_restore_file_bytes(ex, nt, np, key_str_b, expected_file_bytes)) {
        reason = "byte-size overflow in header counts";
        return false;
    }
    if (file_size != expected_file_bytes) {
        reason = "file size mismatch (file=" + std::to_string(file_size) + " expected=" +
                 std::to_string(expected_file_bytes) + ")";
        return false;
    }

    uint64_t expected_lat_b = 0, expected_kpe_b = 0;
    if (!checked_mul_u64((uint64_t) nt, ex.mla_lat_row_bytes, expected_lat_b) ||
        !checked_mul_u64((uint64_t) nt, ex.mla_kpe_row_bytes, expected_kpe_b)) {
        reason = "MLA buffer size overflow";
        return false;
    }
    if ((ex.kda_state_bytes % sizeof(float)) != 0 || (ex.kda_conv_bytes % sizeof(float)) != 0 ||
        (expected_kpe_b % sizeof(uint16_t)) != 0) {
        reason = "misaligned expected layer buffer size";
        return false;
    }

    RestoreSnapshotData sp;
    sp.kv_q8 = kvq8;
    sp.rope_delta = (int) rdelta;

    sp.tokens.resize(nt);
    for (uint32_t i = 0; i < nt; ++i) {
        int32_t tok = -1;
        f.read((char*) &tok, 4);
        if (!f) {
            reason = "truncated token array";
            return false;
        }
        if (tok < 0 || (uint32_t) tok >= ex.vocab) {
            reason = "token id " + std::to_string(tok) + " at index " + std::to_string(i) + " out of range [0, " +
                     std::to_string(ex.vocab) + ")";
            return false;
        }
        sp.tokens[i] = (int) tok;
    }

    sp.pics.resize(np);
    for (uint32_t i = 0; i < np; ++i) {
        f.read((char*) &sp.pics[i].first, sizeof(int64_t));
        f.read((char*) &sp.pics[i].second, sizeof(uint64_t));
        if (!f) {
            reason = "truncated picture metadata";
            return false;
        }
        if (sp.pics[i].first < 0 || (uint64_t) sp.pics[i].first >= (uint64_t) nt) {
            reason = "picture start offset out of token range";
            return false;
        }
    }

    sp.states.resize(nk);
    sp.convs.resize(nk);
    for (uint32_t i = 0; i < nk; ++i) {
        uint64_t sb = 0, cb = 0;
        f.read((char*) &sb, 8);
        if (!f || sb != ex.kda_state_bytes) {
            reason = "KDA layer " + std::to_string(i) + " state size mismatch (file=" + std::to_string(sb) +
                     " expected=" + std::to_string(ex.kda_state_bytes) + ")";
            return false;
        }
        sp.states[i].resize((size_t) (sb / sizeof(float)));
        if (sb) f.read((char*) sp.states[i].data(), (std::streamsize) sb);
        f.read((char*) &cb, 8);
        if (!f || cb != ex.kda_conv_bytes) {
            reason = "KDA layer " + std::to_string(i) + " conv size mismatch (file=" + std::to_string(cb) +
                     " expected=" + std::to_string(ex.kda_conv_bytes) + ")";
            return false;
        }
        sp.convs[i].resize((size_t) (cb / sizeof(float)));
        if (cb) f.read((char*) sp.convs[i].data(), (std::streamsize) cb);
        if (!f) {
            reason = "truncated KDA layer " + std::to_string(i);
            return false;
        }
    }

    sp.mla_lat.resize(nm);
    sp.mla_kpe.resize(nm);
    for (uint32_t i = 0; i < nm; ++i) {
        uint64_t lb = 0, kb = 0;
        f.read((char*) &lb, 8);
        if (!f || lb != expected_lat_b) {
            reason = "MLA layer " + std::to_string(i) + " latent size mismatch (file=" + std::to_string(lb) +
                     " expected=" + std::to_string(expected_lat_b) + ")";
            return false;
        }
        sp.mla_lat[i].resize((size_t) lb);
        if (lb) f.read((char*) sp.mla_lat[i].data(), (std::streamsize) lb);
        f.read((char*) &kb, 8);
        if (!f || kb != expected_kpe_b) {
            reason = "MLA layer " + std::to_string(i) + " k_pe size mismatch (file=" + std::to_string(kb) +
                     " expected=" + std::to_string(expected_kpe_b) + ")";
            return false;
        }
        sp.mla_kpe[i].resize((size_t) (kb / sizeof(uint16_t)));
        if (kb) f.read((char*) sp.mla_kpe[i].data(), (std::streamsize) kb);
        if (!f) {
            reason = "truncated MLA layer " + std::to_string(i);
            return false;
        }
    }

    out = std::move(sp);
    return true;
}

inline size_t load_restore_dir(const std::string& dir, const RestoreExpect& ex, uint64_t max_dir_bytes,
                               std::vector<RestoreSnapshotData>& out,
                               std::vector<std::string>* skipped_logs = nullptr) {
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return 0;
    if (max_dir_bytes > 0) (void) enforce_restore_dir_cap(dir, max_dir_bytes, 0, nullptr, nullptr);

    struct FileRec {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
    };
    std::vector<FileRec> files;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (de.path().extension() != ".lingrp") continue;
        const auto mt = de.last_write_time(ec);
        files.push_back({de.path(), ec ? std::filesystem::file_time_type::min() : mt});
    }
    std::sort(files.begin(), files.end(), [](const FileRec& a, const FileRec& b) {
        if (a.mtime != b.mtime) return a.mtime > b.mtime;
        return a.path.filename().string() > b.path.filename().string();
    });

    size_t loaded = 0;
    for (const auto& fr : files) {
        RestoreSnapshotData sp;
        std::string reason;
        if (load_restore_file(fr.path, ex, sp, reason)) {
            out.push_back(std::move(sp));
            ++loaded;
        } else if (skipped_logs != nullptr) {
            skipped_logs->push_back("ling restore: skipping " + fr.path.filename().string() + ": " + reason);
        }
    }
    return loaded;
}

}  // namespace ling::sys

// =============================================================================
// Stage C - content-addressed segmented KV persistence.
//
// Kept in its own namespace (ling::paging_restore) so the legacy self-contained
// .lingrp API in ling::sys above is completely untouched.
//
// Disk layout (every `dir` argument below is the paging ROOT = MAYA_LING_PAGING_DIR):
//   <dir>/segments/<hash16>.seg   raw per-layer lat+kpe bytes + a 52-byte header
//   <dir>/ckpt/<rid16>.ckpt      checkpoint meta: tokens/pics/rope_delta/kv_q8,
//                                KDA states+convs (85 MiB, NOT shared), seg refs,
//                                n_kv, the RestoreKey fingerprint and a version.
// A segment is written once; several checkpoints referencing the same content
// hash therefore deduplicate for free.  Writes are .tmp + rename (atomic).
// C++17 only: <fstream>/<filesystem>/<string>/<vector>, no new dependencies.
// =============================================================================
namespace ling::paging_restore {

using ::ling::sys::RestoreExpect;
using ::ling::sys::RestoreKey;
using ::ling::sys::kRestoreMaxStrLen;
using ::ling::sys::kRestoreMaxPics;
using ::ling::sys::checked_add_u64;
using ::ling::sys::checked_mul_u64;

static constexpr char kSegMagic[4] = {'L', 'P', 'S', '1'};   // "LPS1"
static constexpr char kCkptMagic[4] = {'L', 'P', 'C', '1'};  // "LPC1"
static constexpr char kKdaMagic[4] = {'L', 'P', 'K', '2'};   // "LPK2"
static constexpr uint32_t kSegFormatVersion = 5;
static constexpr uint32_t kCkptFormatVersion = 7;
static constexpr uint32_t kKdaFormatVersion = 2;
// magic(4)+ver(4)+fp(8)+ctx(4)+kv_q8(4)+n_tokens(4)+nk(4)+lm(4)+lq(4)+le(4)
// +id(32)+checksum(8) = 84.  The checksum covers every byte except itself.
static constexpr uint64_t kKdaFixedHeaderBytes = 84;
static constexpr uint64_t kKdaChecksumOffset = 76;
static constexpr uint64_t kKdaChecksumBytes = 8;

// seg fixed header: magic(4)+ver(4)+id(32 ASCII)+n_layers(4)+n_tokens(4)+kv_q8(4)
//                   +payload_bytes(8)+checksum(8) = 68 bytes
static constexpr uint64_t kSegFixedHeaderBytes = 68;
// ckpt v3 fixed header: magic(4)+ver(4)+fp(8)+ctx(4)+kv_q8(4)+rope_delta(4)+nt(4)+np(4)
//                    +nk(4)+nseg(4)+nkv(4)+len_model(4)+len_quant(4)+len_eng(4)+n_mla(4) = 64 bytes
// n_mla == 0: legacy flat segs (one packed segment per block, all MLA layers).
// n_mla > 0 : per-block, per-layer shards (n_mla refs per block).
static constexpr uint64_t kCkptFixedHeaderBytes = 100;  // 64 + 32-byte KDA id + 4-byte boundary token count

struct SegRef {
    std::string hash16;  // 16-hex content hash, or 32-hex UUID block id
    int n_tokens = 0;    // valid tokens in this segment (last segment may be short)
};

struct SegCheckpoint {
    std::string rid;                 // ckpt file stem
    std::vector<int> tokens;                                // full logical token sequence
    std::vector<std::pair<int64_t, uint64_t>> pics;         // picture offsets (as in RestoreSnapshotData)
    int rope_delta = 0;
    uint32_t kv_q8 = 0;              // KV format code (see KvFormatCode)
    std::vector<std::vector<float>> states;                 // legacy v6 inline KDA (NOT shared)
    std::vector<std::vector<float>> convs;                  // legacy v6 inline KDA (NOT shared)
    std::string kda_hash;                                   // v7: 32-hex KDA block at a 16K boundary
    uint32_t kda_n_tokens = 0;                              // v7: token position of that KDA block
    std::vector<SegRef> segs;                               // flat mode: one packed segment per block
    std::vector<std::vector<SegRef>> layer_segs;            // per-layer mode: [block][mla layer]
    int n_kv = 0;                                           // logical KV length; 0 => tokens.size() on save
};

// ---- low-level helpers -------------------------------------------------------

// XXH3 over raw bytes.  Used for content-addressed segment ids and for the
// per-block checksum written at flush time.
inline uint64_t paging_hash(const void* data, size_t bytes) {
    return ling::hash::xxh3(data, bytes);
}

inline std::string hex16(uint64_t h) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) h);
    return std::string(b, 16);
}

inline bool valid_hash16(const std::string& s) {
    if (s.size() != 16 && s.size() != 32) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}


inline std::string kda_dir(const std::string& dir) { return (std::filesystem::path(dir) / "kda").string(); }
inline std::filesystem::path kda_file(const std::string& dir, const std::string& hash16) {
    return std::filesystem::path(kda_dir(dir)) / (hash16 + ".kda");
}

// Content id for a KDA block at one 16K token boundary.  It includes the full
// KDA bytes and the model/format key: byte-identical states at the same context
// fingerprint are the only safe case for cross-checkpoint sharing.
inline std::string content_kda_id(const std::vector<std::vector<float>>& states,
                                  const std::vector<std::vector<float>>& convs,
                                  const sys::RestoreExpect& ex) {
    ling::hash::Xxh3 h1, h2(0x9e3779b97f4a7c15ULL);
    auto mix1 = [&](const void* p, size_t n) { h1.update(p, n); };
    auto mix2 = [&](const void* p, size_t n) { h2.update(p, n); };
    mix1(ex.key.model_id.data(), ex.key.model_id.size());
    mix1(ex.key.quant_tag.data(), ex.key.quant_tag.size());
    mix1(ex.key.engine_version.data(), ex.key.engine_version.size());
    mix1(&ex.key.gguf_fingerprint, sizeof ex.key.gguf_fingerprint);
    mix1(&ex.key.ctx, sizeof ex.key.ctx);
    mix1(&ex.key.kv_q8, sizeof ex.key.kv_q8);
    // The persisted layout is part of the identity: LPK1 (no checksum) and
    // LPK2 (with checksum) must never collide on the same content hash.
    const uint32_t kfmt = kKdaFormatVersion;
    mix1(&kfmt, sizeof kfmt);
    mix1(&ex.n_kda_layers, sizeof ex.n_kda_layers);
    const uint32_t nk = (uint32_t) states.size();
    mix1(&nk, sizeof nk);
    for (const auto& v : states) mix1(v.data(), v.size() * sizeof(float));
    for (const auto& v : convs) mix2(v.data(), v.size() * sizeof(float));
    char b[33] = {};
    std::snprintf(b, sizeof b, "%016llx%016llx",
                  (unsigned long long) h1.digest(), (unsigned long long) h2.digest());
    return std::string(b, 32);
}

inline bool save_kda_file(const std::string& dir, const std::string& hash16,
                          const sys::RestoreExpect& ex, uint32_t n_tokens,
                          const std::vector<std::vector<float>>& states,
                          const std::vector<std::vector<float>>& convs, std::string& err) {
    err.clear();
    if (dir.empty()) { err = "kda directory not configured"; return false; }
    if (!valid_hash16(hash16)) { err = "bad KDA id"; return false; }
    if (states.size() != ex.n_kda_layers || convs.size() != ex.n_kda_layers) {
        err = "KDA layer count mismatch"; return false;
    }
    for (uint32_t i = 0; i < ex.n_kda_layers; ++i) {
        if ((uint64_t) states[i].size() * sizeof(float) != ex.kda_state_bytes ||
            (uint64_t) convs[i].size() * sizeof(float) != ex.kda_conv_bytes) {
            err = "KDA layer buffer size mismatch"; return false;
        }
    }
    std::error_code ec;
    std::filesystem::create_directories(kda_dir(dir), ec);
    if (ec) { err = "cannot create KDA directory: " + ec.message(); return false; }
    const auto final_p = kda_file(dir, hash16);
    if (std::filesystem::exists(final_p, ec) && !ec) {
        // Dedup only for a file written in this exact layout.  A stale or
        // malformed file must be replaced, not silently accepted forever.
        char got_magic[4] = {};
        uint32_t got_ver = 0;
        std::ifstream vf(final_p, std::ios::binary);
        if (vf) {
            vf.read(got_magic, 4);
            vf.read((char*) &got_ver, 4);
        }
        if (vf && std::memcmp(got_magic, kKdaMagic, 4) == 0 && got_ver == kKdaFormatVersion)
            return true;
        // Do NOT delete the old file here: a later write failure would leave
        // every checkpoint referencing this hash unrecoverable.  Write a fresh
        // temp file and rename over the target atomically instead.
    }
    ec.clear();
    const std::string tmp_p = (final_p.string() + ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::ofstream f(tmp_p, std::ios::binary);
    if (!f) { err = "cannot open KDA temp file"; return false; }
    const uint32_t ver = kKdaFormatVersion;
    const uint32_t lm = (uint32_t) ex.key.model_id.size();
    const uint32_t lq = (uint32_t) ex.key.quant_tag.size();
    const uint32_t le = (uint32_t) ex.key.engine_version.size();
    const uint32_t kvq8 = ex.key.kv_q8;
    const uint32_t nk = ex.n_kda_layers;
    f.write(kKdaMagic, 4);
    f.write((const char*) &ver, 4);
    f.write((const char*) &ex.key.gguf_fingerprint, 8);
    f.write((const char*) &ex.key.ctx, 4);
    f.write((const char*) &kvq8, 4);
    f.write((const char*) &n_tokens, 4);
    f.write((const char*) &nk, 4);
    f.write((const char*) &lm, 4);
    f.write((const char*) &lq, 4);
    f.write((const char*) &le, 4);
    char idbuf[32] = {};
    std::memcpy(idbuf, hash16.data(), std::min<size_t>(32, hash16.size()));
    f.write(idbuf, 32);
    const uint64_t chk_placeholder = 0;
    f.write((const char*) &chk_placeholder, kKdaChecksumBytes);
    if (lm) f.write(ex.key.model_id.data(), lm);
    if (lq) f.write(ex.key.quant_tag.data(), lq);
    if (le) f.write(ex.key.engine_version.data(), le);
    for (uint32_t i = 0; i < nk; ++i) {
        const uint64_t sb = (uint64_t) states[i].size() * sizeof(float);
        const uint64_t cb = (uint64_t) convs[i].size() * sizeof(float);
        f.write((const char*) &sb, 8);
        if (sb) f.write((const char*) states[i].data(), (std::streamsize) sb);
        f.write((const char*) &cb, 8);
        if (cb) f.write((const char*) convs[i].data(), (std::streamsize) cb);
    }
    f.close();
    if (!f) { std::filesystem::remove(tmp_p, ec); err = "KDA write failed"; return false; }

    // Checksum covers every byte except the 8-byte checksum field itself.
    std::fstream rf(tmp_p, std::ios::binary | std::ios::in | std::ios::out);
    if (!rf) { std::filesystem::remove(tmp_p, ec); err = "KDA checksum pass failed"; return false; }
    std::vector<char> head((size_t) kKdaChecksumOffset);
    rf.seekg(0);
    rf.read(head.data(), (std::streamsize) head.size());
    if (!rf) { std::filesystem::remove(tmp_p, ec); err = "KDA checksum pass failed"; return false; }
    ling::hash::Xxh3 h;
    h.update(head.data(), head.size());
    rf.seekg((std::streamoff) (kKdaChecksumOffset + kKdaChecksumBytes));
    std::vector<char> chunk(64 * 1024);
    while (rf.good()) {
        rf.read(chunk.data(), (std::streamsize) chunk.size());
        const auto got = rf.gcount();
        if (got > 0) h.update(chunk.data(), (size_t) got);
    }
    const uint64_t chk = h.digest();
    rf.clear();
    rf.seekp((std::streamoff) kKdaChecksumOffset);
    rf.write((const char*) &chk, kKdaChecksumBytes);
    rf.flush();
    if (!rf) { std::filesystem::remove(tmp_p, ec); err = "KDA checksum write failed"; return false; }
    rf.close();
    std::filesystem::rename(tmp_p, final_p, ec);
    if (ec) { std::filesystem::remove(tmp_p, ec); err = "KDA rename failed"; return false; }
    return true;
}

inline bool load_kda_file(const std::string& dir, const std::string& hash16,
                          const sys::RestoreExpect& ex,
                          std::vector<std::vector<float>>& states,
                          std::vector<std::vector<float>>& convs, std::string& err) {
    err.clear();
    if (dir.empty()) { err = "kda directory not configured"; return false; }
    const auto path = kda_file(dir, hash16);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) { err = "KDA file missing"; return false; }
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < kKdaFixedHeaderBytes) { err = "truncated KDA header"; return false; }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open KDA file"; return false; }
    char magic[4] = {}, idbuf[32] = {};
    uint32_t ver = 0, ctx = 0, kvq8 = 0, n_tok = 0, nk = 0, lm = 0, lq = 0, le = 0;
    uint64_t fp = 0, chk = 0;
    f.read(magic, 4); f.read((char*) &ver, 4); f.read((char*) &fp, 8);
    f.read((char*) &ctx, 4); f.read((char*) &kvq8, 4); f.read((char*) &n_tok, 4);
    f.read((char*) &nk, 4); f.read((char*) &lm, 4); f.read((char*) &lq, 4);
    f.read((char*) &le, 4); f.read(idbuf, 32); f.read((char*) &chk, kKdaChecksumBytes);
    if (!f || std::memcmp(magic, kKdaMagic, 4) != 0 || ver != kKdaFormatVersion) {
        err = "bad KDA header"; return false;
    }
    if (fp != ex.key.gguf_fingerprint || ctx != ex.key.ctx || kvq8 != ex.key.kv_q8 ||
        nk != ex.n_kda_layers || lm > kRestoreMaxStrLen || lq > kRestoreMaxStrLen ||
        le > kRestoreMaxStrLen) { err = "KDA key mismatch"; return false; }
    std::string got_id(idbuf, 32);
    while (!got_id.empty() && got_id.back() == '\0') got_id.pop_back();
    if (got_id != hash16) { err = "KDA id mismatch"; return false; }
    std::string fm(lm, '\0'), fq(lq, '\0'), fe(le, '\0');
    if (lm) f.read(&fm[0], lm);
    if (lq) f.read(&fq[0], lq);
    if (le) f.read(&fe[0], le);
    if (!f || fm != ex.key.model_id || fq != ex.key.quant_tag || fe != ex.key.engine_version) {
        err = "KDA model key mismatch"; return false;
    }
    uint64_t expect = kKdaFixedHeaderBytes + lm + lq + le;
    for (uint32_t i = 0; i < nk; ++i) expect += 16ULL + ex.kda_state_bytes + ex.kda_conv_bytes;
    if (expect != fsz) { err = "KDA file size mismatch"; return false; }

    // Verify before touching any payload.  The checksum covers the whole file
    // except the checksum field, so a corrupted header string is caught too.
    {
        ling::hash::Xxh3 h;
        std::vector<char> head((size_t) kKdaChecksumOffset);
        f.clear();
        f.seekg(0);
        f.read(head.data(), (std::streamsize) head.size());
        if (!f) { err = "KDA checksum pass failed"; return false; }
        h.update(head.data(), head.size());
        f.clear();
        f.seekg((std::streamoff) (kKdaChecksumOffset + kKdaChecksumBytes));
        std::vector<char> chunk(64 * 1024);
        while (f.good()) {
            f.read(chunk.data(), (std::streamsize) chunk.size());
            const auto got = f.gcount();
            if (got > 0) h.update(chunk.data(), (size_t) got);
        }
        f.clear();
        if (h.digest() != chk) { err = "KDA checksum mismatch"; return false; }
    }

    const uint64_t payload_off = kKdaFixedHeaderBytes + (uint64_t) lm + lq + le;
    f.clear();
    f.seekg((std::streamoff) payload_off);
    if (!f) { err = "KDA payload seek failed"; return false; }
    states.resize(nk); convs.resize(nk);
    for (uint32_t i = 0; i < nk; ++i) {
        uint64_t sb = 0, cb = 0;
        f.read((char*) &sb, 8);
        if (!f || sb != ex.kda_state_bytes) { err = "KDA state size mismatch"; return false; }
        states[i].resize((size_t) (sb / sizeof(float)));
        if (sb) f.read((char*) states[i].data(), (std::streamsize) sb);
        f.read((char*) &cb, 8);
        if (!f || cb != ex.kda_conv_bytes) { err = "KDA conv size mismatch"; return false; }
        convs[i].resize((size_t) (cb / sizeof(float)));
        if (cb) f.read((char*) convs[i].data(), (std::streamsize) cb);
        if (!f) { err = "truncated KDA layer"; return false; }
    }
    return true;
}


inline std::string segments_dir(const std::string& dir) {
    return (std::filesystem::path(dir) / "segments").string();
}
inline std::string ckpt_dir(const std::string& dir) {
    return (std::filesystem::path(dir) / "ckpt").string();
}
inline std::filesystem::path seg_file(const std::string& dir, const std::string& hash16) {
    return std::filesystem::path(dir) / "segments" / (hash16 + ".seg");
}

// LRU-ish cap over BOTH <dir>/segments/*.seg and <dir>/ckpt/*.ckpt.  max_bytes=0
// means "no cap".  Deleting a .seg can orphan an older .ckpt; load_checkpoint_dir
// verifies every referenced segment exists and skips (logs) orphaned checkpoints.
inline bool enforce_paging_dir_cap(const std::string& dir, uint64_t max_bytes, uint64_t reserve_bytes,
                                   size_t* evicted_out = nullptr, std::string* err = nullptr) {
    if (evicted_out) *evicted_out = 0;
    if (dir.empty()) {
        if (err) *err = "paging directory not configured";
        return false;
    }
    if (max_bytes == 0) return true;
    if (reserve_bytes > max_bytes) {
        if (err) *err = "reservation exceeds paging-dir cap";
        return false;
    }
    struct Entry {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
        uint64_t size = 0;
    };
    std::vector<Entry> files;
    uint64_t total = 0;
    std::error_code ec;
    for (const char* sub : {"segments", "ckpt", "kda"}) {
        const auto sd = std::filesystem::path(dir) / sub;
        if (!std::filesystem::is_directory(sd, ec)) {
            ec.clear();
            continue;
        }
        for (const auto& de : std::filesystem::directory_iterator(sd, ec)) {
            if (ec) break;
            if (!de.is_regular_file(ec) || ec) {
                ec.clear();
                continue;
            }
            const auto ext = de.path().extension().string();
            if (ext != ".seg" && ext != ".ckpt" && ext != ".kda") continue;
            const uint64_t sz = de.file_size(ec);
            if (ec) {
                ec.clear();
                continue;
            }
            auto mt = de.last_write_time(ec);
            if (ec) {
                ec.clear();
                mt = std::filesystem::file_time_type::min();
            }
            if (!checked_add_u64(total, sz, total)) {
                if (err) *err = "paging-dir size overflow";
                return false;
            }
            files.push_back({de.path(), mt, sz});
        }
        ec.clear();
    }
    uint64_t need = 0;
    if (!checked_add_u64(total, reserve_bytes, need)) {
        if (err) *err = "paging-dir size overflow";
        return false;
    }
    if (need <= max_bytes) return true;

    std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) {
        if (a.mtime != b.mtime) return a.mtime < b.mtime;
        return a.path.filename().string() < b.path.filename().string();
    });
    size_t evicted = 0;
    for (const auto& fe : files) {
        if (need <= max_bytes) break;
        std::error_code rc;
        if (std::filesystem::remove(fe.path, rc) && !rc) {
            total = (total >= fe.size) ? (total - fe.size) : 0;
            need = total + reserve_bytes;
            ++evicted;
        }
    }
    if (evicted_out) *evicted_out = evicted;
    if (need > max_bytes) {
        if (err) *err = "unable to free enough room under paging-dir cap";
        return false;
    }
    return true;
}

// ---- segment payload packing -------------------------------------------------
// Payload layout: for each MLA layer i, lat[i] (n_tokens * mla_lat_row_bytes
// bytes, uint8) followed by kpe[i] (n_tokens * mla_kpe_row_bytes bytes, uint16).

inline bool pack_segment_payload(const RestoreExpect& ex,
                                 const std::vector<std::vector<uint8_t>>& lat,
                                 const std::vector<std::vector<uint16_t>>& kpe,
                                 uint32_t n_tokens, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    const uint32_t nl = ex.n_mla_layers;
    if (nl == 0 || n_tokens == 0) {
        err = "empty layer set or token count";
        return false;
    }
    if (lat.size() != nl || kpe.size() != nl) {
        err = "MLA layer count mismatch in segment payload";
        return false;
    }
    uint64_t lat_b = 0, kpe_b = 0, one = 0, total = 0;
    if (!checked_mul_u64(n_tokens, ex.mla_lat_row_bytes, lat_b) ||
        !checked_mul_u64(n_tokens, ex.mla_kpe_row_bytes, kpe_b) ||
        !checked_add_u64(lat_b, kpe_b, one) || !checked_mul_u64(nl, one, total)) {
        err = "segment payload size overflow";
        return false;
    }
    for (uint32_t i = 0; i < nl; ++i) {
        if ((uint64_t) lat[i].size() != lat_b) {
            err = "latent byte count mismatch on MLA layer";
            return false;
        }
        if ((uint64_t) kpe[i].size() * sizeof(uint16_t) != kpe_b) {
            err = "k_pe byte count mismatch on MLA layer";
            return false;
        }
    }
    out.reserve((size_t) total);
    for (uint32_t i = 0; i < nl; ++i) {
        if (!lat[i].empty()) out.insert(out.end(), lat[i].begin(), lat[i].end());
        if (kpe_b) {
            const auto* p = reinterpret_cast<const uint8_t*>(kpe[i].data());
            out.insert(out.end(), p, p + kpe_b);
        }
    }
    return true;
}

inline bool unpack_segment_payload(const RestoreExpect& ex, const std::vector<uint8_t>& payload,
                                   uint32_t n_tokens, std::vector<std::vector<uint8_t>>& lat,
                                   std::vector<std::vector<uint16_t>>& kpe, std::string& err) {
    lat.clear();
    kpe.clear();
    const uint32_t nl = ex.n_mla_layers;
    uint64_t lat_b = 0, kpe_b = 0, one = 0, total = 0;
    if (!checked_mul_u64(n_tokens, ex.mla_lat_row_bytes, lat_b) ||
        !checked_mul_u64(n_tokens, ex.mla_kpe_row_bytes, kpe_b) ||
        !checked_add_u64(lat_b, kpe_b, one) || !checked_mul_u64(nl, one, total)) {
        err = "segment payload size overflow";
        return false;
    }
    if ((uint64_t) payload.size() != total) {
        err = "segment payload byte count mismatch";
        return false;
    }
    if (kpe_b % sizeof(uint16_t)) {
        err = "misaligned k_pe size";
        return false;
    }
    lat.resize(nl);
    kpe.resize(nl);
    size_t off = 0;
    for (uint32_t i = 0; i < nl; ++i) {
        lat[i].assign(payload.begin() + (std::ptrdiff_t) off,
                      payload.begin() + (std::ptrdiff_t) (off + lat_b));
        off += (size_t) lat_b;
        kpe[i].resize((size_t) (kpe_b / sizeof(uint16_t)));
        if (kpe_b) std::memcpy(kpe[i].data(), payload.data() + off, (size_t) kpe_b);
        off += (size_t) kpe_b;
    }
    return true;
}

// ---- segment files -----------------------------------------------------------

// Writes <dir>/segments/<hash16>.seg atomically.  `hash16` is the caller's
// content id; the payload integrity is the header checksum verified on read.
// If the file already exists the write is skipped = natural deduplication.

inline std::string unique_tmp(const std::filesystem::path& final_p) {
    static std::atomic<uint64_t> seq{0};
    return final_p.string() + ".tmp." + std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
}

inline bool save_segment_file(const std::string& dir, const std::string& hash16,
                              const RestoreExpect& ex, uint32_t n_tokens,
                              const std::vector<uint8_t>& payload, std::string& err,
                              uint64_t max_dir_bytes = 0) {
    if (dir.empty()) {
        err = "paging directory not configured";
        return false;
    }
    if (!valid_hash16(hash16)) {
        err = "segment hash must be 16 hex chars";
        return false;
    }
    if (n_tokens == 0) {
        err = "segment token count is zero";
        return false;
    }
    uint64_t lat_b = 0, kpe_b = 0, one = 0, expect = 0;
    if (!checked_mul_u64(n_tokens, ex.mla_lat_row_bytes, lat_b) ||
        !checked_mul_u64(n_tokens, ex.mla_kpe_row_bytes, kpe_b) ||
        !checked_add_u64(lat_b, kpe_b, one) || !checked_mul_u64(ex.n_mla_layers, one, expect)) {
        err = "segment byte-size overflow";
        return false;
    }
    if ((uint64_t) payload.size() != expect) {
        err = "segment payload byte count mismatch";
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(segments_dir(dir), ec);
    if (ec) {
        err = "cannot create segments directory: " + ec.message();
        return false;
    }
    const auto final_p = seg_file(dir, hash16);
    if (std::filesystem::exists(final_p, ec) && !ec) {
        (void) enforce_paging_dir_cap(dir, max_dir_bytes, 0, nullptr, nullptr);
        return true;  // dedup: identical content hash, no rewrite
    }
    ec.clear();
    uint64_t reserve = 0;
    if (!checked_add_u64(kSegFixedHeaderBytes, (uint64_t) payload.size(), reserve) ||
        !enforce_paging_dir_cap(dir, max_dir_bytes, reserve, nullptr, &err)) {
        return false;
    }

    const std::string tmp_p = unique_tmp(final_p);
    std::ofstream f(tmp_p, std::ios::binary);
    if (!f) {
        err = "cannot open segment temp file " + tmp_p;
        return false;
    }
    const uint32_t ver = kSegFormatVersion;
    const uint32_t nl = ex.n_mla_layers;
    const uint32_t nt = n_tokens;
    const uint32_t kvq8 = ex.key.kv_q8;
    const uint64_t pbytes = (uint64_t) payload.size();
    const uint64_t checksum = paging_hash(payload.data(), payload.size());
    f.write(kSegMagic, 4);
    f.write((const char*) &ver, 4);
    char idbuf[32] = {};
    std::memcpy(idbuf, hash16.data(), std::min<size_t>(32, hash16.size()));
    f.write(idbuf, 32);
    f.write((const char*) &nl, 4);
    f.write((const char*) &nt, 4);
    f.write((const char*) &kvq8, 4);
    f.write((const char*) &pbytes, 8);
    f.write((const char*) &checksum, 8);
    if (pbytes) f.write((const char*) payload.data(), (std::streamsize) pbytes);
    f.close();
    if (!f) {
        std::filesystem::remove(tmp_p, ec);
        err = "write failed on " + tmp_p;
        return false;
    }
    std::filesystem::rename(tmp_p, final_p, ec);
    if (ec) {
        std::filesystem::remove(tmp_p, ec);
        err = "rename failed on " + final_p.string() + ": " + ec.message();
        return false;
    }
    (void) enforce_paging_dir_cap(dir, max_dir_bytes, 0, nullptr, nullptr);
    return true;
}

// Reads <dir>/segments/<hash16>.seg; verifies magic/version/hash-field/payload
// size/XXH3 checksum.  `out` receives the raw payload (use unpack_segment_payload).
inline bool load_segment_file(const std::string& dir, const std::string& hash16,
                              std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (!valid_hash16(hash16)) {
        err = "segment hash must be 16 hex chars";
        return false;
    }
    const auto p = seg_file(dir, hash16);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec) || ec) {
        err = "segment file not found: " + p.string();
        return false;
    }
    const uint64_t fsz = std::filesystem::file_size(p, ec);
    if (ec || fsz < kSegFixedHeaderBytes) {
        err = "truncated segment header";
        return false;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        err = "cannot open segment file";
        return false;
    }
    char magic[4] = {}, h[32] = {};
    uint32_t ver = 0, nl = 0, nt = 0, kvq8 = 0;
    uint64_t pbytes = 0, checksum = 0;
    f.read(magic, 4);
    f.read((char*) &ver, 4);
    f.read(h, 32);
    f.read((char*) &nl, 4);
    f.read((char*) &nt, 4);
    f.read((char*) &kvq8, 4);
    f.read((char*) &pbytes, 8);
    f.read((char*) &checksum, 8);
    if (!f) {
        err = "short segment header read";
        return false;
    }
    if (std::memcmp(magic, kSegMagic, 4) != 0) {
        err = "bad segment magic (expected LPS1)";
        return false;
    }
    if (ver != kSegFormatVersion) {
        err = "segment format version mismatch";
        return false;
    }
    size_t hl = 0;
    while (hl < 32 && h[hl] != '\0') ++hl;
    if (std::string(h, hl) != hash16) {
        err = "segment hash field does not match file name";
        return false;
    }
    if (kvq8 > 3 || nl == 0 || nt == 0) {
        err = "invalid segment header counts";
        return false;
    }
    uint64_t expect_fsz = 0;
    if (!checked_add_u64(kSegFixedHeaderBytes, pbytes, expect_fsz) || expect_fsz != fsz) {
        err = "segment file size mismatch";
        return false;
    }
    out.resize((size_t) pbytes);
    if (pbytes) {
        f.read((char*) out.data(), (std::streamsize) pbytes);
        if (!f || (uint64_t) f.gcount() != pbytes) {
            out.clear();
            err = "truncated segment payload";
            return false;
        }
    }
    if (paging_hash(out.data(), out.size()) != checksum) {
        out.clear();
        err = "segment checksum mismatch";
        return false;
    }
    return true;
}

namespace detail {

// Checkpoint id = XXH3 over the same key fields RestoreExpect uses plus the
// logical contents.  Used as <rid16>.ckpt file name; stable for identical ckpts.
inline std::string checkpoint_hash(const SegCheckpoint& ck, const RestoreExpect& ex) {
    ling::hash::Xxh3 hasher;
    auto mix = [&](const void* p, size_t n) { hasher.update(p, n); };
    mix(ex.key.model_id.data(), ex.key.model_id.size());
    mix(ex.key.quant_tag.data(), ex.key.quant_tag.size());
    mix(ex.key.engine_version.data(), ex.key.engine_version.size());
    mix(&ex.key.gguf_fingerprint, sizeof ex.key.gguf_fingerprint);
    mix(&ex.key.ctx, sizeof ex.key.ctx);
    mix(&ex.key.kv_q8, sizeof ex.key.kv_q8);
    const int32_t rd = (int32_t) ck.rope_delta;
    const int32_t nkv = (int32_t) ck.n_kv;
    mix(&rd, sizeof rd);
    mix(&nkv, sizeof nkv);
    mix(ck.kda_hash.data(), ck.kda_hash.size());
    mix(&ck.kda_n_tokens, sizeof ck.kda_n_tokens);
    for (int t : ck.tokens) {
        const int32_t v = (int32_t) t;
        mix(&v, sizeof v);
    }
    for (const auto& pr : ck.pics) {
        mix(&pr.first, sizeof pr.first);
        mix(&pr.second, sizeof pr.second);
    }
    for (const auto& sr : ck.segs) {
        mix(sr.hash16.data(), sr.hash16.size());
        const int32_t n = (int32_t) sr.n_tokens;
        mix(&n, sizeof n);
    }
    const int32_t nmla = (int32_t) ck.layer_segs.size();
    mix(&nmla, sizeof nmla);
    for (const auto& block : ck.layer_segs) {
        const int32_t nl = (int32_t) block.size();
        mix(&nl, sizeof nl);
        for (const auto& sr : block) {
            mix(sr.hash16.data(), sr.hash16.size());
            const int32_t n = (int32_t) sr.n_tokens;
            mix(&n, sizeof n);
        }
    }
    return hex16(hasher.digest());
}

// Validate + parse one .ckpt file.  All RestoreKey fields are checked against
// `ex` exactly as load_restore_file does; mismatches land in `reason`.
inline bool load_checkpoint_file(const std::filesystem::path& path, const RestoreExpect& ex,
                                 SegCheckpoint& out, std::string& reason,
                                 bool skip_kda = false) {
    out = SegCheckpoint{};
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        reason = "not a regular file";
        return false;
    }
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < kCkptFixedHeaderBytes) {
        reason = "truncated checkpoint header";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        reason = "cannot open checkpoint file";
        return false;
    }
    char magic[4] = {}, kda_id[32] = {};
    uint32_t ver = 0, ctx = 0, kvq8 = 0, nt = 0, np = 0, nk = 0, nseg = 0, nmla = 0;
    uint32_t lm = 0, lq = 0, le = 0, kda_tok = 0;
    uint64_t fp = 0;
    int32_t rd = 0, nkv = 0;
    f.read(magic, 4);
    f.read((char*) &ver, 4);
    f.read((char*) &fp, 8);
    f.read((char*) &ctx, 4);
    f.read((char*) &kvq8, 4);
    f.read((char*) &rd, 4);
    f.read((char*) &nt, 4);
    f.read((char*) &np, 4);
    f.read((char*) &nk, 4);
    f.read((char*) &nseg, 4);
    f.read((char*) &nkv, 4);
    f.read((char*) &lm, 4);
    f.read((char*) &lq, 4);
    f.read((char*) &le, 4);
    f.read((char*) &nmla, 4);
    f.read(kda_id, 32);
    f.read((char*) &kda_tok, 4);
    if (!f) {
        reason = "short checkpoint header read";
        return false;
    }
    if (std::memcmp(magic, kCkptMagic, 4) != 0) {
        reason = "bad checkpoint magic (expected LPC1)";
        return false;
    }
    if (ver != kCkptFormatVersion) {
        reason = "checkpoint format version mismatch";
        return false;
    }
    if (lm > kRestoreMaxStrLen || lq > kRestoreMaxStrLen || le > kRestoreMaxStrLen) {
        reason = "oversized model-key string";
        return false;
    }
    if (nmla != 0 && nmla != ex.n_mla_layers) {
        reason = "MLA layer count mismatch";
        return false;
    }
    const uint64_t key_str_b = (uint64_t) lm + (uint64_t) lq + (uint64_t) le;
    if (kCkptFixedHeaderBytes + key_str_b > fsz) {
        reason = "truncated model key";
        return false;
    }
    std::string fm(lm, '\0'), fq(lq, '\0'), fe(le, '\0');
    if (lm) f.read(&fm[0], (std::streamsize) lm);
    if (lq) f.read(&fq[0], (std::streamsize) lq);
    if (le) f.read(&fe[0], (std::streamsize) le);
    if (!f) {
        reason = "short model-key read";
        return false;
    }
    if (fe != ex.key.engine_version) {
        reason = "engine version mismatch";
        return false;
    }
    if (fm != ex.key.model_id) {
        reason = "model mismatch";
        return false;
    }
    if (fq != ex.key.quant_tag) {
        reason = "quant mismatch";
        return false;
    }
    if (fp != ex.key.gguf_fingerprint) {
        reason = "GGUF fingerprint mismatch";
        return false;
    }
    if (ctx != ex.key.ctx) {
        reason = "context mismatch";
        return false;
    }
    if (kvq8 > 3 || kvq8 != ex.key.kv_q8) {
        reason = "KV format mismatch";
        return false;
    }
    if (nk != ex.n_kda_layers) {
        reason = "KDA layer count mismatch";
        return false;
    }
    if (nt == 0 || nt >= ex.key.ctx) {
        reason = "token count out of range";
        return false;
    }
    if (np > nt || np > kRestoreMaxPics) {
        reason = "picture count out of range";
        return false;
    }
    if (nkv <= 0 || (uint32_t) nkv > ex.key.ctx) {
        reason = "n_kv out of range";
        return false;
    }
    if (nseg == 0 || nseg > nt) {
        reason = "segment count out of range";
        return false;
    }
    {
        std::string id(kda_id, 32);
        while (!id.empty() && id.back() == '\0') id.pop_back();
        if (!valid_hash16(id) || kda_tok == 0 || kda_tok > nt) {
            reason = "bad KDA block reference";
            return false;
        }
    }
    uint64_t tok_b = 0, pic_b = 0, seg_count = 0, expect = 0;
    if (!checked_mul_u64(nt, (uint64_t) sizeof(int32_t), tok_b) ||
        !checked_mul_u64(np, (uint64_t) (sizeof(int64_t) + sizeof(uint64_t)), pic_b) ||
        !checked_mul_u64(nmla == 0 ? (uint64_t) nseg : (uint64_t) nseg * (uint64_t) nmla,
                         (uint64_t) (32 + sizeof(int32_t)), seg_count) ||
        !checked_add_u64(kCkptFixedHeaderBytes, key_str_b, expect) ||
        !checked_add_u64(expect, tok_b, expect) || !checked_add_u64(expect, pic_b, expect) ||
        !checked_add_u64(expect, seg_count, expect)) {
        reason = "checkpoint byte-size overflow";
        return false;
    }
    if (expect != fsz) {
        reason = "checkpoint file size mismatch";
        return false;
    }
    if ((ex.kda_state_bytes % sizeof(float)) != 0 || (ex.kda_conv_bytes % sizeof(float)) != 0) {
        reason = "misaligned expected KDA buffer size";
        return false;
    }

    out.rid = path.stem().string();
    out.kda_hash.assign(kda_id, 32);
    while (!out.kda_hash.empty() && out.kda_hash.back() == '\0') out.kda_hash.pop_back();
    out.kda_n_tokens = kda_tok;
    out.tokens.resize(nt);
    for (uint32_t i = 0; i < nt; ++i) {
        int32_t t = -1;
        f.read((char*) &t, 4);
        if (!f) {
            reason = "truncated token array";
            return false;
        }
        if (t < 0 || (uint32_t) t >= ex.vocab) {
            reason = "token id out of range";
            return false;
        }
        out.tokens[i] = (int) t;
    }
    out.pics.resize(np);
    for (uint32_t i = 0; i < np; ++i) {
        f.read((char*) &out.pics[i].first, sizeof(int64_t));
        f.read((char*) &out.pics[i].second, sizeof(uint64_t));
        if (!f) {
            reason = "truncated picture metadata";
            return false;
        }
        if (out.pics[i].first < 0 || (uint64_t) out.pics[i].first >= (uint64_t) nt) {
            reason = "picture start offset out of token range";
            return false;
        }
    }
    // v7 checkpoints carry only a KDA block hash; states/convs are materialized
    // from kda/<hash>.kda.  `skip_kda` is retained for API compatibility.
    (void) skip_kda;

    auto read_ref = [&](SegRef& sr) -> bool {
        char hh[32] = {};
        int32_t st = 0;
        f.read(hh, 32);
        f.read((char*) &st, 4);
        if (!f) {
            reason = "truncated segment list";
            return false;
        }
        size_t hl = 0;
        while (hl < 32 && hh[hl] != '\0') ++hl;
        sr.hash16 = std::string(hh, hl);
        if (!valid_hash16(sr.hash16)) {
            reason = "bad segment hash in checkpoint";
            return false;
        }
        if (st <= 0 || (uint32_t) st > nt) {
            reason = "segment token count out of range";
            return false;
        }
        sr.n_tokens = (int) st;
        return true;
    };

    if (nmla == 0) {
        out.segs.resize(nseg);
        int64_t sum_tokens = 0;
        for (uint32_t i = 0; i < nseg; ++i) {
            if (!read_ref(out.segs[i])) return false;
            sum_tokens += out.segs[i].n_tokens;
        }
        if (sum_tokens != (int64_t) nt) {
            reason = "segment token counts do not sum to token array";
            return false;
        }
    } else {
        out.layer_segs.assign(nseg, {});
        int64_t sum_tokens = 0;
        for (uint32_t b = 0; b < nseg; ++b) {
            out.layer_segs[b].resize(nmla);
            int32_t block_tokens = -1;
            for (uint32_t l = 0; l < nmla; ++l) {
                if (!read_ref(out.layer_segs[b][l])) return false;
                if (block_tokens < 0) block_tokens = out.layer_segs[b][l].n_tokens;
                else if (block_tokens != out.layer_segs[b][l].n_tokens) {
                    reason = "layer shards disagree on block token count";
                    return false;
                }
            }
            sum_tokens += block_tokens;
        }
        if (sum_tokens != (int64_t) nt) {
            reason = "block token counts do not sum to token array";
            return false;
        }
    }
    out.rope_delta = (int) rd;
    out.kv_q8 = kvq8;
    out.n_kv = (int) nkv;
    return true;
}

}  // namespace detail

// Writes <dir>/ckpt/<rid16>.ckpt atomically.  The rid is the content hash of
// the checkpoint (XXH3, same hash family as RestoreExpect's key check).  `max_dir_bytes`
// = 0 disables the cap; pass o_.restore_dir_max_mb << 20 from the model.
inline bool save_checkpoint_file(const std::string& dir, const SegCheckpoint& ck,
                                 const RestoreExpect& ex, std::string& err,
                                 uint64_t max_dir_bytes = 0) {
    if (dir.empty()) {
        err = "paging directory not configured";
        return false;
    }
    if (ex.key.model_id.size() > kRestoreMaxStrLen || ex.key.quant_tag.size() > kRestoreMaxStrLen ||
        ex.key.engine_version.size() > kRestoreMaxStrLen) {
        err = "model key string too long";
        return false;
    }
    if (ck.tokens.empty() || ck.tokens.size() >= ex.key.ctx) {
        err = "token count out of range";
        return false;
    }
    if (ck.pics.size() > ck.tokens.size() || ck.pics.size() > kRestoreMaxPics) {
        err = "picture count out of range";
        return false;
    }
    for (int t : ck.tokens) {
        if (t < 0 || (uint32_t) t >= ex.vocab) {
            err = "token id out of range";
            return false;
        }
    }
    for (const auto& pr : ck.pics) {
        if (pr.first < 0 || (uint64_t) pr.first >= ck.tokens.size()) {
            err = "picture offset out of token range";
            return false;
        }
    }
    if (!valid_hash16(ck.kda_hash) || ck.kda_n_tokens == 0 ||
        ck.kda_n_tokens != ck.tokens.size()) {
        err = "bad KDA block reference (checkpoints must sit at a KDA block boundary)";
        return false;
    }
    if (ck.kv_q8 != ex.key.kv_q8) {
        err = "KV format mismatch with RestoreExpect";
        return false;
    }

    const bool layered = !ck.layer_segs.empty();
    if (layered && !ck.segs.empty()) {
        err = "checkpoint mixes flat and per-layer segment layouts";
        return false;
    }
    const uint32_t nseg = (uint32_t) (layered ? ck.layer_segs.size() : ck.segs.size());
    if (nseg == 0) {
        err = "no segments referenced by checkpoint";
        return false;
    }
    if (layered && ex.n_mla_layers == 0) {
        err = "per-layer checkpoint has no MLA layers";
        return false;
    }

    // Validate every reference and make sure token counts line up with the
    // token array.  In per-layer mode every layer of a block must cover the
    // same token range.
    int64_t sum_tokens = 0;
    auto validate_ref = [&](const SegRef& sr) -> bool {
        if (!valid_hash16(sr.hash16)) {
            err = "bad segment hash in checkpoint";
            return false;
        }
        if (sr.n_tokens <= 0 || (uint64_t) sr.n_tokens > ck.tokens.size()) {
            err = "segment token count out of range";
            return false;
        }
        return true;
    };
    if (layered) {
        for (const auto& block : ck.layer_segs) {
            if (block.size() != ex.n_mla_layers) {
                err = "per-layer checkpoint has a block with the wrong layer count";
                return false;
            }
            int block_tokens = -1;
            for (const auto& sr : block) {
                if (!validate_ref(sr)) return false;
                if (block_tokens < 0) block_tokens = sr.n_tokens;
                else if (block_tokens != sr.n_tokens) {
                    err = "layer shards disagree on block token count";
                    return false;
                }
            }
            sum_tokens += block_tokens;
        }
    } else {
        for (const auto& sr : ck.segs) {
            if (!validate_ref(sr)) return false;
            sum_tokens += sr.n_tokens;
        }
    }
    if (sum_tokens != (int64_t) ck.tokens.size()) {
        err = "segment token counts do not sum to token array";
        return false;
    }

    const int32_t nkv = ck.n_kv > 0 ? (int32_t) ck.n_kv : (int32_t) ck.tokens.size();
    if (nkv <= 0 || (uint32_t) nkv > ex.key.ctx) {
        err = "n_kv out of range";
        return false;
    }
    SegCheckpoint saved = ck;
    saved.n_kv = nkv;

    const uint64_t key_str_b = (uint64_t) ex.key.model_id.size() + (uint64_t) ex.key.quant_tag.size() +
                               (uint64_t) ex.key.engine_version.size();
    const uint32_t nt = (uint32_t) saved.tokens.size();
    const uint32_t np = (uint32_t) saved.pics.size();
    const uint32_t nk = ex.n_kda_layers;
    const uint32_t nmla = layered ? ex.n_mla_layers : 0;
    const uint64_t ref_count = layered ? (uint64_t) nseg * (uint64_t) nmla : (uint64_t) nseg;
    uint64_t tok_b = 0, pic_b = 0, seg_b = 0, expect = 0;
    if (!checked_mul_u64(nt, (uint64_t) sizeof(int32_t), tok_b) ||
        !checked_mul_u64(np, (uint64_t) (sizeof(int64_t) + sizeof(uint64_t)), pic_b) ||
        !checked_mul_u64(ref_count, (uint64_t) (32 + sizeof(int32_t)), seg_b) ||
        !checked_add_u64(kCkptFixedHeaderBytes, key_str_b, expect) ||
        !checked_add_u64(expect, tok_b, expect) || !checked_add_u64(expect, pic_b, expect) ||
        !checked_add_u64(expect, seg_b, expect)) {
        err = "checkpoint byte-size overflow";
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(ckpt_dir(dir), ec);
    if (ec) {
        err = "cannot create checkpoint directory: " + ec.message();
        return false;
    }
    if (!enforce_paging_dir_cap(dir, max_dir_bytes, expect, nullptr, &err)) return false;

    const std::string rid = detail::checkpoint_hash(saved, ex);
    const auto final_p = std::filesystem::path(dir) / "ckpt" / (rid + ".ckpt");
    const std::string tmp_p = unique_tmp(final_p);
    std::ofstream f(tmp_p, std::ios::binary);
    if (!f) {
        err = "cannot open checkpoint temp file " + tmp_p;
        return false;
    }
    const uint32_t ver = kCkptFormatVersion;
    const uint32_t len_m = (uint32_t) ex.key.model_id.size();
    const uint32_t len_q = (uint32_t) ex.key.quant_tag.size();
    const uint32_t len_e = (uint32_t) ex.key.engine_version.size();
    const int32_t rdelta = (int32_t) saved.rope_delta;
    const uint32_t kvq8 = ex.key.kv_q8;
    f.write(kCkptMagic, 4);
    f.write((const char*) &ver, 4);
    f.write((const char*) &ex.key.gguf_fingerprint, 8);
    f.write((const char*) &ex.key.ctx, 4);
    f.write((const char*) &kvq8, 4);
    f.write((const char*) &rdelta, 4);
    f.write((const char*) &nt, 4);
    f.write((const char*) &np, 4);
    f.write((const char*) &nk, 4);
    f.write((const char*) &nseg, 4);
    f.write((const char*) &nkv, 4);
    f.write((const char*) &len_m, 4);
    f.write((const char*) &len_q, 4);
    f.write((const char*) &len_e, 4);
    f.write((const char*) &nmla, 4);
    char kda_idbuf[32] = {};
    std::memcpy(kda_idbuf, saved.kda_hash.data(), std::min<size_t>(32, saved.kda_hash.size()));
    f.write(kda_idbuf, 32);
    f.write((const char*) &saved.kda_n_tokens, 4);
    if (len_m) f.write(ex.key.model_id.data(), (std::streamsize) len_m);
    if (len_q) f.write(ex.key.quant_tag.data(), (std::streamsize) len_q);
    if (len_e) f.write(ex.key.engine_version.data(), (std::streamsize) len_e);
    for (uint32_t i = 0; i < nt; ++i) {
        const int32_t v = (int32_t) saved.tokens[i];
        f.write((const char*) &v, 4);
    }
    for (const auto& pr : saved.pics) {
        f.write((const char*) &pr.first, sizeof pr.first);
        f.write((const char*) &pr.second, sizeof pr.second);
    }
    // v7: KDA lives in kda/<kda_hash>.kda, not inline in the checkpoint.
    auto write_ref = [&](const SegRef& sr) {
        char idbuf[32] = {};
        std::memcpy(idbuf, sr.hash16.data(), std::min<size_t>(32, sr.hash16.size()));
        f.write(idbuf, 32);
        const int32_t st = (int32_t) sr.n_tokens;
        f.write((const char*) &st, 4);
    };
    if (layered) {
        for (const auto& block : saved.layer_segs)
            for (const auto& sr : block) write_ref(sr);
    } else {
        for (const auto& sr : saved.segs) write_ref(sr);
    }
    f.close();
    if (!f) {
        std::filesystem::remove(tmp_p, ec);
        err = "write failed on " + tmp_p;
        return false;
    }
    std::filesystem::rename(tmp_p, final_p, ec);
    if (ec) {
        std::filesystem::remove(tmp_p, ec);
        err = "rename failed on " + final_p.string() + ": " + ec.message();
        return false;
    }
    (void) enforce_paging_dir_cap(dir, max_dir_bytes, 0, nullptr, nullptr);
    return true;
}

inline bool load_checkpoint_dir(const std::string& dir, const RestoreExpect& ex,
                                std::vector<SegCheckpoint>& out,
                                std::vector<std::string>* skipped = nullptr,
                                uint64_t max_dir_bytes = 0,
                                const std::vector<std::string>* allowed_rids = nullptr) {
    if (dir.empty()) return false;
    std::error_code ec;
    const auto cdir = ckpt_dir(dir);
    if (!std::filesystem::is_directory(cdir, ec)) return false;
    if (max_dir_bytes > 0) (void) enforce_paging_dir_cap(dir, max_dir_bytes, 0, nullptr, nullptr);

    struct FileRec {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
    };
    std::vector<FileRec> files;
    for (const auto& de : std::filesystem::directory_iterator(cdir, ec)) {
        if (ec) break;
        if (de.path().extension() != ".ckpt") continue;
        auto mt = de.last_write_time(ec);
        if (ec) {
            ec.clear();
            mt = std::filesystem::file_time_type::min();
        }
        files.push_back({de.path(), mt});
    }
    std::sort(files.begin(), files.end(), [](const FileRec& a, const FileRec& b) {
        if (a.mtime != b.mtime) return a.mtime > b.mtime;
        return a.path.filename().string() > b.path.filename().string();
    });

    for (const auto& fr : files) {
        // The SQLite index is the single source of truth: a .ckpt file it no longer lists
        // (GC'd, orphaned, or an index.db that vanished) is treated as expired and skipped.
        if (allowed_rids) {
            const std::string rid = fr.path.stem().string();
            bool listed = false;
            for (const auto& a : *allowed_rids) {
                if (a == rid) { listed = true; break; }
            }
            if (!listed) continue;
        }
        SegCheckpoint ck;
        std::string reason;
        if (!detail::load_checkpoint_file(fr.path, ex, ck, reason)) {
            if (skipped) {
                skipped->push_back("ling paging ckpt: skipping " + fr.path.filename().string() + ": " + reason);
            }
            continue;
        }
        bool complete = true;
        auto check_ref = [&](const SegRef& sr) -> bool {
            std::error_code se;
            if (!std::filesystem::is_regular_file(seg_file(dir, sr.hash16), se) || se) {
                if (skipped) {
                    skipped->push_back("ling paging ckpt: skipping " + fr.path.filename().string() +
                                       ": missing segment " + sr.hash16);
                }
                return false;
            }
            return true;
        };
        if (!ck.layer_segs.empty()) {
            for (const auto& block : ck.layer_segs) {
                for (const auto& sr : block) {
                    if (!check_ref(sr)) { complete = false; break; }
                }
                if (!complete) break;
            }
        } else {
            for (const auto& sr : ck.segs) {
                if (!check_ref(sr)) { complete = false; break; }
            }
        }
        if (!complete) continue;
        out.push_back(std::move(ck));
    }
    return true;
}

// Lightweight startup catalog: read ckpt headers, token/picture metadata and
// block refs, but skip the (large) KDA payload and do not touch any block file.
// A checkpoint is materialized only when admit() actually selects its prefix.
inline bool load_checkpoint_catalog(const std::string& dir, const RestoreExpect& ex,
                                    std::vector<SegCheckpoint>& out,
                                    std::vector<std::string>* skipped = nullptr,
                                    const std::vector<std::string>* allowed_rids = nullptr) {
    if (dir.empty()) return false;
    std::error_code ec;
    const auto cdir = ckpt_dir(dir);
    if (!std::filesystem::is_directory(cdir, ec)) return true;   // empty cache

    for (const auto& de : std::filesystem::directory_iterator(cdir, ec)) {
        if (ec) break;
        if (de.path().extension() != ".ckpt") continue;
        const std::string rid = de.path().stem().string();
        if (allowed_rids) {
            bool listed = false;
            for (const auto& a : *allowed_rids) {
                if (a == rid) { listed = true; break; }
            }
            if (!listed) continue;
        }
        SegCheckpoint ck;
        std::string reason;
        if (!detail::load_checkpoint_file(de.path(), ex, ck, reason, /*skip_kda=*/true)) {
            if (skipped) skipped->push_back("ling kv-store catalog: skipping " + rid + ": " + reason);
            continue;
        }
        out.push_back(std::move(ck));
    }
    return true;
}

}  // namespace ling::paging_restore
