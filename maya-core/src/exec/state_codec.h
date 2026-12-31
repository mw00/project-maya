// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Binary serialization helpers for Q4RS (full sequence state) and Q4RF
// (fixed/uncuttable restore point) across plug-in gpu_model and cpu_model
// sessions. Every read validates bounds and headers before any mutation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::exec {

constexpr uint32_t kMagicQ4RS        = 0x53523451u;  // "Q4RS"
constexpr uint32_t kMagicQ4RF        = 0x46523451u;  // "Q4RF"
constexpr uint32_t kPluginStateVer   = 2u;           // single-stage plug-in module record
constexpr uint32_t kMultiStageVer    = 3u;           // multi-stage container wrapping per-stage v2 records

enum class state_variant : uint32_t {
    generic = 0,
    ik2     = 1,
    nc      = 2,
    glm53   = 3,
    ds4     = 4,
    hy4     = 5
};

class StateWriter {
public:
    explicit StateWriter(std::vector<uint8_t> &out) : out_(out) {}

    void u8(uint8_t v) { out_.push_back(v); }

    void u32(uint32_t v) {
        out_.push_back(static_cast<uint8_t>(v & 0xffu));
        out_.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
        out_.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
        out_.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
    }

    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }

    void u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) {
            out_.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
        }
    }

    void str(const std::string &s) {
        u32(static_cast<uint32_t>(s.size()));
        if (!s.empty()) {
            out_.insert(out_.end(), s.begin(), s.end());
        }
    }

    void reserve_extra(size_t extra) {
        if (extra > 0) {
            out_.reserve(out_.size() + extra);
        }
    }

    size_t size() const noexcept { return out_.size(); }
    uint8_t *data() noexcept { return out_.data(); }

    uint8_t *alloc_bytes(size_t n) {
        u64(static_cast<uint64_t>(n));
        if (n == 0) {
            return nullptr;
        }
        const size_t off = out_.size();
        out_.resize(off + n);
        return out_.data() + off;
    }

    void bytes(const void *p, size_t n) {
        u64(static_cast<uint64_t>(n));
        if (n > 0) {
            const uint8_t *b = static_cast<const uint8_t *>(p);
            out_.insert(out_.end(), b, b + n);
        }
    }

    void raw(const void *p, size_t n) {
        if (n > 0) {
            const uint8_t *b = static_cast<const uint8_t *>(p);
            out_.insert(out_.end(), b, b + n);
        }
    }

private:
    std::vector<uint8_t> &out_;
};

class StateReader {
public:
    StateReader(const uint8_t *data, size_t n) : data_(data), n_(n) {}

    size_t remaining() const { return n_ - pos_; }
    size_t offset() const { return pos_; }
    bool   eof() const { return pos_ == n_; }

    uint8_t u8() {
        require(1u, "truncated u8");
        return data_[pos_++];
    }

    uint32_t u32() {
        require(4u, "truncated u32");
        const uint32_t v = static_cast<uint32_t>(data_[pos_]) |
                           (static_cast<uint32_t>(data_[pos_ + 1u]) << 8) |
                           (static_cast<uint32_t>(data_[pos_ + 2u]) << 16) |
                           (static_cast<uint32_t>(data_[pos_ + 3u]) << 24);
        pos_ += 4u;
        return v;
    }

    int32_t i32() { return static_cast<int32_t>(u32()); }

    uint64_t u64() {
        require(8u, "truncated u64");
        uint64_t v = 0;
        for (int b = 0; b < 8; ++b) {
            v |= static_cast<uint64_t>(data_[pos_ + static_cast<size_t>(b)]) << (8 * b);
        }
        pos_ += 8u;
        return v;
    }

    std::string str(size_t max_len = 256u) {
        const uint32_t len = u32();
        if (len > max_len) throw std::runtime_error("state codec: string length exceeds limit");
        require(len, "truncated string");
        std::string s(reinterpret_cast<const char *>(data_ + pos_), len);
        pos_ += len;
        return s;
    }

    const uint8_t *slice(size_t &len_out) {
        const uint64_t len = u64();
        if (len > remaining()) throw std::runtime_error("state codec: buffer length exceeds remaining bytes");
        len_out = static_cast<size_t>(len);
        const uint8_t *p = data_ + pos_;
        pos_ += len_out;
        return p;
    }

    void require_eof() const {
        if (pos_ != n_) throw std::runtime_error("state codec: trailing bytes in state record");
    }

private:
    void require(size_t k, const char *what) const {
        if (k > remaining()) throw std::runtime_error(std::string("state codec: ") + what);
    }

    const uint8_t *data_ = nullptr;
    size_t         n_    = 0;
    size_t         pos_  = 0;
};

struct StateHeader {
    uint32_t    magic       = 0;
    uint32_t    version     = 0;
    std::string module_id;
    uint32_t    variant     = 0;
    uint32_t    n_layer     = 0;
    uint32_t    stage_begin = 0;
    uint32_t    stage_end   = 0;
    uint32_t    n_embd      = 0;
    uint32_t    n_vocab     = 0;
    uint32_t    kv_format   = 0;
    uint32_t    position    = 0;
    uint64_t    steps       = 0;
};

inline void write_state_header(StateWriter &w, const StateHeader &h) {
    w.u32(h.magic);
    w.u32(h.version);
    w.str(h.module_id);
    w.u32(h.variant);
    w.u32(h.n_layer);
    w.u32(h.stage_begin);
    w.u32(h.stage_end);
    w.u32(h.n_embd);
    w.u32(h.n_vocab);
    w.u32(h.kv_format);
    w.u32(h.position);
    w.u64(h.steps);
}

inline StateHeader read_state_header(StateReader &r, uint32_t expect_magic, const StateHeader &expect) {
    StateHeader h{};
    h.magic = r.u32();
    if (h.magic != expect_magic) {
        throw std::runtime_error("state codec: magic mismatch");
    }
    h.version = r.u32();
    if (h.version != kPluginStateVer) {
        throw std::runtime_error("state codec: unsupported record version");
    }
    h.module_id   = r.str();
    h.variant     = r.u32();
    h.n_layer     = r.u32();
    h.stage_begin = r.u32();
    h.stage_end   = r.u32();
    h.n_embd      = r.u32();
    h.n_vocab     = r.u32();
    h.kv_format   = r.u32();
    h.position    = r.u32();
    h.steps       = r.u64();

    if (h.module_id != expect.module_id || h.variant != expect.variant || h.n_layer != expect.n_layer ||
        h.stage_begin != expect.stage_begin || h.stage_end != expect.stage_end || h.n_embd != expect.n_embd ||
        h.n_vocab != expect.n_vocab || h.kv_format != expect.kv_format) {
        throw std::runtime_error("state codec: geometry or model mismatch");
    }
    return h;
}

inline uint32_t peek_state_position(const uint8_t *data, size_t n, uint32_t expect_magic) {
    StateReader r(data, n);
    const uint32_t magic = r.u32();
    if (magic != expect_magic) throw std::runtime_error("state codec: magic mismatch");
    const uint32_t ver = r.u32();
    if (ver == kMultiStageVer) {
        (void)r.u32();  // n_stages
        return r.u32(); // position
    }
    if (ver != kPluginStateVer) throw std::runtime_error("state codec: unsupported record version");
    (void)r.str();  // module_id
    (void)r.u32();  // variant
    (void)r.u32();  // n_layer
    (void)r.u32();  // stage_begin
    (void)r.u32();  // stage_end
    (void)r.u32();  // n_embd
    (void)r.u32();  // n_vocab
    (void)r.u32();  // kv_format
    return r.u32(); // position
}

}  // namespace maya::exec
