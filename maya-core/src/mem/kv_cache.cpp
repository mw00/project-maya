// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/kv_cache.h"
#include "include/maya/side_table.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace maya::kv {
namespace {

[[noreturn]] void fail(const std::string & message) { throw std::runtime_error("kv cache: " + message); }

bool is_hadamard(maya_kv_format f) {
    return f == MAYA_KV_FP4_HADAMARD;
}
bool is_valid_format(uint32_t f) { return f >= MAYA_KV_F32 && f <= MAYA_KV_FP4_HADAMARD; }

bool power_of_two(uint32_t v) { return v != 0 && (v & (v - 1u)) == 0; }

uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

double sign_of(uint32_t i, uint32_t seed) {
    return (mix32((i + 1u) * 2654435761u + seed) >> 31) ? 1.0 : -1.0;
}

void fwht(uint32_t n, float * v) {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += len << 1) {
            for (uint32_t j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = static_cast<float>(a + b);
                v[i + j + len] = static_cast<float>(a - b);
            }
        }
    }
    const double norm = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0; i < n; ++i) v[i] = static_cast<float>(static_cast<double>(v[i]) * norm);
}

maya::side::row_type side_type(maya_kv_format f) {
    switch (f) {
    case MAYA_KV_F32:
        return maya::side::row_f32;
    case MAYA_KV_F16:
        return maya::side::row_f16;
    case MAYA_KV_Q8:
        return maya::side::row_q8_0;
    case MAYA_KV_FP8:
    case MAYA_KV_MLA_FP8:
        return maya::side::row_mxfp8;
    case MAYA_KV_FP4:
    case MAYA_KV_MLA_FP4:
    case MAYA_KV_FP4_HADAMARD:
        return maya::side::row_nvfp4;
    default:
        return static_cast<maya::side::row_type>(0);
    }
}

}  // namespace

}  // namespace maya::kv

// C entry points declared in core_blocks.h.
size_t maya_kv_row_bytes(maya_kv_format format, uint32_t values) {
    if (!maya::kv::is_valid_format(static_cast<uint32_t>(format)) || values == 0) return 0;
    if (maya::kv::is_hadamard(format)) {
        if (values < 16 || values > 4096 || !maya::kv::power_of_two(values)) return 0;
        return static_cast<size_t>(values / 16) * 9;
    }
    if (format == MAYA_KV_F32) return static_cast<size_t>(values) * 4;
    if (format == MAYA_KV_F16) return static_cast<size_t>(values) * 2;
    return maya::side::row_bytes(maya::kv::side_type(format), values);
}

int maya_kv_encode_ref(maya_kv_format format, uint32_t values, const float * src, uint8_t * dst, uint32_t seed) {
    if (!maya::kv::is_valid_format(static_cast<uint32_t>(format)) || values == 0 || !src || !dst) return -1;
    const size_t bytes = maya_kv_row_bytes(format, values);
    if (bytes == 0) return -1;
    if (!maya::kv::is_hadamard(format)) {
        try {
            maya::side::encode_row(maya::kv::side_type(format), values, src, 1.0f, dst);
            return 0;
        } catch (const std::exception &) {
            return -1;
        }
    }
    std::vector<float> rotated(values);
    for (uint32_t i = 0; i < values; ++i) {
        rotated[i] = static_cast<float>(static_cast<double>(src[i]) * maya::kv::sign_of(i, seed));
    }
    maya::kv::fwht(values, rotated.data());
    try {
        maya::side::encode_row(maya::side::row_nvfp4, values, rotated.data(), 1.0f, dst);
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}

int maya_kv_decode_ref(maya_kv_format format, uint32_t values, const uint8_t * src, float * dst, uint32_t seed) {
    if (!maya::kv::is_valid_format(static_cast<uint32_t>(format)) || values == 0 || !src || !dst) return -1;
    const size_t bytes = maya_kv_row_bytes(format, values);
    if (bytes == 0) return -1;
    if (!maya::kv::is_hadamard(format)) {
        try {
            maya::side::decode_row(maya::kv::side_type(format), values, src, 1.0f, dst);
            return 0;
        } catch (const std::exception &) {
            return -1;
        }
    }
    std::vector<float> decoded(values);
    try {
        maya::side::decode_row(maya::side::row_nvfp4, values, src, 1.0f, decoded.data());
    } catch (const std::exception &) {
        return -1;
    }
    maya::kv::fwht(values, decoded.data());
    for (uint32_t i = 0; i < values; ++i) {
        const double v = static_cast<double>(decoded[i]) * maya::kv::sign_of(i, seed);
        dst[i] = static_cast<float>(v);
    }
    return 0;
}

int maya_kv_hadamard_ref(uint32_t values, const float * src, uint32_t seed, int inverse, float * dst) {
    if (!src || !dst || values < 4 || values > 4096 || !maya::kv::power_of_two(values)) return -1;
    std::vector<float> work(src, src + values);
    if (!inverse) {
        for (uint32_t i = 0; i < values; ++i) {
            work[i] = static_cast<float>(static_cast<double>(work[i]) * maya::kv::sign_of(i, seed));
        }
        maya::kv::fwht(values, work.data());
        std::memcpy(dst, work.data(), values * sizeof(float));
    } else {
        maya::kv::fwht(values, work.data());
        for (uint32_t i = 0; i < values; ++i) {
            dst[i] = static_cast<float>(static_cast<double>(work[i]) * maya::kv::sign_of(i, seed));
        }
    }
    return 0;
}

namespace maya::kv {

struct Store::impl {
    config cfg{};
    uint64_t vals = 0;
    uint64_t vbytes = 0;
    uint64_t tbytes = 0;
    struct Slot {
        uint64_t pos = 0;
        bool valid = false;
        std::vector<uint8_t> k;
        std::vector<uint8_t> v;
    };
    std::vector<Slot> ring;
    uint64_t next_pos = 0;
    uint64_t evicted = 0;
    uint64_t spill_written = 0;
    uint64_t spill_loaded = 0;
    uint64_t spill_dropped_rows = 0;
    uint64_t spill_bytes_total = 0;

    struct SpillRow {
        std::vector<uint8_t> k;
        std::vector<uint8_t> v;
    };
    std::unordered_map<uint64_t, SpillRow> spill;
    std::deque<uint64_t> spill_order;

    void encode_pair(const float * k, const float * v, std::vector<uint8_t> & ek, std::vector<uint8_t> & ev) const {
        ek.assign(static_cast<size_t>(vbytes), 0);
        ev.assign(static_cast<size_t>(vbytes), 0);
        if (maya_kv_encode_ref(cfg.format, static_cast<uint32_t>(vals), k, ek.data(), cfg.seed) != 0 ||
            maya_kv_encode_ref(cfg.format, static_cast<uint32_t>(vals), v, ev.data(), cfg.seed) != 0) {
            fail("encode failed");
        }
    }

    void spill_row(uint64_t pos, const std::vector<uint8_t> & ek, const std::vector<uint8_t> & ev) {
        if (!cfg.spill_enabled) return;
        if (cfg.spill_limit_bytes > 0) {
            while (!spill_order.empty() &&
                   spill_bytes_total + tbytes > cfg.spill_limit_bytes) {
                const uint64_t old = spill_order.front();
                spill_order.pop_front();
                const auto it = spill.find(old);
                if (it != spill.end()) {
                    spill_bytes_total -= tbytes;
                    spill.erase(it);
                    ++spill_dropped_rows;
                }
            }
            if (spill_bytes_total + tbytes > cfg.spill_limit_bytes) {
                ++spill_dropped_rows;
                return;
            }
        }
        SpillRow row{ek, ev};
        auto ins = spill.emplace(pos, std::move(row));
        if (!ins.second) {
            ins.first->second.k = ek;
            ins.first->second.v = ev;
            return;
        }
        spill_order.push_back(pos);
        spill_bytes_total += tbytes;
        ++spill_written;
    }

    void evict_slot(uint64_t slot) {
        Slot & s = ring[static_cast<size_t>(slot)];
        if (!s.valid) return;
        ++evicted;
        if (cfg.spill_enabled) spill_row(s.pos, s.k, s.v);
        s.valid = false;
        s.k.clear();
        s.v.clear();
    }

    void decode_pair(const std::vector<uint8_t> & ek, const std::vector<uint8_t> & ev, float * k, float * v) const {
        if (maya_kv_decode_ref(cfg.format, static_cast<uint32_t>(vals), ek.data(), k, cfg.seed) != 0 ||
            maya_kv_decode_ref(cfg.format, static_cast<uint32_t>(vals), ev.data(), v, cfg.seed) != 0) {
            fail("decode failed");
        }
    }
};

Store::Store(config cfg) : p_(new impl) {
    if (cfg.n_kv_head == 0 || cfg.head_dim == 0) fail("invalid KV geometry");
    if (cfg.ring_cells == 0) fail("ring needs at least one cell");
    if (!maya::kv::is_valid_format(static_cast<uint32_t>(cfg.format))) fail("unknown KV format");
    p_->cfg = cfg;
    p_->vals = static_cast<uint64_t>(cfg.n_kv_head) * cfg.head_dim;
    if (p_->vals > std::numeric_limits<uint32_t>::max()) fail("KV vector too large");
    p_->vbytes = maya_kv_row_bytes(cfg.format, static_cast<uint32_t>(p_->vals));
    if (p_->vbytes == 0) fail("invalid KV geometry for format");
    p_->tbytes = p_->vbytes * 2;
    if (p_->cfg.ring_cells > std::numeric_limits<uint64_t>::max() / p_->vbytes) fail("ring size overflow");
    p_->ring.resize(static_cast<size_t>(cfg.ring_cells));
}

Store::~Store() = default;

uint64_t Store::vector_bytes() const { return p_->vbytes; }
uint64_t Store::token_bytes() const { return p_->tbytes; }
uint64_t Store::capacity() const { return p_->cfg.ring_cells; }
uint64_t Store::values() const { return p_->vals; }
uint64_t Store::tokens() const { return p_->next_pos; }

uint64_t Store::resident_count() const {
    uint64_t n = 0;
    for (const auto & s : p_->ring) n += s.valid ? 1 : 0;
    return n;
}

void Store::append(const float * k, const float * v) {
    if (!k || !v) fail("null KV input");
    const uint64_t pos = p_->next_pos;
    std::vector<uint8_t> ek, ev;
    p_->encode_pair(k, v, ek, ev);
    const uint64_t slot = pos % p_->cfg.ring_cells;
    p_->evict_slot(slot);
    impl::Slot & s = p_->ring[static_cast<size_t>(slot)];
    s.pos = pos;
    s.valid = true;
    s.k = std::move(ek);
    s.v = std::move(ev);
    p_->next_pos = pos + 1;
}

bool Store::is_resident(uint64_t pos) const {
    if (pos >= p_->next_pos) return false;
    const impl::Slot & s = p_->ring[static_cast<size_t>(pos % p_->cfg.ring_cells)];
    return s.valid && s.pos == pos;
}

bool Store::is_spilled(uint64_t pos) const { return p_->spill.find(pos) != p_->spill.end(); }

void Store::fetch(uint64_t pos, float * k, float * v, bool reload) {
    if (!k || !v) fail("null KV output");
    if (pos >= p_->next_pos) fail("position has not been written");
    if (is_resident(pos)) {
        const impl::Slot & s = p_->ring[static_cast<size_t>(pos % p_->cfg.ring_cells)];
        p_->decode_pair(s.k, s.v, k, v);
        return;
    }
    const auto it = p_->spill.find(pos);
    if (it == p_->spill.end()) fail("row is neither resident nor spilled");
    p_->decode_pair(it->second.k, it->second.v, k, v);
    ++p_->spill_loaded;
    if (reload) {
        std::vector<uint8_t> rk = std::move(it->second.k);
        std::vector<uint8_t> rv = std::move(it->second.v);
        p_->spill_bytes_total -= p_->tbytes;
        p_->spill.erase(it);
        for (auto qit = p_->spill_order.begin(); qit != p_->spill_order.end(); ++qit) {
            if (*qit == pos) {
                p_->spill_order.erase(qit);
                break;
            }
        }
        const uint64_t slot = pos % p_->cfg.ring_cells;
        p_->evict_slot(slot);
        impl::Slot & s = p_->ring[static_cast<size_t>(slot)];
        s.pos = pos;
        s.valid = true;
        s.k = std::move(rk);
        s.v = std::move(rv);
    }
}

void Store::spill_all() {
    if (!p_->cfg.spill_enabled) fail("spill tier is disabled");
    for (uint64_t slot = 0; slot < p_->cfg.ring_cells; ++slot) p_->evict_slot(slot);
}

void Store::rewind(uint64_t new_tokens) {
    if (new_tokens > p_->next_pos) fail("rewind target exceeds written tokens");
    if (new_tokens == p_->next_pos) return;
    for (auto & s : p_->ring) {
        if (s.valid && s.pos >= new_tokens) {
            s.valid = false;
            s.k.clear();
            s.v.clear();
        }
    }
    if (!p_->spill.empty()) {
        std::deque<uint64_t> kept;
        for (uint64_t pos : p_->spill_order) {
            if (pos >= new_tokens) {
                const auto it = p_->spill.find(pos);
                if (it != p_->spill.end()) {
                    p_->spill_bytes_total -= p_->tbytes;
                    p_->spill.erase(it);
                }
            } else {
                kept.push_back(pos);
            }
        }
        p_->spill_order = std::move(kept);
    }
    p_->next_pos = new_tokens;
}

uint64_t Store::evictions() const { return p_->evicted; }
uint64_t Store::spill_writes() const { return p_->spill_written; }
uint64_t Store::spill_reloads() const { return p_->spill_loaded; }
uint64_t Store::spill_dropped() const { return p_->spill_dropped_rows; }
uint64_t Store::spill_bytes() const { return p_->spill_bytes_total; }
uint64_t Store::spill_entries() const { return p_->spill.size(); }
uint64_t Store::spill_limit() const { return p_->cfg.spill_limit_bytes; }

std::string Store::check() const {
    if (p_->ring.size() != p_->cfg.ring_cells) return "ring slot count mismatch";
    for (uint64_t slot = 0; slot < p_->cfg.ring_cells; ++slot) {
        const auto & s = p_->ring[static_cast<size_t>(slot)];
        if (!s.valid) continue;
        if (s.pos >= p_->next_pos) return "resident position past the end";
        if (s.pos % p_->cfg.ring_cells != slot) return "resident row in the wrong slot";
        if (s.k.size() != p_->vbytes || s.v.size() != p_->vbytes) return "resident row size mismatch";
        if (p_->spill.find(s.pos) != p_->spill.end()) return "row both resident and spilled";
    }
    if (p_->spill.size() != p_->spill_order.size()) return "spill index disagrees with order";
    uint64_t bytes = 0;
    for (const auto & [pos, row] : p_->spill) {
        if (pos >= p_->next_pos) return "spilled position past the end";
        if (row.k.size() != p_->vbytes || row.v.size() != p_->vbytes) return "spilled row size mismatch";
        bytes += p_->tbytes;
    }
    if (bytes != p_->spill_bytes_total) return "spill byte accounting mismatch";
    if (p_->cfg.spill_limit_bytes > 0 && p_->spill_bytes_total > p_->cfg.spill_limit_bytes) {
        return "spill store over its limit";
    }
    return {};
}

}  // namespace maya::kv
