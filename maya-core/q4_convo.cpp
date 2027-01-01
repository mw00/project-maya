// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// The conversation state of the protocol loop: see q4_convo.h. The file layout is docs/maya-core/STATE.md section 4.

#include "q4_convo.h"
#include "src/exec/state_tx_guards.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <system_error>
#include <utility>

namespace q4 {

namespace {

std::string fmt(const char * f, ...) {
    char    b[512];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return n < 0 ? std::string() : std::string(b, (size_t) std::min<int>(n, (int) sizeof b - 1));
}

double mib(uint64_t b) {
    return (double) b / (1024.0 * 1024.0);
}

const char     FILE_MAGIC[4]   = {'Q', '4', 'C', 'V'};
const uint32_t FILE_VERSION_V1 = 1;
const uint32_t FILE_VERSION    = 2;
const char     ENTRY_MAGIC[4]  = {'Q', '4', 'C', 'E'};
const uint32_t ENTRY_VERSION   = 1;
const uint32_t ENTRY_HEADER_MAX = 1u << 20;

int64_t spans_mismatch_pos(const std::vector<convo_image_span> & prev,
                           const std::vector<convo_image_span> & cur) noexcept {
    const size_t n = std::min(prev.size(), cur.size());
    for (size_t i = 0; i < n; ++i) {
        if (prev[i] != cur[i]) {
            return std::min(prev[i].start, cur[i].start);
        }
    }
    if (prev.size() < cur.size()) return cur[n].start;
    if (prev.size() > cur.size()) return prev[n].start;
    return INT64_MAX;
}

std::vector<convo_image_span> trim_spans_to(const std::vector<convo_image_span> & spans, int64_t limit) {
    std::vector<convo_image_span> out;
    for (const auto & s : spans) {
        if (s.start >= 0 && s.length > 0 && s.start + s.length <= limit) {
            out.push_back(s);
        }
    }
    return out;
}

constexpr uint64_t FNV1A_OFFSET = 14695981039346656037ull;
constexpr uint64_t FNV1A_PRIME  = 1099511628211ull;

uint64_t fnv1a_byte(uint64_t h, uint8_t b) {
    return (h ^ static_cast<uint64_t>(b)) * FNV1A_PRIME;
}

uint64_t fnv1a_u32(uint64_t h, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        h = fnv1a_byte(h, static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    return h;
}

uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h = fnv1a_byte(h, static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    return h;
}

uint32_t canonical_f32_bits(float f) {
    if (f == 0.0f) {
        return 0u;
    }
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

float f32_from_bits(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f == 0.0f ? 0.0f : f;
}

void hash_steer_table(uint64_t & h, const steer_table & t, float & out_scale) {
    h = fnv1a_u32(h, static_cast<uint32_t>(t.kind));
    h = fnv1a_u32(h, static_cast<uint32_t>(t.n_embd));
    h = fnv1a_byte(h, t.add ? 1u : 0u);
    h = fnv1a_u64(h, static_cast<uint64_t>(t.scale.size()));
    float rep_scale = 0.0f;
    bool  got_scale = false;
    for (size_t l = 0; l < t.scale.size(); ++l) {
        const float    s  = t.scale[l];
        const uint32_t sb = canonical_f32_bits(s);
        h                 = fnv1a_u32(h, sb);
        if (s != 0.0f) {
            if (!got_scale) {
                rep_scale = s;
                got_scale = true;
            }
            if (t.n_embd > 0 && (l + 1u) * static_cast<size_t>(t.n_embd) <= t.dir.size()) {
                const float * row = t.dir.data() + l * static_cast<size_t>(t.n_embd);
                for (int32_t j = 0; j < t.n_embd; ++j) {
                    h = fnv1a_u32(h, canonical_f32_bits(row[j]));
                }
            }
        }
    }
    out_scale = rep_scale;
}

// --- little-endian bytes ---------------------------------------------------------------------------------------
void put_u8(std::vector<uint8_t> & o, uint8_t v) {
    o.push_back(v);
}

void put_u32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_u64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_bytes(std::vector<uint8_t> & o, const std::vector<uint8_t> & b) {
    put_u64(o, (uint64_t) b.size());
    o.insert(o.end(), b.begin(), b.end());
}

// A reader that checks every length against the bytes left before it uses it.
struct reader {
    const uint8_t * p;
    size_t          left;

    void need(uint64_t n) const {
        if (n > (uint64_t) left) {
            throw error("cut short");
        }
    }
    uint8_t u8() {
        need(1);
        const uint8_t v = p[0];
        ++p;
        --left;
        return v;
    }
    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= (uint32_t) p[i] << (8 * i);
        }
        p += 4;
        left -= 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        p += 8;
        left -= 8;
        return v;
    }
    // n bytes in place
    const uint8_t * take(uint64_t n) {
        need(n);
        const uint8_t * at = p;
        p += n;
        left -= (size_t) n;
        return at;
    }
};

void put_str(std::vector<uint8_t> & o, const std::string & s) {
    put_u32(o, (uint32_t) s.size());
    o.insert(o.end(), s.begin(), s.end());
}

std::string reader_str(reader & r) {
    const uint32_t  n = r.u32();
    const uint8_t * p = r.take(n);
    return std::string((const char *) p, n);
}

uint32_t rd_u32(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= (uint32_t) p[i] << (8 * i);
    }
    return v;
}

uint64_t now_ms() {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return ms > 0 ? (uint64_t) ms : 0;
}

struct hash_state {
    uint64_t a = FNV1A_OFFSET;
    uint64_t b = FNV1A_OFFSET ^ 0x9e3779b97f4a7c15ull;
};

void h_byte(hash_state & h, uint8_t v) {
    h.a = fnv1a_byte(h.a, v);
    h.b = fnv1a_byte(h.b, (uint8_t) (v ^ 0xa5u));
}

void h_u32(hash_state & h, uint32_t v) {
    for (int i = 0; i < 4; ++i) h_byte(h, (uint8_t) (v >> (8 * i)));
}

void h_u64(hash_state & h, uint64_t v) {
    for (int i = 0; i < 8; ++i) h_byte(h, (uint8_t) (v >> (8 * i)));
}

void h_str(hash_state & h, const std::string & s) {
    h_u64(h, (uint64_t) s.size());
    for (unsigned char c : s) h_byte(h, c);
}

std::string hash_hex(const hash_state & h) {
    char b[33];
    std::snprintf(b, sizeof b, "%016llx%016llx", (unsigned long long) h.a, (unsigned long long) h.b);
    return std::string(b, 32);
}

std::string identity_scope_name(const std::string & key, const std::string & projector, uint32_t n_vocab) {
    hash_state h;
    h_u32(h, 0x53434f50u);  // "SCOP"
    h_str(h, key);
    h_str(h, projector);
    h_u32(h, n_vocab);
    return hash_hex(h);
}

std::string entry_file_stem(const std::string & key, const steering_binding & steer,
                            const std::vector<int32_t> & hist) {
    hash_state h;
    h_u32(h, 0x454e5452u);  // "ENTR"
    h_str(h, key);
    h_u64(h, steer.steering_hash);
    h_u32(h, steering_binding::canonical_scale_bits(steer.steering_scale));
    h_u32(h, steer.steering_flags);
    h_u64(h, (uint64_t) hist.size());
    for (int32_t t : hist) h_u32(h, (uint32_t) t);
    return hash_hex(h);
}

struct entry_meta {
    std::string      identity;
    std::string      projector;
    uint32_t         n_vocab       = 0;
    steering_binding steer;
    uint64_t         tokens        = 0;
    bool             pinned        = false;
    uint64_t         last_used_ms  = 0;
    uint64_t         payload_len   = 0;
    uint32_t         payload_crc   = 0;
};

std::vector<uint8_t> build_entry_header(const entry_meta & m) {
    std::vector<uint8_t> fields;
    put_str(fields, m.identity);
    put_str(fields, m.projector);
    put_u32(fields, m.n_vocab);
    put_u64(fields, m.steer.steering_hash);
    put_u32(fields, steering_binding::canonical_scale_bits(m.steer.steering_scale));
    put_u32(fields, m.steer.steering_flags);
    put_u64(fields, m.tokens);
    put_u8(fields, m.pinned ? 1 : 0);
    put_u64(fields, m.last_used_ms);
    put_u64(fields, m.payload_len);
    put_u32(fields, m.payload_crc);

    std::vector<uint8_t> head;
    head.insert(head.end(), ENTRY_MAGIC, ENTRY_MAGIC + 4);
    put_u32(head, ENTRY_VERSION);
    put_u32(head, (uint32_t) (fields.size() + 4));
    head.insert(head.end(), fields.begin(), fields.end());
    put_u32(head, crc32_of(head.data(), head.size()));
    return head;
}

bool parse_entry_header(const uint8_t * data, size_t len, uint64_t file_size, entry_meta & m,
                        size_t & header_bytes, std::string & err) {
    if (len < 16 || std::memcmp(data, ENTRY_MAGIC, 4) != 0) {
        err = "not a cache entry";
        return false;
    }
    if (rd_u32(data + 4) != ENTRY_VERSION) {
        err = "another entry layout version";
        return false;
    }
    const uint32_t hlen = rd_u32(data + 8);
    if (hlen < 4 || hlen > ENTRY_HEADER_MAX || (uint64_t) 12 + hlen > len ||
        (uint64_t) 12 + hlen > file_size) {
        err = "bad entry header length";
        return false;
    }
    const uint32_t stored = rd_u32(data + 12 + hlen - 4);
    if (stored != crc32_of(data, 12 + hlen - 4)) {
        err = "damaged entry header (CRC-32)";
        return false;
    }
    try {
        reader r{data + 12, hlen - 4};
        m.identity = reader_str(r);
        m.projector = reader_str(r);
        m.n_vocab = r.u32();
        m.steer.steering_hash = r.u64();
        m.steer.steering_scale = f32_from_bits(r.u32());
        m.steer.steering_flags = r.u32();
        m.tokens = r.u64();
        m.pinned = r.u8() != 0;
        m.last_used_ms = r.u64();
        m.payload_len = r.u64();
        m.payload_crc = r.u32();
        if (r.left != 0) {
            throw error("bytes past the entry header fields");
        }
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
    header_bytes = 12 + hlen;
    if (m.tokens == 0 || m.payload_len != file_size - header_bytes) {
        err = "entry size does not match its header";
        return false;
    }
    return true;
}

bool read_entry_meta(const std::filesystem::path & p, entry_meta & m, uint64_t & file_size, std::string & err) {
    std::error_code ec;
    file_size = (uint64_t) std::filesystem::file_size(p, ec);
    if (ec || file_size < 16 || file_size > (uint64_t) SIZE_MAX - 1) {
        err = ec ? ec.message() : std::string("bad entry size");
        return false;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        err = "could not open";
        return false;
    }
    std::vector<uint8_t> buf(12);
    f.read((char *) buf.data(), (std::streamsize) buf.size());
    if (!f) {
        err = "could not read";
        return false;
    }
    if (std::memcmp(buf.data(), ENTRY_MAGIC, 4) != 0 || rd_u32(buf.data() + 4) != ENTRY_VERSION) {
        err = "not a cache entry";
        return false;
    }
    const uint32_t hlen = rd_u32(buf.data() + 8);
    if (hlen < 4 || hlen > ENTRY_HEADER_MAX || (uint64_t) 12 + hlen > file_size ||
        (uint64_t) 12 + hlen > (uint64_t) SIZE_MAX - 1) {
        err = "bad entry header length";
        return false;
    }
    const size_t full = (size_t) 12 + hlen;
    buf.resize(full);
    f.read((char *) buf.data() + 12, (std::streamsize) hlen);
    if (!f) {
        err = "could not read header";
        return false;
    }
    size_t hb = 0;
    return parse_entry_header(buf.data(), buf.size(), file_size, m, hb, err);
}

bool read_entry_file(const std::filesystem::path & p, uint64_t max_bytes, entry_meta & m,
                     std::vector<uint8_t> & payload, std::string & err) {
    std::error_code ec;
    const uint64_t fsz = (uint64_t) std::filesystem::file_size(p, ec);
    if (ec) {
        err = ec.message();
        return false;
    }
    if (fsz > max_bytes) {
        err = "entry is over its cap";
        return false;
    }
    if (fsz < 16 || fsz > (uint64_t) SIZE_MAX - 1) {
        err = "bad entry size";
        return false;
    }
    std::vector<uint8_t> buf((size_t) fsz);
    {
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            err = "could not open";
            return false;
        }
        f.read((char *) buf.data(), (std::streamsize) buf.size());
        if (!f) {
            err = "could not read";
            return false;
        }
    }
    size_t hb = 0;
    if (!parse_entry_header(buf.data(), buf.size(), fsz, m, hb, err)) {
        return false;
    }
    payload.assign(buf.begin() + (ptrdiff_t) hb, buf.end());
    if (crc32_of(payload.data(), payload.size()) != m.payload_crc) {
        err = "damaged entry payload (CRC-32)";
        return false;
    }
    return true;
}

std::string unique_temp_suffix() {
    static std::atomic<uint64_t> seq{0};
    uint64_t                     r = 0;
    try {
        std::random_device rd;
        r = ((uint64_t) rd() << 32) ^ (uint64_t) rd();
    } catch (...) {
        r = 0;
    }
    const uint64_t t = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t n = ++seq;
    hash_state     h;
    h_u64(h, r);
    h_u64(h, t);
    h_u64(h, n);
    return hash_hex(h).substr(0, 24);
}

bool write_entry_atomic(const std::filesystem::path & final_path, const std::vector<uint8_t> & header,
                        const std::vector<uint8_t> & payload, std::string & err) {
    std::filesystem::path tmp = final_path;
    tmp += ".tmp-" + unique_temp_suffix();
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "could not open temporary entry";
            return false;
        }
        f.write((const char *) header.data(), (std::streamsize) header.size());
        f.write((const char *) payload.data(), (std::streamsize) payload.size());
        f.flush();
        if (!f) {
            f.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            err = "could not write temporary entry";
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, final_path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp, ec2);
        err = "could not rename entry into place: " + ec.message();
        return false;
    }
    return true;
}

}  // namespace

uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc) {
    static uint32_t table[256];
    static bool     made = [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[i] = c;
        }
        return true;
    }();
    (void) made;
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

steering_binding compute_steering_binding(const steer_table * cvec, bool cvec_on,
                                          const steer_table * ablate, bool ablate_on) {
    const bool use_cvec   = cvec_on && cvec != nullptr;
    const bool use_ablate = ablate_on && ablate != nullptr;
    if (!use_cvec && !use_ablate) {
        return steering_binding{};
    }
    uint64_t cvec_h = 0, ablate_h = 0;
    float    cvec_s = 0.0f, ablate_s = 0.0f;
    bool     cvec_add = true;
    if (use_cvec) {
        cvec_h   = FNV1A_OFFSET;
        cvec_h   = fnv1a_u32(cvec_h, 0x43564543u);  // "CVEC"
        hash_steer_table(cvec_h, *cvec, cvec_s);
        if (cvec_h == 0u) {
            cvec_h = 1u;
        }
        cvec_add = cvec->add;
    }
    if (use_ablate) {
        ablate_h = FNV1A_OFFSET;
        ablate_h = fnv1a_u32(ablate_h, 0x41424c54u);  // "ABLT"
        hash_steer_table(ablate_h, *ablate, ablate_s);
        if (ablate_h == 0u) {
            ablate_h = 1u;
        }
    }
    return make_steering_binding(cvec_h, cvec_s, cvec_add, use_cvec, ablate_h, ablate_s, use_ablate);
}

steering_binding make_steering_binding(uint64_t cvec_hash, float cvec_scale, bool cvec_add, bool cvec_on,
                                       uint64_t ablate_hash, float ablate_scale, bool ablate_on) {
    steering_binding b{};
    if (!cvec_on && !ablate_on) {
        return b;
    }
    uint64_t h = FNV1A_OFFSET;
    uint32_t f = steer_flag_none;
    if (cvec_on) {
        f |= steer_flag_cvec;
        if (cvec_add) {
            f |= steer_flag_cvec_add;
        }
        const uint64_t ch = cvec_hash != 0u ? cvec_hash : 0x637665635f646566ull;
        const float    cs = cvec_scale != 0.0f ? cvec_scale : 1.0f;
        h                 = fnv1a_u32(h, 0x43564543u);
        h                 = fnv1a_u64(h, ch);
        h                 = fnv1a_u32(h, canonical_f32_bits(cs));
        h                 = fnv1a_byte(h, cvec_add ? 1u : 0u);
        b.steering_scale  = cs;
    }
    if (ablate_on) {
        f |= steer_flag_ablate;
        const uint64_t ah = ablate_hash != 0u ? ablate_hash : 0x61626c745f646566ull;
        const float    as = ablate_scale != 0.0f ? ablate_scale : 1.0f;
        h                 = fnv1a_u32(h, 0x41424c54u);
        h                 = fnv1a_u64(h, ah);
        h                 = fnv1a_u32(h, canonical_f32_bits(as));
        b.steering_scale  = cvec_on ? (b.steering_scale + as) : as;
    }
    if (h == 0u) {
        h = 1u;
    }
    b.steering_hash  = h;
    b.steering_flags = f;
    if (b.steering_scale == 0.0f) {
        b.steering_scale = 0.0f;  // canonicalize -0.0f
    }
    return b;
}

slot_env_config resolve_slot_env(const std::string & default_file,
                                 const std::function<void(const std::string &)> & warn,
                                 const std::function<const char *(const char *)> & getenv_fn) {
    auto get = [&](const char * name) -> const char * {
        return getenv_fn ? getenv_fn(name) : std::getenv(name);
    };
    auto parse_i64 = [&](const char * name, int64_t lo, int64_t hi, int64_t def) -> int64_t {
        const char * e = get(name);
        if (e == nullptr || *e == '\0') {
            return def;
        }
        errno      = 0;
        char * end = nullptr;
        const long long x = std::strtoll(e, &end, 10);
        if (errno == 0 && end != e && *end == '\0' && x >= lo && x <= hi) {
            return static_cast<int64_t>(x);
        }
        if (warn) {
            warn(fmt("maya-core: WARNING - %s=%s is not a number from %lld to %lld; using %lld", name, e,
                     (long long) lo, (long long) hi, (long long) def));
        }
        return def;
    };
    auto alias_i64 = [&](const char * primary, const char * fallback, int64_t lo, int64_t hi, int64_t def) -> int64_t {
        const char * e = get(primary);
        if (e != nullptr && *e != '\0') {
            return parse_i64(primary, lo, hi, def);
        }
        return parse_i64(fallback, lo, hi, def);
    };
    auto alias_str = [&](const char * primary, const char * fallback) -> const char * {
        const char * e = get(primary);
        if (e != nullptr && *e != '\0') {
            return e;
        }
        e = get(fallback);
        return (e != nullptr && *e != '\0') ? e : nullptr;
    };

    slot_env_config cfg;
    cfg.keep_on  = alias_i64("MAYA_NC_SLOT_KEEP", "MAYA_Q4_SLOT_KEEP", 0, 1, 0) == 1;
    cfg.keep_cap = static_cast<int>(alias_i64("MAYA_NC_SLOT_CAP", "MAYA_Q4_SLOT_CAP", 0, 64, 4));
    cfg.keep_min = alias_i64("MAYA_NC_SLOT_MIN", "MAYA_Q4_SLOT_MIN", 1, INT32_MAX, 1024);
    cfg.keep_mib = alias_i64("MAYA_NC_SLOT_MIB", "MAYA_Q4_SLOT_MIB", 0, INT64_C(1) << 40, 0);
    cfg.file_mib = alias_i64("MAYA_NC_SLOT_FILE_MIB", "MAYA_Q4_SLOT_FILE_MIB", 1, INT64_C(1) << 40, 16384);
    const char * f = alias_str("MAYA_NC_SLOT_FILE", "MAYA_Q4_SLOT_FILE");
    if (f != nullptr) {
        cfg.file          = f;
        cfg.file_from_env = true;
    } else {
        cfg.file          = default_file;
        cfg.file_from_env = false;
    }
    const char * d = alias_str("MAYA_NC_SLOT_DIR", "MAYA_Q4_SLOT_DIR");
    if (d != nullptr) {
        cfg.dir          = d;
        cfg.dir_from_env = true;
    }
    cfg.dir_mib     = alias_i64("MAYA_NC_SLOT_DIR_MIB", "MAYA_Q4_SLOT_DIR_MIB", 1, INT64_C(1) << 40, 16384);
    cfg.dir_entries = alias_i64("MAYA_NC_SLOT_DIR_ENTRIES", "MAYA_Q4_SLOT_DIR_ENTRIES", 0, 1000000, 256);
    return cfg;
}

struct convo::impl {
    struct point {
        int32_t  id    = -1;
        int64_t  pos   = 0;
        uint64_t used  = 0;
        uint64_t bytes = 0;
        bool     root  = false;
        bool     prot  = false;  // the current prompt's len - 1 or last-turn point: given up just before the root
    };
    struct kept_point {
        int64_t              pos  = 0;
        bool                 root = false;
        std::vector<uint8_t> bytes;
    };
    struct kept_conv {
        std::vector<int32_t>          hist;
        std::vector<convo_image_span> spans;
        std::vector<uint8_t>          state;
        std::vector<kept_point>       pts;
        uint64_t                      used   = 0;
        bool                          pinned = false;
        steering_binding              steer;

        uint64_t bytes() const {
            uint64_t b = state.size() + hist.size() * sizeof(int32_t);
            for (const kept_point & k : pts) {
                b += k.bytes.size();
            }
            return b;
        }
    };

    struct suspended_point {
        int64_t              pos  = 0;
        uint64_t             used = 0;
        bool                 root = false;
        bool                 prot = false;
        std::vector<uint8_t> bytes;
    };
    struct suspended_live_state {
        std::vector<int32_t>          hist;
        std::vector<convo_image_span> spans;
        std::vector<uint8_t>          state;
        std::vector<suspended_point>  pts;
        bool                          pinned = false;
        steering_binding              steer;
    };

    backend &     be;
    convo_options o;
    log_fn        log;
    bool          io       = false;
    uint64_t      fallback = 1;  // a point's size when the backend does not say

    int32_t                       seq     = -1;
    uint64_t                      seq_gen = 0u;
    std::vector<int32_t>          live;
    std::vector<convo_image_span> live_spans;
    std::vector<point>            pts;
    uint64_t                      pts_bytes = 0;
    uint64_t                      tick      = 0;
    bool                          pinned    = false;
    int64_t                       written_n = 0;
    std::vector<int64_t>          plan_roots;  // the root points planned for the read in flight
    std::vector<int64_t>          plan_prot;   // its len - 1 and last-turn points

    std::vector<kept_conv> kept;
    uint64_t               kept_b = 0;
    // the exact steering binding (Q4CV v2, G20) of the live sequence and active request
    steering_binding       live_steer;

    // Isolated keep=0 read-only ephemeral fork state: never evicts, modifies, or exposes real owners.
    bool                                  eph_active             = false;
    int32_t                               eph_seq                = -1;
    uint64_t                              eph_seq_gen            = 0u;
    bool                                  eph_uses_live_seq      = false;
    // Finding 29: Non-allocating dirty-live flag preventing reuse of a retained handle whose
    // backend clear/release failed (e.g. seq_clear threw and pending_releases reserve hit OOM).
    bool                                  live_seq_needs_cleanup = false;
    struct pending_seq_release {
        int32_t  id        = -1;
        uint64_t lifetime  = 0u;
        bool     ambiguous = false;
    };
    std::vector<pending_seq_release>      pending_releases;       // Finding 29 & 53: retains all pending/ambiguous seq frees

    bool has_pending_releases() const noexcept { return !pending_releases.empty(); }

    bool has_pending_release_id(int32_t id, uint64_t lifetime) const noexcept {
        if (id < 0) return false;
        for (const auto & pr : pending_releases) {
            if (pr.id == id && pr.lifetime == lifetime) return true;
        }
        return false;
    }

    // Finding 29: Reserve pending_releases capacity BEFORE clearing any live/spare handle
    // or invoking seq_free so OOM can never drop a sequence ID.
    void reserve_pending_release_for(int32_t id, uint64_t lifetime) {
        if (id < 0 || has_pending_release_id(id, lifetime)) return;
        pending_releases.reserve(pending_releases.size() + 1u);
    }

    void record_pending_release_reserved(int32_t id, uint64_t lifetime, bool ambiguous) noexcept {
        if (id < 0) return;
        for (auto & pr : pending_releases) {
            if (pr.id == id && pr.lifetime == lifetime) {
                pr.ambiguous = pr.ambiguous || ambiguous;
                return;
            }
        }
        // Precondition: caller reserved capacity via reserve_pending_release_for(id, lifetime).
        if (pending_releases.size() < pending_releases.capacity()) {
            pending_releases.push_back(pending_seq_release{id, lifetime, ambiguous});
        }
    }

    void record_pending_release(int32_t id, uint64_t lifetime, bool ambiguous) {
        if (id < 0) return;
        reserve_pending_release_for(id, lifetime);
        record_pending_release_reserved(id, lifetime, ambiguous);
    }

    void compact_pending_releases() noexcept {
        size_t dst = 0u;
        for (size_t src = 0u; src < pending_releases.size(); ++src) {
            if (pending_releases[src].id >= 0) {
                if (dst != src) pending_releases[dst] = pending_releases[src];
                ++dst;
            }
        }
        pending_releases.resize(dst);
    }
    std::vector<int32_t>                  eph_live;
    std::vector<convo_image_span>         eph_spans;
    steering_binding                      eph_steer;
    bool                                  has_pending_eph_steer = false;
    std::unique_ptr<suspended_live_state> eph_suspended_live;

    impl(backend & b, const convo_options & opt, log_fn l) : be(b), o(opt), log(std::move(l)) {
        io       = be.state_io();
        fallback = std::max<uint64_t>(1, be.memory().state_per_seq);
        if (o.n_vocab == 0) {
            o.n_vocab = be.info().n_vocab;
        }
    }

    void say(const std::string & s) {
        if (log) {
            log(s);
        }
    }

    int32_t get_seq() {
        if (eph_active) {
            return eph_seq;
        }
        if (has_pending_releases()) {
            flush_pending_ephemeral_free();
        }
        if (live_seq_needs_cleanup) {
            std::string cleanup_err;
            if (!clear_or_release_live_seq("get_seq", &cleanup_err)) {
                throw error(cleanup_err.empty() ? "get_seq: failed to clean up retained live sequence" : cleanup_err);
            }
        }
        if (seq < 0) {
            seq     = be.seq_new();
            seq_gen = be.seq_lifetime_id(seq);
            live.clear();
            live_seq_needs_cleanup = false;
        }
        return seq;
    }

    // Restores a previously suspended live owner back onto `seq` without mutating `tick`, `kept`, or LRU ordering.
    // Finding 11: Retain `eph_suspended_live` intact until seq_read, length validation, and every rp_read succeed;
    // on failure, free partial restore points, clear `seq`, keep the backup for save()/retry, and propagate error.
    void restore_suspended_live() {
        if (!eph_suspended_live) {
            return;
        }
        const suspended_live_state & saved = *eph_suspended_live;
        free_all_points();
        std::vector<point> restored_pts;
        uint64_t           restored_pts_bytes = 0;
        auto rp_unwind = maya::exec::make_scope_exit([&]() noexcept {
            for (const point & p : restored_pts) {
                try {
                    be.rp_free(p.id);
                } catch (...) {
                }
            }
            restored_pts.clear();
        });
        try {
            if (seq < 0) {
                seq     = be.seq_new();
                seq_gen = be.seq_lifetime_id(seq);
            }
            be.seq_read(seq, saved.state.data(), saved.state.size());
            if (be.seq_len(seq) != (int64_t) saved.hist.size()) {
                throw error(fmt("suspended live holds %lld inputs, its history %zu", (long long) be.seq_len(seq),
                                saved.hist.size()));
            }
            restored_pts.reserve(saved.pts.size());
            for (const suspended_point & sp : saved.pts) {
                const restore_point rp = be.rp_read(sp.bytes.data(), sp.bytes.size());
                if (rp.pos > (int64_t) saved.hist.size()) {
                    try {
                        be.rp_free(rp.id);
                    } catch (...) {
                    }
                    throw error("a suspended restore point past its conversation");
                }
                const uint64_t bytes = rp.bytes > 0 ? rp.bytes : fallback;
                restored_pts.push_back(point{rp.id, rp.pos, sp.used, bytes, sp.root, sp.prot});
                restored_pts_bytes += bytes;
            }
            // Prepare final owned copies BEFORE committing so final commit cannot throw.
            std::vector<int32_t>          restored_hist  = saved.hist;
            std::vector<convo_image_span> restored_spans = trim_spans_to(saved.spans, (int64_t) restored_hist.size());
            const bool                    restored_pin   = saved.pinned;
            const steering_binding        restored_steer = saved.steer;
            rp_unwind.dismiss();
            live       = std::move(restored_hist);
            live_spans = std::move(restored_spans);
            pinned     = restored_pin;
            live_steer = restored_steer;
            pts        = std::move(restored_pts);
            pts_bytes  = restored_pts_bytes;
            eph_suspended_live.reset();
        } catch (const std::exception & e) {
            const std::string primary_err =
                (e.what() && *e.what()) ? std::string(e.what()) : std::string("restore_suspended_live failed");
            try {
                say(std::string("maya-core: slots: could not restore preserved live conversation after keep=0 fork: ") +
                    primary_err);
            } catch (...) {
            }
            // Keep eph_suspended_live intact so save() and subsequent retries do not lose the preserved owner.
            live.clear();
            live_spans.clear();
            pinned = false;
            // Finding 29: Route failed borrowed-live cleanup through the shared retained-owner / ambiguity
            // routine, preserving the original restoration error AND the separate cleanup status!
            std::string cleanup_err;
            const bool  cleanup_ok = clear_or_release_live_seq("restore_suspended_live", &cleanup_err);
            if (!cleanup_ok) {
                throw error(primary_err + " (borrowed live cleanup failed: " +
                            (cleanup_err.empty() ? std::string("seq_free failed") : cleanup_err) + ")");
            }
            throw;
        } catch (...) {
            // Finding 29: Catch non-standard restore exceptions cleanly so live cleanup never leaks.
            try {
                say("maya-core: slots: could not restore preserved live conversation after keep=0 fork: non-standard exception");
            } catch (...) {
            }
            live.clear();
            live_spans.clear();
            pinned = false;
            std::string cleanup_err;
            const bool  cleanup_ok = clear_or_release_live_seq("restore_suspended_live", &cleanup_err);
            if (!cleanup_ok) {
                throw error("restore_suspended_live failed (borrowed live cleanup failed: " +
                            (cleanup_err.empty() ? std::string("seq_free failed") : cleanup_err) + ")");
            }
            throw;
        }
    }

    // Finding 29 & 53: Shared release/retain helper using lifecycle-only generation-safe
    // be.seq_free_checked(s, s_gen) (separate from ordinary-use be.seq_len).
    //  - freed: released cleanly.
    //  - freed_with_error: handle was definitely consumed/freed, then teardown reported an error;
    //    do NOT retain for retry (a reused numeric ID is NEVER double-freed), surface error now.
    //  - retained_live: handle was NOT freed and remains the same live instance (even if marked
    //    unusable for ordinary use); retain `{s, s_gen, ambiguous=false}` for retry once recovered.
    //  - unknown: backend threw without proving consumption; retain `{s, s_gen, ambiguous=true}`
    //    and NEVER call seq_free(s) blindly.
    bool release_or_retain_seq_reserved(int32_t s, uint64_t s_gen, const char * ctx, std::string * err_out = nullptr) {
        if (s < 0) return true;
        std::string detail;
        const seq_release_status st = be.seq_free_checked(s, s_gen, &detail);
        if (st == seq_release_status::freed) {
            return true;
        }
        if (detail.empty()) detail = "seq_free failed";
        if (st == seq_release_status::retained_live) {
            record_pending_release_reserved(s, s_gen, /*ambiguous=*/false);
        } else if (st == seq_release_status::unknown) {
            record_pending_release_reserved(s, s_gen, /*ambiguous=*/true);
        }
        if (err_out) *err_out = detail;
        try {
            if (st == seq_release_status::retained_live) {
                say(std::string("maya-core: slots: failed to free sequence in ") + ctx +
                    " (retained for retry): " + detail);
            } else if (st == seq_release_status::freed_with_error) {
                say(std::string("maya-core: slots: sequence freed with teardown error in ") + ctx + ": " + detail);
            } else {
                say(std::string("maya-core: slots: unresolved failure freeing sequence in ") + ctx +
                    " (retained as ambiguous): " + detail);
            }
        } catch (...) {
        }
        return false;
    }

    bool clear_or_release_live_seq(const char * ctx, std::string * err_out = nullptr) {
        if (seq < 0) {
            live_seq_needs_cleanup = false;
            return true;
        }
        try {
            be.seq_clear(seq);
            live_seq_needs_cleanup = false;
            return true;
        } catch (...) {
            // Finding 29: Latch non-allocating live_seq_needs_cleanup BEFORE attempting
            // pending_releases reservation so OOM keeps `seq` owned AND blocks reuse as empty!
            live_seq_needs_cleanup = true;
            try {
                reserve_pending_release_for(seq, seq_gen);
            } catch (const std::exception & re) {
                if (err_out) {
                    *err_out = (re.what() && *re.what()) ? std::string(re.what())
                                                         : std::string("failed to reserve pending release record");
                }
                return false;
            } catch (...) {
                if (err_out) *err_out = "failed to reserve pending release record";
                return false;
            }
            const int32_t  s_to_free = seq;
            const uint64_t s_gen     = seq_gen;
            seq                      = -1;
            seq_gen                  = 0u;
            live_seq_needs_cleanup   = false;
            return release_or_retain_seq_reserved(s_to_free, s_gen, ctx, err_out);
        }
    }

    // Finding 29 & 53: Flush ALL pending sequence release obligations IN PLACE using
    // generation-safe lifecycle seq_free_checked(). Marks completed/consumed entries
    // (`id = -1`) and genuinely ambiguous entries (`ambiguous = true`) immediately BEFORE
    // building diagnostics or calling logger callbacks, and compacts on ALL exits.
    void flush_pending_ephemeral_free() {
        bool        any_failed    = false;
        bool        any_ambiguous = false;
        std::string first_err;
        auto compact_guard = maya::exec::make_scope_exit([&]() noexcept {
            compact_pending_releases();
        });
        for (auto & pr : pending_releases) {
            if (pr.id < 0) continue;
            if (pr.ambiguous) {
                any_ambiguous = true;
                continue;
            }
            const int32_t  sid  = pr.id;
            const uint64_t sgen = pr.lifetime;
            std::string    detail;
            const seq_release_status st = be.seq_free_checked(sid, sgen, &detail);
            if (st == seq_release_status::freed) {
                pr.id = -1;
                continue;
            }
            if (st == seq_release_status::freed_with_error) {
                // Handle was definitely consumed (never double-free a reused numeric ID).
                pr.id = -1;
            } else if (st == seq_release_status::unknown) {
                pr.ambiguous  = true;
                any_ambiguous = true;
            }
            any_failed = true;
            if (detail.empty()) detail = "seq_free failed";
            if (first_err.empty()) first_err = detail;
            try {
                if (st == seq_release_status::retained_live) {
                    say(std::string("maya-core: slots: failed to free pending sequence (retained for retry): ") + detail);
                } else if (st == seq_release_status::freed_with_error) {
                    say(std::string("maya-core: slots: pending sequence freed with teardown error: ") + detail);
                } else {
                    say(std::string("maya-core: slots: unresolved failure freeing pending sequence: ") + detail);
                }
            } catch (...) {
            }
        }
        compact_guard.dismiss();
        compact_pending_releases();
        if (any_failed) {
            throw error(first_err.empty() ? std::string("seq_free failed") : first_err);
        }
        if (any_ambiguous) {
            throw error("ephemeral spare sequence release outcome is unresolved; cannot safely retry or reuse sequence");
        }
    }

    // Disposes of any active keep=0 ephemeral fork, freeing its temporary sequence or restoring the preserved live
    // owner so a subsequent turn can never reuse or expose the ephemeral fork. Idempotent when already disposed;
    // retries pending spare release or suspended live restoration and propagates any disposal failure (Findings 11, 29).
    void end_ephemeral(bool clear_pending_steer = true) {
        if (clear_pending_steer) {
            has_pending_eph_steer = false;
        }
        if (!eph_active) {
            flush_pending_ephemeral_free();
            if (live_seq_needs_cleanup) {
                std::string cleanup_err;
                if (!clear_or_release_live_seq("end_ephemeral", &cleanup_err)) {
                    throw error(cleanup_err.empty() ? "end_ephemeral: failed to clean up retained live sequence" : cleanup_err);
                }
            }
            if (eph_suspended_live) {
                restore_suspended_live();
            }
            return;
        }
        const bool     used_live = eph_uses_live_seq;
        const int32_t  tmp_seq   = eph_seq;
        const uint64_t tmp_gen   = eph_seq_gen;
        if (!used_live) {
            // Finding 29: Acquire durable pending_releases capacity BEFORE clearing eph_seq / eph_active
            // so a vector growth failure (std::bad_alloc) never drops the spare sequence handle!
            if (tmp_seq >= 0) {
                reserve_pending_release_for(tmp_seq, tmp_gen);
            }
            eph_live.clear();
            eph_spans.clear();
            eph_active        = false;
            eph_uses_live_seq = false;
            eph_seq           = -1;
            eph_seq_gen       = 0u;
            if (tmp_seq >= 0) {
                record_pending_release_reserved(tmp_seq, tmp_gen, false);
                flush_pending_ephemeral_free();
            }
        } else {
            eph_live.clear();
            eph_spans.clear();
            eph_active        = false;
            eph_uses_live_seq = false;
            eph_seq           = -1;
            eph_seq_gen       = 0u;
            std::string cleanup_err;
            if (!clear_or_release_live_seq("end_ephemeral", &cleanup_err)) {
                throw error(cleanup_err.empty() ? "end_ephemeral: failed to release borrowed live sequence" : cleanup_err);
            }
            if (eph_suspended_live) {
                restore_suspended_live();
            }
        }
    }

    // Loads a kept_conv's prefix onto target_seq WITHOUT materializing any persistent restore points.
    // Any temporary restore point used to rewind to `at_pos` is freed immediately before returning.
    void load_kept_prefix_ephemeral(int32_t target_seq, const kept_conv & src, int64_t r_len, int64_t at_pos) {
        be.seq_read(target_seq, src.state.data(), src.state.size());
        if (be.seq_len(target_seq) != (int64_t) src.hist.size()) {
            throw error(fmt("it holds %lld inputs, its history %zu", (long long) be.seq_len(target_seq),
                            src.hist.size()));
        }
        if (at_pos >= 0) {
            const kept_point * kp = nullptr;
            for (const kept_point & k : src.pts) {
                if (k.pos == at_pos) {
                    kp = &k;
                    break;
                }
            }
            if (kp == nullptr) {
                throw error("missing restore point for read-only fork");
            }
            const restore_point rp = be.rp_read(kp->bytes.data(), kp->bytes.size());
            try {
                if (rp.pos != at_pos || rp.pos > (int64_t) src.hist.size()) {
                    throw error("a restore point past its conversation");
                }
                be.seq_restore(target_seq, rp.id);
            } catch (...) {
                try {
                    be.rp_free(rp.id);
                } catch (...) {
                }
                throw;
            }
            be.rp_free(rp.id);
        }
        eph_live.assign(src.hist.begin(), src.hist.begin() + (ptrdiff_t) r_len);
        eph_spans = trim_spans_to(src.spans, r_len);
    }

    int64_t prepare_ephemeral(const std::vector<int32_t> & ids, bool cold,
                              const std::vector<convo_image_span> & spans) {
        const steering_binding target_steer = has_pending_eph_steer ? eph_steer : live_steer;
        has_pending_eph_steer               = false;
        eph_steer                           = target_steer;

        // 1. Evaluate read-only prefix hits across live (only on exact steering match) and kept owners.
        int64_t at_live = -1;
        int64_t r_live  = 0;
        if (!cold && !live.empty() && seq >= 0 && live_steer == target_steer) {
            r_live = reach(live, live_spans, live_positions(), ids, spans, &at_live);
        }

        size_t  best    = SIZE_MAX;
        int64_t r_best  = r_live;
        int64_t at_best = -1;
        if (io && !cold) {
            for (size_t i = 0; i < kept.size(); ++i) {
                if (kept[i].steer != target_steer) {
                    continue;
                }
                int64_t       at = -1;
                const int64_t r  = reach(kept[i].hist, kept[i].spans, kept_positions(kept[i]), ids, spans, &at);
                if (r > r_best || (r == r_best && best != SIZE_MAX && r > 0 && kept[i].used > kept[best].used)) {
                    best    = i;
                    r_best  = r;
                    at_best = at;
                }
            }
        }
        const bool use_kept = (best != SIZE_MAX);
        const bool use_live = (!use_kept && r_live > 0);

        // 2. Prefer a private temporary sequence so live/pts/pinned/kept/tick/ordering are completely untouched.
        int32_t tmp_seq = -1;
        try {
            tmp_seq = be.seq_new();
        } catch (...) {
            tmp_seq = -1;
        }

        if (tmp_seq >= 0) {
            eph_seq           = tmp_seq;
            eph_seq_gen       = be.seq_lifetime_id(tmp_seq);
            eph_uses_live_seq = false;
            eph_active        = true;
            eph_live.clear();
            eph_spans.clear();
            if (use_kept) {
                try {
                    load_kept_prefix_ephemeral(eph_seq, kept[best], r_best, at_best);
                } catch (const std::exception & e) {
                    say(std::string("maya-core: slots: a kept conversation was refused (read from 0): ") + e.what());
                    eph_live.clear();
                    eph_spans.clear();
                    try {
                        be.seq_clear(eph_seq);
                    } catch (...) {
                        end_ephemeral();
                        throw;
                    }
                }
            } else if (use_live) {
                try {
                    be.seq_copy(seq, eph_seq);
                    if (at_live >= 0) {
                        int32_t rp_id = -1;
                        for (const point & p : pts) {
                            if (p.pos == at_live) {
                                rp_id = p.id;
                                break;
                            }
                        }
                        if (rp_id < 0) {
                            throw error("missing live restore point for read-only fork");
                        }
                        be.seq_restore(eph_seq, rp_id);  // read-only: do NOT bump p.used or tick
                    }
                    eph_live.assign(live.begin(), live.begin() + (ptrdiff_t) r_live);
                    eph_spans = trim_spans_to(live_spans, r_live);
                } catch (const std::exception & e) {
                    say(std::string("maya-core: slots: live fork fell back to reading from 0: ") + e.what());
                    eph_live.clear();
                    eph_spans.clear();
                    try {
                        be.seq_clear(eph_seq);
                    } catch (...) {
                        end_ephemeral();
                        throw;
                    }
                }
            }
            return (int64_t) eph_live.size();
        }

        // 3. No spare sequence slot is available (e.g., n_seq_max == parallel).
        //    - If live is empty on an existing `seq`, reuse `seq` ephemerally and clear it on disposal.
        //    - If live is non-empty and state_io is available, suspend live into a private backup outside `kept`
        //      (zero eviction of kept owners, never destroying a pinned live owner) and restore it on disposal.
        //    - Otherwise reject cleanly BEFORE mutating any owner.
        if (seq < 0) {
            throw error("keep=0 read-only fork: no free backend sequence available");
        }
        if (!live.empty()) {
            if (!io) {
                throw error("keep=0 read-only fork: cannot preserve live conversation without a free sequence or "
                            "state_io");
            }
            std::unique_ptr<suspended_live_state> saved(new suspended_live_state());
            saved->hist   = live;
            saved->spans  = trim_spans_to(live_spans, (int64_t) live.size());
            saved->pinned = pinned;
            saved->steer  = live_steer;
            be.seq_write(seq, saved->state);
            saved->pts.reserve(pts.size());
            for (const point & p : pts) {
                suspended_point sp;
                sp.pos  = p.pos;
                sp.used = p.used;
                sp.root = p.root;
                sp.prot = p.prot;
                be.rp_write(p.id, sp.bytes);
                saved->pts.push_back(std::move(sp));
            }
            // All backup bytes are safely captured before any mutation of `seq` or `pts`.
            int32_t live_rp_id = -1;
            if (use_live && at_live >= 0) {
                for (const point & p : pts) {
                    if (p.pos == at_live) {
                        live_rp_id = p.id;
                        break;
                    }
                }
            }
            eph_suspended_live = std::move(saved);
            eph_seq            = seq;
            eph_seq_gen        = seq_gen;
            eph_uses_live_seq  = true;
            eph_active         = true;
            eph_live.clear();
            eph_spans.clear();
            live.clear();
            live_spans.clear();
            pinned = false;

            if (use_live) {
                try {
                    if (at_live >= 0) {
                        if (live_rp_id < 0) {
                            throw error("missing live restore point for read-only fork");
                        }
                        be.seq_restore(seq, live_rp_id);
                    }
                    free_all_points();
                    eph_live.assign(eph_suspended_live->hist.begin(),
                                    eph_suspended_live->hist.begin() + (ptrdiff_t) r_live);
                    eph_spans = trim_spans_to(eph_suspended_live->spans, r_live);
                } catch (const std::exception & e) {
                    say(std::string("maya-core: slots: live fork fell back to reading from 0: ") + e.what());
                    free_all_points();
                    eph_live.clear();
                    eph_spans.clear();
                    try {
                        be.seq_clear(seq);
                    } catch (...) {
                        end_ephemeral();
                        throw;
                    }
                }
            } else {
                free_all_points();
                be.seq_clear(seq);
                if (use_kept) {
                    try {
                        load_kept_prefix_ephemeral(seq, kept[best], r_best, at_best);
                    } catch (const std::exception & e) {
                        say(std::string("maya-core: slots: a kept conversation was refused (read from 0): ") +
                            e.what());
                        eph_live.clear();
                        eph_spans.clear();
                        try {
                            be.seq_clear(seq);
                        } catch (...) {
                            end_ephemeral();
                            throw;
                        }
                    }
                }
            }
            return (int64_t) eph_live.size();
        }

        // live is empty and seq >= 0: run ephemerally on seq, clearing on disposal.
        free_all_points();
        be.seq_clear(seq);
        eph_seq           = seq;
        eph_seq_gen       = seq_gen;
        eph_uses_live_seq = true;
        eph_active        = true;
        eph_live.clear();
        eph_spans.clear();
        if (use_kept) {
            try {
                load_kept_prefix_ephemeral(seq, kept[best], r_best, at_best);
            } catch (const std::exception & e) {
                say(std::string("maya-core: slots: a kept conversation was refused (read from 0): ") + e.what());
                eph_live.clear();
                eph_spans.clear();
                try {
                    be.seq_clear(seq);
                } catch (...) {
                    end_ephemeral();
                    throw;
                }
            }
        }
        return (int64_t) eph_live.size();
    }

    // --- restore points ----------------------------------------------------------------------------------------
    bool points_on() const { return o.points_max > 0 && o.points_bytes > 0; }

    uint64_t cost_at(int64_t pos) const {
        const uint64_t b = be.rp_bytes_at(pos);
        return b > 0 ? b : fallback;
    }

    void free_point(size_t i) {
        const int32_t id = pts[i].id;
        pts_bytes -= std::min(pts_bytes, pts[i].bytes);
        pts.erase(pts.begin() + (ptrdiff_t) i);
        be.rp_free(id);
    }

    void free_above(int64_t p) {
        for (size_t i = 0; i < pts.size();) {
            if (pts[i].pos > p) {
                free_point(i);
            } else {
                ++i;
            }
        }
    }

    void free_all_points() {
        try {
            free_above(-1);
        } catch (...) {
            pts.clear();
            pts_bytes = 0;
        }
    }

    // gives up the least recently used point: the current prompt's len - 1 and last-turn points only when no other
    // is left, a root one after them; passes < 3 stops earlier (1: neither, 2: no root); false: none left
    bool evict_one(size_t keep = SIZE_MAX, int passes = 3) {
        size_t lru = SIZE_MAX;
        for (int pass = 0; pass < passes && lru == SIZE_MAX; ++pass) {
            for (size_t i = 0; i < pts.size(); ++i) {
                if (i == keep || (pass < 2 && pts[i].root) || (pass == 0 && pts[i].prot)) {
                    continue;
                }
                if (lru == SIZE_MAX || pts[i].used < pts[lru].used) {
                    lru = i;
                }
            }
        }
        if (lru == SIZE_MAX) {
            return false;
        }
        free_point(lru);
        return true;
    }

    bool over(size_t n_more, uint64_t b_more) const {
        return pts.size() + n_more > (size_t) std::max(0, o.points_max) || b_more > o.points_bytes ||
               pts_bytes > o.points_bytes - b_more;
    }

    // Room for n_more points holding b_more bytes, by giving up points; false when even none left is not enough.
    bool make_room(size_t n_more, uint64_t b_more, int passes = 3) {
        while (over(n_more, b_more)) {
            if (!evict_one(SIZE_MAX, passes)) {
                return false;
            }
        }
        return true;
    }

    // Keeps a point the backend took (room was made for it); a backend that says more than it planned is held to the
    // budget at once, the new point given up last.
    void add_point(const restore_point & rp, bool root, bool prot = false, int passes = 3) {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == rp.pos) {  // (a newer copy of the same state)
                free_point(i);
                break;
            }
        }
        const uint64_t bytes = rp.bytes > 0 ? rp.bytes : fallback;
        if (!points_on() || bytes > o.points_bytes) {
            be.rp_free(rp.id);
            return;
        }
        pts.push_back(point{rp.id, rp.pos, ++tick, bytes, root, prot});
        pts_bytes += bytes;
        while (over(0, 0) && evict_one(pts.size() - 1, passes)) {
        }
        if (over(0, 0)) {
            free_point(pts.size() - 1);
        }
    }

    // takes a point at the live sequence's length, room made first (by the points evict_one's passes may give up)
    void take_here(bool root, bool prot = false, int passes = 3) {
        const int64_t  len  = (int64_t) live.size();
        const uint64_t cost = cost_at(len);
        if (!points_on() || len <= 0 || cost > o.points_bytes) {
            return;
        }
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == len) {  // the same state: freed before its replacement is taken
                free_point(i);
                break;
            }
        }
        if (!make_room(1, cost, passes)) {
            return;
        }
        add_point(be.rp_take(get_seq()), root, prot, passes);
    }

    // --- where a prompt can go on from -------------------------------------------------------------------------
    // the longest usable prefix of ids (shorter than ids) that a history, its ordered image spans, and its points
    // reach; *at_point: the position of the point used (-1: the history goes on as it is).
    static int64_t reach(const std::vector<int32_t> & hist, const std::vector<convo_image_span> & hist_spans,
                         const std::vector<int64_t> & positions, const std::vector<int32_t> & ids,
                         const std::vector<convo_image_span> & req_spans, int64_t * at_point) {
        const int64_t n         = (int64_t) ids.size();
        const int64_t pic_limit = spans_mismatch_pos(hist_spans, req_spans);
        const int64_t m         = std::min<int64_t>(std::min<int64_t>((int64_t) hist.size(), n), pic_limit);
        int64_t       lcp       = 0;
        while (lcp < m && hist[(size_t) lcp] == ids[(size_t) lcp]) {
            ++lcp;
        }
        *at_point = -1;
        if (lcp == (int64_t) hist.size() && lcp < n && lcp <= pic_limit) {
            return lcp;
        }
        int64_t best = -1;
        for (int64_t p : positions) {
            if (p <= lcp && p < n && p > best) {
                best = p;
            }
        }
        if (best >= 0) {
            *at_point = best;
            return best;
        }
        return 0;
    }

    std::vector<int64_t> live_positions() const {
        std::vector<int64_t> v;
        for (const point & p : pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    static std::vector<int64_t> kept_positions(const kept_conv & c) {
        std::vector<int64_t> v;
        for (const kept_point & p : c.pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    // --- conversations set aside -------------------------------------------------------------------------------
    void kept_erase(size_t i) {
        kept_b -= std::min(kept_b, kept[i].bytes());
        kept.erase(kept.begin() + (ptrdiff_t) i);
    }

    // the limits: keep_max unpinned ones (and one pinned beyond), keep_bytes (one is kept even when it alone is
    // over); the least recently used given up first, the pinned ones last, never `newest`
    // (extra: more allowed, as when the file is read: save() writes the live conversation and a pinned one too)
    void kept_limit(size_t newest, size_t extra = 0) {
        const size_t cap = (size_t) std::max(0, o.keep_max) + extra;
        for (;;) {
            size_t unpinned = 0;
            for (const kept_conv & c : kept) {
                unpinned += c.pinned ? 0 : 1;
            }
            const bool too_many = unpinned > cap || kept.size() > cap + 1;
            const bool too_big  = kept_b > o.keep_bytes && kept.size() > 1;
            if (!too_many && !too_big) {
                return;
            }
            size_t lru = SIZE_MAX;
            for (int pass = 0; pass < 2 && lru == SIZE_MAX; ++pass) {
                for (size_t i = 0; i < kept.size(); ++i) {
                    if (i == newest || (pass == 0 && kept[i].pinned)) {
                        continue;
                    }
                    if (lru == SIZE_MAX || kept[i].used < kept[lru].used) {
                        lru = i;
                    }
                }
            }
            if (lru == SIZE_MAX) {
                if (newest < kept.size() && kept.size() == 1 && too_many) {
                    kept_erase(newest);  // (keep_max 0 and not pinned)
                }
                return;
            }
            say(fmt("maya-core: slots: gave up a kept conversation of %zu tokens (%.1f MiB; the least recently "
                    "used)", kept[lru].hist.size(), mib(kept[lru].bytes())));
            kept_erase(lru);
            if (newest != SIZE_MAX && lru < newest) {
                --newest;
            }
        }
    }

    // Sets the live conversation aside as bytes. move: the live sequence is emptied (its points freed); else a copy
    // is kept and the live one goes on as it is. allow_evict: false for keep=0 read-only forks so no existing kept
    // owner is ever evicted by budget or slot limits.
    void set_aside(bool move, bool allow_evict = true) {
        if (live.empty() || seq < 0) {
            return;
        }
        if (!allow_evict && o.keep_max > 0 && (int) kept.size() >= o.keep_max) {
            if (move) {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                live_spans.clear();
                pinned = false;
            }
            return;
        }
        kept_conv c;
        try {
            c.hist  = live;
            c.spans = trim_spans_to(live_spans, (int64_t) live.size());
            be.seq_write(seq, c.state);
            for (const point & p : pts) {
                kept_point k;
                k.pos  = p.pos;
                k.root = p.root;
                be.rp_write(p.id, k.bytes);
                c.pts.push_back(std::move(k));
            }
        } catch (const std::exception & e) {
            say(std::string("maya-core: slots: could not set a conversation aside: ") + e.what());
            if (move) {
                try {
                    drop();
                } catch (const std::exception & de) {
                    say(std::string("maya-core: slots: drop after set_aside failure also failed: ") + de.what());
                } catch (...) {
                }
            }
            return;
        }
        const uint64_t cb = c.bytes();
        if (!allow_evict && (cb > o.keep_bytes || kept_b > o.keep_bytes - cb)) {
            if (move) {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                live_spans.clear();
                pinned = false;
            }
            return;
        }
        c.used   = ++tick;
        c.pinned = pinned;
        c.steer  = live_steer;
        say(fmt("maya-core: slots: set aside a conversation of %zu tokens (%.1f MiB, %zu restore points%s)",
                c.hist.size(), mib(cb), c.pts.size(), c.pinned ? ", kept for its next turn" : ""));
        kept_b += cb;
        kept.push_back(std::move(c));
        if (allow_evict) {
            kept_limit(kept.size() - 1);
        }
        if (move) {
            free_all_points();
            be.seq_clear(seq);
            live.clear();
            live_spans.clear();
            pinned = false;
        }
    }

    // The live sequence becomes c (taken out of the list by the caller). Throws after cleaning up: the live
    // sequence is then empty.
    void take_back(kept_conv c) {
        free_all_points();
        try {
            be.seq_read(get_seq(), c.state.data(), c.state.size());
            if (be.seq_len(seq) != (int64_t) c.hist.size()) {
                throw error(fmt("it holds %lld inputs, its history %zu", (long long) be.seq_len(seq), c.hist.size()));
            }
            live       = c.hist;
            live_spans = trim_spans_to(c.spans, (int64_t) live.size());
            for (const kept_point & k : c.pts) {
                const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                if (rp.pos > (int64_t) live.size()) {
                    be.rp_free(rp.id);
                    throw error("a restore point past its conversation");
                }
                add_point(rp, k.root);
            }
        } catch (...) {
            free_all_points();
            live.clear();
            live_spans.clear();
            if (seq >= 0) {
                live_seq_needs_cleanup = true;
                try {
                    (void) clear_or_release_live_seq("take_back");
                } catch (...) {
                }
            }
            throw;
        }
        pinned = false;
        say(fmt("maya-core: slots: took back a conversation of %zu tokens (%zu restore points)", live.size(),
                pts.size()));
    }

    // --- the prompt path ---------------------------------------------------------------------------------------
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & mk, std::vector<int64_t> & snap_at,
                    bool cold, const std::vector<convo_image_span> & spans = {}, bool keep_slot = true) {
        if (eph_active || eph_suspended_live || has_pending_releases() || live_seq_needs_cleanup) {
            end_ephemeral(/*clear_pending_steer=*/false);
        }
        snap_at.clear();
        plan_roots.clear();
        plan_prot.clear();
        written_n = 0;
        if (!keep_slot) {
            return prepare_ephemeral(ids, cold, spans);
        }
        has_pending_eph_steer = false;
        get_seq();
        for (point & p : pts) {
            p.prot = false;  // (the last prompt's; plan() marks this one's)
        }
        const int64_t n = (int64_t) ids.size();

        int64_t at_live = -1;
        int64_t r_live  = cold ? 0 : reach(live, live_spans, live_positions(), ids, spans, &at_live);

        // a kept conversation that goes further (never for a cold request: every prompt is read from token 0;
        // exact steering_binding match required so steered/unsteered/different-scale states never cross-contaminate)
        size_t  best   = SIZE_MAX;
        int64_t r_best = r_live;
        if (io && !cold) {
            for (size_t i = 0; i < kept.size(); ++i) {
                if (kept[i].steer != live_steer) {
                    continue;
                }
                int64_t       at = -1;
                const int64_t r  = reach(kept[i].hist, kept[i].spans, kept_positions(kept[i]), ids, spans, &at);
                if (r > r_best || (r == r_best && best != SIZE_MAX && r > 0 && kept[i].used > kept[best].used)) {
                    best   = i;
                    r_best = r;
                }
            }
        }
        const bool keep_on = io && (o.keep_max > 0 || pinned);
        if (best != SIZE_MAX) {
            kept_conv c = std::move(kept[best]);
            kept_b -= std::min(kept_b, c.bytes());
            kept.erase(kept.begin() + (ptrdiff_t) best);
            if (keep_on && ((int64_t) live.size() >= o.keep_min || pinned)) {
                set_aside(true);
            } else {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                live_spans.clear();
                pinned = false;
            }
            try {
                take_back(std::move(c));
            } catch (const std::exception & e) {
                say(std::string("maya-core: slots: a kept conversation was refused (read from 0): ") + e.what());
            }
            r_live = reach(live, live_spans, live_positions(), ids, spans, &at_live);
            kept_limit(SIZE_MAX);  // (the file's reading may have kept more)
        } else {
            int64_t root_at = 0;
            for (const point & p : pts) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            if (pinned && r_live > root_at) {
                pinned = false;  // PAUSE keep's follow-up: it goes on past the root (a prompt that only shares the
                                 // root is another conversation, and the pinned one is set aside below)
            }
            if (keep_on && !live.empty()) {
                const bool cut_saves = r_live < (int64_t) live.size() &&
                                       (pinned || ((int64_t) live.size() - r_live >= o.keep_min && o.keep_max > 0));
                if (cut_saves) {
                    set_aside(r_live == 0);
                    pinned = false;  // (the copy holds the pin)
                    r_live = reach(live, live_spans, live_positions(), ids, spans, &at_live);
                }
            }
        }

        // bring the live sequence there (trimming to at_live / pic_mismatch)
        if (at_live >= 0) {
            for (point & p : pts) {
                if (p.pos == at_live) {
                    be.seq_restore(seq, p.id);
                    p.used = ++tick;
                    break;
                }
            }
            live.resize((size_t) at_live);
            live_spans = trim_spans_to(live_spans, at_live);
            free_above(at_live);
        } else if (r_live == 0 && !live.empty()) {
            be.seq_clear(seq);
            live.clear();
            live_spans.clear();
            free_all_points();
        } else if (live.empty()) {
            live_spans.clear();
            free_all_points();
        }
        const int64_t reused = (int64_t) live.size();

        // len - 1, when the live state ends right there
        bool have = false;
        for (const point & p : pts) {
            have = have || p.pos == reused;
        }
        if (reused > 0 && reused == n - 1 && !have) {
            take_here(false, true);
        }
        plan(ids, mk, reused, snap_at);
        return reused;
    }

    void plan(const std::vector<int32_t> & ids, const convo_marks & mk, int64_t from, std::vector<int64_t> & at) {
        at.clear();
        if (!points_on()) {
            return;
        }
        const int64_t                         n = (int64_t) ids.size();
        std::vector<std::pair<int64_t, bool>> cand;
        auto want = [&](int64_t p, bool root) {
            if (p <= from || p > n - 1 || p <= 0) {
                return;
            }
            for (auto & c : cand) {
                if (c.first == p) {
                    c.second = c.second || root;
                    return;
                }
            }
            cand.emplace_back(p, root);
        };
        want(n - 1, false);
        int64_t second = -1, last = -1, seen = 0;
        if (o.turn_id >= 0) {
            for (int64_t i = 0; i < n; ++i) {
                if (ids[(size_t) i] == o.turn_id) {
                    if (++seen == 2) {
                        second = i;
                    }
                    last = i;
                }
            }
        }
        want(mk.shared > 0 ? mk.shared : second, true);
        want(last, false);
        for (point & p : pts) {  // the points the next turn goes on from: given up after the others (written ones too)
            p.prot = p.prot || p.pos == n - 1 || (last > 0 && p.pos == last);
        }
        for (int32_t m : mk.marks) {
            want(m, false);
        }
        if (mk.tail > 0) {
            want(mk.tail, false);  // (the server's tail=<pos>: a position of this prompt, as marks and shared are)
        }
        if (o.every > 0 && n >= 2) {
            int64_t p = ((n - 2) / o.every) * o.every;
            for (int k = 0; p > from && k < o.points_max; p -= o.every, ++k) {
                want(p, false);
            }
        }
        // within the budget, in that order of priority
        uint64_t total = 0;
        for (const auto & c : cand) {
            if ((int64_t) at.size() >= o.points_max) {
                break;
            }
            const uint64_t b = cost_at(c.first);
            if (b > o.points_bytes || total > o.points_bytes - b) {
                continue;
            }
            total += b;
            at.push_back(c.first);
            if (c.second) {
                plan_roots.push_back(c.first);
            }
            if (c.first == n - 1 || c.first == last) {
                plan_prot.push_back(c.first);
            }
        }
        std::sort(at.begin(), at.end());
        if (!at.empty() && !make_room(at.size(), total)) {
            at.clear();  // (cannot happen: the plan fits an empty budget)
            plan_roots.clear();
            plan_prot.clear();
        }
    }

    void adopt_shared_prefix(const std::vector<int32_t> & ids, int64_t n_reused, const convo_marks & mk,
                             std::vector<int64_t> & snap_at) {
        if (n_reused <= 0 || n_reused >= (int64_t) ids.size()) {
            return;
        }
        plan_roots.clear();
        plan_prot.clear();
        if (eph_active) {
            eph_live.assign(ids.begin(), ids.begin() + (ptrdiff_t) n_reused);
            eph_spans.clear();
            snap_at.clear();
            return;
        }
        free_all_points();
        live.assign(ids.begin(), ids.begin() + (ptrdiff_t) n_reused);
        plan(ids, mk, n_reused, snap_at);
    }

    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps) {
        if (eph_active) {
            eph_live.insert(eph_live.end(), ids.begin() + (ptrdiff_t) from,
                            ids.begin() + (ptrdiff_t) (from + n_done));
            for (const restore_point & rp : rps) {
                try {
                    be.rp_free(rp.id);
                } catch (...) {
                }
            }
            plan_roots.clear();
            plan_prot.clear();
            return;
        }
        live.insert(live.end(), ids.begin() + (ptrdiff_t) from, ids.begin() + (ptrdiff_t) (from + n_done));
        for (size_t i = 0; i < rps.size(); ++i) {
            const bool root = std::find(plan_roots.begin(), plan_roots.end(), rps[i].pos) != plan_roots.end();
            const bool prot = std::find(plan_prot.begin(), plan_prot.end(), rps[i].pos) != plan_prot.end();
            try {
                add_point(rps[i], root, prot);
            } catch (...) {
                for (size_t k = i + 1; k < rps.size(); ++k) {
                    be.rp_free(rps[k].id);
                }
                throw;
            }
        }
        plan_roots.clear();
        plan_prot.clear();
    }

    void written(int32_t tok) {
        if (eph_active) {
            eph_live.push_back(tok);
            ++written_n;
            return;
        }
        live.push_back(tok);
        ++written_n;
        if (o.written_every > 0 && written_n % o.written_every == 0) {
            take_here(false, false, 1);  // gives up only points that are neither root nor the prompt's len - 1 or
                                         // last turn: a long answer keeps where the next turn goes on from
        }
    }

    void drop() {
        if (eph_active) {
            // An error during a keep=0 ephemeral fork disposes ONLY of the fork and preserves real owners.
            end_ephemeral();
            return;
        }
        bool        pending_failed = false;
        std::string pending_err;
        if (has_pending_releases()) {
            try {
                flush_pending_ephemeral_free();
            } catch (const std::exception & pe) {
                pending_failed = true;
                pending_err = (pe.what() && *pe.what()) ? std::string(pe.what()) : std::string("pending release failed");
            } catch (...) {
                pending_failed = true;
                pending_err = "pending release failed";
            }
        }
        has_pending_eph_steer = false;
        // Finding 29: Mark retained live handle dirty BEFORE discarding local metadata so
        // if seq_clear fails AND pending_releases reserve hits OOM, a subsequent prepare()
        // NEVER treats the populated retained handle as an empty sequence!
        if (seq >= 0) {
            live_seq_needs_cleanup = true;
        }
        live.clear();
        live_spans.clear();
        pinned = false;
        free_all_points();
        // Finding 29: Route failed live cleanup through the shared retained-owner / ambiguity routine
        // and preserve BOTH concurrent errors if both pending and live releases fail.
        std::string cleanup_err;
        const bool  cleanup_ok = clear_or_release_live_seq("drop", &cleanup_err);
        if (!cleanup_ok && pending_failed) {
            throw error("drop: failed to release live sequence: " +
                        (cleanup_err.empty() ? std::string("seq_free failed") : cleanup_err) +
                        "; pending release failed: " + pending_err);
        }
        if (!cleanup_ok) {
            throw error("drop: failed to release live sequence: " +
                        (cleanup_err.empty() ? std::string("seq_free failed") : cleanup_err));
        }
        if (pending_failed) {
            throw error("drop: " + pending_err);
        }
    }

    // --- the file ----------------------------------------------------------------------------------------------
    std::filesystem::path path() const { return std::filesystem::u8path(o.file); }

    std::string projector_key() const { return o.projector_key.empty() ? std::string("none") : o.projector_key; }

    std::filesystem::path dir_root() const { return std::filesystem::u8path(o.dir); }

    std::filesystem::path dir_namespace() const {
        return dir_root() / identity_scope_name(o.key, projector_key(), o.n_vocab);
    }

    // Parses and backend-validates one Q4CV conversation body (the bytes after its length/CRC).
    void parse_conv_body(const uint8_t * b, size_t len, uint32_t file_ver, kept_conv & c) {
        reader q{b, len};
        q.u64();
        q.u8();
        if (file_ver == FILE_VERSION) {
            c.steer.steering_hash  = q.u64();
            c.steer.steering_scale = f32_from_bits(q.u32());
            c.steer.steering_flags = q.u32();
        } else {
            c.steer = steering_binding{};
        }
        const uint64_t nh = q.u64();
        if (nh == 0 || nh > (uint64_t) q.left / 4) {
            throw error("a history of a wrong length");
        }
        c.hist.resize((size_t) nh);
        for (auto & t : c.hist) {
            t = (int32_t) q.u32();
            if (o.n_vocab > 0 && (t < 0 || static_cast<uint32_t>(t) >= o.n_vocab)) {
                throw error("a token id outside vocabulary range");
            }
        }
        const uint64_t sl = q.u64();
        const uint8_t * s = q.take(sl);
        c.state.assign(s, s + sl);
        const uint32_t np = q.u32();
        if (np > (uint32_t) std::max(0, o.points_max) + 64u) {
            throw error("too many restore points");
        }
        for (uint32_t k = 0; k < np; ++k) {
            kept_point kp;
            kp.pos  = (int64_t) q.u64();
            kp.root = q.u8() != 0;
            const uint64_t bl = q.u64();
            const uint8_t * bb = q.take(bl);
            kp.bytes.assign(bb, bb + bl);
            if (kp.pos <= 0 || kp.pos > (int64_t) nh) {
                throw error("a restore point past its conversation");
            }
            c.pts.push_back(std::move(kp));
        }
        if (file_ver == FILE_VERSION) {
            const uint32_t nsp = q.u32();
            if (nsp > 1024u) {
                throw error("too many image spans");
            }
            int64_t prev_end = 0;
            c.spans.reserve(nsp);
            for (uint32_t k = 0; k < nsp; ++k) {
                convo_image_span sp{};
                sp.start  = (int64_t) q.u64();
                sp.length = (int64_t) q.u64();
                sp.p0     = (int32_t) q.u32();
                sp.digest = q.u64();
                if (sp.start < prev_end || sp.length <= 0 || sp.start > (int64_t) nh - sp.length) {
                    throw error("invalid or overlapping image span");
                }
                prev_end = sp.start + sp.length;
                c.spans.push_back(sp);
            }
        }
        if (q.left != 0) {
            throw error("bytes past its end");
        }
        // what the backend says of the bytes (it checks the model, the geometry and every length)
        // Finding 29: Mark validation handle dirty BEFORE seq_read and clear the flag ONLY
        // after seq_clear succeeds so a failed clear on the final record never leaves a
        // populated handle reusable as empty!
        const int32_t load_seq = get_seq();
        live_seq_needs_cleanup = true;
        be.seq_read(load_seq, c.state.data(), c.state.size());
        const int64_t got = be.seq_len(load_seq);
        be.seq_clear(load_seq);
        live_seq_needs_cleanup = false;
        if (got != (int64_t) nh) {
            throw error("its state and its history differ in length");
        }
        for (const kept_point & k : c.pts) {
            const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
            be.rp_free(rp.id);
            if (rp.pos != k.pos) {
                throw error("a restore point at another position");
            }
        }
    }

    // Collects what save() writes: the live conversation (or an ephemeral-suspended live one) first, then the
    // kept ones in most-recently-used order. Returns the live/pinned group and fills `order` with kept indexes.
    std::vector<kept_conv> save_gather(std::vector<size_t> & order) {
        std::vector<kept_conv> all;
        if (eph_suspended_live && !eph_suspended_live->hist.empty()) {
            // Preserve the real suspended live owner (including after a failed restoration attempt)
            // without mutating `tick` or exposing ephemeral fork state.
            kept_conv c;
            c.hist   = eph_suspended_live->hist;
            c.spans  = trim_spans_to(eph_suspended_live->spans, (int64_t) c.hist.size());
            c.state  = eph_suspended_live->state;
            c.used   = tick + 1;
            c.pinned = eph_suspended_live->pinned;
            c.steer  = eph_suspended_live->steer;
            for (const suspended_point & sp : eph_suspended_live->pts) {
                kept_point k;
                k.pos   = sp.pos;
                k.root  = sp.root;
                k.bytes = sp.bytes;
                c.pts.push_back(std::move(k));
            }
            all.push_back(std::move(c));
        } else if (!(eph_active && eph_uses_live_seq) && !live.empty() && seq >= 0) {
            kept_conv c;
            try {
                c.hist  = live;
                c.spans = trim_spans_to(live_spans, (int64_t) live.size());
                be.seq_write(seq, c.state);
                for (const point & p : pts) {
                    kept_point k;
                    k.pos  = p.pos;
                    k.root = p.root;
                    be.rp_write(p.id, k.bytes);
                    c.pts.push_back(std::move(k));
                }
                c.used   = eph_active ? (tick + 1) : ++tick;
                c.pinned = pinned;  // (PAUSE keep's pin, as the record says; a reader ignores it on load)
                c.steer  = live_steer;
                all.push_back(std::move(c));
            } catch (const std::exception & e) {
                say(std::string("maya-core: slots: the live conversation could not be written: ") + e.what());
            }
        }
        order.clear();
        order.reserve(kept.size());
        for (size_t i = 0; i < kept.size(); ++i) {
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return kept[a].used > kept[b].used; });
        return all;
    }

    static void put_conv(std::vector<uint8_t> & body, const kept_conv & c) {
        put_u64(body, c.used);
        put_u8(body, c.pinned ? 1 : 0);
        put_u64(body, c.steer.steering_hash);
        put_u32(body, steering_binding::canonical_scale_bits(c.steer.steering_scale));
        put_u32(body, c.steer.steering_flags);
        put_u64(body, (uint64_t) c.hist.size());
        for (int32_t t : c.hist) {
            put_u32(body, (uint32_t) t);
        }
        put_bytes(body, c.state);
        put_u32(body, (uint32_t) c.pts.size());
        for (const kept_point & k : c.pts) {
            put_u64(body, (uint64_t) k.pos);
            put_u8(body, k.root ? 1 : 0);
            put_bytes(body, k.bytes);
        }
        put_u32(body, (uint32_t) c.spans.size());
        for (const convo_image_span & sp : c.spans) {
            put_u64(body, (uint64_t) sp.start);
            put_u64(body, (uint64_t) sp.length);
            put_u32(body, (uint32_t) sp.p0);
            put_u64(body, sp.digest);
        }
    }

    void save() {
        if (!io) {
            return;
        }
        if (!o.dir.empty()) {
            save_dir();
            return;
        }
        if (o.file.empty()) {
            return;
        }
        std::vector<size_t> order;
        std::vector<kept_conv> all = save_gather(order);

        const std::string proj_key = o.projector_key.empty() ? std::string("none") : o.projector_key;
        std::vector<uint8_t> head;
        head.insert(head.end(), FILE_MAGIC, FILE_MAGIC + 4);
        put_u32(head, FILE_VERSION);
        put_u32(head, (uint32_t) o.key.size());
        head.insert(head.end(), o.key.begin(), o.key.end());
        put_u32(head, (uint32_t) proj_key.size());
        head.insert(head.end(), proj_key.begin(), proj_key.end());
        put_u32(head, o.n_vocab);
        put_u64(head, live_steer.steering_hash);
        put_u32(head, steering_binding::canonical_scale_bits(live_steer.steering_scale));
        put_u32(head, live_steer.steering_flags);

        std::vector<std::vector<uint8_t>> recs;
        uint64_t                          total = head.size() + 8;
        size_t                            n_tok = 0;
        auto                              add   = [&](const kept_conv & c) {
            std::vector<uint8_t> body;
            put_conv(body, c);
            std::vector<uint8_t> r;
            put_u64(r, (uint64_t) body.size());
            put_u32(r, crc32_of(body.data(), body.size()));
            r.insert(r.end(), body.begin(), body.end());
            if (r.size() > o.file_bytes || total > o.file_bytes - r.size()) {
                say(fmt("maya-core: slots: a conversation of %zu tokens (%.1f MiB) is not written: the file "
                                                   "would be over its %.0f MiB",
                                                   c.hist.size(), mib(r.size()), mib(o.file_bytes)));
                return;
            }
            total += r.size();
            n_tok += c.hist.size();
            recs.push_back(std::move(r));
        };
        for (const kept_conv & c : all) {
            add(c);
        }
        for (size_t i : order) {
            add(kept[i]);
        }
        put_u32(head, (uint32_t) recs.size());
        put_u32(head, crc32_of(head.data(), head.size()));

        const std::filesystem::path p   = path();
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::error_code ec;
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write((const char *) head.data(), (std::streamsize) head.size());
            for (const auto & r : recs) {
                f.write((const char *) r.data(), (std::streamsize) r.size());
            }
            f.flush();
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                say("maya-core: slots: could not write " + o.file + " (kept conversations not saved)");
                return;
            }
        }
        std::filesystem::rename(tmp, p, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(tmp, ec2);
            say("maya-core: slots: could not rename the kept conversations' file to " + o.file + ": " +
                ec.message());
            return;
        }
        say(fmt("maya-core: slots: wrote %zu conversation%s (%zu tokens, %.1f MiB) to ", recs.size(),
                recs.size() == 1 ? "" : "s", n_tok, mib(total)) +
            o.file);
    }

    void prune_dir(const std::filesystem::path & root, uint64_t cap_bytes, uint64_t max_entries) {
        struct item {
            std::filesystem::path path;
            uint64_t              bytes = 0;
            uint64_t              stamp = 0;
        };
        std::vector<item> items;
        uint64_t          total = 0;
        std::error_code   ec;
        std::filesystem::recursive_directory_iterator it(
            root, std::filesystem::directory_options::skip_permission_denied, ec);
        const std::filesystem::recursive_directory_iterator end;
        while (!ec && it != end) {
            if (it->is_regular_file(ec) && it->path().extension() == ".q4ce") {
                const std::filesystem::path p = it->path();
                std::error_code             e2;
                const uint64_t              sz = (uint64_t) std::filesystem::file_size(p, e2);
                if (!e2) {
                    entry_meta    m;
                    std::string   err;
                    uint64_t      meta_size = 0;
                    uint64_t      stamp     = 0;
                    if (read_entry_meta(p, m, meta_size, err)) {
                        stamp = m.last_used_ms;
                    }
                    total += sz;
                    items.push_back(item{p, sz, stamp});
                }
            }
            it.increment(ec);
        }
        std::sort(items.begin(), items.end(), [](const item & a, const item & b) {
            if (a.stamp != b.stamp) return a.stamp < b.stamp;
            return a.path.u8string() < b.path.u8string();
        });
        size_t   removed = 0;
        uint64_t freed   = 0;
        uint64_t count   = items.size();
        for (const item & x : items) {
            if (total <= cap_bytes && (max_entries == 0 || count <= max_entries)) {
                break;
            }
            std::error_code e2;
            std::filesystem::remove(x.path, e2);
            if (!e2) {
                total -= std::min<uint64_t>(total, x.bytes);
                if (count > 0) --count;
                ++removed;
                freed += x.bytes;
            }
        }
        if (removed > 0) {
            say(fmt("maya-core: slots: evicted %zu cache entr%s (%.1f MiB); cache directory %s now holds %zu "
                    "entries (%.1f MiB)",
                    removed, removed == 1 ? "y" : "ies", mib(freed), o.dir.c_str(), (size_t) count, mib(total)));
        }
    }

    void save_dir() {
        std::vector<size_t>    order;
        std::vector<kept_conv> all = save_gather(order);
        std::vector<const kept_conv *> recs;
        recs.reserve(all.size() + order.size());
        for (const kept_conv & c : all) recs.push_back(&c);
        for (size_t i : order) recs.push_back(&kept[i]);

        const std::filesystem::path root = dir_root();
        const std::filesystem::path ns   = dir_namespace();
        std::error_code             ec;
        std::filesystem::create_directories(ns, ec);
        if (ec) {
            say("maya-core: slots: could not create cache directory " + ns.u8string() + ": " + ec.message());
            return;
        }
        const uint64_t base = now_ms();
        size_t         written = 0;
        uint64_t       n_tok = 0, bytes = 0;
        for (size_t idx = 0; idx < recs.size(); ++idx) {
            const kept_conv & c = *recs[idx];
            std::vector<uint8_t> payload;
            put_conv(payload, c);
            entry_meta m;
            m.identity     = o.key;
            m.projector    = projector_key();
            m.n_vocab      = o.n_vocab;
            m.steer        = c.steer;
            m.tokens       = (uint64_t) c.hist.size();
            m.pinned       = c.pinned;
            m.last_used_ms = base > idx ? base - (uint64_t) idx : 0;
            m.payload_len  = (uint64_t) payload.size();
            m.payload_crc  = crc32_of(payload.data(), payload.size());
            const std::vector<uint8_t> header = build_entry_header(m);
            const uint64_t total = (uint64_t) header.size() + (uint64_t) payload.size();
            if (total > o.file_bytes || total > o.dir_bytes) {
                say(fmt("maya-core: slots: a conversation of %zu tokens (%.1f MiB) is not written: the cache "
                        "cap would be exceeded",
                        c.hist.size(), mib(total)));
                continue;
            }
            const std::filesystem::path final_path = ns / (entry_file_stem(o.key, c.steer, c.hist) + ".q4ce");
            std::string err;
            if (!write_entry_atomic(final_path, header, payload, err)) {
                say("maya-core: slots: could not write " + final_path.u8string() + ": " + err);
                continue;
            }
            ++written;
            n_tok += c.hist.size();
            bytes += total;
        }
        say(fmt("maya-core: slots: wrote %zu conversation%s (%zu tokens, %.1f MiB) to ", written,
                written == 1 ? "" : "s", n_tok, mib(bytes)) + o.dir);
        prune_dir(root, o.dir_bytes, o.dir_entries);
    }

    void load_dir() {
        const std::filesystem::path ns = dir_namespace();
        std::error_code             ec;
        if (!std::filesystem::is_directory(ns, ec)) {
            return;
        }
        struct candidate {
            std::filesystem::path path;
            entry_meta            meta;
        };
        std::vector<candidate> cs;
        const std::string      want_proj = projector_key();
        std::filesystem::directory_iterator it(ns, ec);
        const std::filesystem::directory_iterator end;
        size_t refused = 0;
        while (!ec && it != end) {
            if (it->is_regular_file(ec) && it->path().extension() == ".q4ce") {
                entry_meta   m;
                uint64_t     sz = 0;
                std::string  err;
                const auto   p = it->path();
                if (!read_entry_meta(p, m, sz, err)) {
                    ++refused;
                    say("maya-core: slots: " + p.u8string() + " is not read: " + err);
                } else if (m.identity != o.key || m.projector != want_proj ||
                           (o.n_vocab > 0 && m.n_vocab != o.n_vocab)) {
                    ++refused;
                    say("maya-core: slots: " + p.u8string() + " is not read: another model's, engine's or settings'");
                } else {
                    cs.push_back(candidate{p, std::move(m)});
                }
            }
            it.increment(ec);
        }
        std::sort(cs.begin(), cs.end(), [](const candidate & a, const candidate & b) {
            if (a.meta.last_used_ms != b.meta.last_used_ms) return a.meta.last_used_ms > b.meta.last_used_ms;
            return a.path.u8string() < b.path.u8string();
        });
        const size_t max_load = (size_t) std::max(0, o.keep_max) + 2;
        size_t       loaded = 0;
        for (size_t idx = 0; idx < cs.size() && loaded < max_load; ++idx) {
            entry_meta          m;
            std::vector<uint8_t> payload;
            std::string         err;
            if (!read_entry_file(cs[idx].path, o.file_bytes, m, payload, err)) {
                ++refused;
                say("maya-core: slots: " + cs[idx].path.u8string() + " is not read: " + err);
                continue;
            }
            if (m.identity != o.key || m.projector != want_proj || (o.n_vocab > 0 && m.n_vocab != o.n_vocab)) {
                ++refused;
                say("maya-core: slots: " + cs[idx].path.u8string() + " is not read: another model's, engine's or settings'");
                continue;
            }
            kept_conv c;
            try {
                parse_conv_body(payload.data(), payload.size(), FILE_VERSION, c);
                if (c.steer != m.steer) {
                    throw error("steering binding differs from its metadata");
                }
                if ((uint64_t) c.hist.size() != m.tokens) {
                    throw error("token count differs from its metadata");
                }
            } catch (const std::exception & e) {
                ++refused;
                say(std::string("maya-core: slots: a cache entry is not read: ") + e.what());
                continue;
            }
            c.used   = (uint64_t) (cs.size() - idx);
            c.pinned = false;
            kept_b += c.bytes();
            kept.push_back(std::move(c));
            ++loaded;
        }
        tick = std::max<uint64_t>(tick, (uint64_t) cs.size());
        kept_limit(SIZE_MAX, 2);
        live.clear();
        if (loaded > 0 || refused > 0) {
            say(fmt("maya-core: slots: read %zu conversation%s from ", loaded, loaded == 1 ? "" : "s") + o.dir +
                (refused ? fmt(" (%zu refused)", refused) : std::string()));
        }
    }

    void load() {
        if (eph_active) {
            end_ephemeral();
        }
        if (!io) {
            return;
        }
        if (!o.dir.empty()) {
            load_dir();
            return;
        }
        if (o.file.empty()) {
            return;
        }
        const std::filesystem::path p = path();
        std::error_code             ec;
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);  // a save cut short (the engine was killed while writing)
        if (!std::filesystem::exists(p, ec)) {
            return;
        }
        const uintmax_t size = std::filesystem::file_size(p, ec);
        if (ec || size > o.file_bytes || size > (uintmax_t) SIZE_MAX / 2) {
            say("maya-core: slots: " + o.file + " is not read (its size is unknown or over the cap)");
            return;
        }
        std::vector<uint8_t> buf((size_t) size);
        {
            std::ifstream f(p, std::ios::binary);
            f.read((char *) buf.data(), (std::streamsize) buf.size());
            if (!f) {
                say("maya-core: slots: could not read " + o.file);
                return;
            }
        }
        reader   r{buf.data(), buf.size()};
        uint32_t file_ver = 0;
        uint32_t n_rec    = 0;
        const std::string want_proj = o.projector_key.empty() ? std::string("none") : o.projector_key;
        try {
            const uint8_t * magic = r.take(4);
            if (std::memcmp(magic, FILE_MAGIC, 4) != 0) {
                throw error("not a kept conversations' file");
            }
            file_ver = r.u32();
            if (file_ver != FILE_VERSION_V1 && file_ver != FILE_VERSION) {
                throw error(fmt("another version of the layout (got v%u, need v%u; left untouched on disk)",
                                file_ver, FILE_VERSION));
            }
            if (file_ver == FILE_VERSION_V1 && want_proj != "none") {
                // Reject ambiguous legacy v1 files cleanly when a vision projector is bound, WITHOUT deleting them.
                throw error(fmt("another version of the layout (got v%u with active projector, need v%u; left untouched on disk)",
                                file_ver, FILE_VERSION));
            }
            const uint32_t  kl   = r.u32();
            const uint8_t * kp   = r.take(kl);
            std::string     fproj = "none";
            uint32_t        fvoc  = o.n_vocab;
            if (file_ver == FILE_VERSION) {
                const uint32_t  pl = r.u32();
                const uint8_t * pp = r.take(pl);
                fproj.assign((const char *) pp, pl);
                fvoc = r.u32();
                (void) r.u64();  // header steering_hash
                (void) r.u32();  // header steering_scale bits
                (void) r.u32();  // header steering_flags
            }
            n_rec           = r.u32();
            const size_t hn = (size_t) (r.p - buf.data());
            if (r.u32() != crc32_of(buf.data(), hn)) {
                throw error("its header is damaged");
            }
            if (std::string((const char *) kp, kl) != o.key) {
                throw error("another model's, engine's or settings'");
            }
            if (file_ver == FILE_VERSION) {
                if (fproj != want_proj) {
                    throw error("another vision projector's");
                }
                if (o.n_vocab > 0 && fvoc != o.n_vocab) {
                    throw error(fmt("vocabulary mismatch (file %u, engine %u)", fvoc, o.n_vocab));
                }
            }
        } catch (const std::exception & e) {
            say("maya-core: slots: " + o.file + " is not read: " + e.what());
            return;
        }
        size_t taken = 0, refused = 0;
        for (uint32_t i = 0; i < n_rec && r.left > 0; ++i) {
            kept_conv       c;
            uint64_t        len = 0;
            uint32_t        crc = 0;
            const uint8_t * b   = nullptr;
            try {
                len = r.u64();
                crc = r.u32();
                b   = r.take(len);
            } catch (const std::exception &) {
                ++refused;
                say(fmt("maya-core: slots: ") + o.file + " is cut short: its other conversations are not read");
                break;
            }
            try {
                if (crc32_of(b, (size_t) len) != crc) {
                    throw error("damaged (CRC-32)");
                }
                parse_conv_body(b, (size_t) len, file_ver, c);
            } catch (const std::exception & e) {
                ++refused;
                say(fmt("maya-core: slots: conversation %u of ", i + 1) + o.file + " is not read: " + e.what());
                continue;
            }
            c.used   = (uint64_t) (n_rec - i);
            c.pinned = false;
            kept_b += c.bytes();
            kept.push_back(std::move(c));
            ++taken;
        }
        tick = std::max<uint64_t>(tick, n_rec);
        kept_limit(SIZE_MAX, 2);  // all save() wrote: the live conversation, keep_max kept ones and a pinned one
        live.clear();
        say(fmt("maya-core: slots: read %zu conversation%s from ", taken, taken == 1 ? "" : "s") + o.file +
            (refused ? fmt(" (%zu refused)", refused) : std::string()));
    }
};

convo::convo(backend & be, const convo_options & o, log_fn log) : p_(new impl(be, o, std::move(log))) {}

convo::~convo() {
    try {
        if (p_->eph_active && !p_->eph_uses_live_seq && p_->eph_seq >= 0) {
            (void) p_->be.seq_free_checked(p_->eph_seq, p_->eph_seq_gen);
            p_->eph_seq     = -1;
            p_->eph_seq_gen = 0u;
        }
        for (const auto & pr : p_->pending_releases) {
            if (pr.id >= 0 && !pr.ambiguous) {
                (void) p_->be.seq_free_checked(pr.id, pr.lifetime);
            }
        }
        p_->pending_releases.clear();
        p_->eph_suspended_live.reset();
        p_->eph_active = false;
        p_->free_all_points();
        if (p_->seq >= 0) {
            (void) p_->be.seq_free_checked(p_->seq, p_->seq_gen);
            p_->seq     = -1;
            p_->seq_gen = 0u;
        }
    } catch (...) {
    }
}

const std::vector<int32_t> & convo::live() const {
    return p_->eph_active ? p_->eph_live : p_->live;
}

const std::vector<convo_image_span> & convo::live_image_spans() const {
    return p_->eph_active ? p_->eph_spans : p_->live_spans;
}

void convo::set_image_spans(const std::vector<convo_image_span> & spans) {
    if (p_->eph_active) {
        p_->eph_spans = trim_spans_to(spans, (int64_t) p_->eph_live.size());
    } else {
        p_->live_spans = trim_spans_to(spans, (int64_t) p_->live.size());
    }
}

int32_t convo::seq() {
    return p_->get_seq();
}

int64_t convo::prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                       bool cold, const std::vector<convo_image_span> & spans, bool keep_slot) {
    return p_->prepare(ids, m, snap_at, cold, spans, keep_slot);
}

void convo::read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done,
                 const std::vector<restore_point> & rps) {
    p_->read(ids, from, n_done, rps);
}
void convo::adopt_shared_prefix(const std::vector<int32_t> & ids, int64_t n_reused, const convo_marks & m,
                                std::vector<int64_t> & snap_at) {
    p_->adopt_shared_prefix(ids, n_reused, m, snap_at);
}

void convo::written(int32_t tok) {
    p_->written(tok);
}

void convo::set_steer(uint32_t key, bool keep_slot) {
    const bool cvec_on   = (key & 1u) != 0u;
    const bool ablate_on = (key & 2u) != 0u;
    set_steering_binding(make_steering_binding(0u, 1.0f, true, cvec_on, 0u, 1.0f, ablate_on), keep_slot);
}

void convo::set_steering_binding(const steering_binding & binding, bool keep_slot) {
    impl & P = *p_;
    if (P.eph_active || P.eph_suspended_live || P.has_pending_releases() || P.live_seq_needs_cleanup) {
        P.end_ephemeral();
    }
    if (!keep_slot) {
        P.eph_steer             = binding;
        P.has_pending_eph_steer = true;
        return;
    }
    P.has_pending_eph_steer = false;
    if (binding == P.live_steer) {
        return;
    }
    const bool keep_on = P.io && (P.o.keep_max > 0 || P.pinned);
    if (!P.live.empty() && keep_on && ((int64_t) P.live.size() >= P.o.keep_min || P.pinned)) {
        P.set_aside(true);
    } else {
        P.drop();
    }
    P.live_steer = binding;
}

steering_binding convo::current_steering_binding() const {
    if (p_->eph_active || p_->has_pending_eph_steer) {
        return p_->eph_steer;
    }
    return p_->live_steer;
}

void convo::end_ephemeral() {
    p_->end_ephemeral();
}

void convo::keep() {
    if (p_->eph_active) return;
    p_->pinned = !p_->live.empty();
}

void convo::drop() {
    p_->drop();
}

void convo::load() {
    try {
        p_->load();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-core: slots: the file was not read: ") + e.what());
    }
}

void convo::save() {
    try {
        p_->save();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-core: slots: the file was not written: ") + e.what());
    }
}

size_t convo::kept() const {
    return p_->kept.size();
}

uint64_t convo::kept_bytes() const {
    return p_->kept_b;
}

std::vector<int64_t> convo::point_positions() const {
    std::vector<int64_t> v = p_->live_positions();
    std::sort(v.begin(), v.end());
    return v;
}

uint64_t convo::point_bytes() const {
    return p_->pts_bytes;
}

}  // namespace q4
