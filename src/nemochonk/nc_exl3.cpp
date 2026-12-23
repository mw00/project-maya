#include "nc_exl3.h"

#include "nc_gguf.h"

#include "maya/kernels/cpu/exl3_cpu.hpp"
#include "maya/kernels/cpu/exl3_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc {
namespace {

struct json {
    enum class kind : uint8_t { null_v, bool_v, num_v, str_v, arr_v, obj_v };
    kind type = kind::null_v;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<json> arr;
    std::unordered_map<std::string, json> obj;

    const json * get(const std::string & key) const {
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool is_obj() const { return type == kind::obj_v; }
    bool is_arr() const { return type == kind::arr_v; }
    bool is_str() const { return type == kind::str_v; }
    bool is_num() const { return type == kind::num_v; }
    double as_num() const { return num; }
    const std::string & as_str() const { return str; }
};

void skip_ws(const std::string & s, size_t & p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) { ++p; }
}

std::string parse_string(const std::string & s, size_t & p) {
    if (p >= s.size() || s[p] != '"') { throw error("bad JSON string"); }
    ++p;
    std::string out;
    while (p < s.size()) {
        const char c = s[p++];
        if (c == '"') { return out; }
        if (c != '\\') { out.push_back(c); continue; }
        if (p >= s.size()) { break; }
        const char e = s[p++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (p + 4 > s.size()) { throw error("bad JSON unicode escape"); }
                unsigned v = 0;
                for (int i = 0; i < 4; ++i) {
                    const char h = s[p++];
                    v <<= 4;
                    if (h >= '0' && h <= '9') { v |= (unsigned) (h - '0'); }
                    else if (h >= 'a' && h <= 'f') { v |= (unsigned) (h - 'a' + 10); }
                    else if (h >= 'A' && h <= 'F') { v |= (unsigned) (h - 'A' + 10); }
                    else { throw error("bad JSON unicode escape"); }
                }
                if (v < 0x80) { out.push_back((char) v); }
                else if (v < 0x800) {
                    out.push_back((char) (0xc0 | (v >> 6)));
                    out.push_back((char) (0x80 | (v & 0x3f)));
                } else {
                    out.push_back((char) (0xe0 | (v >> 12)));
                    out.push_back((char) (0x80 | ((v >> 6) & 0x3f)));
                    out.push_back((char) (0x80 | (v & 0x3f)));
                }
                break;
            }
            default: throw error("bad JSON escape");
        }
    }
    throw error("unterminated JSON string");
}

json parse_json_value(const std::string & s, size_t & p) {
    skip_ws(s, p);
    if (p >= s.size()) { throw error("unexpected end of JSON"); }
    json v;
    const char c = s[p];
    if (c == '"') {
        v.type = json::kind::str_v;
        v.str = parse_string(s, p);
    } else if (c == '{') {
        v.type = json::kind::obj_v;
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return v; }
        for (;;) {
            skip_ws(s, p);
            std::string key = parse_string(s, p);
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') {
                throw error("bad JSON object at " + std::to_string(p) + " (expected ':')");
            }
            ++p;
            v.obj[std::move(key)] = parse_json_value(s, p);
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; break; }
            throw error("bad JSON object at " + std::to_string(p) + " (after value)");
        }
    } else if (c == '[') {
        v.type = json::kind::arr_v;
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return v; }
        for (;;) {
            v.arr.push_back(parse_json_value(s, p));
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; break; }
            throw error("bad JSON array");
        }
    } else if (c == 't' && s.compare(p, 4, "true") == 0) {
        v.type = json::kind::bool_v;
        v.b = true;
        p += 4;
    } else if (c == 'f' && s.compare(p, 5, "false") == 0) {
        v.type = json::kind::bool_v;
        v.b = false;
        p += 5;
    } else if (c == 'n' && s.compare(p, 4, "null") == 0) {
        p += 4;
    } else {
        const size_t b = p;
        if (c == '-' || c == '+') { ++p; }
        while (p < s.size() && ((s[p] >= '0' && s[p] <= '9') || s[p] == '.' || s[p] == 'e' || s[p] == 'E' ||
                                s[p] == '+' || s[p] == '-')) { ++p; }
        if (b == p) { throw error("bad JSON value"); }
        v.type = json::kind::num_v;
        v.num = std::stod(s.substr(b, p - b));
    }
    return v;
}

json parse_json(const std::string & s) {
    size_t p = 0;
    json v = parse_json_value(s, p);
    skip_ws(s, p);
    if (p != s.size()) { throw error("trailing JSON data"); }
    return v;
}

bool read_file(const std::string & path, std::string & out) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { return false; }
    char buf[65536];
    out.clear();
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n > 0) { out.append(buf, n); }
        if (n < sizeof(buf)) { break; }
    }
    std::fclose(f);
    return true;
}

std::string join_path(const std::string & dir, const std::string & name) {
    if (dir.empty() || dir == ".") { return name; }
    const char c = dir.back();
    if (c == '/' || c == '\\') { return dir + name; }
    return dir + "/" + name;
}

double jnum(const json & o, const char * key, double def) {
    const json * v = o.get(key);
    return v && v->is_num() ? v->as_num() : def;
}

std::string jstr(const json & o, const char * key, const std::string & def) {
    const json * v = o.get(key);
    return v && v->is_str() ? v->as_str() : def;
}

uint16_t f32_to_half_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int e = (int) ((bits >> 23) & 0xffu) - 112;
    uint32_t mant = bits & 0x7fffffu;
    uint32_t rounded = (mant + 0x1000u + ((mant >> 13) & 1u)) >> 13;
    if (rounded == 0x400u) { ++e; rounded = 0; }
    return (uint16_t) (sign | ((uint32_t) e << 10) | rounded);
}

float half_to_f32(uint16_t h) {
    const uint32_t exp = (h >> 10) & 31u;
    const uint32_t mant = h & 1023u;
    float v;
    if (exp == 0) {
        v = (float) mant / 16777216.0f;
    } else if (exp == 31) {
        v = mant != 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(1.0f + (float) mant / 1024.0f, (int) exp - 15);
    }
    return (h & 0x8000u) != 0 ? -v : v;
}

float bfloat_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct tensor_info {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
    size_t shard = 0;
};

struct shard {
    std::string path;
    uint8_t * base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE map = nullptr;
#else
    int fd = -1;
#endif
    std::unordered_map<std::string, tensor_info> tensors;

    ~shard() {
        if (base != nullptr) {
#ifdef _WIN32
            UnmapViewOfFile(base);
#else
            munmap(base, size);
#endif
        }
#ifdef _WIN32
        if (map != nullptr) { CloseHandle(map); }
        if (file != INVALID_HANDLE_VALUE) { CloseHandle(file); }
#else
        if (fd >= 0) { ::close(fd); }
#endif
    }
};

uint64_t unsigned_json(const json & value, const std::string & context) {
    const double n = value.as_num();
    if (!value.is_num() || !std::isfinite(n) || n < 0 || n >= 0x1p53 || std::floor(n) != n) {
        throw error(context + ": expected a nonnegative integer");
    }
    return (uint64_t) n;
}

std::unique_ptr<shard> open_shard(const std::string & path, size_t shard_index) {
    auto s = std::make_unique<shard>();
    s->path = path;
#ifdef _WIN32
    s->file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (s->file == INVALID_HANDLE_VALUE) { throw error("cannot open " + path); }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(s->file, &sz)) { throw error("cannot size " + path); }
    s->size = (size_t) sz.QuadPart;
    s->map = CreateFileMappingA(s->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (s->map == nullptr) { throw error("cannot map " + path); }
    s->base = (uint8_t *) MapViewOfFile(s->map, FILE_MAP_READ, 0, 0, 0);
    if (s->base == nullptr) { throw error("cannot map " + path); }
#else
    s->fd = ::open(path.c_str(), O_RDONLY);
    if (s->fd < 0) { throw error("cannot open " + path); }
    struct stat st;
    if (::fstat(s->fd, &st) != 0) { throw error("cannot stat " + path); }
    s->size = (size_t) st.st_size;
    s->base = (uint8_t *) mmap(nullptr, s->size, PROT_READ, MAP_PRIVATE, s->fd, 0);
    if (s->base == MAP_FAILED) {
        s->base = nullptr;
        throw error("cannot map " + path);
    }
#endif
    if (s->size < 16) { throw error(path + " is too small for safetensors"); }
    uint64_t hlen = 0;
    std::memcpy(&hlen, s->base, 8);
    if (hlen > s->size - 8 || hlen > 100000000u) { throw error(path + " has a bad safetensors header"); }
    const std::string text((const char *) (s->base + 8), (size_t) hlen);
    json root = parse_json(text);
    for (const auto & item : root.obj) {
        if (item.first == "__metadata__" || !item.second.is_obj()) { continue; }
        tensor_info t;
        const json * d = item.second.get("dtype");
        const json * sh = item.second.get("shape");
        const json * off = item.second.get("data_offsets");
        if (!d || !d->is_str() || !sh || !sh->is_arr() || !off || !off->is_arr() || off->arr.size() != 2) {
            throw error(path + ": bad safetensors entry " + item.first);
        }
        t.dtype = d->as_str();
        t.off0 = unsigned_json(off->arr[0], item.first);
        t.off1 = unsigned_json(off->arr[1], item.first);
        if (t.off1 < t.off0 || t.off1 > s->size - 8 - hlen) {
            throw error(path + ": tensor " + item.first + " is outside the file");
        }
        const uint64_t element_bytes = (t.dtype == "F16" || t.dtype == "BF16" || t.dtype == "I16") ? 2 :
                                       (t.dtype == "F32" || t.dtype == "I32") ? 4 : 0;
        if (!element_bytes) { throw error(item.first + ": unsupported safetensors dtype " + t.dtype); }
        uint64_t bytes = element_bytes;
        for (const json & v : sh->arr) {
            const uint64_t dim = unsigned_json(v, item.first);
            if (dim == 0 || bytes > (t.off1 - t.off0) / dim) {
                throw error(item.first + ": invalid tensor size");
            }
            bytes *= dim;
            t.shape.push_back((int64_t) dim);
        }
        if (bytes != t.off1 - t.off0) { throw error(item.first + ": inconsistent tensor byte count"); }
        t.shard = shard_index;
        s->tensors.emplace(item.first, std::move(t));
    }
    return s;
}

struct tensor_ref {
    shard * file = nullptr;
    const tensor_info * info = nullptr;
    const uint8_t * data = nullptr;
};

}  // namespace

struct exl3_backing final : fitq_backing {
    std::deque<std::unique_ptr<shard>> shards;
    std::deque<std::vector<float>> floats;
    std::deque<std::vector<exl3_mat>> mats;
};

std::vector<exl3_mapped_region> exl3_model_mappings(const gguf_model_file & model) {
    std::vector<exl3_mapped_region> regions;
    if (const auto * backing = dynamic_cast<const exl3_backing *>(model.fitq_.get())) {
        regions.reserve(backing->shards.size());
        for (const auto & shard : backing->shards) { regions.push_back({shard->base, shard->size}); }
    }
    return regions;
}

struct exl3_view_builder {
    gguf_model_file & m;
    exl3_backing & bk;

    exl3_view_builder(gguf_model_file & model, exl3_backing & backing) : m(model), bk(backing) {}

    void add_kv(gguf_kv && kv) {
        auto it = m.kv_index_.find(kv.key);
        if (it != m.kv_index_.end()) {
            m.kvs_[it->second] = std::move(kv);
            return;
        }
        m.kv_index_[kv.key] = m.kvs_.size();
        m.kvs_.push_back(std::move(kv));
    }
    void add_str(const std::string & key, const std::string & val) {
        gguf_kv kv;
        kv.key = key;
        kv.type = gv::str;
        kv.s = val;
        add_kv(std::move(kv));
    }
    void add_u32(const std::string & key, uint32_t val) {
        gguf_kv kv;
        kv.key = key;
        kv.type = gv::u32;
        kv.u = val;
        add_kv(std::move(kv));
    }
    void add_f32(const std::string & key, float val) {
        gguf_kv kv;
        kv.key = key;
        kv.type = gv::f32;
        kv.f = (double) val;
        add_kv(std::move(kv));
    }
    void add_tensor(gguf_tensor && t) {
        if (m.tensor_index_.count(t.name) != 0) {
            throw error("duplicate EXL3 mapped tensor " + t.name);
        }
        m.tensor_index_[t.name] = m.tensors_.size();
        m.data_bytes_ += t.nbytes;
        m.tensors_.push_back(std::move(t));
    }
    const gguf_tensor * add_f32_tensor(const std::string & name, std::vector<int64_t> ne, std::vector<float> vals) {
        const size_t n = vals.size();
        bk.floats.push_back(std::move(vals));
        gguf_tensor t;
        t.name = name;
        t.n_dims = (uint32_t) ne.size();
        for (size_t i = 0; i < ne.size() && i < 4; ++i) { t.ne[i] = ne[i]; }
        t.type = T_F32;
        t.data = (const uint8_t *) bk.floats.back().data();
        t.nbytes = (uint64_t) n * 4u;
        add_tensor(std::move(t));
        return &m.tensors_.back();
    }

};

namespace {

int64_t elements(const tensor_info & t) {
    int64_t n = 1;
    for (int64_t d : t.shape) { n *= d; }
    return n;
}

std::vector<float> tensor_to_f32(const tensor_ref & t) {
    if (t.file == nullptr || t.info == nullptr) { return {}; }
    const int64_t n = elements(*t.info);
    std::vector<float> out((size_t) n);
    const uint8_t * p = t.data;
    if (t.info->dtype == "F32") {
        if ((size_t) n * 4u != (size_t) (t.info->off1 - t.info->off0)) {
            throw error("bad F32 tensor size");
        }
        std::memcpy(out.data(), p, (size_t) n * 4u);
    } else if (t.info->dtype == "F16") {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + (size_t) i * 2u, 2);
            out[(size_t) i] = half_to_f32(h);
        }
    } else if (t.info->dtype == "BF16") {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, p + (size_t) i * 2u, 2);
            out[(size_t) i] = bfloat_to_f32(h);
        }
    } else if (t.info->dtype == "I32") {
        for (int64_t i = 0; i < n; ++i) {
            int32_t v;
            std::memcpy(&v, p + (size_t) i * 4u, 4);
            out[(size_t) i] = (float) v;
        }
    } else {
        throw error("unsupported safetensors dtype " + t.info->dtype);
    }
    return out;
}

std::vector<float> codebook() {
    static std::vector<float> table = [] {
        std::vector<float> t(65536);
        const float k_inv = half_to_f32(0x1eee);
        const float k_bias = half_to_f32(0xc931);
        for (uint32_t s = 0; s < 65536; ++s) {
            const uint32_t prod = s * 0x83DCD12Du;
            const int bsum = (int) (prod & 255u) + (int) ((prod >> 8) & 255u) + (int) ((prod >> 16) & 255u) +
                             (int) ((prod >> 24) & 255u);
            t[s] = half_to_f32(f32_to_half_bits(std::fma((float) (1024 + bsum), k_inv, k_bias)));
        }
        return t;
    }();
    return table;
}

void hadamard(float * v, int n) {
    for (int h = 1; h < n; h *= 2) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const float a = v[i + j], b = v[i + h + j];
                v[i + j] = a + b;
                v[i + h + j] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) n);
    for (int i = 0; i < n; ++i) { v[i] *= inv; }
}

}  // namespace

void exl3_decode_row(const exl3_mat & m, int64_t row, float * dst) {
    using namespace maya::kernels::cpu;
    if (row < 0 || row >= m.n) { throw error("EXL3 row out of range"); }
    constexpr int band = 128;
    const int first = (int) row / band * band;
    std::vector<float> w((size_t) m.k * band);
    exl3_inner_k2(m.trellis + (size_t) (first / 16) * (4 * m.k2),
                  m.ld, m.k, band, m.k2, m.cb, w.data());
    auto scale_at = [](const uint16_t * p, int64_t i) {
        uint16_t bits;
        std::memcpy(&bits, reinterpret_cast<const uint8_t *>(p) + i * sizeof(bits), sizeof(bits));
        return half_to_f32(bits);
    };
    const float sv = scale_at(m.svh, row);
    for (int k = 0; k < m.k; ++k) {
        float * rotated = w.data() + (size_t) k * band;
        exl3_had128(rotated, band);
        dst[k] = rotated[row - first] * sv;
    }
    exl3_had128(dst, (size_t) m.k);
    for (int k = 0; k < m.k; ++k) { dst[k] *= scale_at(m.suh, k); }
}

void exl3_matmul(const exl3_mat & m, const int32_t * perm, const float * x, int64_t xs, int64_t T,
                 float * y, int64_t ys, thread_pool & tp) {
    using namespace maya::kernels::cpu;
    auto put = [&](int64_t t, int src, float value) {
        const int dst = perm != nullptr ? perm[src] : src;
        y[t * ys + dst] = value;
    };
    auto fallback = [&](int64_t b, int64_t e) {
        std::vector<float> w((size_t) m.k * (size_t) m.n);
        std::vector<float> out((size_t) m.n);
        exl3_inner_k2(m.trellis, m.ld, m.k, m.n, m.k2, m.cb, w.data());
        for (int64_t t = b; t < e; ++t) {
            exl3_mv(w.data(), m.suh, m.svh, m.k, m.n, x + t * xs, out.data());
            for (int c = 0; c < m.n; ++c) { put(t, c, out[(size_t) c]); }
        }
    };
    if (!exl3_cpu_available()) {
        tp.parallel_for(T, fallback);
        return;
    }
    Exl3Part part;
    part.trellis = m.trellis;
    part.suh = m.suh;
    part.svh = m.svh;
    part.k = m.k;
    part.n = m.n;
    part.k2 = m.k2;
    std::vector<std::vector<float>> xh((size_t) T, std::vector<float>((size_t) m.k));
    std::vector<float> xsum((size_t) T, 0.0f);
    tp.parallel_for(T, [&](int64_t b, int64_t e) {
        for (int64_t t = b; t < e; ++t) {
            xsum[(size_t) t] = exl3_cpu_prepare(part, x + t * xs, xh[(size_t) t].data());
        }
    });
    const int64_t nb = m.n / 128;
    tp.parallel_for(nb, [&](int64_t b, int64_t e) {
        for (int64_t band = b; band < e; ++band) {
            const int c0 = (int) (band * 128);
            for (int64_t t0 = 0; t0 < T; t0 += 8) {
                const int nt = (int) std::min<int64_t>(8, T - t0);
                const float * xp[8];
                float * ap[8];
                float acc[8][128];
                for (int i = 0; i < nt; ++i) {
                    xp[i] = xh[(size_t) (t0 + i)].data();
                    ap[i] = acc[i];
                }
                exl3_cpu_band_acc_n(part, xp, nt, c0, 0, m.k / 16, ap);
                for (int i = 0; i < nt; ++i) {
                    float out[128];
                    exl3_cpu_band_out(part, ap[i], xsum[(size_t) (t0 + i)], c0, out);
                    const int64_t t = t0 + i;
                    for (int j = 0; j < 128; ++j) { put(t, c0 + j, out[j]); }
                }
            }
        }
    });
}

bool exl3_is_dir(const std::string & path) {
    std::string idx;
    const std::string p = join_path(path, "model.safetensors.index.json");
    return file_exists(p) && read_file(p, idx) && idx.find("weight_map") != std::string::npos;
}

std::unique_ptr<gguf_model_file> open_exl3(const std::string & path) {
    auto bk = std::make_unique<exl3_backing>();
    auto & backing = *bk;
    std::unique_ptr<gguf_model_file> owner(new gguf_model_file());
    exl3_view_builder b(*owner, *bk);

    std::string raw;
    if (!read_file(join_path(path, "config.json"), raw)) { throw error(path + ": missing config.json"); }
    json cfg = parse_json(raw);
    const json * tc = cfg.get("text_config");
    const json & c = tc != nullptr && tc->is_obj() ? *tc : cfg;

    const int64_t E = (int64_t) jnum(c, "hidden_size", 3072);
    const int64_t V = (int64_t) jnum(c, "vocab_size", 262144);
    int64_t n_layer = (int64_t) jnum(c, "num_hidden_layers", 40);
    const int64_t n_head = (int64_t) jnum(c, "num_attention_heads", 16);
    const int64_t head_dim = (int64_t) jnum(c, "head_dim", 256);
    const int64_t n_exp = (int64_t) jnum(c, "moe_num_experts", 512);
    const int64_t n_used = (int64_t) jnum(c, "moe_num_experts_per_tok", 10);
    const int64_t latent = (int64_t) jnum(c, "moe_expert_latent_dim", 768);
    const int64_t dense_ff = (int64_t) jnum(c, "intermediate_size", 12288);
    const int64_t exp_ff = (int64_t) jnum(c, "moe_expert_hidden_dim", 4096);
    const int64_t idx_heads = (int64_t) jnum(c, "dsa_n_heads", 4);
    const int64_t idx_dim = (int64_t) jnum(c, "dsa_head_dim", 128);
    const int64_t idx_top = (int64_t) jnum(c, "dsa_topk", 2048);
    const int64_t g = (int64_t) jnum(c, "gdp_n_qk_heads", 24);
    const int64_t kdim = (int64_t) jnum(c, "gdp_qk_head_dim", 128);
    const int64_t vg = (int64_t) jnum(c, "gdp_v_head_dim", 64) * g;
    std::string pattern = jstr(c, "hybrid_layer_pattern", "M-M-M*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E*E");

    if (!read_file(join_path(path, "model.safetensors.index.json"), raw)) {
        throw error(path + ": missing model.safetensors.index.json");
    }
    json index = parse_json(raw);
    const json * wm = index.get("weight_map");
    if (wm == nullptr || !wm->is_obj()) { throw error(path + ": bad safetensors index"); }
    std::unordered_map<std::string, std::string> shard_of;
    for (const auto & kv : wm->obj) {
        if (kv.second.is_str()) { shard_of.emplace(kv.first, kv.second.as_str()); }
    }

    std::unordered_map<std::string, size_t> shard_ids;
    auto get_shard = [&](const std::string & name) -> shard * {
        auto it = shard_of.find(name);
        if (it == shard_of.end()) { throw error(path + ": no safetensors shard for " + name); }
        auto id = shard_ids.find(it->second);
        if (id == shard_ids.end()) {
            const size_t next = backing.shards.size();
            const auto leaf = std::filesystem::u8path(it->second);
            if (leaf.filename() != leaf || leaf.extension() != ".safetensors") {
                throw error("invalid EXL3 shard filename: " + it->second);
            }
            backing.shards.push_back(open_shard(join_path(path, it->second), next));
            shard_ids.emplace(it->second, next);
            return backing.shards.back().get();
        }
        return backing.shards[id->second].get();
    };
    auto tr = [&](const std::string & name) -> tensor_ref {
        tensor_ref r;
        r.file = get_shard(name);
        auto it = r.file->tensors.find(name);
        if (it == r.file->tensors.end()) { throw error(path + ": missing tensor " + name); }
        r.info = &it->second;
        uint64_t hlen = 0;
        std::memcpy(&hlen, r.file->base, 8);
        r.data = r.file->base + 8 + hlen + it->second.off0;
        return r;
    };
    auto f32_of = [&](const std::string & name) { return tensor_to_f32(tr(name)); };
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, std::vector<float> vals) {
        return b.add_f32_tensor(name, std::move(ne), std::move(vals));
    };
    auto add_matrix = [&](const std::string & name, const std::string & src, int64_t rows, int64_t cols) {
        const tensor_ref tensor = tr(src);
        if (tensor.info->shape != std::vector<int64_t>{rows, cols}) {
            throw error(src + ": unexpected output/input matrix dimensions");
        }
        // Safetensors is row-major [output, input]. NemoChonk lists the
        // contiguous input dimension first, with the same underlying bytes.
        add_f32(name, {cols, rows}, tensor_to_f32(tensor));
    };
    auto add_vec = [&](const std::string & name, const std::string & src) {
        auto v = f32_of(src);
        const int64_t n = (int64_t) v.size();
        add_f32(name, {n}, std::move(v));
    };

    auto read_matrix = [&](const std::string & prefix) {
        const tensor_ref tt = tr(prefix + ".trellis");
        const tensor_ref su = tr(prefix + ".suh");
        const tensor_ref sv = tr(prefix + ".svh");
        const tensor_ref mu = tr(prefix + ".mul1");
        const auto & shape = tt.info->shape;
        if (tt.info->dtype != "I16" || shape.size() != 3 || shape[0] > INT32_MAX / 16 ||
            shape[1] > INT32_MAX / 16 || shape[2] > 128 || shape[2] % 8 != 0 ||
            su.info->dtype != "F16" || sv.info->dtype != "F16" || mu.info->dtype != "I32" ||
            elements(*mu.info) != 1) {
            throw error(prefix + ": bad EXL3 matrix layout");
        }
        const int k = (int) (16 * shape[0]), n = (int) (16 * shape[1]), k2 = (int) (shape[2] / 8);
        uint32_t mul1;
        std::memcpy(&mul1, mu.data, sizeof(mul1));
        if (k % 128 || n % 128 || elements(*su.info) != k || elements(*sv.info) != n ||
            mul1 != 0x83DCD12Du || !maya::kernels::cpu::exl3_k2_valid(k2, 2)) {
            throw error(prefix + ": unsupported EXL3 shape or codebook");
        }
        return exl3_mat{reinterpret_cast<const uint32_t *>(tt.data),
                        reinterpret_cast<const uint16_t *>(su.data),
                        reinterpret_cast<const uint16_t *>(sv.data), k, n, k2, 2, n / 16};
    };
    auto add_exl3_view = [&](const std::string & name, const std::string & prefix) {
        const exl3_mat m = read_matrix(prefix);
        const int64_t k = m.k, n = m.n, k2 = m.k2;
        backing.mats.push_back({m});
        gguf_tensor t;
        t.name = name;
        t.n_dims = 2;
        t.ne[0] = k;
        t.ne[1] = n;
        t.type = T_EXL3;
        t.data = reinterpret_cast<const uint8_t *>(m.trellis);
        t.nbytes = (uint64_t) (k / 16) * (uint64_t) (n / 16) * (uint64_t) (4 * k2) * 4u;
        t.ex = backing.mats.back().data();
        b.add_tensor(std::move(t));
    };

    b.add_str("general.architecture", "nemochonk");
    b.add_str("tokenizer.ggml.model", "no_vocab");
    b.add_u32("tokenizer.ggml.eos_token_id", (uint32_t) jnum(c, "eos_token_id", 2));
    b.add_str("general.name", jstr(cfg, "model_type", "NemoChonk Nano 95B A7B EXL3"));
    b.add_u32("nemochonk.vocab_size", (uint32_t) V);
    b.add_u32("nemochonk.context_length", (uint32_t) jnum(c, "max_position_embeddings", 1048576));
    b.add_u32("nemochonk.embedding_length", (uint32_t) E);
    b.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    b.add_u32("nemochonk.attention.head_count", (uint32_t) n_head);
    b.add_u32("nemochonk.attention.key_length", (uint32_t) head_dim);
    b.add_u32("nemochonk.attention.value_length", (uint32_t) head_dim);
    b.add_u32("nemochonk.expert_count", (uint32_t) n_exp);
    b.add_u32("nemochonk.expert_used_count", (uint32_t) n_used);
    b.add_u32("nemochonk.expert_shared_count", 1);
    b.add_f32("nemochonk.expert_weights_scale", (float) jnum(c, "moe_routed_scale", 3.16));
    b.add_u32("nemochonk.attention.head_count_kv", 1);
    b.add_u32("nemochonk.feed_forward_length", (uint32_t) dense_ff);
    b.add_u32("nemochonk.expert_feed_forward_length", (uint32_t) exp_ff);
    b.add_f32("nemochonk.params.dsa.norm_eps", 1e-6f);
    b.add_u32("nemochonk.params.moe.expert_latent_dim", (uint32_t) latent);
    b.add_str("nemochonk.params.moe.router_bias_space", "score");
    b.add_str("nemochonk.params.moe.renorm_strategy", "NORMALIZED_SIGMOID");
    b.add_u32("nemochonk.params.dsa.n_heads", (uint32_t) idx_heads);
    b.add_u32("nemochonk.params.dsa.head_dim", (uint32_t) idx_dim);
    b.add_u32("nemochonk.params.dsa.topk", (uint32_t) idx_top);
    b.add_u32("nemochonk.params.gdp.conv_kernel_size", 4);
    b.add_u32("nemochonk.params.gdp.n_qk_heads", (uint32_t) g);
    b.add_u32("nemochonk.params.gdp.qk_head_dim", (uint32_t) kdim);
    b.add_u32("nemochonk.params.gdp.n_v_heads", (uint32_t) g);
    b.add_u32("nemochonk.params.gdp.v_head_dim", (uint32_t) vg / (uint32_t) g);
    b.add_u32("nemochonk.params.residual.wide_residual.num_residuals", 3);
    b.add_f32("nemochonk.params.residual.wide_residual.retention.max_forget", 0.1f);

    const tensor_ref emb_signs = tr("model.language_model.embed_tokens.signs");
    const tensor_ref emb_trel = tr("model.language_model.embed_tokens.trellis");
    const std::vector<float> signs = tensor_to_f32(emb_signs);
    if (emb_signs.info->shape != std::vector<int64_t>{12, 256} ||
        emb_trel.info->dtype != "I16" || emb_trel.info->shape.size() != 2 || E != 3072) {
        throw error("unsupported EXL3 token embedding layout");
    }
    const int64_t groups = emb_signs.info->shape[0];
    const int64_t words = emb_trel.info->shape[1];
    const int64_t ring = words / groups;
    const int64_t Kk = ((ring - 1) * 16) / (E / groups);
    if (groups != 12 || words != 1164 || Kk != 6 || emb_trel.info->shape[0] != V ||
        emb_trel.info->shape[1] != words) {
        throw error("unsupported EXL3 token embedding layout");
    }
    const int64_t embed_rows = V;
    std::vector<float> embed((size_t) embed_rows * (size_t) E);
    const std::vector<float> cb = codebook();
    std::vector<uint16_t> symbols((size_t) (E / groups));
    std::vector<float> buf((size_t) (E / groups));
    const int dim = (int) (E / groups);
    for (int64_t row = 0; row < embed_rows; ++row) {
        for (int64_t g = 0; g < groups; ++g) {
            const uint8_t * packed = emb_trel.data + (size_t) (row * words + g * ring) * 2;
            auto word = [&](int i) {
                uint16_t bits;
                std::memcpy(&bits, packed + i * sizeof(bits), sizeof(bits));
                return (uint32_t) bits;
            };
            const float scale = half_to_f32((uint16_t) word(0));
            const int nstream = (int) (ring - 1);
            for (int i = 0; i < dim; ++i) {
                const int bit = i * (int) Kk;
                const int wi = bit >> 4;
                const uint32_t window = word(wi + 1) | (word((wi + 1) % nstream + 1) << 16);
                symbols[(size_t) i] = (uint16_t) ((window >> (bit & 15)) & ((1u << Kk) - 1u));
            }
            for (int i = 0; i < dim; ++i) {
                uint32_t state = 0;
                for (int j = 0; j < 3; ++j) {
                    state |= (uint32_t) symbols[(size_t) ((i - j + dim) % dim)] << (j * (int) Kk);
                }
                buf[(size_t) i] = cb[(size_t) (state & 0xffffu)] * scale;
            }
            hadamard(buf.data(), dim);
            for (int i = 0; i < dim; ++i) {
                embed[(size_t) (row * E + g * dim + i)] = buf[(size_t) i] * signs[(size_t) (g * dim + i)];
            }
        }
    }
    add_f32("tok_embeddings.weight", {E, V}, std::move(embed));
    add_exl3_view("output.weight", "lm_head");
    add_vec("norm.weight", "model.language_model.norm.weight");
    add_vec("wide_residual_readout.read_logit", "model.language_model.wide_residual_readout.read_logit");

    struct block_map { char mixer; char ffn; int64_t mix_sub; int64_t ffn_sub; };
    std::vector<block_map> blocks;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        if (ch == 'M' || ch == '*') {
            blocks.push_back({ch, 0, (int64_t) i, 0});
        } else if (ch == '-' || ch == 'E') {
            if (blocks.empty() || blocks.back().ffn != 0) { throw error("bad hybrid layer pattern"); }
            blocks.back().ffn = ch;
            blocks.back().ffn_sub = (ch == '-') ? (int64_t) i : blocks.back().mix_sub;
        } else {
            throw error("bad char in hybrid layer pattern");
        }
    }
    if ((int64_t) blocks.size() != n_layer) { throw error("hybrid layer pattern has the wrong block count"); }
    b.add_str("nemochonk.hybrid_layer_pattern", pattern);

    auto has_src = [&](const std::string & name) { return shard_of.count(name) != 0; };
    size_t n_src_layers = 0;
    while (has_src("model.language_model.layers." + std::to_string(n_src_layers) + ".attention_norm.weight")) {
        ++n_src_layers;
    }
    std::vector<char> src_mixer(n_src_layers), src_ffn(n_src_layers);
    for (size_t s = 0; s < n_src_layers; ++s) {
        const std::string ps = "model.language_model.layers." + std::to_string(s) + ".";
        const std::string kt = ps + "mixer.k_proj.trellis";
        if (!has_src(kt)) {
            src_mixer[s] = '?';
        } else {
            shard * sh = get_shard(kt);
            auto it = sh->tensors.find(kt);
            src_mixer[s] = it->second.shape.size() > 1 && it->second.shape[1] > (3 * g * kdim) / 32 ? 'M' : '*';
        }
        src_ffn[s] = has_src(ps + "ffn.w1.trellis") ? '-'
                     : (has_src(ps + "ffn.gate.weight") ? 'E' : 0);
    }
    auto add_moe = [&](const std::string & fp, const std::string & fs) {
        add_vec(fp + "shortcut_moe_pre_norm.weight", fs + "ffn.shortcut_moe_pre_norm.weight");
        add_matrix(fp + "gate.weight", fs + "ffn.gate.weight", n_exp, E);
        add_vec(fp + "router_biases", fs + "ffn.router_biases");
        add_exl3_view(fp + "routed_expert_down_proj.weight", fs + "ffn.routed_expert_down_proj");
        add_exl3_view(fp + "routed_expert_up_proj.weight", fs + "ffn.routed_expert_up_proj");
        add_vec(fp + "routed_expert_norm.weight", fs + "ffn.routed_expert_norm.weight");
        add_exl3_view(fp + "shared_experts.w1.weight", fs + "ffn.shared_w1");
        add_exl3_view(fp + "shared_experts.w2.weight", fs + "ffn.shared_w2");

        std::vector<exl3_mat> up, down;
        up.reserve((size_t) n_exp);
        down.reserve((size_t) n_exp);
        const uint8_t * up_data = nullptr;
        const uint8_t * down_data = nullptr;
        for (int64_t e = 0; e < n_exp; ++e) {
            const std::string base = fs + "ffn.experts." + std::to_string(e) + ".w";
            auto add_one = [&](const std::string & src, std::vector<exl3_mat> & dst, const uint8_t ** first) {
                const exl3_mat m = read_matrix(src);
                if (!dst.empty() && (m.k != dst.front().k || m.n != dst.front().n)) {
                    throw error(src + ": inconsistent expert shape");
                }
                if (*first == nullptr) { *first = reinterpret_cast<const uint8_t *>(m.trellis); }
                dst.push_back(m);
            };
            add_one(base + "1", up, &up_data);
            add_one(base + "2", down, &down_data);
        }
        if (up.empty() || down.empty()) { throw error(fs + " has no experts"); }
        auto add_experts = [&](const std::string & name, std::vector<exl3_mat> & mats, const uint8_t * data) {
            const int64_t k = mats.front().k, n = mats.front().n;
            uint64_t bytes = 0;
            for (const exl3_mat & m : mats) {
                bytes += (uint64_t) (k / 16) * (uint64_t) (n / 16) * (uint64_t) (4 * m.k2) * 4u;
            }
            backing.mats.push_back(std::move(mats));
            gguf_tensor t;
            t.name = name;
            t.n_dims = 3;
            t.ne[0] = k;
            t.ne[1] = n;
            t.ne[2] = (int64_t) backing.mats.back().size();
            t.type = T_EXL3;
            t.data = data;
            t.nbytes = bytes;
            t.ex = backing.mats.back().data();
            b.add_tensor(std::move(t));
        };
        add_experts(fp + "experts.w1.weight", up, up_data);
        add_experts(fp + "experts.w2.weight", down, down_data);
    };

    size_t src_cursor = 0;
    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const block_map & bm = blocks[bi];
        char want_ffn = bm.ffn == 0 ? 0 : bm.ffn;
        size_t src_layer = src_cursor;
        while (src_layer < n_src_layers &&
               (src_mixer[src_layer] != bm.mixer || src_ffn[src_layer] != want_ffn)) {
            ++src_layer;
        }
        if (src_layer == n_src_layers) {
            throw error("no source layer matches engine block " + std::to_string(bi));
        }
        src_cursor = src_layer + 1;
        const std::string src = "model.language_model.layers." + std::to_string(src_layer) + ".";
        const std::string ms = src;
        const std::string fs = src;
        const std::string mp = "layers." + std::to_string(bm.mix_sub) + ".";
        const std::string fp = "layers." + std::to_string(bm.ffn_sub) + ".";
        const std::string bp = "blk." + std::to_string(bi) + ".";

        add_vec(mp + "attention_norm.weight", ms + "attention_norm.weight");
        add_vec(mp + "attention_connection.reader.read_logit", ms + "attention_connection.reader.read_logit");
        add_vec(mp + "attention_connection.writer.write_logit", ms + "attention_connection.writer.write_logit");
        add_vec(mp + "attention_connection.writer.discount.retention_logit",
                ms + "attention_connection.writer.retention_logit");

        add_exl3_view(mp + "attention.wq.weight", ms + "mixer.q_proj");
        add_exl3_view(mp + "attention.wk.weight", ms + "mixer.k_proj");
        add_exl3_view(mp + "attention.wv.weight", ms + "mixer.v_proj");
        add_exl3_view(mp + "attention.wo.weight", ms + "mixer.o_proj");
        if (bm.mixer == 'M') {
            add_exl3_view(mp + "attention.wo_gate.weight", ms + "mixer.o_gate_proj");
            const std::vector<float> conv = f32_of(ms + "mixer.conv1d.weight");
            const int64_t dk = g * kdim;
            const int64_t dkk = 3 * dk;
            const int64_t dvv = 3 * vg;
            const int64_t total = dk + dkk + dvv;
            if ((int64_t) conv.size() != 4 * total) { throw error(ms + "mixer.conv1d.weight has a bad shape"); }
            auto conv_part = [&](int64_t first, int64_t rows) {
                std::vector<float> out((size_t) (4 * rows));
                std::memcpy(out.data(), conv.data() + (size_t) (first * 4), out.size() * sizeof(float));
                return out;
            };
            add_f32(mp + "attention.q_conv1d.weight", {4, dk}, conv_part(0, dk));
            add_f32(mp + "attention.k_conv1d.weight", {4, dkk}, conv_part(dk, dkk));
            add_f32(mp + "attention.v_conv1d.weight", {4, dvv}, conv_part(dk + dkk, dvv));
            add_matrix(mp + "attention.w_decay.weight", ms + "mixer.decay_proj.weight", g, E);
            add_matrix(mp + "attention.w_beta.weight", ms + "mixer.beta_proj.weight", 3 * g, E);
            add_vec(mp + "attention.decay.A_log", ms + "mixer.A_log");
            add_vec(mp + "attention.decay.dt_bias", ms + "mixer.dt_bias");
            add_vec(mp + "attention.o_norm.weight", ms + "mixer.o_norm.weight");
        } else {
            add_vec(mp + "attention.indexer.q_input_norm.weight", ms + "mixer.indexer_q_input_norm.weight");
            add_vec(mp + "attention.indexer.q_input_norm.bias", ms + "mixer.indexer_q_input_norm.bias");
            add_vec(mp + "attention.indexer.k_norm.weight", ms + "mixer.indexer_k_norm.weight");
            add_vec(mp + "attention.indexer.k_norm.bias", ms + "mixer.indexer_k_norm.bias");
            add_matrix(mp + "attention.indexer.wq_b.weight", ms + "mixer.indexer_wq_b.weight", idx_heads * idx_dim, E);
            add_matrix(mp + "attention.indexer.wk.weight", ms + "mixer.indexer_wk.weight", idx_dim, E);
            add_matrix(mp + "attention.indexer.weights_proj.weight", ms + "mixer.indexer_weights_proj.weight", idx_heads, E);
        }

        if (bm.ffn == 0) { continue; }
        add_vec(fp + "ffn_norm.weight", fs + "ffn_norm.weight");
        add_vec(fp + "ffn_connection.reader.read_logit", fs + "ffn_connection.reader.read_logit");
        add_vec(fp + "ffn_connection.writer.write_logit", fs + "ffn_connection.writer.write_logit");
        add_vec(fp + "ffn_connection.writer.discount.retention_logit",
                fs + "ffn_connection.writer.retention_logit");
        if (bm.ffn == '-') {
            add_exl3_view(fp + "ffn.ffn.w1.weight", fs + "ffn.w1");
            add_exl3_view(fp + "ffn.ffn.w2.weight", fs + "ffn.w2");
            continue;
        }
        add_vec(fp + "shortcut_moe_reader.read_logit", fs + "ffn.shortcut_moe_reader.read_logit");
        add_moe(fp, fs);
    }

    // The MTP block (one sparse-MQA layer with a MoE FFN, no wide-residual connections), under the
    // Mistral-native names the model loader reads (mtp_linear, mtp_norm_*, mtp_layers.0.*).
    if (has_src("mtp.fc.trellis") && has_src("mtp.layers.0.attention_norm.weight")) {
        const std::string ms = "mtp.layers.0.";
        const std::string mp = "mtp_layers.0.";
        add_exl3_view("mtp_linear.weight", "mtp.fc");
        add_vec("mtp_norm_e.weight", "mtp.pre_fc_norm_embedding.weight");
        add_vec("mtp_norm_h.weight", "mtp.pre_fc_norm_hidden.weight");
        add_vec("mtp_norm.weight", "mtp.norm.weight");
        add_vec(mp + "attention_norm.weight", ms + "attention_norm.weight");
        add_exl3_view(mp + "attention.wq.weight", ms + "mixer.q_proj");
        add_exl3_view(mp + "attention.wk.weight", ms + "mixer.k_proj");
        add_exl3_view(mp + "attention.wv.weight", ms + "mixer.v_proj");
        add_exl3_view(mp + "attention.wo.weight", ms + "mixer.o_proj");
        add_vec(mp + "attention.indexer.q_input_norm.weight", ms + "mixer.indexer_q_input_norm.weight");
        add_vec(mp + "attention.indexer.q_input_norm.bias", ms + "mixer.indexer_q_input_norm.bias");
        add_vec(mp + "attention.indexer.k_norm.weight", ms + "mixer.indexer_k_norm.weight");
        add_vec(mp + "attention.indexer.k_norm.bias", ms + "mixer.indexer_k_norm.bias");
        add_matrix(mp + "attention.indexer.wq_b.weight", ms + "mixer.indexer_wq_b.weight", idx_heads * idx_dim, E);
        add_matrix(mp + "attention.indexer.wk.weight", ms + "mixer.indexer_wk.weight", idx_dim, E);
        add_matrix(mp + "attention.indexer.weights_proj.weight", ms + "mixer.indexer_weights_proj.weight", idx_heads, E);
        add_vec(mp + "ffn_norm.weight", ms + "ffn_norm.weight");
        add_moe(mp, ms);
    }

    owner->path_ = path;
    for (const auto & sh : backing.shards) {
        owner->part_paths_.push_back(sh->path);
        owner->file_bytes_ += sh->size;
    }
    owner->notes_.push_back("EXL3 safetensors text model");
    owner->version_ = 3;
    owner->fitq_ = std::move(bk);
    return owner;
}

}  // namespace nc

namespace maya::kernels::cpu {

bool cpu_avx2_ok() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

}  // namespace maya::kernels::cpu
