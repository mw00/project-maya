// Project Maya - qwen4moe
//
// q4o.h: header-only C++17 reader and writer of the Q4O1 dump format (no dependencies beyond the standard library).
//
// Q4O1 holds named arrays. The llama.cpp oracle (tools/qwen4/oracle/q4_oracle.cpp) writes its dumps in it
// (tests/maya-core/oracle/<variant>/<run>.q4o), and tools/qwen4/q4oracle.py reads and writes the same bytes.
//
// Layout, every integer little endian, no padding anywhere:
//   char[4]  magic "Q4O1"
//   u32      record count
//   then, per record:
//     u32       name length in bytes, then the name (UTF-8, no terminator; names are unique within a file)
//     u32       dtype: 0 = f32, 1 = i32, 2 = i64
//     u32       ndim (0..8; 0 is a scalar holding one element)
//     u64[ndim] dims, C order: the first is the outermost (slowest), the last is contiguous
//     data      product(dims) elements of the dtype, little endian
// A tensor taken from ggml with ne = {ne0, ne1, ne2, ne3} is stored with dims = {.., ne2, ne1, ne0}
// (ggml's fastest dimension last), so numpy.frombuffer(data).reshape(dims) is the natural view.
//
// Usage:
//   q4o::file f = q4o::read("batch.q4o");            // throws std::runtime_error on a malformed file
//   const q4o::record & r = f.at("logits");          // dims {40, 640}
//   std::vector<float> v = r.f32();                  // copy as float (also converts i32/i64)
//   q4o::file out; out.add_f32("x", {2, 3}, data); q4o::write("x.q4o", out);

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q4o {

enum class dtype : uint32_t { f32 = 0, i32 = 1, i64 = 2 };

inline const char * dtype_name(dtype t) {
    switch (t) {
        case dtype::f32: return "f32";
        case dtype::i32: return "i32";
        case dtype::i64: return "i64";
    }
    return "?";
}

inline size_t dtype_size(dtype t) {
    switch (t) {
        case dtype::f32: return 4;
        case dtype::i32: return 4;
        case dtype::i64: return 8;
    }
    return 0;
}

constexpr uint32_t k_max_ndim     = 8;
constexpr uint32_t k_max_name_len = 4096;

namespace detail {

inline bool host_is_little_endian() {
    const uint32_t one = 1;
    unsigned char b[4];
    std::memcpy(b, &one, 4);
    return b[0] == 1;
}

// reverse the bytes of every element in place (only used on big-endian hosts)
inline void swap_elements(unsigned char * p, size_t n_elem, size_t elem_size) {
    for (size_t i = 0; i < n_elem; ++i) {
        unsigned char * e = p + i * elem_size;
        for (size_t a = 0, b = elem_size - 1; a < b; ++a, --b) {
            const unsigned char t = e[a];
            e[a] = e[b];
            e[b] = t;
        }
    }
}

inline void put_u32(std::vector<unsigned char> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back((unsigned char) ((v >> (8 * i)) & 0xFF));
    }
}

inline void put_u64(std::vector<unsigned char> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back((unsigned char) ((v >> (8 * i)) & 0xFF));
    }
}

// bounds-checked little-endian cursor over a byte buffer
class cursor {
public:
    cursor(const unsigned char * p, size_t n) : p_(p), n_(n) {}

    size_t pos() const { return off_; }
    size_t left() const { return n_ - off_; }

    void need(size_t k, const char * what) const {
        if (k > left()) {
            throw std::runtime_error(std::string("q4o: truncated file while reading ") + what + " at byte " +
                                     std::to_string(off_) + " (" + std::to_string(left()) + " bytes left, " +
                                     std::to_string(k) + " needed)");
        }
    }

    uint32_t u32(const char * what) {
        need(4, what);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= (uint32_t) p_[off_ + i] << (8 * i);
        }
        off_ += 4;
        return v;
    }

    uint64_t u64(const char * what) {
        need(8, what);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (uint64_t) p_[off_ + i] << (8 * i);
        }
        off_ += 8;
        return v;
    }

    const unsigned char * bytes(size_t k, const char * what) {
        need(k, what);
        const unsigned char * r = p_ + off_;
        off_ += k;
        return r;
    }

private:
    const unsigned char * p_;
    size_t n_;
    size_t off_ = 0;
};

} // namespace detail

struct record {
    std::string                name;
    dtype                      type = dtype::f32;
    std::vector<uint64_t>      dims;  // C order, outermost first
    std::vector<unsigned char> data;  // numel() * dtype_size(type) bytes, host byte order once loaded

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : dims) {
            n *= d;
        }
        return n;
    }

    size_t ndim() const { return dims.size(); }

    std::string shape_str() const {
        std::string s = "[";
        for (size_t i = 0; i < dims.size(); ++i) {
            s += (i ? ", " : "") + std::to_string(dims[i]);
        }
        return s + "]";
    }

    // typed copies; f32() also converts integer records, i32()/i64() require the exact type
    std::vector<float> f32() const {
        const size_t n = (size_t) numel();
        std::vector<float> v(n);
        if (type == dtype::f32) {
            if (n) {
                std::memcpy(v.data(), data.data(), n * 4);
            }
        } else if (type == dtype::i32) {
            for (size_t i = 0; i < n; ++i) {
                int32_t x;
                std::memcpy(&x, data.data() + 4 * i, 4);
                v[i] = (float) x;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                int64_t x;
                std::memcpy(&x, data.data() + 8 * i, 8);
                v[i] = (float) x;
            }
        }
        return v;
    }

    std::vector<int32_t> i32() const {
        require(dtype::i32);
        std::vector<int32_t> v((size_t) numel());
        if (!v.empty()) {
            std::memcpy(v.data(), data.data(), v.size() * 4);
        }
        return v;
    }

    std::vector<int64_t> i64() const {
        if (type == dtype::i32) {
            const std::vector<int32_t> s = i32();
            return std::vector<int64_t>(s.begin(), s.end());
        }
        require(dtype::i64);
        std::vector<int64_t> v((size_t) numel());
        if (!v.empty()) {
            std::memcpy(v.data(), data.data(), v.size() * 8);
        }
        return v;
    }

    // one element, any type, as double
    double at(uint64_t i) const {
        if (i >= numel()) {
            throw std::runtime_error("q4o: index " + std::to_string(i) + " out of range for '" + name + "' " + shape_str());
        }
        switch (type) {
            case dtype::f32: { float   x; std::memcpy(&x, data.data() + 4 * i, 4); return x; }
            case dtype::i32: { int32_t x; std::memcpy(&x, data.data() + 4 * i, 4); return x; }
            case dtype::i64: { int64_t x; std::memcpy(&x, data.data() + 8 * i, 8); return (double) x; }
        }
        return 0.0;
    }

    void require(dtype t) const {
        if (type != t) {
            throw std::runtime_error("q4o: record '" + name + "' is " + dtype_name(type) + ", not " + dtype_name(t));
        }
    }
};

struct file {
    std::vector<record> records;

    const record * find(const std::string & name) const {
        for (const record & r : records) {
            if (r.name == name) {
                return &r;
            }
        }
        return nullptr;
    }

    bool has(const std::string & name) const { return find(name) != nullptr; }

    const record & at(const std::string & name) const {
        const record * r = find(name);
        if (!r) {
            throw std::runtime_error("q4o: no record '" + name + "'");
        }
        return *r;
    }

    std::vector<std::string> names() const {
        std::vector<std::string> v;
        v.reserve(records.size());
        for (const record & r : records) {
            v.push_back(r.name);
        }
        return v;
    }

    // writers: data holds product(dims) elements in host byte order
    record & add(const std::string & name, dtype t, const std::vector<uint64_t> & dims, const void * src) {
        if (name.empty() || name.size() > k_max_name_len) {
            throw std::runtime_error("q4o: bad record name '" + name + "'");
        }
        if (dims.size() > k_max_ndim) {
            throw std::runtime_error("q4o: record '" + name + "' has more than 8 dimensions");
        }
        if (has(name)) {
            throw std::runtime_error("q4o: duplicate record '" + name + "'");
        }
        record r;
        r.name = name;
        r.type = t;
        r.dims = dims;
        const size_t nbytes = (size_t) r.numel() * dtype_size(t);
        r.data.resize(nbytes);
        if (nbytes) {
            std::memcpy(r.data.data(), src, nbytes);
        }
        records.push_back(std::move(r));
        return records.back();
    }

    record & add_f32(const std::string & name, const std::vector<uint64_t> & dims, const float * src) {
        return add(name, dtype::f32, dims, src);
    }
    record & add_i32(const std::string & name, const std::vector<uint64_t> & dims, const int32_t * src) {
        return add(name, dtype::i32, dims, src);
    }
    record & add_i64(const std::string & name, const std::vector<uint64_t> & dims, const int64_t * src) {
        return add(name, dtype::i64, dims, src);
    }
    record & add_f32(const std::string & name, const std::vector<uint64_t> & dims, const std::vector<float> & v) {
        check_size(name, dims, v.size());
        return add(name, dtype::f32, dims, v.data());
    }
    record & add_i32(const std::string & name, const std::vector<uint64_t> & dims, const std::vector<int32_t> & v) {
        check_size(name, dims, v.size());
        return add(name, dtype::i32, dims, v.data());
    }
    record & add_i64(const std::string & name, const std::vector<uint64_t> & dims, const std::vector<int64_t> & v) {
        check_size(name, dims, v.size());
        return add(name, dtype::i64, dims, v.data());
    }

private:
    static void check_size(const std::string & name, const std::vector<uint64_t> & dims, size_t n) {
        uint64_t want = 1;
        for (uint64_t d : dims) {
            want *= d;
        }
        if (want != (uint64_t) n) {
            throw std::runtime_error("q4o: record '" + name + "' has " + std::to_string(n) + " values for " +
                                     std::to_string(want) + " elements");
        }
    }
};

inline file parse(const void * buf, size_t size) {
    detail::cursor c((const unsigned char *) buf, size);
    const unsigned char * magic = c.bytes(4, "magic");
    if (std::memcmp(magic, "Q4O1", 4) != 0) {
        throw std::runtime_error("q4o: bad magic (not a Q4O1 file)");
    }
    const uint32_t n_rec = c.u32("record count");
    // every record takes at least 12 bytes, which bounds the count before anything is allocated
    if ((uint64_t) n_rec * 12 > c.left()) {
        throw std::runtime_error("q4o: record count " + std::to_string(n_rec) + " does not fit the file");
    }
    const bool le = detail::host_is_little_endian();

    file f;
    f.records.reserve(n_rec);
    for (uint32_t i = 0; i < n_rec; ++i) {
        record r;
        const uint32_t name_len = c.u32("name length");
        if (name_len == 0 || name_len > k_max_name_len) {
            throw std::runtime_error("q4o: record " + std::to_string(i) + " has a bad name length " + std::to_string(name_len));
        }
        const unsigned char * nm = c.bytes(name_len, "name");
        r.name.assign((const char *) nm, name_len);
        const uint32_t t = c.u32("dtype");
        if (t > 2) {
            throw std::runtime_error("q4o: record '" + r.name + "' has an unknown dtype " + std::to_string(t));
        }
        r.type = (dtype) t;
        const uint32_t ndim = c.u32("ndim");
        if (ndim > k_max_ndim) {
            throw std::runtime_error("q4o: record '" + r.name + "' has ndim " + std::to_string(ndim));
        }
        r.dims.resize(ndim);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            r.dims[d] = c.u64("dims");
            if (r.dims[d] != 0 && numel > UINT64_MAX / r.dims[d]) {
                throw std::runtime_error("q4o: record '" + r.name + "' dims overflow");
            }
            numel *= r.dims[d];
        }
        const size_t esz = dtype_size(r.type);
        if (numel > (uint64_t) c.left() / esz) {
            throw std::runtime_error("q4o: record '" + r.name + "' " + r.shape_str() + " is larger than the rest of the file");
        }
        const size_t nbytes = (size_t) numel * esz;
        const unsigned char * src = c.bytes(nbytes, "data");
        r.data.assign(src, src + nbytes);
        if (!le) {
            detail::swap_elements(r.data.data(), (size_t) numel, esz);
        }
        if (f.has(r.name)) {
            throw std::runtime_error("q4o: duplicate record '" + r.name + "'");
        }
        f.records.push_back(std::move(r));
    }
    if (c.left() != 0) {
        throw std::runtime_error("q4o: " + std::to_string(c.left()) + " trailing bytes after the last record");
    }
    return f;
}

inline file read(const std::string & path) {
    std::FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("q4o: cannot open '" + path + "'");
    }
    std::vector<unsigned char> buf;
    unsigned char chunk[1 << 16];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof(chunk), fp)) > 0) {
        buf.insert(buf.end(), chunk, chunk + n);
    }
    const bool err = std::ferror(fp) != 0;
    std::fclose(fp);
    if (err) {
        throw std::runtime_error("q4o: read error on '" + path + "'");
    }
    try {
        return parse(buf.data(), buf.size());
    } catch (const std::exception & e) {
        throw std::runtime_error(std::string(e.what()) + " ('" + path + "')");
    }
}

inline std::vector<unsigned char> serialize(const file & f) {
    std::vector<unsigned char> out;
    out.insert(out.end(), {'Q', '4', 'O', '1'});
    detail::put_u32(out, (uint32_t) f.records.size());
    const bool le = detail::host_is_little_endian();
    for (const record & r : f.records) {
        const size_t esz = dtype_size(r.type);
        if (r.data.size() != (size_t) r.numel() * esz) {
            throw std::runtime_error("q4o: record '" + r.name + "' data size does not match its dims");
        }
        detail::put_u32(out, (uint32_t) r.name.size());
        out.insert(out.end(), r.name.begin(), r.name.end());
        detail::put_u32(out, (uint32_t) r.type);
        detail::put_u32(out, (uint32_t) r.dims.size());
        for (uint64_t d : r.dims) {
            detail::put_u64(out, d);
        }
        const size_t at = out.size();
        out.insert(out.end(), r.data.begin(), r.data.end());
        if (!le) {
            detail::swap_elements(out.data() + at, (size_t) r.numel(), esz);
        }
    }
    return out;
}

inline void write(const std::string & path, const file & f) {
    const std::vector<unsigned char> bytes = serialize(f);
    std::FILE * fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        throw std::runtime_error("q4o: cannot create '" + path + "'");
    }
    const size_t n = bytes.empty() ? 0 : std::fwrite(bytes.data(), 1, bytes.size(), fp);
    const bool closed = std::fclose(fp) == 0;
    if (n != bytes.size() || !closed) {
        throw std::runtime_error("q4o: write error on '" + path + "'");
    }
}

} // namespace q4o
