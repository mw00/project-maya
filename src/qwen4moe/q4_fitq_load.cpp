// Project Maya - qwen4moe
//
// q4_fitq_load.cpp - a FITQ model folder read as the qwen4exp GGUF it stands for (q4_fitq.h, docs/qwen4moe/FITQ.md).
//
// The file: FORMAT.md 2-5 and 11 (Morrowmake's FITQ snapshot 1.0). The metadata is what llama.cpp's converter writes
// for the same model (ref/llama.cpp-qwen4/conversion/qwen4exp.py and qwen.py at c1ba741d), from the folder's
// config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja and the n-gram table's own constants. The
// tensors keep their GGUF names and layouts:
//   - exact tensors in place (BF16 / F16 / F32), or converted to F32 where the converter changes them (norms + 1,
//     ssm_a = -exp(A_log), the gated DeltaNet's value heads reordered);
//   - packed and plain8 matrices as FITQ tensors in place: the value-head reorder of their outputs is a map of whole
//     128-row blocks (whole output rotation blocks), and of their inputs (ssm_out, an input rotation of 4096) a
//     permutation applied to the activations;
//   - routed experts as one 3-D FITQ tensor a layer and projection, each expert its own record (its own code);
//   - the token embedding (int8row) as Q8_0 with the same values: a row's scale is every block's scale, u - 128 its
//     bytes;
//   - the n-gram table (int8row or packedrow shards) as a FITQ table, its rows decoded on the host.

#include "q4_check.h"
#include "q4_fitq.h"
#include "q4_os.h"
#include "q4_quant.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace q4 {

namespace {

using check::json;

std::string read_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw error("cannot read " + path);
    }
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

json parse_file(const std::string & path) {
    try {
        return check::parse_json(read_text(path));
    } catch (const error &) {
        throw;
    } catch (const std::exception & e) {
        throw error(path + ": " + e.what());
    }
}

std::string join(const std::string & dir, const std::string & name) {
    if (dir.empty()) {
        return name;
    }
    const char last = dir.back();
    return (last == '/' || last == '\\') ? dir + name : dir + "/" + name;
}

bool ends_with(const std::string & s, const std::string & e) {
    return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

std::string parent_of(const std::string & path) {
    const size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? std::string(".") : path.substr(0, cut);
}

// the folder a path names: the folder itself, or the folder of its .fitq file or config.json
std::string folder_of(const std::string & path) {
    if (ends_with(path, ".fitq") || (ends_with(path, "config.json") && !file_exists(join(path, "config.json")))) {
        return parent_of(path);
    }
    return path;
}

int64_t jint(const json & j, const char * key) {
    const json * v = j.find(key);
    if (v == nullptr || (v->kind != json::int_v && v->kind != json::num_v)) {
        throw error(std::string("config.json: ") + key + " is missing or not a number");
    }
    return v->kind == json::int_v ? v->i : (int64_t) v->d;
}

int64_t jint_or(const json & j, const char * key, int64_t def) {
    const json * v = j.find(key);
    if (v == nullptr || v->kind == json::null_v) {
        return def;
    }
    return v->kind == json::int_v ? v->i : (int64_t) v->d;
}

double jnum(const json & j, const char * key, double def) {
    const json * v = j.find(key);
    if (v == nullptr || (v->kind != json::int_v && v->kind != json::num_v)) {
        return def;
    }
    return v->d;
}

// the converter's special-token rule for added tokens without "special": true (qwen.py)
bool looks_special(const std::string & s) {
    auto ends   = [&](const std::string & e) { return ends_with(s, e); };
    auto starts = [&](const std::string & b) { return s.compare(0, b.size(), b) == 0; };
    if (s == "<pad>" || s == "<mask>" || s == "<2mass>" || s == "[@BOS@]") {
        return true;
    }
    if (starts("<|") && ends("|>")) {
        return true;
    }
    if (starts("<\xef\xbd\x9c") && ends("\xef\xbd\x9c>")) {  // <｜ ... ｜>
        return true;
    }
    return starts("<unused") && ends(">");
}

// the gated DeltaNet's value heads, grouped by key head in the checkpoint, tiled in the GGUF: GGUF head h is
// checkpoint head order[h] (the converter's: new head j * n_k + k = old head k * r + j)
std::vector<int64_t> vhead_order(int64_t nk, int64_t nv) {
    const int64_t        r = nv / nk;
    std::vector<int64_t> o;
    for (int64_t j = 0; j < r; ++j) {
        for (int64_t k = 0; k < nk; ++k) {
            o.push_back(k * r + j);
        }
    }
    return o;
}

// is d exactly an fp32 value
bool is_f32_exact(double d) { return (double) (float) d == d; }

// what the tensors point into: kept alive by the gguf_model_file
struct fitq_store {
    std::unique_ptr<os::mapped_file> map;
    std::deque<os::host_buffer>      bufs;
    std::deque<fitq_side>            sides;
};

class builder {
public:
    explicit builder(const std::string & path) : store_(std::make_shared<fitq_store>()) {
        dir_  = folder_of(path);
        path_ = fitq_file_of(dir_);
        if (path_.empty()) {
            throw error("FITQ: " + dir_ + " holds no .fitq file");
        }
    }

    fitq_model build();

private:
    std::string                       dir_, path_;
    std::shared_ptr<fitq_store>       store_;
    json                              hdr_;
    const json *                      tensors_j_ = nullptr;
    std::unordered_map<std::string, const json *> rec_;
    const uint8_t *                   payload_ = nullptr;
    uint64_t                          payload_bytes_ = 0;
    std::vector<gguf_kv>              kvs_;
    std::vector<gguf_tensor>          tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::vector<std::string>          notes_;
    uint64_t                          data_bytes_ = 0;

    // ---- the container ----------------------------------------------------------------------------------------------
    void open_file();
    const json & rec(const std::string & name) const {
        auto it = rec_.find(name);
        if (it == rec_.end()) {
            throw error("FITQ: " + path_ + " lacks the tensor " + name);
        }
        return *it->second;
    }
    bool has(const std::string & name) const { return rec_.count(name) != 0; }
    // a part of a record: its bytes in the mapped payload, checked against nbytes when given
    const uint8_t * part(const std::string & name, const json & r, const char * pname, uint64_t want = UINT64_MAX,
                         uint64_t * got = nullptr) const {
        const json * parts = r.find("parts");
        const json * p     = parts ? parts->find(pname) : nullptr;
        if (p == nullptr || p->kind != json::arr_v || p->a.size() != 2) {
            throw error("FITQ: tensor " + name + " has no part " + pname);
        }
        const uint64_t off = p->a[0].u64(), n = p->a[1].u64();
        if (off > payload_bytes_ || n > payload_bytes_ - off) {
            throw error("FITQ: tensor " + name + ": part " + pname + " lies past the file's end");
        }
        if (want != UINT64_MAX && n != want) {
            throw error("FITQ: tensor " + name + ": part " + pname + " has " + std::to_string(n) + " bytes, " +
                        std::to_string(want) + " were expected");
        }
        if (got) {
            *got = n;
        }
        return payload_ + off;
    }
    static std::vector<int64_t> shape_of(const json & r) {
        std::vector<int64_t> s;
        for (const json & x : r.at("shape").a) {
            s.push_back(x.i);
        }
        return s;
    }
    static std::string kind_of(const json & r) { return r.at("kind").s; }

    // ---- metadata ---------------------------------------------------------------------------------------------------
    gguf_kv & kv(const std::string & key, gv type) {
        gguf_kv k;
        k.key  = key;
        k.type = type;
        kvs_.push_back(std::move(k));
        return kvs_.back();
    }
    void kv_u32(const std::string & key, uint64_t v) { kv(key, gv::u32).u = v; }
    void kv_f32(const std::string & key, double v) { kv(key, gv::f32).f = (double) (float) v; }
    void kv_str(const std::string & key, const std::string & v) { kv(key, gv::str).s = v; }
    void kv_bool(const std::string & key, bool v) { kv(key, gv::boolean).u = v ? 1 : 0; }
    template <class T> void kv_arr(const std::string & key, gv at, const std::vector<T> & v) {
        gguf_kv & k = kv(key, gv::arr);
        k.arr_type  = at;
        k.n         = v.size();
        k.raw.resize(v.size() * sizeof(T));
        if (!v.empty()) {
            std::memcpy(k.raw.data(), v.data(), k.raw.size());
        }
    }
    void kv_strs(const std::string & key, std::vector<std::string> v) {
        gguf_kv & k = kv(key, gv::arr);
        k.arr_type  = gv::str;
        k.n         = v.size();
        k.strs      = std::move(v);
    }

    // ---- tensors ----------------------------------------------------------------------------------------------------
    void add(const std::string & name, std::vector<int64_t> ne, uint32_t type, const uint8_t * data, uint64_t nbytes,
             const fitq_side * fq = nullptr) {
        gguf_tensor t;
        t.name   = name;
        t.n_dims = (uint32_t) ne.size();
        for (size_t i = 0; i < ne.size() && i < 4; ++i) {
            t.ne[i] = ne[i];
        }
        t.type   = type;
        t.data   = data;
        t.nbytes = nbytes;
        t.fq     = fq;
        t.part   = 0;
        if (!index_.emplace(name, tensors_.size()).second) {
            throw error("FITQ: tensor " + name + " added twice");
        }
        data_bytes_ += nbytes;
        tensors_.push_back(std::move(t));
    }
    uint8_t * buffer(uint64_t bytes) {
        store_->bufs.emplace_back((size_t) std::max<uint64_t>(bytes, 1));
        return static_cast<uint8_t *>(store_->bufs.back().data());
    }
    fitq_side * side() {
        store_->sides.emplace_back();
        return &store_->sides.back();
    }
    static uint32_t dtype_type(const std::string & dt) {
        if (dt == "F16") return T_F16;
        if (dt == "BF16") return T_BF16;
        if (dt == "F32") return T_F32;
        return UINT32_MAX;
    }
    static uint64_t dtype_size(const std::string & dt) {
        if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
        if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
        if (dt == "F16" || dt == "BF16" || dt == "I16" || dt == "U16") return 2;
        if (dt == "BOOL" || dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
        return 0;
    }
    // an exact record's values, its dtype and count checked
    const uint8_t * exact_data(const std::string & name, std::string * dtype = nullptr, int64_t * numel = nullptr) {
        const json & r = rec(name);
        if (kind_of(r) != "exact") {
            throw error("FITQ: tensor " + name + " is stored " + kind_of(r) + "; this reader takes it exact");
        }
        const std::string dt = r.at("dtype").s;
        int64_t           n  = 1;
        for (int64_t d : shape_of(r)) {
            n *= d;
        }
        const uint64_t isz = dtype_size(dt);
        if (isz == 0) {
            throw error("FITQ: tensor " + name + " has the unknown dtype " + dt);
        }
        const uint8_t * p = part(name, r, "data", (uint64_t) n * isz);
        if (dtype) *dtype = dt;
        if (numel) *numel = n;
        return p;
    }
    std::vector<float> values(const std::string & name) {
        std::string     dt;
        int64_t         n = 0;
        const uint8_t * p = exact_data(name, &dt, &n);
        std::vector<float> v((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            if (dt == "BF16" || dt == "F16") {
                std::memcpy(&h, p + 2 * i, 2);
                v[(size_t) i] = dt == "BF16" ? bf16_to_fp32(h) : fp16_to_fp32(h);
            } else if (dt == "F32") {
                std::memcpy(&v[(size_t) i], p + 4 * i, 4);
            } else {
                throw error("FITQ: tensor " + name + " (" + dt + ") is not a float tensor");
            }
        }
        return v;
    }
    std::vector<uint64_t> ints(const std::string & name) {
        std::string     dt;
        int64_t         n = 0;
        const uint8_t * p = exact_data(name, &dt, &n);
        if (dt != "I64" && dt != "U64") {
            throw error("FITQ: tensor " + name + " (" + dt + ") is not a 64-bit integer tensor");
        }
        std::vector<uint64_t> v((size_t) n);
        std::memcpy(v.data(), p, (size_t) n * 8);
        return v;
    }
    // an exact tensor as it is: ne is the GGUF shape (the checkpoint shape reversed, squeezed by the caller)
    void raw(const std::string & gname, const std::string & name, std::vector<int64_t> ne) {
        std::string     dt;
        int64_t         n = 0;
        const uint8_t * p = exact_data(name, &dt, &n);
        const uint32_t  ty = dtype_type(dt);
        if (ty == UINT32_MAX) {
            throw error("FITQ: tensor " + name + " has type " + dt + "; F16, BF16 or F32 was expected");
        }
        int64_t want = 1;
        for (int64_t d : ne) {
            want *= d;
        }
        if (want != n) {
            throw error("FITQ: tensor " + name + " has " + std::to_string(n) + " values, " + std::to_string(want) +
                        " were expected for " + gname);
        }
        add(gname, std::move(ne), ty, p, (uint64_t) n * dtype_size(dt));
    }
    void f32(const std::string & gname, std::vector<int64_t> ne, const std::vector<float> & v) {
        uint8_t * p = buffer(v.size() * 4);
        std::memcpy(p, v.data(), v.size() * 4);
        add(gname, std::move(ne), T_F32, p, v.size() * 4);
    }
    void norm1(const std::string & gname, const std::string & name) {
        std::vector<float> v = values(name);
        for (float & x : v) {
            x += 1.0f;
        }
        f32(gname, {(int64_t) v.size()}, v);
    }

    // ---- FITQ matrices ----------------------------------------------------------------------------------------------
    // a packed or plain8 record resolved and checked (FORMAT.md 5.1, 5.2, 5.5, 6, 11.1)
    fitq_mat mat_of(const std::string & name) const {
        const json &      r    = rec(name);
        const std::string kind = kind_of(r);
        if (kind != "packed" && kind != "plain8") {
            throw error("FITQ: tensor " + name + " is stored " + kind + "; a packed or plain8 matrix was expected");
        }
        const std::vector<int64_t> sh = shape_of(r);
        if (sh.size() != 2 || sh[0] <= 0 || sh[1] <= 0 || sh[0] % 16 != 0 || sh[1] % 16 != 0) {
            throw error("FITQ: tensor " + name + " is not a matrix of whole 16 x 16 tiles");
        }
        fitq_mat m;
        m.N       = sh[0];
        m.K       = sh[1];
        m.rot_in  = (int32_t) r.at("rot_in").i;
        m.rot_out = (int32_t) r.at("rot_out").i;
        auto pow2_divides = [](int64_t b, int64_t n) { return b >= 1 && (b & (b - 1)) == 0 && n % b == 0; };
        if (!pow2_divides(m.rot_in, m.K) || !pow2_divides(m.rot_out, m.N)) {
            throw error("FITQ: tensor " + name + ": its rotation blocks (" + std::to_string(m.rot_in) + ", " +
                        std::to_string(m.rot_out) + ") are not powers of two dividing its shape");
        }
        if (m.rot_in > 4096 || m.rot_out > 128) {  // the engine's transforms (FORMAT.md 7.2 asks 4096 and 128)
            throw error("FITQ: tensor " + name + ": a rotation block of " + std::to_string(m.rot_in) + " inputs / " +
                        std::to_string(m.rot_out) + " outputs is larger than this engine takes (4096 / 128)");
        }
        uint64_t s0 = 0;
        m.s_row     = (const uint16_t *) part(name, r, "s_row", 2 * (uint64_t) m.N);
        const uint8_t * first = (const uint8_t *) m.s_row;
        const uint8_t * last  = first + 2 * (uint64_t) m.N;
        auto            grow  = [&](const uint8_t * p, uint64_t n) {
            first = std::min(first, p);
            last  = std::max(last, p + n);
        };
        if (m.rot_out > 1) {
            const uint64_t n = 4 * (uint64_t) ((m.N + 31) / 32);
            m.out_signs      = (const uint32_t *) part(name, r, "out_signs", n);
            grow((const uint8_t *) m.out_signs, n);
        }
        if (kind == "packed") {
            m.code = fitq_code_index(r.at("code").s);
            if (m.code < 0) {
                throw error("FITQ: tensor " + name + " has the unknown code type " + r.at("code").s);
            }
            const fitq_code & c = fitq_codes()[m.code];
            const double      unit = r.at("unit").d;
            if (!(unit > 0) || !std::isfinite(unit) || !is_f32_exact(unit)) {
                throw error("FITQ: tensor " + name + ": its unit is not a positive fp32 value");
            }
            if (r.at("L").i != c.L || r.at("kS").i != c.kS || r.at("V").i != 4 ||
                r.at("centre").d != (double) c.centre256 / 256.0) {
                throw error("FITQ: tensor " + name + ": its code constants disagree with code type " + c.name);
            }
            m.unit             = (float) unit;
            const uint64_t n   = (uint64_t) (m.N / 16) * (uint64_t) (m.K / 16) * (uint64_t) c.W * 4;
            m.streams          = (const uint32_t *) part(name, r, "streams", n);
            grow((const uint8_t *) m.streams, n);
        } else {
            const uint64_t n = (uint64_t) m.N * (uint64_t) m.K;
            m.u8             = part(name, r, "u8", n);
            grow(m.u8, n);
        }
        (void) s0;
        const json * si = r.find("sign_in");
        if (m.rot_in > 1) {
            if (si == nullptr || si->kind != json::str_v) {
                throw error("FITQ: tensor " + name + " rotates its inputs but names no sign vector");
            }
            const json & sr = rec(si->s);
            if (kind_of(sr) != "signs" || sr.at("n").i != m.K || sr.at("block").i != m.rot_in) {
                throw error("FITQ: tensor " + name + ": its sign vector " + si->s + " does not fit it");
            }
            m.in_signs = (const uint32_t *) part(si->s, sr, "bits", 4 * (uint64_t) ((m.K + 31) / 32));
        } else if (si != nullptr && si->kind != json::null_v) {
            throw error("FITQ: tensor " + name + " names a sign vector without rotating its inputs");
        }
        m.span        = first;
        m.span_bytes  = (uint64_t) (last - first);
        m.span_offset = store_->map != nullptr ? (uint64_t) (first - store_->map->data()) : UINT64_MAX;
        return m;
    }

    // a matrix of the checkpoint: a FITQ tensor (packed / plain8) or an exact one, under its GGUF name. rows: the GGUF
    // view's output row blocks of 128 (view block b = stored block rows[b]; empty: every row in order); in_blocks:
    // the view's inputs in blocks of 128 (view block b = stored block in_blocks[b]; empty: in order).
    void matrix(const std::string & gname, const std::string & name, const std::vector<int64_t> & rows = {},
                const std::vector<int64_t> & in_blocks = {}) {
        const json & r = rec(name);
        if (kind_of(r) == "exact") {
            exact_matrix(gname, name, rows, in_blocks);
            return;
        }
        fitq_side * s = side();
        s->mats.push_back(mat_of(name));
        const fitq_mat & m = s->mats[0];
        if (!rows.empty()) {
            if (128 % m.rot_out != 0 || m.N % 128 != 0) {
                throw error("FITQ: tensor " + name + ": its output rotation (" + std::to_string(m.rot_out) +
                            ") does not keep whole blocks of 128 rows, which its GGUF view moves");
            }
            for (int64_t b : rows) {
                if (b < 0 || b >= m.N / 128) {
                    throw error("FITQ: tensor " + name + ": row block " + std::to_string(b) + " is out of range");
                }
                s->rows_map.push_back((int32_t) b);
            }
        }
        if (!in_blocks.empty()) {
            // stored input i (stored block sb, offset o) reads view input vb * 128 + o, with in_blocks[vb] = sb
            std::vector<int64_t> view_of((size_t) (m.K / 128), -1);
            for (size_t vb = 0; vb < in_blocks.size(); ++vb) {
                view_of[(size_t) in_blocks[vb]] = (int64_t) vb;
            }
            s->in_perm.resize((size_t) m.K);
            for (int64_t i = 0; i < m.K; ++i) {
                s->in_perm[(size_t) i] = (int32_t) (view_of[(size_t) (i / 128)] * 128 + i % 128);
            }
        }
        add(gname, {m.K, s->view_rows()}, T_FITQ, m.span, m.span_bytes, s);
    }
    // an exact matrix [N][K] of the checkpoint under its GGUF name, its row and input blocks taken as given
    void exact_matrix(const std::string & gname, const std::string & name, const std::vector<int64_t> & rows,
                      const std::vector<int64_t> & in_blocks) {
        const std::vector<int64_t> sh = shape_of(rec(name));
        if (sh.size() != 2) {
            throw error("FITQ: tensor " + name + " is not a matrix");
        }
        const int64_t N = sh[0], K = sh[1];
        if (rows.empty() && in_blocks.empty()) {
            raw(gname, name, {K, N});
            return;
        }
        std::string     dt;
        const uint8_t * p   = exact_data(name, &dt);
        const uint64_t  isz = dtype_size(dt);
        const uint32_t  ty  = dtype_type(dt);
        if (ty == UINT32_MAX) {
            throw error("FITQ: tensor " + name + " has type " + dt + "; F16, BF16 or F32 was expected");
        }
        std::vector<int64_t> rr, ib = in_blocks;
        if (rows.empty()) {
            for (int64_t b = 0; b < N / 128; ++b) rr.push_back(b);
        } else {
            rr = rows;
        }
        if (ib.empty()) {
            for (int64_t b = 0; b < K / 128; ++b) ib.push_back(b);
        }
        const int64_t VN = (int64_t) rr.size() * 128, VK = (int64_t) ib.size() * 128;
        uint8_t *     o  = buffer((uint64_t) VN * (uint64_t) VK * isz);
        for (int64_t vr = 0; vr < VN; ++vr) {
            const int64_t sr = rr[(size_t) (vr / 128)] * 128 + vr % 128;
            for (int64_t vb = 0; vb < (int64_t) ib.size(); ++vb) {
                std::memcpy(o + ((uint64_t) vr * (uint64_t) VK + (uint64_t) vb * 128) * isz,
                            p + ((uint64_t) sr * (uint64_t) K + (uint64_t) ib[(size_t) vb] * 128) * isz,
                            (size_t) (128 * isz));
            }
        }
        add(gname, {VK, VN}, ty, o, (uint64_t) VN * (uint64_t) VK * isz);
    }
    // routed experts: one 3-D tensor a layer and projection, each expert its own record (in place)
    void experts(const std::string & gname, const std::string & prefix, const std::string & which, int64_t n_exp) {
        fitq_side * s = side();
        for (int64_t e = 0; e < n_exp; ++e) {
            const std::string n = prefix + std::to_string(e) + "." + which;
            s->mats.push_back(mat_of(n));
            const fitq_mat & m = s->mats.back();
            if (m.N != s->mats[0].N || m.K != s->mats[0].K) {
                throw error("FITQ: expert " + n + " has another shape than expert 0 of its layer");
            }
        }
        uint64_t bytes = 0;
        for (const fitq_mat & m : s->mats) {
            bytes += m.span_bytes;
        }
        add(gname, {s->mats[0].K, s->mats[0].N, n_exp}, T_FITQ, s->mats[0].span, bytes, s);
    }

    void token_embd(const std::string & name, int64_t n_embd, int64_t n_vocab);
    void ngram_table(const std::string & pre, int64_t * dim);
    void build_metadata(const json & cfg_top, const json & c, int64_t n_vocab, const std::vector<int64_t> & ple_layers,
                        const std::vector<uint8_t> & recr, const std::vector<int32_t> & ratios);
};

void builder::open_file() {
    store_->map.reset(new os::mapped_file(path_, os::access_hint::random));
    const uint8_t * p  = store_->map->data();
    const uint64_t  fs = store_->map->size();
    if (fs < 16 || std::memcmp(p, "FITQ", 4) != 0) {
        throw error("FITQ: " + path_ + " does not start with the FITQ magic");
    }
    uint32_t ver;
    uint64_t H;
    std::memcpy(&ver, p + 4, 4);
    std::memcpy(&H, p + 8, 8);
    if (ver != 1) {
        throw error("FITQ: " + path_ + " has container version " + std::to_string(ver) + "; this reader takes 1");
    }
    if (H > fs - 16 || (16 + H) % 64 != 0) {
        throw error("FITQ: " + path_ + ": the header length " + std::to_string(H) + " does not fit the file");
    }
    std::string text((const char *) p + 16, (size_t) H);
    while (!text.empty() && text.back() == ' ') {
        text.pop_back();
    }
    if (16 + text.size() + 64 <= 16 + H) {  // the padding is minimal (FORMAT.md 3.1)
        throw error("FITQ: " + path_ + ": the header is padded past the next multiple of 64");
    }
    try {
        hdr_ = check::parse_json(text);
    } catch (const std::exception & e) {
        throw error("FITQ: " + path_ + ": the header is not JSON: " + e.what());
    }
    if (hdr_.find("format") == nullptr || hdr_.at("format").s != "FITQ" || hdr_.find("version") == nullptr ||
        hdr_.at("version").i != 1) {
        throw error("FITQ: " + path_ + ": the header's format / version is not FITQ 1");
    }
    const json * meta = hdr_.find("meta");
    tensors_j_        = hdr_.find("tensors");
    if (meta == nullptr || tensors_j_ == nullptr || tensors_j_->kind != json::obj_v) {
        throw error("FITQ: " + path_ + ": the header has no meta or tensors");
    }
    // meta.signature (FORMAT.md 4.2.1): the header text with the 64 signature digits zeroed
    {
        const std::string key = "\"signature\":\"";
        const size_t      at  = text.find(key);
        if (at == std::string::npos || text.find(key, at + 1) != std::string::npos || at + key.size() + 64 > text.size()) {
            throw error("FITQ: " + path_ + ": the header has no single meta.signature");
        }
        const std::string sig = text.substr(at + key.size(), 64);
        std::string       z   = text;
        std::fill(z.begin() + (std::ptrdiff_t) (at + key.size()), z.begin() + (std::ptrdiff_t) (at + key.size() + 64),
                  '0');
        if (check::sha256_hex(z.data(), z.size()) != sig) {
            throw error("FITQ: " + path_ + ": meta.signature does not match the header: the file is damaged");
        }
    }
    const json * names = meta->find("names");
    if (names == nullptr || names->kind != json::obj_v || names->o.size() != 4) {
        throw error("FITQ: " + path_ + ": meta.names is missing or malformed");
    }
    for (const char * k : {"embedding", "experts", "head", "layers"}) {
        const json * v = names->find(k);
        if (v == nullptr || v->kind != json::str_v || v->s.empty()) {
            throw error(std::string("FITQ: ") + path_ + ": meta.names." + k + " is missing");
        }
    }
    if (const json * part = meta->find("partial"); part != nullptr && part->kind != json::null_v) {
        throw error("FITQ: " + path_ + " is a partial file (meta.partial): it is not a whole model");
    }
    payload_       = p + 16 + H;
    payload_bytes_ = fs - 16 - H;
    uint64_t end   = 0;
    for (const auto & kvp : tensors_j_->o) {
        rec_[kvp.first] = &kvp.second;
        if (const json * parts = kvp.second.find("parts")) {
            for (const auto & pp : parts->o) {
                if (pp.second.kind == json::arr_v && pp.second.a.size() == 2) {
                    end = std::max(end, pp.second.a[0].u64() + pp.second.a[1].u64());
                }
            }
        }
    }
    if (end != payload_bytes_) {  // the file ends exactly at its last part (FORMAT.md 3.3)
        throw error("FITQ: " + path_ + " has " + std::to_string(payload_bytes_) + " payload bytes, its records " +
                    std::to_string(end) + ": the file is truncated or padded");
    }
}

void builder::token_embd(const std::string & name, int64_t n_embd, int64_t n_vocab) {
    const json &      r    = rec(name);
    const std::string kind = kind_of(r);
    if (kind == "exact") {
        raw("token_embd.weight", name, {n_embd, n_vocab});
        return;
    }
    if (kind != "int8row") {
        throw error("FITQ: the token embedding " + name + " is stored " + kind + "; this reader takes int8row or exact");
    }
    const std::vector<int64_t> sh = shape_of(r);
    if (sh.size() != 2 || sh[0] != n_vocab || sh[1] != n_embd || n_embd % 32 != 0) {
        throw error("FITQ: the token embedding " + name + " has an unexpected shape");
    }
    const uint16_t * scale = (const uint16_t *) part(name, r, "scale", 2 * (uint64_t) n_vocab);
    const uint8_t *  u     = part(name, r, "u8", (uint64_t) n_vocab * (uint64_t) n_embd);
    // Q8_0: per block of 32, the FP16 scale then 32 int8 values; every block of a row takes the row's scale
    const uint64_t nb  = (uint64_t) n_embd / 32;
    const uint64_t rb  = nb * 34;
    uint8_t *      out = buffer(rb * (uint64_t) n_vocab);
    const unsigned nt  = std::max(1u, std::min<unsigned>(16, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned k = 0; k < nt; ++k) {
        th.emplace_back([&, k] {
            for (int64_t row = k; row < n_vocab; row += nt) {
                const uint8_t * src = u + (uint64_t) row * (uint64_t) n_embd;
                uint8_t *       dst = out + (uint64_t) row * rb;
                for (uint64_t b = 0; b < nb; ++b) {
                    std::memcpy(dst + b * 34, scale + row, 2);
                    for (int i = 0; i < 32; ++i) {
                        dst[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) src[b * 32 + i] - 128);
                    }
                }
            }
        });
    }
    for (std::thread & t : th) {
        t.join();
    }
    add("token_embd.weight", {n_embd, n_vocab}, T_Q8_0, out, rb * (uint64_t) n_vocab);
    notes_.push_back("FITQ: the token embedding (int8row) is held as Q8_0 with the same values");
}

void builder::ngram_table(const std::string & pre, int64_t * dim) {
    fitq_side * s     = side();
    int64_t     rows  = 0;
    for (int i = 0;; ++i) {
        const std::string n = pre + "shard_" + std::to_string(i) + ".weight";
        if (!has(n)) {
            break;
        }
        const json &               r    = rec(n);
        const std::string          kind = kind_of(r);
        const std::vector<int64_t> sh   = shape_of(r);
        if (sh.size() != 2) {
            throw error("FITQ: the n-gram table shard " + n + " is not a table");
        }
        fitq_shard d;
        d.rows  = sh[0];
        d.scale = (const uint16_t *) part(n, r, "scale", 2 * (uint64_t) d.rows);
        if (i == 0) {
            s->dim = sh[1];
        } else if (sh[1] != s->dim) {
            throw error("FITQ: the n-gram table shard " + n + " has another width than shard 0");
        }
        if (kind == "int8row") {
            d.code   = -1;
            d.stride = s->dim;
            d.data   = part(n, r, "u8", (uint64_t) d.rows * (uint64_t) s->dim);
        } else if (kind == "packedrow") {
            d.code = fitq_code_index(r.at("code").s);
            if (d.code < 0 || s->dim % 32 != 0) {
                throw error("FITQ: the n-gram table shard " + n + " has an unknown code or a width that is not a "
                            "multiple of 32");
            }
            const fitq_code & c  = fitq_codes()[d.code];
            const double      un = r.at("unit").d;
            if (!(un > 0) || !is_f32_exact(un)) {
                throw error("FITQ: the n-gram table shard " + n + ": its unit is not a positive fp32 value");
            }
            d.unit             = (float) un;
            const int64_t full = s->dim / 256, tail = s->dim % 256;
            d.stride           = full * c.W + (tail ? ((tail / 4) * c.kS + 31) / 32 : 0);
            d.data             = part(n, r, "streams", (uint64_t) d.rows * (uint64_t) d.stride * 4);
        } else {
            throw error("FITQ: the n-gram table shard " + n + " is stored " + kind + "; this reader takes int8row or "
                        "packedrow");
        }
        rows += d.rows;
        s->shards.push_back(d);
    }
    if (s->shards.empty()) {
        throw error("FITQ: " + path_ + " lacks its n-gram table (" + pre + "shard_*.weight)");
    }
    *dim = s->dim;
    uint64_t bytes = 0;
    for (const fitq_shard & d : s->shards) {
        bytes += (uint64_t) d.rows * (d.code < 0 ? (uint64_t) s->dim : (uint64_t) d.stride * 4) + 2 * (uint64_t) d.rows;
    }
    add("per_layer_token_embd.weight", {s->dim, rows}, T_FITQ_TABLE, s->shards[0].data, bytes, s);
}

fitq_model builder::build() {
    open_file();
    const json cfg_top = parse_file(join(dir_, "config.json"));
    const json * tc    = cfg_top.find("text_config");
    const json & c     = tc ? *tc : cfg_top;
    std::string  mt    = c.find("model_type") ? c.at("model_type").s : std::string();
    std::string  arch_hf;
    if (const json * a = cfg_top.find("architectures"); a && !a->a.empty()) {
        arch_hf = a->a[0].s;
    }
    if (mt.rfind("qwen4", 0) != 0 && arch_hf.rfind("Qwen4", 0) != 0) {
        throw error("FITQ: " + dir_ + " is not a Qwen4 MoE model (model_type \"" + mt + "\", architecture \"" +
                    arch_hf + "\"): maya-qwen4moe reads Qwen4MoeForConditionalGeneration FITQ quants");
    }
    const json & names = hdr_.at("meta").at("names");
    const std::string P = names.at("layers").s;      // "model.language_model.layers."
    const std::string X = names.at("experts").s;     // "mlp.experts"
    const std::string E = names.at("embedding").s;
    const std::string Hn = names.at("head").s;
    std::string       root = P;                       // the text model's prefix: "model.language_model."
    if (ends_with(root, "layers.")) {
        root.resize(root.size() - 7);
    }

    const int64_t n_layer  = jint(c, "num_hidden_layers");
    const int64_t n_mtp    = jint_or(c, "mtp_num_hidden_layers", 0);
    const int64_t n_embd   = jint(c, "hidden_size");
    const int64_t n_exp    = jint(c, "num_experts");
    const int64_t nk       = jint(c, "linear_num_key_heads");
    const int64_t nv       = jint(c, "linear_num_value_heads");
    const int64_t hk       = jint(c, "linear_key_head_dim");
    const int64_t hv       = jint(c, "linear_value_head_dim");
    const int64_t idx_nh   = jint(c, "indexer_n_heads");
    const int64_t idx_hd   = jint(c, "indexer_head_dim");
    if (hv != 128 || hk % 128 != 0) {
        throw error("FITQ: the gated DeltaNet's head sizes (" + std::to_string(hk) + ", " + std::to_string(hv) +
                    ") are not the 128 the value-head reorder of its matrices needs");
    }
    std::vector<std::string> layer_types;
    if (const json * lt = c.find("layer_types")) {
        for (const json & x : lt->a) layer_types.push_back(x.s);
    }
    if ((int64_t) layer_types.size() != n_layer) {
        throw error("FITQ: config.json layer_types has " + std::to_string(layer_types.size()) + " entries for " +
                    std::to_string(n_layer) + " layers");
    }
    std::vector<uint8_t> recr;
    std::vector<int32_t> ratios;
    for (int64_t i = 0; i < n_layer + n_mtp; ++i) {
        const bool lin = i < n_layer && layer_types[(size_t) i] == "linear_attention";
        recr.push_back(lin ? 1 : 0);
        ratios.push_back(lin ? 0 : (int32_t) jint(c, "indexer_compress_ratio"));
    }
    std::vector<int64_t> ple_layers;
    if (const json * pl = c.find("ple_layer_ids")) {
        for (const json & x : pl->a) ple_layers.push_back(x.i - 1);  // 1-based in the HF config
    }
    const std::vector<int64_t> emb_shape = shape_of(rec(E));
    const int64_t              n_vocab   = emb_shape.at(0);
    build_metadata(cfg_top, c, n_vocab, ple_layers, recr, ratios);

    // ---- tensors ------------------------------------------------------------------------------------------------
    token_embd(E, n_embd, n_vocab);
    matrix("output.weight", Hn);
    const int64_t hcd = n_embd * jint(c, "hc_count"), lr = jint(c, "hc_lowrank"), hcn = jint(c, "hc_count");
    auto hc_head = [&](const std::string & g, const std::string & hf) {
        norm1(g + "norm.weight", hf + "hc_norm.weight");
        matrix(g + "down.weight", hf + "input_mix_weight_down.weight");
        matrix(g + "up.weight", hf + "input_mix_weight_up.weight");
    };
    hc_head("output_hc_", root + "hyper_connection_mixer.");
    (void) lr;

    const std::vector<int64_t> vord      = vhead_order(nk, nv);
    const int64_t              qk_blocks = 2 * nk * hk / 128;  // in_proj_qkv: q and k blocks, then the value heads
    for (int64_t il = 0; il < n_layer + n_mtp; ++il) {
        const bool        mtp = il >= n_layer;
        const std::string lp  = mtp ? "mtp.layers." + std::to_string(il - n_layer) + "." : P + std::to_string(il) + ".";
        const std::string g   = "blk." + std::to_string(il) + ".";
        const bool        lin = recr[(size_t) il] != 0;
        for (const char * which : {"attn", "ffn"}) {
            const std::string hf = lp + (std::string(which) == "attn" ? "attn_hyper_connection." : "mlp_hyper_connection.");
            const std::string gp = g + "hc_" + which + "_";
            norm1(gp + "norm.weight", hf + "hc_norm.weight");
            matrix(gp + "up.weight", hf + "input_mix_weight_up.weight");
            matrix(gp + "down.weight", hf + "input_mix_weight_down.weight");
            raw(gp + "inject.weight", hf + "block_inject_weight.weight", {hcd, hcn});
        }
        if (lin) {
            const std::string la = lp + "linear_attn.";
            std::vector<int64_t> qkv_rows;
            for (int64_t b = 0; b < qk_blocks; ++b) qkv_rows.push_back(b);
            for (int64_t h : vord) qkv_rows.push_back(qk_blocks + h);
            matrix(g + "attn_qkv.weight", la + "in_proj_qkv.weight", qkv_rows);
            matrix(g + "attn_gate.weight", la + "in_proj_z.weight", vord);
            matrix(g + "ssm_out.weight", la + "out_proj.weight", {}, vord);
            auto reorder_rows = [&](const std::string & hfn, int64_t rowlen) {
                const std::vector<float> v = values(hfn);
                std::vector<float>       o(v.size());
                for (size_t h = 0; h < vord.size(); ++h) {
                    std::copy(v.begin() + (int64_t) vord[h] * rowlen, v.begin() + ((int64_t) vord[h] + 1) * rowlen,
                              o.begin() + (int64_t) h * rowlen);
                }
                return o;
            };
            f32(g + "ssm_beta.weight", {n_embd, nv}, reorder_rows(la + "in_proj_b.weight", n_embd));
            f32(g + "ssm_alpha.weight", {n_embd, nv}, reorder_rows(la + "in_proj_a.weight", n_embd));
            std::vector<float> a = reorder_rows(la + "A_log", 1);
            for (float & x : a) x = -std::exp(x);  // in FP32, as the model
            f32(g + "ssm_a", {nv}, a);
            f32(g + "ssm_dt.bias", {nv}, reorder_rows(la + "dt_bias", 1));
            {
                const std::vector<float> w   = values(la + "conv1d.weight");  // [channels, 1, kernel]
                const int64_t            ker = jint(c, "linear_conv_kernel_dim");
                const int64_t            ch  = (int64_t) w.size() / ker;
                const int64_t            qk  = 2 * nk * hk;
                std::vector<float>       o(w.size());
                std::copy(w.begin(), w.begin() + qk * ker, o.begin());
                for (size_t h = 0; h < vord.size(); ++h) {
                    std::copy(w.begin() + (qk + (int64_t) vord[h] * hv) * ker,
                              w.begin() + (qk + ((int64_t) vord[h] + 1) * hv) * ker, o.begin() + (qk + (int64_t) h * hv) * ker);
                }
                f32(g + "ssm_conv1d.weight", {ker, ch}, o);
            }
            f32(g + "ssm_norm.weight", {hv}, values(la + "norm.weight"));
        } else {
            const std::string sa = lp + "self_attn.";
            matrix(g + "attn_q.weight", sa + "q_proj.weight");
            matrix(g + "attn_k.weight", sa + "k_proj.weight");
            matrix(g + "attn_v.weight", sa + "v_proj.weight");
            matrix(g + "attn_output.weight", sa + "o_proj.weight");
            norm1(g + "attn_q_norm.weight", sa + "q_norm.weight");
            norm1(g + "attn_k_norm.weight", sa + "k_norm.weight");
            const int64_t qb = idx_nh * idx_hd / 128, kb = idx_hd / 128;
            if (idx_nh * idx_hd % 128 != 0 || idx_hd % 128 != 0) {
                throw error("FITQ: the indexer's q / k split is not a whole number of 128 blocks");
            }
            std::vector<int64_t> qo, ko;
            for (int64_t b = 0; b < qb; ++b) qo.push_back(b);
            for (int64_t b = 0; b < kb; ++b) ko.push_back(qb + b);
            matrix(g + "indexer.q_proj.weight", sa + "indexer.index_qk_proj.weight", qo);
            matrix(g + "indexer.k_proj.weight", sa + "indexer.index_qk_proj.weight", ko);
            norm1(g + "indexer.q_norm.weight", sa + "indexer.q_layernorm.weight");
            norm1(g + "indexer.k_norm.weight", sa + "indexer.k_layernorm.weight");
        }
        // MoE
        raw(g + "ffn_gate_inp.weight", lp + "mlp.gate.weight", {n_embd, n_exp});
        raw(g + "ffn_gate_inp_shexp.weight", lp + "mlp.shared_expert_gate.weight", {n_embd});
        matrix(g + "ffn_gate_shexp.weight", lp + "mlp.shared_expert.gate_proj.weight");
        matrix(g + "ffn_up_shexp.weight", lp + "mlp.shared_expert.up_proj.weight");
        matrix(g + "ffn_down_shexp.weight", lp + "mlp.shared_expert.down_proj.weight");
        experts(g + "ffn_gate_up_exps.weight", lp + X + ".", "gate_up", n_exp);
        experts(g + "ffn_down_exps.weight", lp + X + ".", "down", n_exp);
        // PLE
        if (std::find(ple_layers.begin(), ple_layers.end(), il) != ple_layers.end()) {
            const std::string          pp = lp + "ple.";
            const std::vector<int64_t> ks = shape_of(rec(pp + "key_proj.weight"));
            matrix(g + "ple_key.weight", pp + "key_proj.weight");
            matrix(g + "ple_value.weight", pp + "value_proj.weight");
            norm1(g + "ple_norm_key.weight", pp + "norm_key.weight");
            norm1(g + "ple_norm_query.weight", pp + "norm_query.weight");
            norm1(g + "ple_norm_conv.weight", pp + "norm_conv.weight");
            const std::vector<int64_t> cv = shape_of(rec(pp + "conv1d.weight"));  // [channels, 1, kernel]
            raw(g + "ple_conv1d.weight", pp + "conv1d.weight", {cv.back(), cv[0]});
            (void) ks;
        }
        if (mtp) {
            norm1(g + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight");
            norm1(g + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight");
            hc_head(g + "nextn.hc_head_", "mtp.hyper_connection_mixer.");
            matrix(g + "nextn.eh_proj_embd.weight", "mtp.fc_embedding.weight");
            matrix(g + "nextn.eh_proj_hidden.weight", "mtp.fc_hidden.weight");
        }
    }

    fitq_model m;
    m.dir        = dir_;
    m.path       = path_;
    m.kvs        = std::move(kvs_);
    m.tensors    = std::move(tensors_);
    m.notes      = std::move(notes_);
    m.file_bytes = store_->map->size();
    m.data_bytes = data_bytes_;
    m.keep       = store_;
    return m;
}

void builder::build_metadata(const json & cfg_top, const json & c, int64_t n_vocab,
                             const std::vector<int64_t> & ple_layers, const std::vector<uint8_t> & recr,
                             const std::vector<int32_t> & ratios) {
    const std::string A        = "qwen4exp.";
    const int64_t     n_layer  = jint(c, "num_hidden_layers");
    const int64_t     n_mtp    = jint_or(c, "mtp_num_hidden_layers", 0);
    const int64_t     head_dim = jint(c, "head_dim");
    const json *      rp       = c.find("rope_parameters");
    const json &      rpar     = rp ? *rp : c;
    const double      theta    = jnum(rpar, "rope_theta", jnum(c, "rope_theta", 10000.0));
    const double      prf      = jnum(rpar, "partial_rotary_factor", jnum(c, "partial_rotary_factor", 0.25));
    std::vector<int32_t> sections = {11, 11, 10, 0};  // the converter's default (_Qwen35MRopeMixin)
    if (const json * ms = rpar.find("mrope_section"); ms && !ms->a.empty()) {
        sections.assign(4, 0);
        for (size_t i = 0; i < ms->a.size() && i < 4; ++i) sections[i] = (int32_t) ms->a[i].i;
    }

    kv_str("general.architecture", "qwen4exp");
    std::string name = dir_;
    while (!name.empty() && (name.back() == '/' || name.back() == '\\')) name.pop_back();
    if (const size_t cut = name.find_last_of("/\\"); cut != std::string::npos) name = name.substr(cut + 1);
    kv_str("general.name", name);
    kv_str("general.quantized_by", "FITQ");
    kv_u32(A + "block_count", (uint64_t) (n_layer + n_mtp));
    kv_u32(A + "context_length", (uint64_t) jint(c, "max_position_embeddings"));
    kv_u32(A + "embedding_length", (uint64_t) jint(c, "hidden_size"));
    kv_u32(A + "attention.head_count", (uint64_t) jint(c, "num_attention_heads"));
    kv_u32(A + "attention.head_count_kv", (uint64_t) jint(c, "num_key_value_heads"));
    kv_arr(A + "rope.dimension_sections", gv::i32, sections);
    kv_f32(A + "rope.freq_base", theta);
    kv_f32(A + "attention.layer_norm_rms_epsilon", jnum(c, "rms_norm_eps", 1e-6));
    kv_u32(A + "expert_count", (uint64_t) jint(c, "num_experts"));
    kv_u32(A + "expert_used_count", (uint64_t) jint(c, "num_experts_per_tok"));
    kv_u32(A + "attention.key_length", (uint64_t) head_dim);
    kv_u32(A + "attention.value_length", (uint64_t) head_dim);
    kv_u32(A + "expert_feed_forward_length", (uint64_t) jint(c, "moe_intermediate_size"));
    kv_u32(A + "expert_shared_feed_forward_length", (uint64_t) jint(c, "shared_expert_intermediate_size"));
    kv_u32(A + "nextn_predict_layers", (uint64_t) n_mtp);
    kv_u32(A + "ssm.conv_kernel", (uint64_t) jint(c, "linear_conv_kernel_dim"));
    kv_u32(A + "ssm.state_size", (uint64_t) jint(c, "linear_key_head_dim"));
    kv_u32(A + "ssm.group_count", (uint64_t) jint(c, "linear_num_key_heads"));
    kv_u32(A + "ssm.time_step_rank", (uint64_t) jint(c, "linear_num_value_heads"));
    kv_u32(A + "ssm.inner_size", (uint64_t) (jint(c, "linear_value_head_dim") * jint(c, "linear_num_value_heads")));
    kv_arr(A + "attention.recurrent_layers", gv::boolean, recr);
    kv_u32(A + "full_attention_interval", (uint64_t) jint_or(c, "full_attention_interval", 4));
    kv_u32(A + "rope.dimension_count", (uint64_t) (int64_t) ((double) head_dim * prf));
    kv_u32(A + "hyper_connection.count", (uint64_t) jint(c, "hc_count"));
    kv_u32(A + "hyper_connection.low_rank", (uint64_t) jint(c, "hc_lowrank"));
    kv_u32(A + "attention.indexer.head_count", (uint64_t) jint(c, "indexer_n_heads"));
    kv_u32(A + "attention.indexer.key_length", (uint64_t) jint(c, "indexer_head_dim"));
    kv_u32(A + "attention.indexer.top_k", (uint64_t) jint(c, "indexer_budget"));
    kv_arr(A + "attention.compress_ratios", gv::i32, ratios);

    // ---- PLE: the n-gram table and its constants ---------------------------------------------------------------
    if (!ple_layers.empty()) {
        const std::string pre = hdr_.at("meta").at("names").at("layers").s + std::to_string(ple_layers[0]) +
                                ".ple.ple_embedding.";
        std::vector<uint32_t> pl32;
        for (int64_t l : ple_layers) pl32.push_back((uint32_t) l);
        kv_arr(A + "ple.layers", gv::u32, pl32);
        kv_u32(A + "ple.ngram_size", (uint64_t) jint(c, "ngram_size"));
        kv_u32(A + "ple.heads_per_ngram", (uint64_t) jint(c, "heads_per_ngram"));
        kv_u32(A + "ple.conv_kernel", (uint64_t) jint(c, "ple_conv_kernel_size"));
        int64_t eos = 0;
        if (const json * e = c.find("eos_token_id")) {
            eos = e->kind == json::arr_v ? e->a.back().i : e->i;  // the converter: the last of a list
        }
        kv_u32(A + "ple.eos_token_id", (uint64_t) eos);
        if (const json * img = cfg_top.find("image_token_id")) {
            kv_u32(A + "ple.image_token_id", (uint64_t) img->i);
        }
        int64_t dim = 0;
        ngram_table(pre + "ngram_embedding.", &dim);
        kv_u32(A + "embedding_length_per_layer_input", (uint64_t) dim);
        kv_arr(A + "ple.layer_multipliers", gv::u64, ints(pre + "layer_multipliers"));
        std::vector<uint32_t> o32, v32;
        for (uint64_t x : ints(pre + "ngram_heads_offsets")) o32.push_back((uint32_t) x);
        for (uint64_t x : ints(pre + "ngram_heads_vocab_sizes")) v32.push_back((uint32_t) x);
        kv_arr(A + "ple.head_offsets", gv::u32, o32);
        kv_arr(A + "ple.head_vocab_sizes", gv::u32, v32);
    }

    // ---- tokenizer ----------------------------------------------------------------------------------------------
    const json               tj = parse_file(join(dir_, "tokenizer.json"));
    std::vector<std::string> toks((size_t) n_vocab);
    std::vector<int32_t>     types((size_t) n_vocab, 0);
    std::map<std::string, int64_t> id_of;
    for (const auto & kvp : tj.at("model").at("vocab").o) {
        const int64_t id = kvp.second.i;
        if (id >= 0 && id < n_vocab) {
            toks[(size_t) id]  = kvp.first;
            types[(size_t) id] = 1;
            id_of[kvp.first]   = id;
        }
    }
    if (const json * at = tj.find("added_tokens")) {
        for (const json & a : at->a) {
            const int64_t id = a.at("id").i;
            if (id < 0 || id >= n_vocab) continue;
            const std::string & s  = a.at("content").s;
            const json *        sp = a.find("special");
            toks[(size_t) id]      = s;
            types[(size_t) id]     = ((sp && sp->b) || looks_special(s)) ? 3 : 4;
            id_of[s]               = id;
        }
    }
    for (int64_t i = 0; i < n_vocab; ++i) {
        if (types[(size_t) i] == 0) {
            toks[(size_t) i]  = "[PAD" + std::to_string(i) + "]";
            types[(size_t) i] = 5;
        }
    }
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_str("tokenizer.ggml.pre", "qwen4");
    kv_strs("tokenizer.ggml.tokens", std::move(toks));
    kv_arr("tokenizer.ggml.token_type", gv::i32, types);
    const std::string tcp = join(dir_, "tokenizer_config.json");
    if (file_exists(tcp)) {
        const json tcj = parse_file(tcp);
        auto       tok = [&](const char * key) -> int64_t {
            const json * v = tcj.find(key);
            if (!v) return -1;
            const std::string s = v->kind == json::str_v ? v->s : (v->find("content") ? v->at("content").s : "");
            auto it = id_of.find(s);
            return it == id_of.end() ? -1 : it->second;
        };
        if (const int64_t e = tok("eos_token"); e >= 0) kv_u32("tokenizer.ggml.eos_token_id", (uint64_t) e);
        if (const int64_t p = tok("pad_token"); p >= 0) kv_u32("tokenizer.ggml.padding_token_id", (uint64_t) p);
    }
    kv_bool("tokenizer.ggml.add_bos_token", false);
    kv_bool("tokenizer.ggml.add_eos_token", false);
    const std::string tpl = join(dir_, "chat_template.jinja");
    if (file_exists(tpl)) {
        kv_str("tokenizer.chat_template", read_text(tpl));
    }
}

}  // namespace

std::string fitq_file_of(const std::string & path) {
    std::string dir;
    try {
        if (ends_with(path, ".fitq")) {
            return file_exists(path) ? path : std::string();
        }
        dir = folder_of(path);
    } catch (...) {
        return std::string();
    }
    std::string found;
    for (const std::string & n : list_files(dir)) {
        if (ends_with(n, ".fitq")) {
            if (!found.empty()) {
                throw error("FITQ: " + dir + " holds two .fitq files (" + found + ", " + n + "): which is the model "
                            "is ambiguous");
            }
            found = n;
        }
    }
    return found.empty() ? std::string() : join(dir, found);
}

bool is_fitq_model(const std::string & path) {
    try {
        return !fitq_file_of(path).empty();
    } catch (...) {
        return true;  // two .fitq files: opening it reports the ambiguity
    }
}

fitq_model fitq_read_dir(const std::string & path) {
    builder b(path);
    return b.build();
}

}  // namespace q4
