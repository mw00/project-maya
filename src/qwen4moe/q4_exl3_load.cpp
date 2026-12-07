// Project Maya - qwen4moe
//
// q4_exl3_load.cpp - an EXL3 model directory (exllamav3's safetensors) read as the qwen4exp GGUF it stands for
// (q4_exl3.h, docs/qwen4moe/EXL3.md 5). The metadata is what llama.cpp's converter writes for the same model
// (ref/llama.cpp-qwen4/conversion/qwen4exp.py and qwen.py at c1ba741d), from config.json, tokenizer.json,
// tokenizer_config.json and the n-gram table's own constants. The tensors keep their GGUF names and layouts:
//  - unquantized ones the converter copies as they are point into the mapped files (F16, BF16, F32);
//  - the ones it changes (norms + 1, -exp(A_log), the value-head reorder of the gated DeltaNet's small tensors,
//    squeezed convolutions) are converted to F32;
//  - EXL3 matrices are T_EXL3_BASE + K tensors with their suh / svh (q4_exl3.h). The converter's reorders of them
//    (the value heads of in_proj_qkv / in_proj_z rows and of out_proj's inputs) and its split of the indexer's
//    index_qk_proj move whole blocks of 128, the Hadamard transform's blocks, so they are made here by moving tiles
//    and suh / svh segments: the matrix computes exactly what the reordered one would. Routed experts are stacked
//    into one tensor a layer (the files keep one tensor an expert).
//  - the MTP block's eh_proj, two EXL3 matrices whose outputs add (fc_embedding(e) + fc_hidden(h)), is two tensors:
//    nextn.eh_proj_embd and nextn.eh_proj_hidden (q4_model.h).

#include "q4_check.h"
#include "q4_exl3.h"
#include "q4_os.h"
#include "q4_quant.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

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

std::string dir_of_config(const std::string & path) {
    const size_t n = path.size();
    const std::string tail = "config.json";
    if (n >= tail.size() && path.compare(n - tail.size(), tail.size(), tail) == 0 && !file_exists(join(path, tail))) {
        const size_t cut = path.find_last_of("/\\");
        return cut == std::string::npos ? std::string(".") : path.substr(0, cut);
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

// one tensor of a safetensors file
struct st_tensor {
    const uint8_t *      p = nullptr;
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             nbytes = 0;
    uint32_t             file_idx = 0;
    uint64_t             file_off = 0;
    int64_t              numel() const {
        int64_t n = 1;
        for (int64_t d : shape) {
            n *= d;
        }
        return n;
    }
};

// what the tensors point into: kept alive by the gguf_model_file
struct exl3_store {
    std::vector<std::unique_ptr<os::mapped_file>> maps;
    std::vector<os::host_buffer>                  bufs;
    std::vector<std::unique_ptr<exl3_side>>       sides;
};

uint32_t dtype_type(const std::string & dt) {
    if (dt == "F16") return T_F16;
    if (dt == "BF16") return T_BF16;
    if (dt == "F32") return T_F32;
    return UINT32_MAX;
}

float value_at(const st_tensor & t, int64_t i) {
    if (t.dtype == "F16") {
        uint16_t h;
        std::memcpy(&h, t.p + 2 * i, 2);
        return fp16_to_fp32(h);
    }
    if (t.dtype == "BF16") {
        uint16_t h;
        std::memcpy(&h, t.p + 2 * i, 2);
        return bf16_to_fp32(h);
    }
    if (t.dtype == "F32") {
        float f;
        std::memcpy(&f, t.p + 4 * i, 4);
        return f;
    }
    throw error("EXL3: a tensor of type " + t.dtype + " where a float tensor was expected");
}

// the converter's "does the token look special" (gguf-py: a control token although not marked special)
bool looks_special(const std::string & s) {
    auto ends   = [&](const std::string & e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; };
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

class builder {
  public:
    explicit builder(const std::string & dir) : dir_(dir), store_(std::make_shared<exl3_store>()) {}

    // ---- inputs ---------------------------------------------------------------------------------------------------

    void map_files() {
        for (const std::string & name : list_files(dir_)) {
            const size_t n = name.size();
            if (n < 12 || name.compare(n - 12, 12, ".safetensors") != 0) {
                continue;
            }
            const std::string path = join(dir_, name);
            std::unique_ptr<os::mapped_file> mf;
            try {
                mf.reset(new os::mapped_file(path, os::access_hint::random));
            } catch (const std::exception & e) {
                throw error(std::string("EXL3: ") + e.what());
            }
            const uint8_t * base = mf->data();
            const uint64_t  size = mf->size();
            if (size < 8) {
                throw error("EXL3: " + path + " is not a safetensors file (too short)");
            }
            uint64_t hl;
            std::memcpy(&hl, base, 8);
            if (hl > size - 8 || hl > (UINT64_C(1) << 31)) {
                throw error("EXL3: " + path + " has a header length past its end");
            }
            json h;
            try {
                h = check::parse_json(std::string((const char *) base + 8, (size_t) hl));
            } catch (const std::exception & e) {
                throw error("EXL3: " + path + ": " + e.what());
            }
            const uint64_t data0 = 8 + hl;
            for (const auto & kv : h.o) {
                if (kv.first == "__metadata__") {
                    if (name == "ngram_embedding.safetensors") {
                        ngram_meta_ = kv.second;
                    }
                    continue;
                }
                const json & v = kv.second;
                st_tensor    t;
                t.dtype = v.at("dtype").s;
                for (const json & d : v.at("shape").a) {
                    t.shape.push_back(d.i);
                }
                const json & off = v.at("data_offsets");
                if (off.a.size() != 2 || off.a[0].i < 0 || off.a[1].i < off.a[0].i ||
                    (uint64_t) off.a[1].i > size - data0) {
                    throw error("EXL3: " + path + ": tensor " + kv.first + " lies outside the file");
                }
                t.p        = base + data0 + (uint64_t) off.a[0].i;
                t.nbytes   = (uint64_t) (off.a[1].i - off.a[0].i);
                t.file_idx = (uint32_t) store_->maps.size();
                t.file_off = data0 + (uint64_t) off.a[0].i;
                if (!st_.emplace(kv.first, t).second) {
                    throw error("EXL3: tensor " + kv.first + " is in two files of " + dir_);
                }
            }
            file_bytes_ += size;
            store_->maps.push_back(std::move(mf));
        }
        if (st_.empty()) {
            throw error("EXL3: " + dir_ + " has no .safetensors files");
        }
    }

    const st_tensor & st(const std::string & name) const {
        auto it = st_.find(name);
        if (it == st_.end()) {
            throw error("EXL3: " + dir_ + " lacks the tensor " + name);
        }
        return it->second;
    }
    bool has(const std::string & name) const { return st_.count(name) != 0; }

    // ---- metadata -------------------------------------------------------------------------------------------------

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

    // ---- tensors --------------------------------------------------------------------------------------------------

    void add(const std::string & name, std::vector<int64_t> ne, uint32_t type, const uint8_t * data, uint64_t nbytes,
             const exl3_side * x3 = nullptr) {
        gguf_tensor t;
        t.name   = name;
        t.n_dims = (uint32_t) ne.size();
        for (size_t i = 0; i < ne.size() && i < 4; ++i) {
            t.ne[i] = ne[i];
        }
        t.type   = type;
        t.data   = data;
        t.nbytes = nbytes;
        t.x3     = x3;
        t.part   = 0;
        if (!index_.emplace(name, tensors_.size()).second) {
            throw error("EXL3: tensor " + name + " added twice");
        }
        data_bytes_ += nbytes;
        tensors_.push_back(std::move(t));
    }

    uint8_t * buffer(uint64_t bytes) {
        store_->bufs.emplace_back((size_t) std::max<uint64_t>(bytes, 1));
        return static_cast<uint8_t *>(store_->bufs.back().data());
    }

    // an unquantized tensor as it is: ne is the GGUF shape (the safetensors shape reversed, squeezed by the caller)
    void raw(const std::string & gname, const std::string & hf, std::vector<int64_t> ne) {
        const st_tensor & t  = st(hf);
        const uint32_t    ty = dtype_type(t.dtype);
        if (ty == UINT32_MAX) {
            throw error("EXL3: tensor " + hf + " has type " + t.dtype + "; F16, BF16 or F32 was expected");
        }
        int64_t n = 1;
        for (int64_t d : ne) {
            n *= d;
        }
        if (n != t.numel()) {
            throw error("EXL3: tensor " + hf + " has " + std::to_string(t.numel()) + " values, " +
                        std::to_string(n) + " were expected for " + gname);
        }
        add(gname, std::move(ne), ty, t.p, t.nbytes);
    }

    // an F32 tensor computed here
    void f32(const std::string & gname, std::vector<int64_t> ne, const std::vector<float> & v) {
        uint8_t * p = buffer(v.size() * 4);
        std::memcpy(p, v.data(), v.size() * 4);
        add(gname, std::move(ne), T_F32, p, v.size() * 4);
    }

    std::vector<float> values(const std::string & hf) const {
        const st_tensor &  t = st(hf);
        std::vector<float> v((size_t) t.numel());
        for (int64_t i = 0; i < t.numel(); ++i) {
            v[(size_t) i] = value_at(t, i);
        }
        return v;
    }

    // norms the converter adds 1 to
    void norm1(const std::string & gname, const std::string & hf) {
        std::vector<float> v = values(hf);
        for (float & x : v) {
            x += 1.0f;
        }
        f32(gname, {(int64_t) v.size()}, v);
    }

    // ---- EXL3 matrices --------------------------------------------------------------------------------------------

    struct exl3_src {
        const st_tensor *tr, *suh, *svh;
        int              K, cb;
        int64_t          n_in, n_out;
    };

    exl3_src exl3_of(const std::string & prefix) const {
        exl3_src s;
        s.tr  = &st(prefix + ".trellis");
        s.suh = &st(prefix + ".suh");
        s.svh = &st(prefix + ".svh");
        if (s.tr->dtype != "I16" || s.tr->shape.size() != 3 || s.suh->dtype != "F16" || s.svh->dtype != "F16") {
            throw error("EXL3: " + prefix + " is not an EXL3 matrix (trellis I16 [k/16, n/16, 16K], suh / svh F16)");
        }
        if (s.tr->shape[2] % 16 != 0 || s.tr->shape[2] / 16 < 1 || s.tr->shape[2] / 16 > 8) {
            throw error("EXL3: " + prefix + " has " + std::to_string(s.tr->shape[2]) + " words a tile: only whole "
                        "bitrates of 1 to 8 bits are read (not exllamav3's half-integer ones)");
        }
        if (has(prefix + ".su") || has(prefix + ".sv")) {
            throw error("EXL3: " + prefix + " stores packed sign vectors (su / sv): this reader takes suh / svh");
        }
        s.K     = (int) (s.tr->shape[2] / 16);
        s.cb    = has(prefix + ".mul1") ? 2 : has(prefix + ".mcg") ? 1 : 0;
        s.n_in  = s.tr->shape[0] * 16;
        s.n_out = s.tr->shape[1] * 16;
        if (s.n_in % 128 != 0 || s.n_out % 128 != 0 || s.suh->numel() != s.n_in || s.svh->numel() != s.n_out) {
            throw error("EXL3: " + prefix + ": the sizes do not fit (" + std::to_string(s.n_in) + " x " +
                        std::to_string(s.n_out) + ")");
        }
        if (s.tr->nbytes != exl3_slice_bytes(s.K, s.n_in, s.n_out)) {
            throw error("EXL3: " + prefix + ": the trellis has " + std::to_string(s.tr->nbytes) + " bytes");
        }
        return s;
    }

    exl3_side * side(int K, int cb, const uint16_t * suh, const uint16_t * svh) {
        store_->sides.emplace_back(new exl3_side());
        exl3_side * x = store_->sides.back().get();
        x->K          = K;
        x->cb         = cb;
        x->suh        = suh;
        x->svh        = svh;
        return x;
    }

    // a matrix as it is in the files
    void exl3(const std::string & gname, const std::string & prefix) {
        const exl3_src s = exl3_of(prefix);
        add(gname, {s.n_in, s.n_out}, T_EXL3_BASE + (uint32_t) s.K, s.tr->p, s.tr->nbytes,
            side(s.K, s.cb, (const uint16_t *) s.suh->p, (const uint16_t *) s.svh->p));
    }

    // a matrix with its blocks of 128 inputs and outputs taken in the order given (new block i = old block in[i]);
    // an empty list keeps that side as it is
    void exl3_blocks(const std::string & gname, const std::string & prefix, std::vector<int64_t> in_b,
                     std::vector<int64_t> out_b) {
        const exl3_src s = exl3_of(prefix);
        if (in_b.empty()) {
            for (int64_t i = 0; i < s.n_in / 128; ++i) in_b.push_back(i);
        }
        if (out_b.empty()) {
            for (int64_t i = 0; i < s.n_out / 128; ++i) out_b.push_back(i);
        }
        const int64_t  n_in = (int64_t) in_b.size() * 128, n_out = (int64_t) out_b.size() * 128;
        const int64_t  nt0 = s.n_out / 16, nt = n_out / 16;
        const uint64_t tb   = exl3_tile_bytes(s.K);
        uint8_t *      tr   = buffer(exl3_slice_bytes(s.K, n_in, n_out));
        uint16_t *     suh  = (uint16_t *) buffer((uint64_t) n_in * 2);
        uint16_t *     svh  = (uint16_t *) buffer((uint64_t) n_out * 2);
        for (int64_t ki = 0; ki < n_in / 16; ++ki) {
            const int64_t sk = in_b[(size_t) (ki / 8)] * 8 + ki % 8;
            for (int64_t ni = 0; ni < nt; ++ni) {
                const int64_t sn = out_b[(size_t) (ni / 8)] * 8 + ni % 8;
                std::memcpy(tr + ((uint64_t) ki * (uint64_t) nt + (uint64_t) ni) * tb,
                            s.tr->p + ((uint64_t) sk * (uint64_t) nt0 + (uint64_t) sn) * tb, (size_t) tb);
            }
        }
        for (size_t b = 0; b < in_b.size(); ++b) {
            std::memcpy(suh + b * 128, s.suh->p + (uint64_t) in_b[b] * 256, 256);
        }
        for (size_t b = 0; b < out_b.size(); ++b) {
            std::memcpy(svh + b * 128, s.svh->p + (uint64_t) out_b[b] * 256, 256);
        }
        add(gname, {n_in, n_out}, T_EXL3_BASE + (uint32_t) s.K, tr, exl3_slice_bytes(s.K, n_in, n_out),
            side(s.K, s.cb, suh, svh));
    }

    // routed experts: one tensor a layer and projection, the experts' trellises back to back (filled later, threaded)
    struct stack_job {
        std::vector<const st_tensor *> tr, suh, svh;
        uint8_t *                      dst_tr;
        uint16_t *                     dst_suh;
        uint16_t *                     dst_svh;
        int64_t                        n_in, n_out;
    };
    void exl3_experts(const std::string & gname, const std::string & fmt_prefix, int64_t n_expert) {
        stack_job j;
        int       K = 0, cb = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            std::string p = fmt_prefix;
            p.replace(p.find("{}"), 2, std::to_string(e));
            const exl3_src s = exl3_of(p);
            if (e == 0) {
                K = s.K, cb = s.cb, j.n_in = s.n_in, j.n_out = s.n_out;
            } else if (s.K != K || s.cb != cb || s.n_in != j.n_in || s.n_out != j.n_out) {
                throw error("EXL3: expert " + p + " differs from expert 0 of its layer (bits, codebook or sizes): "
                            "this reader stacks a layer's experts as one tensor");
            }
            j.tr.push_back(s.tr);
            j.suh.push_back(s.suh);
            j.svh.push_back(s.svh);
        }
        const uint64_t sb = exl3_slice_bytes(K, j.n_in, j.n_out);
        j.dst_tr          = buffer(sb * (uint64_t) n_expert);
        j.dst_suh         = (uint16_t *) buffer((uint64_t) n_expert * (uint64_t) j.n_in * 2);
        j.dst_svh         = (uint16_t *) buffer((uint64_t) n_expert * (uint64_t) j.n_out * 2);
        exl3_side * sd = const_cast<exl3_side *>(side(K, cb, j.dst_suh, j.dst_svh));
        sd->expert_part.reserve((size_t) n_expert);
        sd->expert_file_off.reserve((size_t) n_expert);
        for (const st_tensor * tr : j.tr) {
            sd->expert_part.push_back(tr->file_idx);
            sd->expert_file_off.push_back(tr->file_off);
        }
        add(gname, {j.n_in, j.n_out, n_expert}, T_EXL3_BASE + (uint32_t) K, j.dst_tr, sb * (uint64_t) n_expert, sd);
        jobs_.push_back(std::move(j));
    }

    void run_jobs() {
        // the experts are most of the model's bytes: copied by as many threads as there are jobs and cores
        std::atomic<size_t> next{0};
        std::string         failure;
        std::mutex          fm;
        const unsigned      n = std::max(1u, std::min<unsigned>(16, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (unsigned k = 0; k < n; ++k) {
            th.emplace_back([&] {
                for (;;) {
                    const size_t i = next.fetch_add(1);
                    if (i >= jobs_.size()) {
                        return;
                    }
                    try {
                        const stack_job & j  = jobs_[i];
                        const uint64_t    sb = j.tr[0]->nbytes;
                        for (size_t e = 0; e < j.tr.size(); ++e) {
                            std::memcpy(j.dst_tr + e * sb, j.tr[e]->p, (size_t) sb);
                            std::memcpy(j.dst_suh + e * (uint64_t) j.n_in, j.suh[e]->p, (size_t) j.n_in * 2);
                            std::memcpy(j.dst_svh + e * (uint64_t) j.n_out, j.svh[e]->p, (size_t) j.n_out * 2);
                        }
                    } catch (const std::exception & e) {
                        std::lock_guard<std::mutex> g(fm);
                        failure = e.what();
                    }
                }
            });
        }
        for (std::thread & t : th) {
            t.join();
        }
        if (!failure.empty()) {
            throw error("EXL3: stacking the experts: " + failure);
        }
        jobs_.clear();
    }

    // ---- the model ------------------------------------------------------------------------------------------------

    void build();

    std::string                       dir_;
    std::shared_ptr<exl3_store>       store_;
    std::map<std::string, st_tensor>  st_;
    json                              ngram_meta_;
    std::vector<gguf_kv>              kvs_;
    std::vector<gguf_tensor>          tensors_;
    std::map<std::string, size_t>     index_;
    std::vector<stack_job>            jobs_;
    uint64_t                          data_bytes_ = 0, file_bytes_ = 0;
};

// the value-head reorder (converter's _reorder_v_heads): new head (j, k) <- old head (k, j), for nv = nk * r heads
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

void builder::build() {
    const json cfg_top = parse_file(join(dir_, "config.json"));
    const json * tc    = cfg_top.find("text_config");
    const json & c     = tc ? *tc : cfg_top;
    const json * qc    = cfg_top.find("quantization_config");
    if (qc == nullptr || qc->find("quant_method") == nullptr || qc->at("quant_method").s != "exl3") {
        throw error("EXL3: " + dir_ + "/config.json has no quantization_config with quant_method \"exl3\"");
    }
    std::string mt = c.find("model_type") ? c.at("model_type").s : std::string();
    std::string arch_hf;
    if (const json * a = cfg_top.find("architectures"); a && !a->a.empty()) {
        arch_hf = a->a[0].s;
    }
    if (mt.rfind("qwen4", 0) != 0 && arch_hf.rfind("Qwen4", 0) != 0) {
        throw error("EXL3: " + dir_ + " is not a Qwen4 MoE model (model_type \"" + mt + "\", architecture \"" +
                    arch_hf + "\"): maya-qwen4moe reads Qwen4MoeForConditionalGeneration EXL3 quants");
    }

    map_files();

    const std::string A = "qwen4exp.";
    const std::string P = "model.language_model.";
    const int64_t n_layer = jint(c, "num_hidden_layers");
    const int64_t n_mtp   = jint_or(c, "mtp_num_hidden_layers", 0);
    const int64_t n_embd  = jint(c, "hidden_size");
    const int64_t n_exp   = jint(c, "num_experts");
    const int64_t nk      = jint(c, "linear_num_key_heads");
    const int64_t nv      = jint(c, "linear_num_value_heads");
    const int64_t hk      = jint(c, "linear_key_head_dim");
    const int64_t hv      = jint(c, "linear_value_head_dim");
    const int64_t head_dim = jint(c, "head_dim");
    const int64_t ratio   = jint(c, "indexer_compress_ratio");
    const int64_t idx_nh  = jint(c, "indexer_n_heads");
    const int64_t idx_hd  = jint(c, "indexer_head_dim");
    if (hv != 128 || hk % 128 != 0) {
        throw error("EXL3: the gated DeltaNet's head sizes (" + std::to_string(hk) + ", " + std::to_string(hv) +
                    ") are not the 128 the value-head reorder of EXL3 matrices needs");
    }
    std::vector<std::string> layer_types;
    if (const json * lt = c.find("layer_types")) {
        for (const json & x : lt->a) layer_types.push_back(x.s);
    }
    if ((int64_t) layer_types.size() != n_layer) {
        throw error("EXL3: config.json layer_types has " + std::to_string(layer_types.size()) + " entries for " +
                    std::to_string(n_layer) + " layers");
    }
    const json * rp     = c.find("rope_parameters");
    const json & rpar   = rp ? *rp : c;
    const double theta  = jnum(rpar, "rope_theta", jnum(c, "rope_theta", 10000.0));
    const double prf    = jnum(rpar, "partial_rotary_factor", jnum(c, "partial_rotary_factor", 0.25));
    std::vector<int32_t> sections = {11, 11, 10, 0};  // the converter's default (_Qwen35MRopeMixin)
    if (const json * ms = rpar.find("mrope_section"); ms && !ms->a.empty()) {
        sections.assign(4, 0);
        for (size_t i = 0; i < ms->a.size() && i < 4; ++i) sections[i] = (int32_t) ms->a[i].i;
    }

    // ---- general and architecture keys ----------------------------------------------------------------------------
    kv_str("general.architecture", "qwen4exp");
    std::string name = dir_;
    while (!name.empty() && (name.back() == '/' || name.back() == '\\')) name.pop_back();
    if (const size_t cut = name.find_last_of("/\\"); cut != std::string::npos) name = name.substr(cut + 1);
    kv_str("general.name", name);
    kv_str("general.quantized_by", "exllamav3 (EXL3)");
    kv_u32(A + "block_count", (uint64_t) (n_layer + n_mtp));
    kv_u32(A + "context_length", (uint64_t) jint(c, "max_position_embeddings"));
    kv_u32(A + "embedding_length", (uint64_t) n_embd);
    kv_u32(A + "attention.head_count", (uint64_t) jint(c, "num_attention_heads"));
    kv_u32(A + "attention.head_count_kv", (uint64_t) jint(c, "num_key_value_heads"));
    kv_arr(A + "rope.dimension_sections", gv::i32, sections);
    kv_f32(A + "rope.freq_base", theta);
    kv_f32(A + "attention.layer_norm_rms_epsilon", jnum(c, "rms_norm_eps", 1e-6));
    kv_u32(A + "expert_count", (uint64_t) n_exp);
    kv_u32(A + "expert_used_count", (uint64_t) jint(c, "num_experts_per_tok"));
    kv_u32(A + "attention.key_length", (uint64_t) head_dim);
    kv_u32(A + "attention.value_length", (uint64_t) head_dim);
    kv_u32(A + "expert_feed_forward_length", (uint64_t) jint(c, "moe_intermediate_size"));
    kv_u32(A + "expert_shared_feed_forward_length", (uint64_t) jint(c, "shared_expert_intermediate_size"));
    kv_u32(A + "nextn_predict_layers", (uint64_t) n_mtp);
    kv_u32(A + "ssm.conv_kernel", (uint64_t) jint(c, "linear_conv_kernel_dim"));
    kv_u32(A + "ssm.state_size", (uint64_t) hk);
    kv_u32(A + "ssm.group_count", (uint64_t) nk);
    kv_u32(A + "ssm.time_step_rank", (uint64_t) nv);
    kv_u32(A + "ssm.inner_size", (uint64_t) (hv * nv));
    std::vector<uint8_t> recr;
    std::vector<int32_t> ratios;
    for (int64_t i = 0; i < n_layer + n_mtp; ++i) {
        const bool lin = i < n_layer && layer_types[(size_t) i] == "linear_attention";
        recr.push_back(lin ? 1 : 0);
        ratios.push_back(lin ? 0 : (int32_t) ratio);
    }
    kv_arr(A + "attention.recurrent_layers", gv::boolean, recr);
    kv_u32(A + "full_attention_interval", (uint64_t) jint_or(c, "full_attention_interval", 4));
    kv_u32(A + "rope.dimension_count", (uint64_t) (int64_t) ((double) head_dim * prf));
    kv_u32(A + "hyper_connection.count", (uint64_t) jint(c, "hc_count"));
    kv_u32(A + "hyper_connection.low_rank", (uint64_t) jint(c, "hc_lowrank"));
    kv_u32(A + "attention.indexer.head_count", (uint64_t) idx_nh);
    kv_u32(A + "attention.indexer.key_length", (uint64_t) idx_hd);
    kv_u32(A + "attention.indexer.top_k", (uint64_t) jint(c, "indexer_budget"));
    kv_arr(A + "attention.compress_ratios", gv::i32, ratios);

    // ---- PLE (the n-gram table and its constants come from ngram_embedding.safetensors) ---------------------------
    std::vector<int64_t> ple_layers;
    if (const json * pl = c.find("ple_layer_ids")) {
        for (const json & x : pl->a) ple_layers.push_back(x.i - 1);  // 1-based in the HF config
    }
    std::string ple_pre;
    if (!ple_layers.empty()) {
        ple_pre = P + "layers." + std::to_string(ple_layers[0]) + ".ple.ple_embedding.ngram_embedding.";
        if (!has(ple_pre + "shard_0.trellis")) {
            throw error("EXL3: " + dir_ + " lacks its n-gram table (ngram_embedding.safetensors, " + ple_pre +
                        "shard_*.trellis)");
        }
        auto i64s = [&](const std::string & n) {
            const st_tensor &     t = st(ple_pre + n);
            std::vector<uint64_t> v((size_t) t.numel());
            std::memcpy(v.data(), t.p, v.size() * 8);
            return v;
        };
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
        const st_tensor & sh0 = st(ple_pre + "shard_0.trellis");
        int               K   = 4;
        if (const json * k = ngram_meta_.find("K")) K = std::atoi(k->s.c_str());
        if (const json * f = ngram_meta_.find("format"); !f || f->s != "exl3_ngram_trellis") {
            throw error("EXL3: ngram_embedding.safetensors is not in the exl3_ngram_trellis format");
        }
        if (const json * cbn = ngram_meta_.find("codebook"); cbn && cbn->s != "mul1") {
            throw error("EXL3: the n-gram table's codebook is \"" + cbn->s + "\"; mul1 was expected");
        }
        const int64_t words = sh0.shape[1];
        const int64_t dim   = (words - 1) * 16 / K;
        kv_u32(A + "embedding_length_per_layer_input", (uint64_t) dim);
        std::vector<uint64_t> mult = i64s("layer_multipliers"), offs = i64s("head_offsets"),
                              vocs = i64s("head_vocab_sizes");
        kv_arr(A + "ple.layer_multipliers", gv::u64, mult);
        std::vector<uint32_t> o32, v32;
        for (uint64_t x : offs) o32.push_back((uint32_t) x);
        for (uint64_t x : vocs) v32.push_back((uint32_t) x);
        kv_arr(A + "ple.head_offsets", gv::u32, o32);
        kv_arr(A + "ple.head_vocab_sizes", gv::u32, v32);
        // the shards are one table when they lie back to back in index order
        int64_t         rows = 0;
        const uint8_t * expect = sh0.p;
        for (int i = 0;; ++i) {
            const std::string n = ple_pre + "shard_" + std::to_string(i) + ".trellis";
            if (!has(n)) break;
            const st_tensor & s = st(n);
            if (s.p != expect || s.shape.size() != 2 || s.shape[1] != words) {
                throw error("EXL3: the n-gram table's shard " + std::to_string(i) + " does not follow shard " +
                            std::to_string(i - 1) + " in the file: this reader takes the table in place");
            }
            rows += s.shape[0];
            expect = s.p + s.nbytes;
        }
        exl3_side * x  = side(K, 2, nullptr, nullptr);
        x->head_bias   = (const uint16_t *) st(ple_pre + "head_bias").p;
        x->head_offsets = offs;
        add("per_layer_token_embd.weight", {dim, rows}, T_EXL3_RING + (uint32_t) K, sh0.p,
            (uint64_t) rows * (uint64_t) words * 2, x);
    }

    // ---- tokenizer ------------------------------------------------------------------------------------------------
    const st_tensor & emb    = st(P + "embed_tokens.weight");
    const int64_t     n_vocab = emb.shape[0];
    {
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
                const std::string & s = a.at("content").s;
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

    // ---- tensors --------------------------------------------------------------------------------------------------
    raw("token_embd.weight", P + "embed_tokens.weight", {n_embd, n_vocab});
    exl3("output.weight", "lm_head");
    const int64_t hcd = n_embd * jint(c, "hc_count"), lr = jint(c, "hc_lowrank"), hcn = jint(c, "hc_count");
    auto hc_head = [&](const std::string & g, const std::string & hf) {
        norm1(g + "norm.weight", hf + "hc_norm.weight");
        raw(g + "down.weight", hf + "input_mix_weight_down.weight", {hcd, lr});
        raw(g + "up.weight", hf + "input_mix_weight_up.weight", {lr, hcd});
    };
    hc_head("output_hc_", P + "hyper_connection_mixer.");

    const std::vector<int64_t> vord = vhead_order(nk, nv);
    const int64_t              qk_blocks = 2 * nk * hk / 128;  // in_proj_qkv: q and k blocks, then the value heads
    for (int64_t il = 0; il < n_layer + n_mtp; ++il) {
        const bool        mtp = il >= n_layer;
        const std::string lp  = mtp ? "mtp.layers." + std::to_string(il - n_layer) + "." : P + "layers." + std::to_string(il) + ".";
        const std::string g   = "blk." + std::to_string(il) + ".";
        const bool        lin = recr[(size_t) il] != 0;
        for (const char * part : {"attn", "ffn"}) {
            const std::string hf = lp + (std::string(part) == "attn" ? "attn_hyper_connection." : "mlp_hyper_connection.");
            const std::string gp = g + "hc_" + part + "_";
            norm1(gp + "norm.weight", hf + "hc_norm.weight");
            raw(gp + "up.weight", hf + "input_mix_weight_up.weight", {lr, hcd});
            raw(gp + "down.weight", hf + "input_mix_weight_down.weight", {hcd, lr});
            raw(gp + "inject.weight", hf + "block_inject_weight.weight", {hcd, hcn});
        }
        if (lin) {
            const std::string la = lp + "linear_attn.";
            std::vector<int64_t> qkv_out;
            for (int64_t b = 0; b < qk_blocks; ++b) qkv_out.push_back(b);
            for (int64_t h : vord) qkv_out.push_back(qk_blocks + h);
            exl3_blocks(g + "attn_qkv.weight", la + "in_proj_qkv", {}, qkv_out);
            exl3_blocks(g + "attn_gate.weight", la + "in_proj_z", {}, vord);
            exl3_blocks(g + "ssm_out.weight", la + "out_proj", vord, {});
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
            for (float & x : a) x = -std::exp(x);  // in FP32, as the model (the converter's is in the file's BF16)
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
            exl3(g + "attn_q.weight", sa + "q_proj");
            exl3(g + "attn_k.weight", sa + "k_proj");
            exl3(g + "attn_v.weight", sa + "v_proj");
            exl3(g + "attn_output.weight", sa + "o_proj");
            norm1(g + "attn_q_norm.weight", sa + "q_norm.weight");
            norm1(g + "attn_k_norm.weight", sa + "k_norm.weight");
            const int64_t qb = idx_nh * idx_hd / 128, kb = idx_hd / 128;
            if (idx_nh * idx_hd % 128 != 0 || idx_hd % 128 != 0) {
                throw error("EXL3: the indexer's q / k split is not a whole number of 128 blocks");
            }
            std::vector<int64_t> qo, ko;
            for (int64_t b = 0; b < qb; ++b) qo.push_back(b);
            for (int64_t b = 0; b < kb; ++b) ko.push_back(qb + b);
            exl3_blocks(g + "indexer.q_proj.weight", sa + "indexer.index_qk_proj", {}, qo);
            exl3_blocks(g + "indexer.k_proj.weight", sa + "indexer.index_qk_proj", {}, ko);
            norm1(g + "indexer.q_norm.weight", sa + "indexer.q_layernorm.weight");
            norm1(g + "indexer.k_norm.weight", sa + "indexer.k_layernorm.weight");
        }
        // MoE
        raw(g + "ffn_gate_inp.weight", lp + "mlp.gate.weight", {n_embd, n_exp});
        raw(g + "ffn_gate_inp_shexp.weight", lp + "mlp.shared_expert_gate.weight", {n_embd});
        exl3(g + "ffn_gate_shexp.weight", lp + "mlp.shared_expert.gate_proj");
        exl3(g + "ffn_up_shexp.weight", lp + "mlp.shared_expert.up_proj");
        exl3(g + "ffn_down_shexp.weight", lp + "mlp.shared_expert.down_proj");
        exl3_experts(g + "ffn_gate_exps.weight", lp + "mlp.experts.{}.gate_proj", n_exp);
        exl3_experts(g + "ffn_up_exps.weight", lp + "mlp.experts.{}.up_proj", n_exp);
        exl3_experts(g + "ffn_down_exps.weight", lp + "mlp.experts.{}.down_proj", n_exp);
        // PLE
        if (std::find(ple_layers.begin(), ple_layers.end(), il) != ple_layers.end()) {
            const std::string pp = lp + "ple.";
            const st_tensor & kp = st(pp + "key_proj.weight");
            raw(g + "ple_key.weight", pp + "key_proj.weight", {kp.shape[1], kp.shape[0]});
            raw(g + "ple_value.weight", pp + "value_proj.weight", {n_embd, n_embd});
            norm1(g + "ple_norm_key.weight", pp + "norm_key.weight");
            norm1(g + "ple_norm_query.weight", pp + "norm_query.weight");
            norm1(g + "ple_norm_conv.weight", pp + "norm_conv.weight");
            const st_tensor & cv = st(pp + "conv1d.weight");  // [channels, 1, kernel]
            raw(g + "ple_conv1d.weight", pp + "conv1d.weight", {cv.shape.back(), cv.shape[0]});
        }
        if (mtp) {
            norm1(g + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight");
            norm1(g + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight");
            hc_head(g + "nextn.hc_head_", "mtp.hyper_connection_mixer.");
            exl3(g + "nextn.eh_proj_embd.weight", "mtp.fc_embedding");
            exl3(g + "nextn.eh_proj_hidden.weight", "mtp.fc_hidden");
        }
    }
    run_jobs();
}

}  // namespace

bool is_exl3_model(const std::string & path) {
    try {
        const std::string dir = dir_of_config(path);
        const std::string cfg = join(dir, "config.json");
        if (!file_exists(cfg)) {
            return false;
        }
        const json   c  = check::parse_json(read_text(cfg));
        const json * qc = c.find("quantization_config");
        const json * qm = qc ? qc->find("quant_method") : nullptr;
        return qm != nullptr && qm->kind == json::str_v && qm->s == "exl3";
    } catch (...) {
        return false;
    }
}

exl3_model exl3_read_dir(const std::string & path) {
    const std::string dir = dir_of_config(path);
    builder           b(dir);
    b.build();
    exl3_model m;
    m.dir        = dir;
    m.file_bytes = b.file_bytes_;
    m.data_bytes = b.data_bytes_;
    for (size_t i = 0; i < b.store_->maps.size(); ++i) {
        m.paths.push_back(b.store_->maps[i]->path());
    }
    m.kvs     = std::move(b.kvs_);
    m.tensors = std::move(b.tensors_);
    m.notes.push_back("EXL3 model directory " + dir + ": " + std::to_string(b.store_->maps.size()) +
                      " safetensors files, read as a qwen4exp model (the routed experts stacked in RAM)");
    m.keep = b.store_;
    return m;
}

}  // namespace q4
