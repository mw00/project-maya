// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
//
// FITQ 1.0 -> gguf_model_file view loader for Qwen4 MoE checkpoints.
// Maps a FITQ 1.0 model folder (or .fitq file) onto the standard q4::gguf_model_file interface so
// q4::model, q4::ref_engine, the CPU lane, PLE cache, and future GPU backends read one unified view.

#include "q4_fitq.h"
#include "q4_check.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#if defined(__linux__)
#    include <fcntl.h>
#    include <unistd.h>
#    if defined(O_DIRECT)
#        define Q4F_DIRECT_IO 1
#    endif
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace q4 {

namespace {

// Direct (O_DIRECT) reads of a FITQ container part: the mapped file's page faults over NFS/FS-Cache are CPU-bound
// per 4 KiB page, while a direct read of the same bytes streams at wire speed. Falls back to the mapping if the
// platform, file or read does not support it.
bool direct_io_enabled() {
    const char * e = std::getenv("MAYA_Q4_O_DIRECT");
    if (e == nullptr || *e == '\0') {
        return true;
    }
    return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0 ||
             std::strcmp(e, "no") == 0);
}

struct direct_read_buf {
    uint8_t * p   = nullptr;
    size_t    cap = 0;
    direct_read_buf() = default;
    ~direct_read_buf() { std::free(p); }
    direct_read_buf(const direct_read_buf &)             = delete;
    direct_read_buf & operator=(const direct_read_buf &) = delete;
    bool              ensure(size_t n) {
        if (n <= cap) {
            return true;
        }
        std::free(p);
        p   = nullptr;
        cap = 0;
#if defined(Q4F_DIRECT_IO)
        void * q = nullptr;
        if (posix_memalign(&q, 4096, n) != 0) {
            return false;
        }
        p   = static_cast<uint8_t *>(q);
        cap = n;
        return true;
#else
        (void) n;
        return false;
#endif
    }
};

bool direct_read_span(int fd, uint64_t foff, size_t n, direct_read_buf & buf, const uint8_t *& out) {
#if defined(Q4F_DIRECT_IO)
    if (fd < 0 || n > (size_t) -1 - 16384u) {
        return false;
    }
    if (n == 0) {
        out = nullptr;
        return true;
    }
    if (!buf.ensure(n + 16384u)) {
        return false;
    }
    const size_t   a      = 4096;
    const uint64_t astart = foff & ~((uint64_t) a - 1);
    const size_t   prefix = (size_t) (foff - astart);
    const size_t   want   = prefix + n;
    const size_t   alen   = (want + a - 1) / a * a;
    if (alen > buf.cap) {
        return false;
    }
    size_t have = 0;
    while (have < alen) {
        const ssize_t r = ::pread(fd, buf.p + have, alen - have, (off_t) (astart + have));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            break;
        }
        have += (size_t) r;
        if (have % a != 0) {
            break;
        }
    }
    if (have < want) {
        return false;
    }
    out = buf.p + prefix;
    return true;
#else
    (void) fd;
    (void) foff;
    (void) n;
    (void) buf;
    (void) out;
    return false;
#endif
}

struct fitq_view_backing final : fitq_backing {
    std::unique_ptr<fitq_file>                         ff;
    std::deque<fitq_tensor_desc>                       tdescs;
    std::deque<fitq_table_desc>                        tabdescs;
    std::deque<std::vector<uint8_t>>                   bufs;
    std::deque<std::vector<int32_t>>                   maps;
};

#ifdef _WIN32
std::wstring widen_path(const std::string & path) {
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) {
        return {};
    }
    std::wstring w((size_t) wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wn);
    w.resize((size_t) wn - 1);
    return w;
}
#endif

bool read_whole_file(const std::string & path, std::string & out) {
    std::FILE * fp = nullptr;
#ifdef _WIN32
    const std::wstring wp = widen_path(path);
    fp                    = wp.empty() ? nullptr : _wfopen(wp.c_str(), L"rb");
#else
    fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) {
        return false;
    }
    out.clear();
    char buf[65536];
    for (;;) {
        const size_t nr = std::fread(buf, 1, sizeof(buf), fp);
        if (nr > 0) {
            out.append(buf, nr);
        }
        if (nr < sizeof(buf)) {
            break;
        }
    }
    std::fclose(fp);
    return true;
}

std::string join_path(const std::string & dir, const std::string & name) {
    if (dir.empty() || dir == ".") {
        return name;
    }
    const char b = dir.back();
    if (b == '/' || b == '\\') {
        return dir + name;
    }
    return dir + "/" + name;
}

std::string base_name(const std::string & path) {
#ifdef _WIN32
    const size_t p = path.find_last_of("/\\");
#else
    const size_t p = path.find_last_of('/');
#endif
    return p == std::string::npos ? path : path.substr(p + 1);
}

uint32_t exact_ggml_type(fitq_dtype dt, const std::string & ctx) {
    switch (dt) {
        case fitq_dtype::F32:     return T_F32;
        case fitq_dtype::F16:     return T_F16;
        case fitq_dtype::BF16:    return T_BF16;
        case fitq_dtype::I8:      return T_I8;
        case fitq_dtype::I16:     return T_I16;
        case fitq_dtype::I32:     return T_I32;
        case fitq_dtype::I64:     return T_I64;
        case fitq_dtype::F64:     return T_F64;
        case fitq_dtype::F8_E4M3: return T_F8_E4M3;
        default:
            throw error(ctx + ": unsupported exact dtype for Qwen4 tensor");
    }
}

// Converts an exact numeric tensor (F32 / BF16 / F16 / F64) into FP32 elements.
void exact_to_f32(const fitq_record & rec, std::vector<float> & out, const std::string & ctx) {
    const fitq_part * pt = rec.part("data");
    if (!pt) {
        throw error(ctx + ": exact tensor missing data part");
    }
    const size_t es  = fitq_dtype_size(rec.dtype);
    const size_t nel = (size_t) (pt->nbytes / es);
    out.resize(nel);
    const uint8_t * p = pt->ptr;
    switch (rec.dtype) {
        case fitq_dtype::F32:
            std::memcpy(out.data(), p, nel * 4);
            break;
        case fitq_dtype::BF16:
            for (size_t i = 0; i < nel; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                out[i] = bf16_to_fp32(h);
            }
            break;
        case fitq_dtype::F16:
            for (size_t i = 0; i < nel; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                out[i] = fp16_to_fp32(h);
            }
            break;
        case fitq_dtype::F64:
            for (size_t i = 0; i < nel; ++i) {
                double d;
                std::memcpy(&d, p + 8 * i, 8);
                out[i] = (float) d;
            }
            break;
        default:
            throw error(ctx + ": expected float exact dtype (F32/BF16/F16/F64)");
    }
}

void exact_to_u64_vec(const fitq_record & rec, std::vector<uint64_t> & out, const std::string & ctx) {
    const fitq_part * pt = rec.part("data");
    if (!pt || rec.dtype != fitq_dtype::I64) {
        throw error(ctx + ": expected I64 exact tensor");
    }
    const size_t n = (size_t) (pt->nbytes / 8);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t v = 0;
        std::memcpy(&v, pt->ptr + 8 * i, 8);
        if (v < 0) {
            throw error(ctx + ": negative integer in PLE constant tensor");
        }
        out[i] = (uint64_t) v;
    }
}

// GDN value-head reorder: GGUF value head j (0..Hv-1) belongs to key head (j % Hk),
// while HF stores value heads grouped by key head: h_hf(j) = (j % Hk) * (Hv / Hk) + (j / Hk).
inline int32_t gdn_gguf_to_hf_head(int32_t j_gguf, int32_t Hk, int32_t Hv) {
    const int32_t r = Hv / Hk;
    return (j_gguf % Hk) * r + (j_gguf / Hk);
}

inline int32_t gdn_hf_to_gguf_head(int32_t j_hf, int32_t Hk, int32_t Hv) {
    const int32_t r = Hv / Hk;
    return (j_hf % r) * Hk + (j_hf / r);
}

// Config JSON readers
uint32_t cfg_u32(const fitq_json & obj, const char * key, uint32_t def_val, bool required, const std::string & ctx) {
    const fitq_json * v = obj.get(key);
    if (!v || v->is_null()) {
        if (required) {
            throw error(ctx + ": missing config key \"" + key + "\"");
        }
        return def_val;
    }
    if (!v->is_int() || v->i < 0 || v->i > (int64_t) UINT32_MAX) {
        throw error(ctx + ": config key \"" + key + "\" must be a non-negative integer");
    }
    return (uint32_t) v->i;
}

float cfg_f32(const fitq_json & obj, const char * key, float def_val, bool required, const std::string & ctx) {
    const fitq_json * v = obj.get(key);
    if (!v || v->is_null()) {
        if (required) {
            throw error(ctx + ": missing config key \"" + key + "\"");
        }
        return def_val;
    }
    if (!v->is_number()) {
        throw error(ctx + ": config key \"" + key + "\" must be numeric");
    }
    return (float) v->as_double();
}

}  // namespace

struct fitq_view_builder {
    gguf_model_file &                                                   m;
    fitq_view_backing &                                                 bk;
    const fitq_file &                                                   ff;
    std::function<bool(const std::string & filename, std::string & out)> read_sibling;

    static std::unique_ptr<gguf_model_file> build(
        std::unique_ptr<fitq_file> ff,
        const std::function<bool(const std::string & filename, std::string & out)> & read_sibling);

    void add_kv_str(const std::string & key, const std::string & val) {
        gguf_kv kv;
        kv.key  = key;
        kv.type = gv::str;
        kv.s    = val;
        put_kv(std::move(kv));
    }

    void add_kv_u32(const std::string & key, uint32_t val) {
        gguf_kv kv;
        kv.key  = key;
        kv.type = gv::u32;
        kv.u    = val;
        put_kv(std::move(kv));
    }

    void add_kv_bool(const std::string & key, bool val) {
        gguf_kv kv;
        kv.key  = key;
        kv.type = gv::boolean;
        kv.u    = val ? 1u : 0u;
        put_kv(std::move(kv));
    }

    void add_kv_f32(const std::string & key, float val) {
        gguf_kv kv;
        kv.key  = key;
        kv.type = gv::f32;
        kv.f    = (double) val;
        put_kv(std::move(kv));
    }

    void add_kv_u32_arr(const std::string & key, const std::vector<uint32_t> & vals) {
        gguf_kv kv;
        kv.key      = key;
        kv.type     = gv::arr;
        kv.arr_type = gv::u32;
        kv.n        = vals.size();
        kv.raw.resize(vals.size() * 4);
        if (!vals.empty()) {
            std::memcpy(kv.raw.data(), vals.data(), vals.size() * 4);
        }
        put_kv(std::move(kv));
    }

    void add_kv_i32_arr(const std::string & key, const std::vector<int32_t> & vals) {
        gguf_kv kv;
        kv.key      = key;
        kv.type     = gv::arr;
        kv.arr_type = gv::i32;
        kv.n        = vals.size();
        kv.raw.resize(vals.size() * 4);
        if (!vals.empty()) {
            std::memcpy(kv.raw.data(), vals.data(), vals.size() * 4);
        }
        put_kv(std::move(kv));
    }

    void add_kv_u64_arr(const std::string & key, const std::vector<uint64_t> & vals) {
        gguf_kv kv;
        kv.key      = key;
        kv.type     = gv::arr;
        kv.arr_type = gv::u64;
        kv.n        = vals.size();
        kv.raw.resize(vals.size() * 8);
        if (!vals.empty()) {
            std::memcpy(kv.raw.data(), vals.data(), vals.size() * 8);
        }
        put_kv(std::move(kv));
    }

    void add_kv_str_arr(const std::string & key, std::vector<std::string> vals) {
        gguf_kv kv;
        kv.key      = key;
        kv.type     = gv::arr;
        kv.arr_type = gv::str;
        kv.n        = vals.size();
        kv.strs     = std::move(vals);
        put_kv(std::move(kv));
    }

    void put_kv(gguf_kv && kv) {
        auto it = m.kv_index_.find(kv.key);
        if (it != m.kv_index_.end()) {
            m.kvs_[it->second] = std::move(kv);
            return;
        }
        m.kv_index_[kv.key] = m.kvs_.size();
        m.kvs_.push_back(std::move(kv));
    }

    void add_tensor(gguf_tensor && t) {
        if (m.tensor_index_.count(t.name) != 0) {
            throw error(ff.path() + ": duplicate mapped GGUF tensor \"" + t.name + "\"");
        }
        m.tensor_index_[t.name] = m.tensors_.size();
        m.data_bytes_ += t.nbytes;
        m.tensors_.push_back(std::move(t));
    }

    const uint8_t * store_f32(const std::vector<float> & v) {
        bk.bufs.emplace_back(v.size() * sizeof(float));
        if (!v.empty()) {
            std::memcpy(bk.bufs.back().data(), v.data(), v.size() * sizeof(float));
        }
        return bk.bufs.back().data();
    }

    const int32_t * store_map(std::vector<int32_t> v) {
        bk.maps.push_back(std::move(v));
        return bk.maps.back().data();
    }

    const fitq_record & need_rec(const std::string & name) const {
        const fitq_record * r = ff.record(name);
        if (!r) {
            throw error(ff.path() + ": missing required FITQ tensor \"" + name + "\"");
        }
        ff.validate_record(*r, false);
        return *r;
    }

    const std::string * container_path() const { return &ff.path(); }
    uint64_t            container_off(const fitq_part * p) const { return ff.payload_offset() + p->offset; }

    // Adds a 1D/ND F32 vector from an owned float buffer.
    void add_f32_vec(const std::string & gname, const std::vector<float> & vals,
                     const std::vector<int64_t> & shape_ggml) {
        gguf_tensor t;
        t.name   = gname;
        t.n_dims = (uint32_t) shape_ggml.size();
        for (size_t d = 0; d < shape_ggml.size() && d < 4; ++d) {
            t.ne[d] = shape_ggml[d];
        }
        t.type   = T_F32;
        t.part   = 0;
        t.data   = store_f32(vals);
        t.nbytes = (uint64_t) vals.size() * 4ull;
        add_tensor(std::move(t));
    }

    // Adds a norm vector (exact BF16/F16/F32 -> FP32, optionally with +1.0f fold).
    void add_norm(const std::string & gname, const std::string & fname, bool add_one,
                  const std::vector<int64_t> & shape_ggml) {
        const fitq_record & rec = need_rec(fname);
        if (rec.kind != fitq_kind::exact) {
            throw error(ff.path() + ": norm tensor \"" + fname + "\" must have kind exact");
        }
        std::vector<float> vals;
        exact_to_f32(rec, vals, ff.path() + ": " + fname);
        if (add_one) {
            for (float & v : vals) {
                v = v + 1.0f;
            }
        }
        add_f32_vec(gname, vals, shape_ggml);
    }

    // Adds a 2D matrix [N, K] in HF shape -> {K, N} in GGUF shape (zero-copy for packed, plain8, and exact).
    void add_matrix_2d(const std::string & gname, const std::string & fname, int64_t expect_N, int64_t expect_K,
                       const int32_t * rows_map = nullptr, int32_t row_block = 0, const int32_t * in_perm = nullptr,
                       bool force_1d = false) {
        const fitq_record & rec = need_rec(fname);
        if (rec.shape.size() != 2 || rec.shape[0] != expect_N || rec.shape[1] != expect_K) {
            throw error(ff.path() + ": tensor \"" + fname + "\" shape mismatch (expected [" +
                        std::to_string(expect_N) + ", " + std::to_string(expect_K) + "])");
        }
        gguf_tensor t;
        t.name   = gname;
        t.n_dims = force_1d ? 1u : 2u;
        t.ne[0]  = expect_K;
        t.ne[1]  = force_1d ? 1 : expect_N;
        t.part   = 0;

        if (rec.kind == fitq_kind::packed || rec.kind == fitq_kind::plain8) {
            fitq_matrix_desc md = ff.make_matrix_desc(rec);
            if (rows_map != nullptr) {
                if (row_block <= 0 || (row_block & 15) != 0 || (row_block % md.rot_out) != 0 ||
                    (expect_N % row_block) != 0) {
                    throw error(ff.path() + ": tensor \"" + fname + "\" rot_out=" + std::to_string(md.rot_out) +
                                " does not divide row_block=" + std::to_string(row_block));
                }
                md.rows_map  = rows_map;
                md.row_block = row_block;
            }
            if (in_perm != nullptr) {
                md.in_perm = in_perm;
            }
            bk.tdescs.emplace_back();
            bk.tdescs.back().slices.push_back(md);
            t.type   = T_FITQ;
            t.fq     = &bk.tdescs.back();
            t.data   = md.streams;
            t.nbytes = md.span_bytes;
            add_tensor(std::move(t));
            return;
        }
        if (rec.kind == fitq_kind::exact) {
            const uint32_t    gt = exact_ggml_type(rec.dtype, ff.path() + ": " + fname);
            const size_t      es = fitq_dtype_size(rec.dtype);
            const uint64_t    rb = (uint64_t) expect_K * (uint64_t) es;
            const fitq_part * pt = rec.part("data");
            t.type               = gt;
            t.nbytes             = pt->nbytes;
            if (rows_map == nullptr && in_perm == nullptr) {
                t.data      = pt->ptr;
                t.file_path = container_path();
                t.file_off  = container_off(pt);
            } else {
                bk.bufs.emplace_back((size_t) pt->nbytes);
                uint8_t * dst = bk.bufs.back().data();
                if (rows_map != nullptr) {
                    const int64_t nblk = expect_N / row_block;
                    for (int64_t lb = 0; lb < nblk; ++lb) {
                        const int64_t sb = rows_map[lb];
                        std::memcpy(dst + (uint64_t) (lb * row_block) * rb,
                                    pt->ptr + (uint64_t) (sb * row_block) * rb, (size_t) ((uint64_t) row_block * rb));
                    }
                } else {
                    // in_perm: logical column c_log is stored at HF column c_hf where in_perm[c_hf] == c_log
                    for (int64_t r = 0; r < expect_N; ++r) {
                        const uint8_t * srow = pt->ptr + (uint64_t) r * rb;
                        uint8_t *       drow = dst + (uint64_t) r * rb;
                        for (int64_t c_hf = 0; c_hf < expect_K; ++c_hf) {
                            const int64_t c_log = in_perm[c_hf];
                            std::memcpy(drow + (uint64_t) c_log * es, srow + (uint64_t) c_hf * es, es);
                        }
                    }
                }
                t.data = dst;
            }
            add_tensor(std::move(t));
            return;
        }
        throw error(ff.path() + ": tensor \"" + fname + "\" has unsupported kind for 2D matrix");
    }

    // Splits self_attn.indexer.index_qk_proj.weight [q_rows + k_rows, E] zero-copy into idx_q and idx_k.
    void add_indexer_qk(const std::string & gq, const std::string & gk, const std::string & fname, int64_t q_rows,
                        int64_t k_rows, int64_t E) {
        const fitq_record & rec = need_rec(fname);
        if (rec.shape.size() != 2 || rec.shape[0] != q_rows + k_rows || rec.shape[1] != E) {
            throw error(ff.path() + ": indexer tensor \"" + fname + "\" shape mismatch");
        }
        if (rec.kind == fitq_kind::exact) {
            const uint32_t    gt = exact_ggml_type(rec.dtype, ff.path() + ": " + fname);
            const uint64_t    rb = (uint64_t) E * (uint64_t) fitq_dtype_size(rec.dtype);
            const fitq_part * pt = rec.part("data");
            gguf_tensor       tq;
            tq.name   = gq;
            tq.n_dims = 2;
            tq.ne[0]  = E;
            tq.ne[1]  = q_rows;
            tq.type      = gt;
            tq.data      = pt->ptr;
            tq.nbytes    = (uint64_t) q_rows * rb;
            tq.file_path = container_path();
            tq.file_off  = container_off(pt);
            add_tensor(std::move(tq));

            gguf_tensor tk;
            tk.name      = gk;
            tk.n_dims    = 2;
            tk.ne[0]     = E;
            tk.ne[1]     = k_rows;
            tk.type      = gt;
            tk.data      = pt->ptr + (uint64_t) q_rows * rb;
            tk.nbytes    = (uint64_t) k_rows * rb;
            tk.file_path = container_path();
            tk.file_off  = container_off(pt) + (uint64_t) q_rows * rb;
            add_tensor(std::move(tk));
            return;
        }
        if (rec.kind == fitq_kind::packed || rec.kind == fitq_kind::plain8) {
            const fitq_matrix_desc base_md = ff.make_matrix_desc(rec);
            const int32_t          rblk    = (int32_t) k_rows;
            if (rblk <= 0 || (rblk & 15) != 0 || (rblk % base_md.rot_out) != 0 || (q_rows % rblk) != 0) {
                throw error(ff.path() + ": indexer tensor \"" + fname + "\" rot_out=" +
                            std::to_string(base_md.rot_out) + " does not divide indexer head dim " +
                            std::to_string(rblk));
            }
            const int32_t        nqb = (int32_t) (q_rows / rblk);
            std::vector<int32_t> qmap((size_t) nqb);
            for (int32_t i = 0; i < nqb; ++i) {
                qmap[(size_t) i] = i;
            }
            std::vector<int32_t> kmap = {nqb};

            fitq_matrix_desc qd = base_md;
            qd.n_out            = q_rows;
            qd.rows_map         = store_map(std::move(qmap));
            qd.row_block        = rblk;
            bk.tdescs.emplace_back();
            bk.tdescs.back().slices.push_back(qd);

            gguf_tensor tq;
            tq.name   = gq;
            tq.n_dims = 2;
            tq.ne[0]  = E;
            tq.ne[1]  = q_rows;
            tq.type   = T_FITQ;
            tq.fq     = &bk.tdescs.back();
            tq.data   = qd.streams;
            tq.nbytes = base_md.span_bytes;  // full underlying span counted once on q_proj
            add_tensor(std::move(tq));

            fitq_matrix_desc kd = base_md;
            kd.n_out            = k_rows;
            kd.rows_map         = store_map(std::move(kmap));
            kd.row_block        = rblk;
            bk.tdescs.emplace_back();
            bk.tdescs.back().slices.push_back(kd);

            gguf_tensor tk;
            tk.name   = gk;
            tk.n_dims = 2;
            tk.ne[0]  = E;
            tk.ne[1]  = k_rows;
            tk.type   = T_FITQ;
            tk.fq     = &bk.tdescs.back();
            tk.data   = kd.streams;
            tk.nbytes = 0;  // shares storage with q_proj
            add_tensor(std::move(tk));
            return;
        }
        throw error(ff.path() + ": indexer tensor \"" + fname + "\" has unsupported kind");
    }

    // Adds a 3D routed-expert tensor {K, N, n_expert} from per-expert FITQ records.
    void add_experts_3d(const std::string & gname, const std::string & exp_prefix, const std::string & suffix,
                        uint32_t n_expert, int64_t expect_N, int64_t expect_K) {
        const std::string   first_name = exp_prefix + ".0." + suffix;
        const fitq_record & r0         = need_rec(first_name);
        if (r0.kind == fitq_kind::exact) {
            const uint32_t gt     = exact_ggml_type(r0.dtype, ff.path() + ": " + first_name);
            const size_t   es     = fitq_dtype_size(r0.dtype);
            const uint64_t ebytes = (uint64_t) expect_N * (uint64_t) expect_K * (uint64_t) es;
            bk.bufs.emplace_back((size_t) (ebytes * n_expert));
            uint8_t * dst = bk.bufs.back().data();
            for (uint32_t e = 0; e < n_expert; ++e) {
                const std::string   nm  = exp_prefix + "." + std::to_string(e) + "." + suffix;
                const fitq_record & rec = need_rec(nm);
                if (rec.kind != fitq_kind::exact || rec.dtype != r0.dtype || rec.shape.size() != 2 ||
                    rec.shape[0] != expect_N || rec.shape[1] != expect_K) {
                    throw error(ff.path() + ": expert tensor \"" + nm + "\" dtype or shape mismatch");
                }
                std::memcpy(dst + (uint64_t) e * ebytes, rec.part("data")->ptr, (size_t) ebytes);
            }
            gguf_tensor t;
            t.name   = gname;
            t.n_dims = 3;
            t.ne[0]  = expect_K;
            t.ne[1]  = expect_N;
            t.ne[2]  = n_expert;
            t.type   = gt;
            t.data   = dst;
            t.nbytes = ebytes * n_expert;
            add_tensor(std::move(t));
            return;
        }

        bk.tdescs.emplace_back();
        fitq_tensor_desc & td = bk.tdescs.back();
        td.slices.reserve(n_expert);
        uint64_t         total_bytes = 0;
        const uint32_t * ref_signs   = nullptr;
        int32_t          ref_rot_in  = 0;
        bool             same_in     = true;

        for (uint32_t e = 0; e < n_expert; ++e) {
            const std::string   nm  = exp_prefix + "." + std::to_string(e) + "." + suffix;
            const fitq_record & rec = need_rec(nm);
            if ((rec.kind != fitq_kind::packed && rec.kind != fitq_kind::plain8) || rec.shape.size() != 2 ||
                rec.shape[0] != expect_N || rec.shape[1] != expect_K) {
                throw error(ff.path() + ": expert tensor \"" + nm + "\" kind or shape mismatch");
            }
            fitq_matrix_desc md = ff.make_matrix_desc(rec);
            if (e == 0) {
                ref_signs  = md.in_signs;
                ref_rot_in = md.rot_in;
            } else if (md.in_signs != ref_signs || md.rot_in != ref_rot_in) {
                same_in = false;
            }
            total_bytes += md.span_bytes;
            td.slices.push_back(md);
        }
        td.shared_in_signs = same_in;

        gguf_tensor t;
        t.name   = gname;
        t.n_dims = 3;
        t.ne[0]  = expect_K;
        t.ne[1]  = expect_N;
        t.ne[2]  = n_expert;
        t.type   = T_FITQ;
        t.fq     = &td;
        t.data   = td.slices[0].streams;
        t.nbytes = total_bytes;
        add_tensor(std::move(t));
    }

    // Adds token_embd.weight: int8row -> lossless Q8_0, exact -> native zero-copy, packedrow -> FP32.
    void add_embedding(const std::string & fname, int64_t expect_V, int64_t expect_E) {
        const fitq_record & rec = need_rec(fname);
        if (rec.shape.size() != 2 || rec.shape[0] != expect_V || rec.shape[1] != expect_E) {
            throw error(ff.path() + ": embedding tensor \"" + fname + "\" shape mismatch");
        }
        gguf_tensor t;
        t.name   = "token_embd.weight";
        t.n_dims = 2;
        t.ne[0]  = expect_E;
        t.ne[1]  = expect_V;
        t.part   = 0;

        if (rec.kind == fitq_kind::int8row) {
            if ((expect_E & 31) != 0) {
                throw error(ff.path() + ": int8row embedding width must be a multiple of 32 for lossless Q8_0");
            }
            const int64_t        nb     = expect_E / 32;
            const uint64_t       rb     = (uint64_t) nb * 34ull;
            const uint64_t       tot    = (uint64_t) expect_V * rb;
            const fitq_part *    pu8    = rec.part("u8");
            const fitq_part *    psc    = rec.part("scale");
            bk.bufs.emplace_back((size_t) tot);
            uint8_t *            dst    = bk.bufs.back().data();
            const uint64_t       u8_off = ff.payload_offset() + pu8->offset;
            const uint64_t       sc_off = ff.payload_offset() + psc->offset;
            int                  dfd    = -1;
#if defined(Q4F_DIRECT_IO)
            if (direct_io_enabled()) {
                dfd = ::open(ff.path().c_str(), O_RDONLY | O_DIRECT);
            }
#endif
            direct_read_buf ubuf, sbuf;
            const int64_t   row_chunk = std::max<int64_t>(1, (16ll << 20) / std::max<int64_t>(1, expect_E));
            for (int64_t r0 = 0; r0 < expect_V; r0 += row_chunk) {
                const int64_t   rn        = std::min(row_chunk, expect_V - r0);
                const uint8_t * srow_base = pu8->ptr + (uint64_t) r0 * (uint64_t) expect_E;
                const uint8_t * f16_base  = psc->ptr + (uint64_t) r0 * 2ull;
                if (dfd >= 0) {
                    const uint8_t * sp = nullptr;
                    const uint8_t * fp = nullptr;
                    if (direct_read_span(dfd, u8_off + (uint64_t) r0 * (uint64_t) expect_E,
                                         (size_t) ((uint64_t) rn * (uint64_t) expect_E), ubuf, sp) &&
                        direct_read_span(dfd, sc_off + (uint64_t) r0 * 2ull, (size_t) ((uint64_t) rn * 2ull), sbuf, fp)) {
                        srow_base = sp;
                        f16_base  = fp;
                    }
                }
                for (int64_t rr = 0; rr < rn; ++rr) {
                    const uint8_t * srow = srow_base + (uint64_t) rr * (uint64_t) expect_E;
                    const uint8_t * f16  = f16_base + (uint64_t) rr * 2ull;
                    uint8_t *       drow = dst + (uint64_t) (r0 + rr) * rb;
                    for (int64_t b = 0; b < nb; ++b) {
                        uint8_t * blk = drow + (uint64_t) b * 34ull;
                        blk[0]        = f16[0];
                        blk[1]        = f16[1];
                        for (int k = 0; k < 32; ++k) {
                            blk[2 + k] = (uint8_t) ((int32_t) srow[b * 32 + k] - 128);
                        }
                    }
                }
            }
            if (dfd >= 0) {
#if defined(Q4F_DIRECT_IO)
                ::close(dfd);
#endif
            }
            t.type   = T_Q8_0;
            t.data   = dst;
            t.nbytes = tot;
            add_tensor(std::move(t));
            return;
        }
        if (rec.kind == fitq_kind::exact) {
            const fitq_part * pt = rec.part("data");
            t.type      = exact_ggml_type(rec.dtype, ff.path() + ": " + fname);
            t.data      = pt->ptr;
            t.nbytes    = pt->nbytes;
            t.file_path = container_path();
            t.file_off  = container_off(pt);
            add_tensor(std::move(t));
            return;
        }
        if (rec.kind == fitq_kind::packedrow) {
            const uint32_t   stride = fitq_packedrow_stride_words(rec.code, (int32_t) expect_E);
            const uint8_t *  sptr   = rec.part("streams")->ptr;
            const uint8_t *  scptr  = rec.part("scale")->ptr;
            std::vector<float>    fvals((size_t) (expect_V * expect_E));
            std::vector<uint32_t> roww(stride);
            for (int64_t r = 0; r < expect_V; ++r) {
                uint16_t sc = 0;
                std::memcpy(&sc, scptr + (uint64_t) r * 2ull, 2);
                std::memcpy(roww.data(), sptr + (uint64_t) r * (uint64_t) stride * 4ull, (size_t) stride * 4);
                fitq_decode_packedrow_f32(rec.code, roww.data(), sc, rec.unit, (int32_t) expect_E,
                                          fvals.data() + (size_t) r * (size_t) expect_E);
            }
            t.type   = T_F32;
            t.data   = store_f32(fvals);
            t.nbytes = (uint64_t) fvals.size() * 4ull;
            add_tensor(std::move(t));
            return;
        }
        throw error(ff.path() + ": unsupported kind for embedding tensor \"" + fname + "\"");
    }

    // Loads tokenizer.json / tokenizer_config.json / chat_template.jinja when present beside the .fitq file.
    void load_tokenizer_sidecars(uint32_t vocab_size, uint32_t eos_id, uint32_t bos_id) {
        add_kv_str("tokenizer.ggml.model", "gpt2");
        add_kv_str("tokenizer.ggml.pre", "qwen4");
        add_kv_u32("tokenizer.ggml.eos_token_id", eos_id);
        add_kv_u32("tokenizer.ggml.bos_token_id", bos_id);
        add_kv_bool("tokenizer.ggml.add_bos_token", false);
        add_kv_bool("tokenizer.ggml.add_space_prefix", false);

        // chat_template.jinja
        {
            std::string tmpl;
            if (read_sibling("chat_template.jinja", tmpl)) {
                ff.verify_sibling_bytes("chat_template.jinja", tmpl);
                if (!tmpl.empty()) {
                    add_kv_str("tokenizer.chat_template", tmpl);
                }
            }
        }

        // tokenizer_config.json (verify against source_files if listed)
        {
            std::string tcraw;
            if (read_sibling("tokenizer_config.json", tcraw)) {
                ff.verify_sibling_bytes("tokenizer_config.json", tcraw);
            }
        }

        // The token list (tokenizer.ggml.tokens, tokenizer.ggml.token_type) from tokenizer.json, or, in a folder that
        // ships the byte-pair table as tiktoken.model instead, from that table and tokenizer_config.json's added
        // tokens. The two give the same list: a table line is a token's bytes in base64 and its id, and
        // tokenizer.json writes those bytes one character a byte (the byte-level alphabet: the printable Latin-1
        // bytes as themselves, every other byte as U+0100 and up, in byte order).
        {
            std::vector<std::string> tokens(vocab_size);
            std::vector<int32_t>     ttypes(vocab_size, 1);  // 1 = normal
            std::vector<uint8_t>     named(vocab_size, 0);
            bool                     have_any = false;
            const auto name_token = [&](int64_t id, const std::string & text, bool special) {
                if (id >= 0 && id < (int64_t) vocab_size) {
                    tokens[(size_t) id] = text;
                    named[(size_t) id]  = 1;
                    if (special) {
                        ttypes[(size_t) id] = 3;  // 3 = control/special
                    }
                    have_any = true;
                }
            };
            const std::string tpath = join_path(ff.dir(), "tokenizer.json");
            std::string       raw;
            if (read_sibling("tokenizer.json", raw)) {
                ff.verify_sibling_bytes("tokenizer.json", raw);
                if (!raw.empty()) {
                    fitq_json tj = fitq_parse_json(raw.data(), raw.size(), tpath);
                    if (const fitq_json * jm = tj.get("model")) {
                        if (const fitq_json * jv = jm->get("vocab"); jv && jv->is_obj()) {
                            for (const auto & kv : jv->obj) {
                                if (kv.second.is_int()) {
                                    name_token(kv.second.i, kv.first, false);
                                }
                            }
                        }
                    }
                    if (const fitq_json * ja = tj.get("added_tokens"); ja && ja->is_arr()) {
                        for (const fitq_json & at : ja->arr) {
                            const fitq_json * jid  = at.get("id");
                            const fitq_json * jcnt = at.get("content");
                            const fitq_json * jsp  = at.get("special");
                            if (jid && jid->is_int() && jcnt && jcnt->is_str()) {
                                name_token(jid->i, jcnt->s, jsp && jsp->is_bool() && jsp->b);
                            }
                        }
                    }
                }
            } else if (read_sibling("tiktoken.model", raw)) {
                ff.verify_sibling_bytes("tiktoken.model", raw);
                if (!raw.empty()) {
                    // the byte-level alphabet
                    uint32_t alpha[256];
                    uint32_t next = 256;
                    for (uint32_t b = 0; b < 256; ++b) {
                        const bool self = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae);
                        alpha[b]        = self ? b : next++;
                    }
                    const auto b64 = [](unsigned char ch) -> int {
                        if (ch >= 'A' && ch <= 'Z') return ch - 'A';
                        if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
                        if (ch >= '0' && ch <= '9') return ch - '0' + 52;
                        return ch == '+' ? 62 : (ch == '/' ? 63 : -1);
                    };
                    size_t pos = 0;
                    while (pos < raw.size()) {
                        size_t eol = raw.find('\n', pos);
                        if (eol == std::string::npos) {
                            eol = raw.size();
                        }
                        const size_t sp = raw.find(' ', pos);
                        if (sp != std::string::npos && sp < eol) {
                            std::string text;
                            uint32_t    acc = 0;
                            int         nb  = 0;
                            bool        ok  = true;
                            for (size_t i = pos; i < sp && raw[i] != '='; ++i) {
                                const int v = b64((unsigned char) raw[i]);
                                if (v < 0) {
                                    ok = false;
                                    break;
                                }
                                acc = (acc << 6) | (uint32_t) v;
                                nb += 6;
                                if (nb >= 8) {
                                    nb -= 8;
                                    const uint32_t cp = alpha[(acc >> nb) & 0xffu];  // below U+0800: one or two bytes
                                    if (cp < 0x80) {
                                        text += (char) cp;
                                    } else {
                                        text += (char) (0xc0 | (cp >> 6));
                                        text += (char) (0x80 | (cp & 0x3f));
                                    }
                                }
                            }
                            char *          endp = nullptr;
                            const long long id   = std::strtoll(raw.c_str() + sp + 1, &endp, 10);
                            if (ok && endp != raw.c_str() + sp + 1) {
                                name_token(id, text, false);
                            }
                        }
                        pos = eol + 1;
                    }
                }
                const std::string cpath = join_path(ff.dir(), "tokenizer_config.json");
                std::string       craw;
                if (read_sibling("tokenizer_config.json", craw) && !craw.empty()) {
                    fitq_json cj = fitq_parse_json(craw.data(), craw.size(), cpath);
                    if (const fitq_json * jd = cj.get("added_tokens_decoder"); jd && jd->is_obj()) {
                        for (const auto & kv : jd->obj) {
                            char *            endp = nullptr;
                            const long long   id   = std::strtoll(kv.first.c_str(), &endp, 10);
                            const fitq_json * jcnt = kv.second.get("content");
                            const fitq_json * jsp  = kv.second.get("special");
                            if (endp != kv.first.c_str() && *endp == 0 && jcnt && jcnt->is_str()) {
                                name_token(id, jcnt->s, jsp && jsp->is_bool() && jsp->b);
                            }
                        }
                    }
                }
            }
            if (have_any) {
                // An id nothing names (the embedding has more rows than the tokenizer has tokens) gets the name and
                // the type the GGUF files of the same model give it, "[PAD<id>]" and unused (5), so that the two
                // views of one vocabulary are the same list: a drafter file made for the model is checked against
                // it token by token (q4_model.cpp).
                for (size_t i = 0; i < tokens.size(); ++i) {
                    if (!named[i]) {
                        tokens[i] = "[PAD" + std::to_string(i) + "]";
                        ttypes[i] = 5;
                    }
                }
                add_kv_str_arr("tokenizer.ggml.tokens", std::move(tokens));
                add_kv_i32_arr("tokenizer.ggml.token_type", ttypes);
            }
        }
    }

    // Maps one trunk or MTP decoder layer (HF prefix `hpre`, GGUF block index `il`, linear vs full attention).
    void map_layer(const std::string & hpre, uint32_t il, bool is_recr, bool is_ple, int64_t E, int64_t hc,
                   int64_t hc_dim, int64_t hc_lr, int64_t hd, int64_t nq, int64_t nkv, int64_t idx_heads,
                   int64_t idx_dim, int64_t S, int64_t Hk, int64_t Hv, int64_t d_conv, int64_t ple_conv_k,
                   uint32_t n_expert, int64_t n_ff_exp, int64_t n_ff_shexp) {
        const std::string gp = "blk." + std::to_string(il) + ".";

        // Hyper-connections (norms get +1.0f)
        add_norm(gp + "hc_attn_norm.weight", hpre + "attn_hyper_connection.hc_norm.weight", true, {E, hc});
        add_matrix_2d(gp + "hc_attn_down.weight", hpre + "attn_hyper_connection.input_mix_weight_down.weight", hc_lr,
                      hc_dim);
        add_matrix_2d(gp + "hc_attn_up.weight", hpre + "attn_hyper_connection.input_mix_weight_up.weight", hc_dim,
                      hc_lr);
        add_matrix_2d(gp + "hc_attn_inject.weight", hpre + "attn_hyper_connection.block_inject_weight.weight", hc,
                      hc_dim);

        add_norm(gp + "hc_ffn_norm.weight", hpre + "mlp_hyper_connection.hc_norm.weight", true, {E, hc});
        add_matrix_2d(gp + "hc_ffn_down.weight", hpre + "mlp_hyper_connection.input_mix_weight_down.weight", hc_lr,
                      hc_dim);
        add_matrix_2d(gp + "hc_ffn_up.weight", hpre + "mlp_hyper_connection.input_mix_weight_up.weight", hc_dim,
                      hc_lr);
        add_matrix_2d(gp + "hc_ffn_inject.weight", hpre + "mlp_hyper_connection.block_inject_weight.weight", hc,
                      hc_dim);

        if (!is_recr) {
            // Full attention + QSA indexer
            add_matrix_2d(gp + "attn_q.weight", hpre + "self_attn.q_proj.weight", 2 * nq, E);
            add_matrix_2d(gp + "attn_k.weight", hpre + "self_attn.k_proj.weight", nkv, E);
            add_matrix_2d(gp + "attn_v.weight", hpre + "self_attn.v_proj.weight", nkv, E);
            add_matrix_2d(gp + "attn_output.weight", hpre + "self_attn.o_proj.weight", E, nq);
            add_norm(gp + "attn_q_norm.weight", hpre + "self_attn.q_norm.weight", true, {hd});
            add_norm(gp + "attn_k_norm.weight", hpre + "self_attn.k_norm.weight", true, {hd});

            add_indexer_qk(gp + "indexer.q_proj.weight", gp + "indexer.k_proj.weight",
                           hpre + "self_attn.indexer.index_qk_proj.weight", idx_heads * idx_dim, idx_dim, E);
            add_norm(gp + "indexer.q_norm.weight", hpre + "self_attn.indexer.q_layernorm.weight", true, {idx_dim});
            add_norm(gp + "indexer.k_norm.weight", hpre + "self_attn.indexer.k_layernorm.weight", true, {idx_dim});
        } else {
            // Gated DeltaNet with zero-copy value-head reordering
            const int64_t kd      = S * Hk;
            const int64_t vd      = S * Hv;
            const int64_t cd      = 2 * kd + vd;
            const bool    reorder = (Hv > Hk);

            const int32_t * qkv_map = nullptr;
            const int32_t * z_map   = nullptr;
            const int32_t * ba_map  = nullptr;
            const int32_t * out_prm = nullptr;

            if (reorder) {
                std::vector<int32_t> qm((size_t) (2 * Hk + Hv));
                for (int32_t i = 0; i < (int32_t) (2 * Hk); ++i) {
                    qm[(size_t) i] = i;
                }
                for (int32_t j = 0; j < (int32_t) Hv; ++j) {
                    qm[(size_t) (2 * Hk + j)] = (int32_t) (2 * Hk) + gdn_gguf_to_hf_head(j, (int32_t) Hk, (int32_t) Hv);
                }
                qkv_map = store_map(std::move(qm));

                std::vector<int32_t> zm((size_t) Hv);
                for (int32_t j = 0; j < (int32_t) Hv; ++j) {
                    zm[(size_t) j] = gdn_gguf_to_hf_head(j, (int32_t) Hk, (int32_t) Hv);
                }
                z_map  = store_map(zm);
                ba_map = z_map;  // row_block = 1 for [Hv, E]

                std::vector<int32_t> op((size_t) vd);
                for (int32_t j_hf = 0; j_hf < (int32_t) Hv; ++j_hf) {
                    const int32_t j_gguf = gdn_hf_to_gguf_head(j_hf, (int32_t) Hk, (int32_t) Hv);
                    for (int32_t d = 0; d < (int32_t) S; ++d) {
                        op[(size_t) (j_hf * S + d)] = j_gguf * (int32_t) S + d;
                    }
                }
                out_prm = store_map(std::move(op));
            }

            add_matrix_2d(gp + "attn_qkv.weight", hpre + "linear_attn.in_proj_qkv.weight", cd, E, qkv_map, (int32_t) S);
            add_matrix_2d(gp + "attn_gate.weight", hpre + "linear_attn.in_proj_z.weight", vd, E, z_map, (int32_t) S);
            add_matrix_2d(gp + "ssm_beta.weight", hpre + "linear_attn.in_proj_b.weight", Hv, E, ba_map, 1);
            add_matrix_2d(gp + "ssm_alpha.weight", hpre + "linear_attn.in_proj_a.weight", Hv, E, ba_map, 1);
            add_matrix_2d(gp + "ssm_out.weight", hpre + "linear_attn.out_proj.weight", E, vd, nullptr, 0, out_prm);

            // conv1d [conv_dim, 1, d_conv] -> F32 {d_conv, conv_dim}, V channels reordered
            {
                const fitq_record & crec = need_rec(hpre + "linear_attn.conv1d.weight");
                if (crec.kind != fitq_kind::exact) {
                    throw error(ff.path() + ": conv1d must be exact");
                }
                std::vector<float> raw, reord;
                exact_to_f32(crec, raw, ff.path() + ": " + crec.name);
                if ((int64_t) raw.size() != cd * d_conv) {
                    throw error(ff.path() + ": conv1d element count mismatch");
                }
                if (reorder) {
                    reord.resize(raw.size());
                    std::memcpy(reord.data(), raw.data(), (size_t) (2 * kd * d_conv) * sizeof(float));
                    for (int32_t j = 0; j < (int32_t) Hv; ++j) {
                        const int32_t j_hf = gdn_gguf_to_hf_head(j, (int32_t) Hk, (int32_t) Hv);
                        std::memcpy(reord.data() + (size_t) ((2 * kd + j * S) * d_conv),
                                    raw.data() + (size_t) ((2 * kd + j_hf * S) * d_conv),
                                    (size_t) (S * d_conv) * sizeof(float));
                    }
                    add_f32_vec(gp + "ssm_conv1d.weight", reord, {d_conv, cd});
                } else {
                    add_f32_vec(gp + "ssm_conv1d.weight", raw, {d_conv, cd});
                }
            }

            // dt_bias [Hv] -> F32 {Hv} (reordered)
            {
                const fitq_record & drec = need_rec(hpre + "linear_attn.dt_bias");
                std::vector<float>  raw, reord((size_t) Hv);
                exact_to_f32(drec, raw, ff.path() + ": " + drec.name);
                if ((int64_t) raw.size() != Hv) {
                    throw error(ff.path() + ": dt_bias length mismatch");
                }
                for (int32_t j = 0; j < (int32_t) Hv; ++j) {
                    reord[(size_t) j] = raw[(size_t) (reorder ? gdn_gguf_to_hf_head(j, (int32_t) Hk, (int32_t) Hv) : j)];
                }
                add_f32_vec(gp + "ssm_dt.bias", reord, {Hv});
            }

            // A_log [Hv] -> ssm_a = -expf(A_log) in F32 {Hv} (reordered)
            {
                const fitq_record & arec = need_rec(hpre + "linear_attn.A_log");
                std::vector<float>  raw, ssm_a((size_t) Hv);
                exact_to_f32(arec, raw, ff.path() + ": " + arec.name);
                if ((int64_t) raw.size() != Hv) {
                    throw error(ff.path() + ": A_log length mismatch");
                }
                for (int32_t j = 0; j < (int32_t) Hv; ++j) {
                    const float al    = raw[(size_t) (reorder ? gdn_gguf_to_hf_head(j, (int32_t) Hk, (int32_t) Hv) : j)];
                    ssm_a[(size_t) j] = -std::exp(al);
                }
                add_f32_vec(gp + "ssm_a", ssm_a, {Hv});
            }

            // linear_attn.norm.weight: stored WITHOUT +1.0f fold (SPEC.md §5.5 & §12 item 21)
            add_norm(gp + "ssm_norm.weight", hpre + "linear_attn.norm.weight", false, {S});
        }

        if (is_ple) {
            add_matrix_2d(gp + "ple_key.weight", hpre + "ple.key_proj.weight", hc_dim, E);
            add_matrix_2d(gp + "ple_value.weight", hpre + "ple.value_proj.weight", E, E);
            add_norm(gp + "ple_norm_key.weight", hpre + "ple.norm_key.weight", true, {E, hc});
            add_norm(gp + "ple_norm_query.weight", hpre + "ple.norm_query.weight", true, {E, hc});
            add_norm(gp + "ple_norm_conv.weight", hpre + "ple.norm_conv.weight", true, {E, hc});
            {
                const fitq_record & pc = need_rec(hpre + "ple.conv1d.weight");
                if (pc.kind != fitq_kind::exact) {
                    throw error(ff.path() + ": ple.conv1d.weight must be exact");
                }
                const fitq_part * pt = pc.part("data");
                gguf_tensor t;
                t.name      = gp + "ple_conv1d.weight";
                t.n_dims    = 3;
                t.ne[0]     = ple_conv_k;
                t.ne[1]     = 1;
                t.ne[2]     = hc_dim;
                t.type      = exact_ggml_type(pc.dtype, ff.path() + ": " + pc.name);
                t.data      = pt->ptr;
                t.nbytes    = pt->nbytes;
                t.file_path = container_path();
                t.file_off  = container_off(pt);
                add_tensor(std::move(t));
            }
        }

        // MoE FFN (routed experts + shared expert)
        add_matrix_2d(gp + "ffn_gate_inp.weight", hpre + "mlp.gate.weight", (int64_t) n_expert, E);
        add_experts_3d(gp + "ffn_gate_up_exps.weight", hpre + ff.names().experts, "gate_up", n_expert, 2 * n_ff_exp, E);
        add_experts_3d(gp + "ffn_down_exps.weight", hpre + ff.names().experts, "down", n_expert, E, n_ff_exp);
        add_matrix_2d(gp + "ffn_gate_inp_shexp.weight", hpre + "mlp.shared_expert_gate.weight", 1, E, nullptr, 0,
                      nullptr, /*force_1d=*/true);
        add_matrix_2d(gp + "ffn_gate_shexp.weight", hpre + "mlp.shared_expert.gate_proj.weight", n_ff_shexp, E);
        add_matrix_2d(gp + "ffn_up_shexp.weight", hpre + "mlp.shared_expert.up_proj.weight", n_ff_shexp, E);
        add_matrix_2d(gp + "ffn_down_shexp.weight", hpre + "mlp.shared_expert.down_proj.weight", E, n_ff_shexp);
    }
};

std::unique_ptr<gguf_model_file> fitq_view_builder::build(
    std::unique_ptr<fitq_file> ff,
    const std::function<bool(const std::string & filename, std::string & out)> & read_sibling) {
    // Check sibling config.json against meta.source_files if listed.
    std::string cfg_raw;
    const bool has_cfg_file = read_sibling("config.json", cfg_raw);
    if (has_cfg_file) {
        ff->verify_sibling_bytes("config.json", cfg_raw);
    }

    // Locate model configuration (meta.model.config, or fallback to sibling config.json).
    fitq_json         cfg_owned;
    const fitq_json * cfg_root = nullptr;
    if (const fitq_json * jm = ff->meta().get("model")) {
        if (const fitq_json * jc = jm->get("config"); jc && jc->is_obj()) {
            cfg_root = jc;
        }
    }
    if (!cfg_root) {
        const std::string cfg_path = join_path(ff->dir(), "config.json");
        if (!has_cfg_file) {
            throw error(ff->path() + ": missing meta.model.config and sibling config.json");
        }
        cfg_owned = fitq_parse_json(cfg_raw.data(), cfg_raw.size(), cfg_path);
        cfg_root  = &cfg_owned;
    }
    const fitq_json * tc = cfg_root->get("text_config");
    if (!tc || !tc->is_obj()) {
        tc = cfg_root;
    }
    const std::string ctx = ff->path() + " config";

    // Structural architecture keys are required from config.json; only upstream HF Qwen4 defaults
    // (rms_norm_eps, partial_rotary_factor, rope_theta, full_attention_interval, bos/image ids) remain optional.
    const uint32_t vocab_size  = cfg_u32(*tc, "vocab_size", 0, true, ctx);
    const uint32_t max_pos     = cfg_u32(*tc, "max_position_embeddings", 0, true, ctx);
    const uint32_t hidden_size = cfg_u32(*tc, "hidden_size", 0, true, ctx);
    const uint32_t n_layers    = cfg_u32(*tc, "num_hidden_layers", 0, true, ctx);
    const float    rms_eps     = cfg_f32(*tc, "rms_norm_eps", 1e-6f, false, ctx);

    const uint32_t n_expert      = cfg_u32(*tc, "num_experts", 0, true, ctx);
    const uint32_t n_expert_used = cfg_u32(*tc, "num_experts_per_tok", 0, true, ctx);
    const uint32_t n_ff_exp      = cfg_u32(*tc, "moe_intermediate_size", 0, true, ctx);
    const uint32_t n_ff_shexp    = cfg_u32(*tc, "shared_expert_intermediate_size", n_ff_exp, false, ctx);

    const uint32_t n_head    = cfg_u32(*tc, "num_attention_heads", 0, true, ctx);
    const uint32_t n_head_kv = cfg_u32(*tc, "num_key_value_heads", n_head, false, ctx);
    const uint32_t head_dim  = cfg_u32(*tc, "head_dim", hidden_size / std::max(1u, n_head), false, ctx);

    const uint32_t hc_mult     = cfg_u32(*tc, "hc_count", 0, true, ctx);
    const uint32_t hc_low_rank = cfg_u32(*tc, "hc_lowrank", 0, true, ctx);

    const uint32_t ssm_d_conv = cfg_u32(*tc, "linear_conv_kernel_dim", 0, true, ctx);
    const uint32_t ssm_d_k    = cfg_u32(*tc, "linear_key_head_dim", 0, true, ctx);
    const uint32_t ssm_d_v    = cfg_u32(*tc, "linear_value_head_dim", ssm_d_k, false, ctx);
    const uint32_t ssm_n_kh   = cfg_u32(*tc, "linear_num_key_heads", 0, true, ctx);
    const uint32_t ssm_n_vh   = cfg_u32(*tc, "linear_num_value_heads", 0, true, ctx);
    if (ssm_d_k != ssm_d_v) {
        throw error(ctx + ": linear_key_head_dim != linear_value_head_dim");
    }

    const uint32_t idx_heads  = cfg_u32(*tc, "indexer_n_heads", 0, true, ctx);
    const uint32_t idx_dim    = cfg_u32(*tc, "indexer_head_dim", 0, true, ctx);
    const uint32_t idx_budget = cfg_u32(*tc, "indexer_budget", 0, true, ctx);
    const uint32_t idx_ratio  = cfg_u32(*tc, "indexer_compress_ratio", 0, true, ctx);

    // RoPE parameters
    float                 partial_rot = cfg_f32(*tc, "partial_rotary_factor", 0.25f, false, ctx);
    float                 rope_theta  = cfg_f32(*tc, "rope_theta", 10000000.0f, false, ctx);
    std::vector<uint32_t> rope_sec    = {11, 11, 10, 0};
    if (const fitq_json * rp = tc->get("rope_parameters"); rp && rp->is_obj()) {
        partial_rot = cfg_f32(*rp, "partial_rotary_factor", partial_rot, false, ctx);
        rope_theta  = cfg_f32(*rp, "rope_theta", rope_theta, false, ctx);
        if (const fitq_json * ms = rp->get("mrope_section"); ms && ms->is_arr() && ms->arr.size() >= 3) {
            rope_sec.assign(4, 0u);
            for (size_t i = 0; i < std::min<size_t>(ms->arr.size(), 4); ++i) {
                if (ms->arr[i].is_int() && ms->arr[i].i >= 0) {
                    rope_sec[i] = (uint32_t) ms->arr[i].i;
                }
            }
        }
    }
    const uint32_t n_rot = (uint32_t) std::lround((double) head_dim * (double) partial_rot);

    // Detect built-in MTP block by presence of mtp.layers.0.attn_hyper_connection.hc_norm.weight
    const bool     has_mtp     = ff->record("mtp.layers.0.attn_hyper_connection.hc_norm.weight") != nullptr;
    const uint32_t n_nextn     = has_mtp ? 1u : 0u;
    const uint32_t n_layer_all = n_layers + n_nextn;

    // Layer types (linear_attention vs full_attention)
    std::vector<uint32_t> is_recr(n_layer_all, 0u);
    std::vector<uint32_t> compress(n_layer_all, 0u);
    if (const fitq_json * lt = tc->get("layer_types"); lt && lt->is_arr() && lt->arr.size() == n_layers) {
        for (uint32_t il = 0; il < n_layers; ++il) {
            const bool lin = lt->arr[il].is_str() && lt->arr[il].s == "linear_attention";
            is_recr[il]    = lin ? 1u : 0u;
            compress[il]   = lin ? 0u : idx_ratio;
        }
    } else {
        const uint32_t interval = cfg_u32(*tc, "full_attention_interval", 4, false, ctx);
        for (uint32_t il = 0; il < n_layers; ++il) {
            const bool lin = ((il + 1) % interval) != 0;
            is_recr[il]    = lin ? 1u : 0u;
            compress[il]   = lin ? 0u : idx_ratio;
        }
    }
    if (has_mtp) {
        is_recr[n_layers]  = 0u;
        compress[n_layers] = idx_ratio;
    }

    // Detect PLE layer (0-based) directly from the checkpoint's layer records
    int32_t ple_il = -1;
    for (uint32_t il = 0; il < n_layers; ++il) {
        if (ff->record(ff->names().layers + std::to_string(il) + ".ple.key_proj.weight") != nullptr) {
            if (ple_il >= 0) {
                throw error(ff->path() + ": multiple PLE layers found (only one is supported)");
            }
            ple_il = (int32_t) il;
        }
    }

    const uint32_t eos_id   = cfg_u32(*tc, "eos_token_id", 248044, false, ctx);
    const uint32_t bos_id   = cfg_u32(*tc, "bos_token_id", eos_id, false, ctx);
    const uint32_t image_id = cfg_u32(*cfg_root, "image_token_id", 0, false, ctx);

    // Construct gguf_model_file + backing
    std::unique_ptr<gguf_model_file> m(new gguf_model_file());
    auto                             bk_ptr = std::make_unique<fitq_view_backing>();
    fitq_view_backing &              bk     = *bk_ptr;
    bk.ff                                   = std::move(ff);
    const fitq_file &                fref   = *bk.ff;

    m->path_       = fref.path();
    m->version_    = 1;
    m->file_bytes_ = fref.file_bytes();
    m->part_paths_.push_back(fref.path());
    m->n_backbone_files_ = m->part_paths_.size();
    m->notes_.push_back("FITQ 1.0 container (" + fref.path() + ")");
    for (const std::string & sk : fref.skipped_unknown()) {
        m->notes_.push_back("FITQ skipped unknown record: " + sk);
    }

    fitq_view_builder vb{*m, bk, fref, read_sibling};

    // Populate qwen4exp.* KVs
    vb.add_kv_str("general.architecture", "qwen4exp");
    vb.add_kv_str("general.name", base_name(fref.dir()));
    vb.add_kv_u32("qwen4exp.context_length", max_pos);
    vb.add_kv_u32("qwen4exp.embedding_length", hidden_size);
    vb.add_kv_u32("qwen4exp.block_count", n_layer_all);
    vb.add_kv_u32("qwen4exp.nextn_predict_layers", n_nextn);
    vb.add_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", rms_eps);
    vb.add_kv_u32("qwen4exp.expert_count", n_expert);
    vb.add_kv_u32("qwen4exp.expert_used_count", n_expert_used);
    vb.add_kv_u32("qwen4exp.expert_feed_forward_length", n_ff_exp);
    vb.add_kv_u32("qwen4exp.expert_shared_feed_forward_length", n_ff_shexp);
    vb.add_kv_u32("qwen4exp.attention.head_count", n_head);
    vb.add_kv_u32("qwen4exp.attention.head_count_kv", n_head_kv);
    vb.add_kv_u32("qwen4exp.attention.key_length", head_dim);
    vb.add_kv_u32("qwen4exp.attention.value_length", head_dim);
    vb.add_kv_u32("qwen4exp.rope.dimension_count", n_rot);
    vb.add_kv_u32_arr("qwen4exp.rope.dimension_sections", rope_sec);
    vb.add_kv_f32("qwen4exp.rope.freq_base", rope_theta);
    vb.add_kv_str("qwen4exp.rope.scaling.type", "none");
    vb.add_kv_u32("qwen4exp.ssm.conv_kernel", ssm_d_conv);
    vb.add_kv_u32("qwen4exp.ssm.state_size", ssm_d_k);
    vb.add_kv_u32("qwen4exp.ssm.group_count", ssm_n_kh);
    vb.add_kv_u32("qwen4exp.ssm.time_step_rank", ssm_n_vh);
    vb.add_kv_u32("qwen4exp.ssm.inner_size", ssm_d_v * ssm_n_vh);
    vb.add_kv_u32("qwen4exp.hyper_connection.count", hc_mult);
    vb.add_kv_u32("qwen4exp.hyper_connection.low_rank", hc_low_rank);
    vb.add_kv_u32("qwen4exp.attention.indexer.head_count", idx_heads);
    vb.add_kv_u32("qwen4exp.attention.indexer.key_length", idx_dim);
    vb.add_kv_u32("qwen4exp.attention.indexer.top_k", idx_budget);
    vb.add_kv_u32_arr("qwen4exp.attention.recurrent_layers", is_recr);
    vb.add_kv_u32_arr("qwen4exp.attention.compress_ratios", compress);

    const uint32_t ple_conv_k = cfg_u32(*tc, "ple_conv_kernel_size", 4, false, ctx);
    if (ple_il >= 0) {
        const uint32_t ngram_sz    = cfg_u32(*tc, "ngram_size", 3, false, ctx);
        const uint32_t h_per_ngram = cfg_u32(*tc, "heads_per_ngram", 8, false, ctx);
        const uint32_t ple_heads   = (ngram_sz - 1) * h_per_ngram;
        const uint32_t ple_dim     = cfg_u32(*tc, "ple_embed_dim", hidden_size, false, ctx);
        const uint32_t ple_hd      = ple_dim / std::max(1u, ple_heads);
        const std::string ppre     = fref.names().layers + std::to_string(ple_il) + ".ple.ple_embedding.";

        std::vector<uint64_t> mults, offs, vsizes;
        exact_to_u64_vec(vb.need_rec(ppre + "layer_multipliers"), mults, ppre + "layer_multipliers");
        exact_to_u64_vec(vb.need_rec(ppre + "ngram_heads_offsets"), offs, ppre + "ngram_heads_offsets");
        exact_to_u64_vec(vb.need_rec(ppre + "ngram_heads_vocab_sizes"), vsizes, ppre + "ngram_heads_vocab_sizes");

        vb.add_kv_u32_arr("qwen4exp.ple.layers", {(uint32_t) ple_il});
        vb.add_kv_u32("qwen4exp.ple.ngram_size", ngram_sz);
        vb.add_kv_u32("qwen4exp.ple.heads_per_ngram", h_per_ngram);
        vb.add_kv_u32("qwen4exp.ple.conv_kernel", ple_conv_k);
        vb.add_kv_u32("qwen4exp.ple.eos_token_id", eos_id);
        if (image_id > 0) {
            vb.add_kv_u32("qwen4exp.ple.image_token_id", image_id);
        }
        vb.add_kv_u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
        vb.add_kv_u64_arr("qwen4exp.ple.layer_multipliers", mults);
        vb.add_kv_u64_arr("qwen4exp.ple.head_offsets", offs);
        vb.add_kv_u64_arr("qwen4exp.ple.head_vocab_sizes", vsizes);

        // Build zero-copy sharded PLE table descriptor (T_FITQ_TABLE)
        bk.tabdescs.emplace_back();
        fitq_table_desc & tab = bk.tabdescs.back();
        tab.head_dim          = (int32_t) ple_hd;
        uint64_t cur_row      = 0;
        uint64_t tab_bytes    = 0;

        for (uint32_t si = 0;; ++si) {
            const std::string   snm = ppre + "ngram_embedding.shard_" + std::to_string(si) + ".weight";
            const fitq_record * sr  = fref.record(snm);
            if (!sr) {
                break;
            }
            fref.validate_record(*sr, false);
            if (sr->shape.size() != 2 || sr->shape[1] != (int64_t) ple_hd || sr->shape[0] <= 0) {
                throw error(fref.path() + ": PLE shard \"" + snm + "\" shape mismatch");
            }
            fitq_table_shard sh;
            sh.row_start = cur_row;
            sh.n_rows    = (uint64_t) sr->shape[0];
            sh.head_dim  = (int32_t) ple_hd;
            if (sr->kind == fitq_kind::packedrow) {
                sh.code      = sr->code;
                sh.unit      = sr->unit;
                sh.centre256 = fitq_code_spec(sr->code)->centre256;
                sh.row_words = fitq_packedrow_stride_words(sr->code, (int32_t) ple_hd);
                sh.row_bytes = (uint64_t) sh.row_words * 4ull;
                sh.data      = sr->part("streams")->ptr;
                sh.scale     = reinterpret_cast<const uint16_t *>(sr->part("scale")->ptr);
                tab_bytes += sr->part("streams")->nbytes + sr->part("scale")->nbytes;
            } else if (sr->kind == fitq_kind::int8row) {
                sh.code      = FITQ_PLAIN8;
                sh.unit      = 1.0f;
                sh.centre256 = 32768;
                sh.row_bytes = (uint64_t) ple_hd;
                sh.data      = sr->part("u8")->ptr;
                sh.scale     = reinterpret_cast<const uint16_t *>(sr->part("scale")->ptr);
                tab_bytes += sr->part("u8")->nbytes + sr->part("scale")->nbytes;
            } else if (sr->kind == fitq_kind::exact) {
                sh.code       = -2;
                sh.exact_type = exact_ggml_type(sr->dtype, fref.path() + ": " + snm);
                sh.row_bytes  = row_bytes(sh.exact_type, (int64_t) ple_hd);
                sh.data       = sr->part("data")->ptr;
                tab_bytes += sr->part("data")->nbytes;
            } else {
                throw error(fref.path() + ": unsupported kind for PLE shard \"" + snm + "\"");
            }
            tab.max_row_bytes = std::max(tab.max_row_bytes, sh.row_bytes);
            cur_row += sh.n_rows;
            tab.shards.push_back(sh);
        }
        if (tab.shards.empty()) {
            throw error(fref.path() + ": PLE layer " + std::to_string(ple_il) + " has no n-gram embedding shards");
        }
        tab.total_rows = cur_row;
        // Detect uniform shard stride for O(1) lookup
        bool uniform = true;
        const uint64_t s0 = tab.shards[0].n_rows;
        for (size_t i = 1; i + 1 < tab.shards.size(); ++i) {
            if (tab.shards[i].n_rows != s0) {
                uniform = false;
                break;
            }
        }
        if (uniform && (tab.shards.size() == 1 || tab.shards.back().n_rows <= s0)) {
            tab.uniform_stride = s0;
        }

        gguf_tensor pt;
        pt.name   = k_ple_table_tensor;
        pt.n_dims = 2;
        pt.ne[0]  = (int64_t) ple_hd;
        pt.ne[1]  = (int64_t) tab.total_rows;
        pt.type   = T_FITQ_TABLE;
        pt.fqt    = &tab;
        pt.data   = nullptr;  // sharded: accessed via fqt->locate / decode_row
        pt.nbytes = tab_bytes;
        vb.add_tensor(std::move(pt));
    }

    vb.load_tokenizer_sidecars(vocab_size, eos_id, bos_id);

    // Global tensors
    const int64_t E      = hidden_size;
    const int64_t hc     = hc_mult;
    const int64_t hc_dim = E * hc;
    const int64_t hc_lr  = hc_low_rank;
    const int64_t nq     = (int64_t) head_dim * n_head;
    const int64_t nkv    = (int64_t) head_dim * n_head_kv;

    vb.add_embedding(fref.names().embedding, vocab_size, E);
    vb.add_matrix_2d("output.weight", fref.names().head, vocab_size, E);

    // Final hyper-connection mixer: infer prefix from layers prefix (strip "layers.")
    std::string lm_prefix = fref.names().layers;
    if (lm_prefix.size() >= 7 && lm_prefix.compare(lm_prefix.size() - 7, 7, "layers.") == 0) {
        lm_prefix.resize(lm_prefix.size() - 7);
    }
    vb.add_norm("output_hc_norm.weight", lm_prefix + "hyper_connection_mixer.hc_norm.weight", true, {E, hc});
    vb.add_matrix_2d("output_hc_down.weight", lm_prefix + "hyper_connection_mixer.input_mix_weight_down.weight", hc_lr,
                     hc_dim);
    vb.add_matrix_2d("output_hc_up.weight", lm_prefix + "hyper_connection_mixer.input_mix_weight_up.weight", hc_dim,
                     hc_lr);

    // Trunk layers
    for (uint32_t il = 0; il < n_layers; ++il) {
        const std::string hpre = fref.names().layers + std::to_string(il) + ".";
        vb.map_layer(hpre, il, is_recr[il] != 0, (int32_t) il == ple_il, E, hc, hc_dim, hc_lr, head_dim, nq, nkv,
                     idx_heads, idx_dim, ssm_d_k, ssm_n_kh, ssm_n_vh, ssm_d_conv, ple_conv_k, n_expert, n_ff_exp,
                     n_ff_shexp);
    }

    // Built-in MTP block (block index = n_layers)
    if (has_mtp) {
        const uint32_t    mil = n_layers;
        const std::string mgp = "blk." + std::to_string(mil) + ".";
        vb.map_layer("mtp.layers.0.", mil, false, false, E, hc, hc_dim, hc_lr, head_dim, nq, nkv, idx_heads, idx_dim,
                     ssm_d_k, ssm_n_kh, ssm_n_vh, ssm_d_conv, ple_conv_k, n_expert, n_ff_exp, n_ff_shexp);
        vb.add_matrix_2d(mgp + "nextn.eh_proj_embd.weight", "mtp.fc_embedding.weight", E, E);
        vb.add_matrix_2d(mgp + "nextn.eh_proj_hidden.weight", "mtp.fc_hidden.weight", E, E);
        vb.add_norm(mgp + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", true, {E});
        vb.add_norm(mgp + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", true, {E, hc});
        vb.add_norm(mgp + "nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", true, {E, hc});
        vb.add_matrix_2d(mgp + "nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                         hc_lr, hc_dim);
        vb.add_matrix_2d(mgp + "nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                         hc_dim, hc_lr);
    }

    m->fitq_ = std::move(bk_ptr);
    return m;
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_fitq(const std::string & path) {
    auto ff = fitq_file::open(path);
    const std::string dir = ff->dir();
    return fitq_view_builder::build(std::move(ff), [&dir](const std::string & filename, std::string & out) -> bool {
        const std::string full = join_path(dir, filename);
        if (!file_exists(full)) return false;
        return read_whole_file(full, out);
    });
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_fitq_verified_no_revalidate(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    bool require_lifetime_immutability) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("open_fitq_verified: unverified or empty shard set");
    }
    const check::verified_shard_member * fitq_mem = nullptr;
    // R5-P1-03: Prefer the retained primary_rel_path (supporting direct non-.fitq files like weights.bin),
    // otherwise resolve an unambiguous *.fitq member or single model member, and ALWAYS confirm the
    // 4-byte "FITQ" signature directly on the pinned member handle!
    if (!verified->primary_rel_path.empty()) {
        const auto * pm = verified->find_member(verified->primary_rel_path);
        if (pm && pm->role == "model") {
            fitq_mem = pm;
        }
    }
    if (!fitq_mem) {
        std::vector<const check::verified_shard_member *> by_suffix;
        std::vector<const check::verified_shard_member *> all_model;
        for (const auto & mem : verified->members) {
            if (mem.role != "model") continue;
            all_model.push_back(&mem);
            std::string low = mem.rel_path;
            for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (low.size() >= 5u && low.compare(low.size() - 5u, 5u, ".fitq") == 0) {
                by_suffix.push_back(&mem);
            }
        }
        if (by_suffix.size() > 1u) {
            throw error("open_fitq_verified: multiple *.fitq members present in verified container");
        }
        if (by_suffix.size() == 1u) {
            fitq_mem = by_suffix[0];
        } else if (all_model.size() == 1u) {
            fitq_mem = all_model[0];
        }
    }
    if (!fitq_mem || !fitq_mem->handle || !fitq_mem->handle->valid()) {
        throw error("open_fitq_verified: missing verified FITQ primary member handle");
    }
    {
        std::string merr;
        const bool ok_sig = check::verified_member_has_fitq_magic(*fitq_mem, merr);
        if (!merr.empty()) {
            throw error("open_fitq_verified: failed checking FITQ signature on '" + fitq_mem->rel_path + "': " + merr);
        }
        if (!ok_sig) {
            throw error("open_fitq_verified: verified member lacks 4-byte FITQ signature: " + fitq_mem->rel_path);
        }
    }

    // P1-03: Probe durable backing immutability for the FITQ container handle and enforce strict mode.
    const backing_immutability backing =
        probe_verified_handle_durable_immutability(fitq_mem->handle->native_handle());
    if (require_lifetime_immutability && backing == backing_immutability::writable_external_backing) {
        throw error("open_fitq_verified: verified FITQ container mapped from writable external backing "
                    "(lifetime immutability unavailable): " + fitq_mem->rel_path);
    }

    const size_t sl = fitq_mem->rel_path.rfind('/');
    const std::string prefix = (sl == std::string::npos) ? std::string() : fitq_mem->rel_path.substr(0, sl + 1u);
    const std::string display_path = verified->verified_root + "/" + fitq_mem->rel_path;
    const std::string display_dir  = prefix.empty()
                                         ? verified->verified_root
                                         : (verified->verified_root + "/" + prefix.substr(0, prefix.size() - 1u));

    auto ff = fitq_file::open_verified_handle(
        display_path, display_dir,
        fitq_mem->handle->duplicate_native_handle(),
        fitq_mem->identity.dev_or_vol, fitq_mem->identity.ino_or_idx, fitq_mem->identity.size);

    auto m = fitq_view_builder::build(std::move(ff), [&](const std::string & filename, std::string & out) -> bool {
        std::string norm_sub, nerr;
        if (!check::normalize_relative_path(filename, norm_sub, &nerr)) return false;
        const std::string target_rel = prefix + norm_sub;
        for (const auto & mem : verified->members) {
            if ((mem.role == "model" || mem.role == "metadata") && mem.rel_path == target_rel) {
                std::string rerr;
                if (!check::read_verified_member_bytes(mem, out, rerr)) {
                    throw error("open_fitq_verified: " + rerr);
                }
                return true;
            }
        }
        return false;
    });
    m->set_verified_proof(verified);
    m->set_container_immutability(backing);
    return m;
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_fitq_verified(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    bool already_just_verified,
    bool require_lifetime_immutability) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("open_fitq_verified: unverified or empty shard set");
    }
    std::string verr;
    if (!check::revalidate_verified_shard_set(*verified, verr, /*rehash_content=*/!already_just_verified)) {
        throw error("verified FITQ container revalidation failed: " + verr);
    }
    return open_fitq_verified_no_revalidate(verified, require_lifetime_immutability);
}

}  // namespace q4
