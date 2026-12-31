// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "gguf_model.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace maya::loader {
namespace {

uint64_t read_le(const std::vector<uint8_t> &raw, size_t offset, size_t width) {
    uint64_t value = 0;
    for (size_t i = 0; i < width && offset + i < raw.size(); ++i) {
        value |= static_cast<uint64_t>(raw[offset + i]) << (8 * i);
    }
    return value;
}

size_t gv_width(q4::gv type) {
    switch (type) {
    case q4::gv::u8: case q4::gv::i8: case q4::gv::boolean: return 1;
    case q4::gv::u16: case q4::gv::i16: return 2;
    case q4::gv::u32: case q4::gv::i32: case q4::gv::f32: return 4;
    case q4::gv::u64: case q4::gv::i64: case q4::gv::f64: return 8;
    default: return 0;
    }
}

bool gv_signed(q4::gv type) {
    return type == q4::gv::i8 || type == q4::gv::i16 || type == q4::gv::i32 || type == q4::gv::i64;
}

std::string shape_text(const int64_t *dims, size_t rank) {
    std::string out = "[";
    for (size_t i = 0; i < rank; ++i) {
        if (i) out += ", ";
        out += std::to_string(dims[i]);
    }
    out += "]";
    return out;
}

}  // namespace

std::unique_ptr<gguf_source> gguf_source::from_opened(std::unique_ptr<q4::gguf_model_file> file,
                                                      const std::string &validated_prefix) {
    if (!file) throw std::runtime_error("gguf_source::from_opened: null gguf_model_file");
    std::unique_ptr<gguf_source> source(new gguf_source());
    const std::string path = file->path();
    source->file_ = std::move(file);
    if (!source->file_->get("general.architecture", source->architecture_) || source->architecture_.empty())
        throw std::runtime_error(path + ": missing general.architecture metadata");
    if (!validated_prefix.empty()) {
        source->prefix_ = validated_prefix;
    } else if (!source->file_->get("maya.meta_prefix", source->prefix_) || source->prefix_.empty()) {
        source->prefix_ = source->architecture_;
    }
    source->view_.struct_size = sizeof(maya_gguf_view);
    source->view_.format = source->file_->is_fitq() ? "fitq" : (source->file_->is_exl3() ? "exl3" : "gguf");
    source->view_.architecture = source->architecture_.c_str();
    source->view_.context = source.get();
    source->view_.meta_u64 = &gguf_source::meta_u64_cb;
    source->view_.meta_f32 = &gguf_source::meta_f32_cb;
    source->view_.meta_str = &gguf_source::meta_str_cb;
    source->view_.meta_array = &gguf_source::meta_array_cb;
    source->view_.tensor = &gguf_source::tensor_cb;
    source->view_.has_key_prefix = &gguf_source::has_key_prefix_cb;
    source->view_.meta_bool = &gguf_source::meta_bool_cb;
    source->view_.meta_int_array = &gguf_source::meta_int_array_cb;
    source->view_.meta_bool_array = &gguf_source::meta_bool_array_cb;
    return source;
}

std::unique_ptr<gguf_source> gguf_source::open(const std::string &path) {
    return from_opened(q4::gguf_model_file::open(path));
}

std::unique_ptr<gguf_source> gguf_source::open_verified(
    const std::shared_ptr<const q4::h3::verified_shard_set> &verified,
    const std::string &validated_prefix) {
    return from_opened(q4::gguf_model_file::open_verified(verified), validated_prefix);
}

int gguf_source::meta_u64_cb(const void *ctx, const char *key, uint64_t *out) {
    if (!ctx || !key || !out) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    switch (kv->type) {
    case q4::gv::u8: case q4::gv::u16: case q4::gv::u32: case q4::gv::u64:
        *out = kv->u;
        return 1;
    case q4::gv::i8: case q4::gv::i16: case q4::gv::i32: case q4::gv::i64:
        if (kv->i < 0) return -1;
        *out = static_cast<uint64_t>(kv->i);
        return 1;
    default:
        // Never convert GGUF booleans or non-integers to unsigned integers (P0-03).
        return -1;
    }
}

int gguf_source::meta_bool_cb(const void *ctx, const char *key, int *out) {
    if (!ctx || !key || !out) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    if (kv->type != q4::gv::boolean) return -1;
    *out = kv->u ? 1 : 0;
    return 1;
}

int gguf_source::meta_f32_cb(const void *ctx, const char *key, float *out) {
    if (!ctx || !key || !out) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    if (kv->type == q4::gv::f32 || kv->type == q4::gv::f64) {
        *out = static_cast<float>(kv->f);
        return 1;
    }
    if (kv->type == q4::gv::arr && kv->n > 0) {
        if (kv->arr_type == q4::gv::f32 && kv->raw.size() >= sizeof(float)) {
            float v = 0.0f;
            std::memcpy(&v, kv->raw.data(), sizeof(float));
            *out = v;
            return 1;
        }
        if (kv->arr_type == q4::gv::f64 && kv->raw.size() >= sizeof(double)) {
            double v = 0.0;
            std::memcpy(&v, kv->raw.data(), sizeof(double));
            *out = static_cast<float>(v);
            return 1;
        }
    }
    return -1;
}

int gguf_source::meta_str_cb(const void *ctx, const char *key, const char **out, uint32_t *len) {
    if (!ctx || !key || !out || !len) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    if (kv->type != q4::gv::str) return -1;
    *out = kv->s.c_str();
    *len = static_cast<uint32_t>(std::min<size_t>(kv->s.size(), UINT32_MAX));
    return 1;
}

int gguf_source::meta_array_cb(const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *count) {
    if (!ctx || !key || !count) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    if (kv->type != q4::gv::arr) return -1;
    if (kv->n > UINT32_MAX) return -1;
    *count = static_cast<uint32_t>(kv->n);
    if (kv->arr_type == q4::gv::str) return 1;
    if (cap > 0 && !out) return -1;
    if (kv->arr_type == q4::gv::f32 || kv->arr_type == q4::gv::f64) return -1;
    const size_t width = gv_width(kv->arr_type);
    if (width == 0 || kv->n > kv->raw.size() / width) return -1;
    const size_t copy = std::min<size_t>(kv->n, cap);
    for (size_t i = 0; i < copy; ++i) {
        const uint64_t raw = read_le(kv->raw, i * width, width);
        if (gv_signed(kv->arr_type)) {
            const uint64_t sign = 1ull << (width * 8 - 1);
            if (raw & sign) return -1;
        }
        out[i] = raw;
    }
    return 1;
}

// P0-03: Strictly integer-only array callback (NEVER converts GGUF boolean arrays).
int gguf_source::meta_int_array_cb(const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *count) {
    if (!ctx || !key || !count) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    if (kv->type != q4::gv::arr) return -1;
    switch (kv->arr_type) {
    case q4::gv::u8: case q4::gv::u16: case q4::gv::u32: case q4::gv::u64:
    case q4::gv::i8: case q4::gv::i16: case q4::gv::i32: case q4::gv::i64:
        break;
    default:
        return -1;
    }
    if (kv->n > UINT32_MAX) return -1;
    *count = static_cast<uint32_t>(kv->n);
    if (cap > 0 && !out) return -1;
    const size_t width = gv_width(kv->arr_type);
    if (width == 0 || kv->n > kv->raw.size() / width) return -1;
    const size_t copy = std::min<size_t>(kv->n, cap);
    for (size_t i = 0; i < copy; ++i) {
        const uint64_t raw = read_le(kv->raw, i * width, width);
        if (gv_signed(kv->arr_type)) {
            const uint64_t sign = 1ull << (width * 8 - 1);
            if (raw & sign) return -1;
        }
        out[i] = raw;
    }
    return 1;
}

// P0-03: Strictly boolean-only array callback (GGUF gv::boolean arrays only).
int gguf_source::meta_bool_array_cb(const void *ctx, const char *key, uint8_t *out, uint32_t cap, uint32_t *count) {
    if (!ctx || !key || !count) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_kv *kv = self.file_->kv(key);
    if (!kv) return 0;
    if (kv->type != q4::gv::arr || kv->arr_type != q4::gv::boolean) return -1;
    if (kv->n > UINT32_MAX || kv->n > kv->raw.size()) return -1;
    *count = static_cast<uint32_t>(kv->n);
    if (cap > 0 && !out) return -1;
    const size_t copy = std::min<size_t>(kv->n, cap);
    for (size_t i = 0; i < copy; ++i) {
        out[i] = kv->raw[i] ? 1u : 0u;
    }
    return 1;
}

int gguf_source::tensor_cb(const void *ctx, const char *name, maya_gguf_tensor *out) {
    if (!ctx || !name || !out || out->struct_size < sizeof(*out)) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const q4::gguf_tensor *t = self.file_->tensor(name);
    if (!t) return 0;
    out->n_dims = t->n_dims;
    for (int i = 0; i < 4; ++i) out->ne[i] = t->ne[i];
    out->type = t->type;
    out->nbytes = t->nbytes;
    out->data = t->data;
    return 1;
}

int gguf_source::has_key_prefix_cb(const void *ctx, const char *prefix) {
    if (!ctx || !prefix || !*prefix) return -1;
    const auto &self = *static_cast<const gguf_source *>(ctx);
    const size_t plen = std::strlen(prefix);
    auto low_c = [](unsigned char c) -> unsigned char {
        return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c - 'A' + 'a') : c;
    };
    for (const auto &kv : self.file_->kvs()) {
        if (kv.key.size() < plen) continue;
        bool match = true;
        for (size_t i = 0; i < plen; ++i) {
            if (low_c(static_cast<unsigned char>(kv.key[i])) != low_c(static_cast<unsigned char>(prefix[i]))) {
                match = false;
                break;
            }
        }
        if (match) return 1;
    }
    return 0;
}

bool gguf_source::get_u32(const std::string &key, uint32_t &out) const {
    uint64_t value = 0;
    if (meta_u64_cb(this, key.c_str(), &value) != 1 || value > UINT32_MAX) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

bool gguf_source::get_f32(const std::string &key, float &out) const {
    return meta_f32_cb(this, key.c_str(), &out) == 1;
}

bool gguf_source::get_str(const std::string &key, std::string &out) const {
    const char *text = nullptr;
    uint32_t len = 0;
    if (meta_str_cb(this, key.c_str(), &text, &len) != 1) return false;
    out.assign(text, len);
    return true;
}

bool gguf_source::get_array(const std::string &key, std::vector<uint64_t> &out) const {
    uint32_t count = 0;
    const int rc = meta_array_cb(this, key.c_str(), nullptr, 0, &count);
    if (rc != 1) return false;
    out.assign(count, 0);
    if (count == 0) return true;
    std::vector<uint64_t> buf(count);
    if (meta_array_cb(this, key.c_str(), buf.data(), count, &count) != 1) return false;
    out = std::move(buf);
    return true;
}

bool gguf_source::get_int_array(const std::string &key, std::vector<uint64_t> &out) const {
    uint32_t count = 0;
    const int rc = meta_int_array_cb(this, key.c_str(), nullptr, 0, &count);
    if (rc != 1) return false;
    out.assign(count, 0);
    if (count == 0) return true;
    std::vector<uint64_t> buf(count);
    if (meta_int_array_cb(this, key.c_str(), buf.data(), count, &count) != 1) return false;
    out = std::move(buf);
    return true;
}

bool gguf_source::get_bool_array(const std::string &key, std::vector<uint8_t> &out) const {
    uint32_t count = 0;
    const int rc = meta_bool_array_cb(this, key.c_str(), nullptr, 0, &count);
    if (rc != 1) return false;
    out.assign(count, 0);
    if (count == 0) return true;
    std::vector<uint8_t> buf(count, 0);
    if (meta_bool_array_cb(this, key.c_str(), buf.data(), count, &count) != 1) return false;
    out = std::move(buf);
    return true;
}

geometry_values read_geometry(const gguf_source &source) {
    const std::string p = source.prefix() + ".";
    auto read = [&](const char *suffix, int64_t fallback, bool allow_uniform_arr = false,
                    bool allow_nonuniform_first = false) -> int64_t {
        uint32_t value = 0;
        if (source.get_u32(p + suffix, value)) return static_cast<int64_t>(value);
        if (allow_uniform_arr || allow_nonuniform_first) {
            std::vector<uint64_t> arr;
            if (source.get_int_array(p + suffix, arr) && !arr.empty() && arr[0] <= UINT32_MAX) {
                if (!allow_nonuniform_first) {
                    for (size_t i = 1; i < arr.size(); ++i) {
                        if (arr[i] != arr[0]) {
                            throw std::runtime_error(source.path() + ": non-uniform array for scalar geometry key " +
                                                     p + suffix);
                        }
                    }
                }
                return static_cast<int64_t>(arr[0]);
            }
        }
        return fallback;
    };
    geometry_values g;
    g.n_embd = read("embedding_length", 0);
    const bool per_layer_heads_arch =
        source.architecture() == "hy_v4_flash" || source.architecture() == "hy4_flash" || source.architecture() == "hy4";
    g.heads = read("attention.head_count", 0, /*allow_uniform_arr=*/true,
                   /*allow_nonuniform_first=*/per_layer_heads_arch);
    g.kv_heads = read("attention.head_count_kv", g.heads, /*allow_uniform_arr=*/false, /*allow_nonuniform_first=*/true);
    g.head_dim = read("attention.key_length", g.heads > 0 ? g.n_embd / g.heads : 0);
    g.n_expert = read("expert_count", 0);
    const int64_t n_used = read("expert_used_count", g.n_expert);
    const int64_t n_ff = read("feed_forward_length", 0);
    g.ff_exp = read("expert_feed_forward_length", n_used > 0 ? n_ff / n_used : 0);
    g.n_ff_shexp = read("expert_shared_feed_forward_length", n_ff);
    g.hc_mult = read("hyper_connection.count", 0);
    g.hc_low_rank = read("hyper_connection.low_rank", 0);
    g.ssm_d_conv = read("ssm.conv_kernel", 0);
    g.ssm_d_state = read("ssm.state_size", 0);
    g.ssm_dt_rank = read("ssm.time_step_rank", 0);
    const int64_t ssm_n_group = read("ssm.group_count", 0);
    g.value_dim = g.ssm_d_state * g.ssm_dt_rank;
    g.conv_dim = 2 * g.ssm_d_state * ssm_n_group + g.value_dim;
    g.indexer_head_size = read("attention.indexer.key_length", 0);
    g.indexer_n_head = read("attention.indexer.head_count", 0);
    g.ple_conv_kernel = read("ple.conv_kernel", 1);
    if (g.n_embd <= 0 || g.heads <= 0 || g.head_dim <= 0)
        throw std::runtime_error(source.path() + ": missing or invalid embedding/attention geometry metadata");
    return g;
}

std::unique_ptr<model_files_storage> make_model_files(const gguf_source &source) {
    auto storage = std::make_unique<model_files_storage>();
    uint32_t block_count = 0;
    const bool has_block_count = source.get_u32(source.prefix() + ".block_count", block_count);
    uint32_t recr_count = 0;
    int arr_rc = source.view().meta_bool_array(source.view().context, "maya.layer_is_recurrent", nullptr, 0, &recr_count);
    if (arr_rc != 1) {
        arr_rc = source.view().meta_int_array(source.view().context, "maya.layer_is_recurrent", nullptr, 0, &recr_count);
    }
    // P0-03: Never let a mismatched maya.layer_is_recurrent mask override validated block_count!
    uint32_t n_layer = 0;
    if (has_block_count && block_count > 0) {
        n_layer = block_count;
        if (arr_rc == 1 && recr_count != block_count) {
            throw std::runtime_error(source.path() + ": maya.layer_is_recurrent has " + std::to_string(recr_count) +
                                     " entries, disagreeing with block_count " + std::to_string(block_count));
        }
    } else if (arr_rc == 1 && recr_count > 0) {
        n_layer = recr_count;
    } else {
        throw std::runtime_error(source.path() + ": missing layer count metadata");
    }
    if (n_layer == 0 || n_layer > 256)
        throw std::runtime_error(source.path() + ": invalid layer count " + std::to_string(n_layer));
    storage->is_recr.assign(n_layer, 0);
    storage->is_ple.assign(n_layer, 0);
    auto load_flags = [&](const char *key, std::vector<uint8_t> &dst) {
        uint32_t n = 0;
        const int brc = source.view().meta_bool_array(source.view().context, key, nullptr, 0, &n);
        if (brc == 1) {
            if (n != n_layer)
                throw std::runtime_error(source.path() + ": " + key + " has " + std::to_string(n) +
                                         " entries for " + std::to_string(n_layer) + " layers");
            std::vector<uint8_t> bvals(n, 0);
            if (source.view().meta_bool_array(source.view().context, key, bvals.data(), n, &n) != 1)
                throw std::runtime_error(source.path() + ": cannot read " + key);
            for (uint32_t i = 0; i < n_layer; ++i) dst[i] = bvals[i] ? 1u : 0u;
            return;
        }
        const int rc = source.view().meta_int_array(source.view().context, key, nullptr, 0, &n);
        if (rc == 0) return;
        if (rc != 1) throw std::runtime_error(source.path() + ": " + key + " is not a boolean or integer array");
        if (n != n_layer)
            throw std::runtime_error(source.path() + ": " + key + " has " + std::to_string(n) +
                                     " entries for " + std::to_string(n_layer) + " layers");
        std::vector<uint64_t> values(n);
        if (source.view().meta_int_array(source.view().context, key, values.data(), n, &n) != 1)
            throw std::runtime_error(source.path() + ": cannot read " + key);
        for (uint32_t i = 0; i < n_layer; ++i) {
            if (values[i] > 1)
                throw std::runtime_error(source.path() + ": " + key + " entry " + std::to_string(i) +
                                         " is not 0 or 1");
            dst[i] = static_cast<uint8_t>(values[i]);
        }
    };
    load_flags("maya.layer_is_recurrent", storage->is_recr);
    load_flags("maya.layer_is_side", storage->is_ple);
    storage->files.struct_size = sizeof(maya_model_files);
    storage->files.n_layer = n_layer;
    storage->files.is_recr = storage->is_recr.data();
    storage->files.is_ple = storage->is_ple.data();
    storage->files.gguf = &source.view();
    return storage;
}

role_binder::role_binder(const gguf_source &source, uint32_t n_layer)
    : source_(source), n_layer_(n_layer), is_recr_(n_layer, 0), is_ple_(n_layer, 0) {
    auto load = [&](const char * key, std::vector<uint8_t> & dst) {
        uint32_t n = 0;
        if (source_.view().meta_array(source_.view().context, key, nullptr, 0, &n) != 1 || n != n_layer_) return;
        std::vector<uint64_t> values(n);
        if (source_.view().meta_array(source_.view().context, key, values.data(), n, &n) != 1) return;
        for (uint32_t i = 0; i < n_layer_; ++i) dst[i] = values[i] ? 1 : 0;
    };
    load("maya.layer_is_recurrent", is_recr_);
    load("maya.layer_is_side", is_ple_);
}

int role_binder::tensor_cb(void *context, uint32_t role, const char *name, const int64_t *dims, size_t rank,
                           int required, int flat) {
    auto &self = *static_cast<role_binder *>(context);
    if (!name || !dims || rank == 0 || rank > 3) {
        if (self.error_.empty()) self.error_ = "invalid tensor request";
        return -1;
    }
    const q4::gguf_tensor *t = self.source_.file().tensor(name);
    const std::string expected = shape_text(dims, rank);
    if (!t) {
        if (!required) return 0;
        if (self.error_.empty()) {
            self.error_ = "missing tensor " + std::string(name) + " (layer " +
                          std::to_string(self.current_layer_) + ", expected shape " + expected + ")";
        }
        return -1;
    }
    int64_t want_n = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (dims[i] <= 0 || want_n > std::numeric_limits<int64_t>::max() / dims[i]) {
            if (self.error_.empty()) self.error_ = "invalid tensor dimensions for " + std::string(name);
            return -1;
        }
        want_n *= dims[i];
    }
    bool ok = true;
    for (size_t d = 0; d < 4; ++d) {
        const int64_t want = d < rank ? dims[d] : 1;
        ok = ok && t->ne[d] == want;
    }
    if (!ok && !(flat && t->nelements() == want_n)) {
        if (self.error_.empty()) {
            self.error_ = "tensor " + std::string(name) + " has shape " + t->shape_str() + ", expected " + expected;
        }
        return -1;
    }
    if (!q4::get_type_info(t->type) && t->type != q4::T_EXL3) {
        if (self.error_.empty()) {
            self.error_ = "tensor " + std::string(name) + " has unknown type id " + std::to_string(t->type);
        }
        return -1;
    }
    if (!t->data || t->nbytes == 0) {
        if (self.error_.empty()) self.error_ = "tensor " + std::string(name) + " has no mapped data";
        return -1;
    }
    self.bound_[{self.current_layer_, role}] = slot{t, std::string(name)};
    return 1;
}

int role_binder::bind_layer(const Module &module, maya_arch *arch, uint32_t layer, int required,
                            const geometry_values &geom) {
    if (!module || !arch || layer >= n_layer_) {
        if (error_.empty()) error_ = "invalid bind request";
        return -1;
    }
    current_layer_ = layer;
    maya_binder b{};
    b.struct_size = sizeof b;
    b.layer = layer;
    b.required = static_cast<uint32_t>(required != 0);
    b.draft = 0;
    b.recurrent = is_recr_[layer];
    b.side = is_ple_[layer];
    b.n_embd = geom.n_embd;
    b.hc_mult = geom.hc_mult;
    b.hc_low_rank = geom.hc_low_rank;
    b.ff_exp = geom.ff_exp;
    b.n_ff_shexp = geom.n_ff_shexp;
    b.value_dim = geom.value_dim;
    b.conv_dim = geom.conv_dim;
    b.ssm_dt_rank = geom.ssm_dt_rank;
    b.head_dim = geom.head_dim;
    b.heads = geom.heads;
    b.kv_heads = geom.kv_heads;
    b.indexer_head_size = geom.indexer_head_size;
    b.indexer_n_head = geom.indexer_n_head;
    b.ssm_d_conv = geom.ssm_d_conv;
    b.ssm_d_state = geom.ssm_d_state;
    b.ple_conv_kernel = geom.ple_conv_kernel;
    b.n_expert = geom.n_expert;
    b.context = this;
    b.tensor = &role_binder::tensor_cb;
    const int rc = module->bind(arch, &b);
    if (rc != 0) {
        if (error_.empty()) error_ = "module bind failed for layer " + std::to_string(layer);
        return -1;
    }
    return 0;
}

int role_binder::bind(const Module &module, maya_arch *arch, const geometry_values &geom) {
    for (uint32_t layer = 0; layer < n_layer_; ++layer) {
        if (bind_layer(module, arch, layer, 1, geom) != 0) return -1;
    }
    return 0;
}

const q4::gguf_tensor *role_binder::find(uint32_t layer, uint32_t role) const {
    const auto it = bound_.find({layer, role});
    return it == bound_.end() ? nullptr : it->second.tensor;
}

}  // namespace maya::loader
