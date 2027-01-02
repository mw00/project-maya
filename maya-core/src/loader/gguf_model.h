// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "include/maya/blocks.h"
#include "include/maya/gguf_view.h"
#include "modules.h"
#include "q4_gguf.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace maya::loader {

// Host view of one GGUF file for module creation and tensor binding.
class gguf_source {
public:
    static std::unique_ptr<gguf_source> open(const std::string &path);
    static std::unique_ptr<gguf_source> from_opened(std::unique_ptr<q4::gguf_model_file> file,
                                                    const std::string &validated_prefix = std::string());
    static std::unique_ptr<gguf_source> open_verified(
        const std::shared_ptr<const q4::h3::verified_shard_set> &verified,
        const std::string &validated_prefix = std::string());

    // Packed MXFP8 row stride helper: 33 bytes per 32-element block (1 E8M0 scale + 32 E4M3 codes).
    static uint64_t packed_mxfp8_row_bytes(int64_t ne0) noexcept;
    // True when a type-43 (T_F8_E4M3) tensor carries packed MXFP8 physical extents (33 B per 32 elements).
    static bool is_packed_mxfp8_tensor(const q4::gguf_tensor &t) noexcept;
    // Physical bytes per row for t, returning 264 B for 256-dim packed MXFP8 and q4::row_bytes otherwise.
    static uint64_t effective_tensor_row_bytes(const q4::gguf_tensor &t);

    const maya_gguf_view &view() const { return view_; }
    const q4::gguf_model_file &file() const { return *file_; }
    q4::gguf_model_file &mutable_file() const noexcept { return *file_; }
    const std::string &path() const { return file_->path(); }
    const std::string &architecture() const { return architecture_; }
    // "maya.meta_prefix" when present, otherwise the architecture.
    const std::string &prefix() const { return prefix_; }

    bool get_u32(const std::string &key, uint32_t &out) const;
    bool get_f32(const std::string &key, float &out) const;
    bool get_str(const std::string &key, std::string &out) const;
    bool get_array(const std::string &key, std::vector<uint64_t> &out) const;
    bool get_int_array(const std::string &key, std::vector<uint64_t> &out) const;
    bool get_bool_array(const std::string &key, std::vector<uint8_t> &out) const;

private:
    gguf_source() = default;

    static int meta_u64_cb(const void *ctx, const char *key, uint64_t *out);
    static int meta_f32_cb(const void *ctx, const char *key, float *out);
    static int meta_str_cb(const void *ctx, const char *key, const char **out, uint32_t *len);
    static int meta_array_cb(const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *count);
    static int tensor_cb(const void *ctx, const char *name, maya_gguf_tensor *out);
    static int has_key_prefix_cb(const void *ctx, const char *prefix);
    static int meta_bool_cb(const void *ctx, const char *key, int *out);
    static int meta_int_array_cb(const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *count);
    static int meta_bool_array_cb(const void *ctx, const char *key, uint8_t *out, uint32_t cap, uint32_t *count);

    std::unique_ptr<q4::gguf_model_file> file_;
    std::string architecture_;
    std::string prefix_;
    maya_gguf_view view_{};
};

// Geometry passed to module binding. The recipe modules read their own
// metadata through the view; the Qwen4 module reads these fields.
struct geometry_values {
    int64_t n_embd = 0, hc_mult = 0, hc_low_rank = 0, ff_exp = 0, n_ff_shexp = 0;
    int64_t value_dim = 0, conv_dim = 0, ssm_dt_rank = 0, head_dim = 0, heads = 0, kv_heads = 0;
    int64_t indexer_head_size = 0, indexer_n_head = 0, ssm_d_conv = 0, ssm_d_state = 0;
    int64_t ple_conv_kernel = 0, n_expert = 0;
};

geometry_values read_geometry(const gguf_source &source);

// Layer geometry handed to module create: is_recr / is_ple arrays and the
// GGUF view pointer. The vectors own the arrays for the lifetime of the holder.
struct model_files_storage {
    std::vector<uint8_t> is_recr, is_ple;
    maya_model_files files{};

    model_files_storage() = default;
    model_files_storage(model_files_storage &&) = delete;
    model_files_storage &operator=(model_files_storage &&) = delete;
    model_files_storage(const model_files_storage &) = delete;
    model_files_storage &operator=(const model_files_storage &) = delete;
};

std::unique_ptr<model_files_storage> make_model_files(const gguf_source &source);

// Resolves tensor requests from module bind() against the GGUF directory,
// checking presence, shape (with the flat element-count rule) and type. The
// first failure is kept as a message for the user.
class role_binder {
public:
    role_binder(const gguf_source &source, uint32_t n_layer);

    // Binds every layer of the instance; returns 0 or fills error().
    int bind(const Module &module, maya_arch *arch, const geometry_values &geom);
    int bind_layer(const Module &module, maya_arch *arch, uint32_t layer, int required,
                   const geometry_values &geom);

    const q4::gguf_tensor *find(uint32_t layer, uint32_t role) const;
    const std::string &error() const { return error_; }
    uint32_t n_layer() const { return n_layer_; }
    size_t bound_slot_count() const { return bound_.size(); }
    std::vector<std::string> bound_tensor_names() const {
        std::vector<std::string> out;
        out.reserve(bound_.size());
        for (const auto &kv : bound_) out.push_back(kv.second.name);
        return out;
    }
    template <class Fn>
    void for_each_bound(Fn &&fn) const {
        for (const auto &kv : bound_) {
            fn(kv.first.first, kv.first.second, kv.second.tensor);
        }
    }

private:
    struct slot {
        const q4::gguf_tensor *tensor = nullptr;
        std::string name;
    };
    const gguf_source &source_;
    uint32_t n_layer_;
    std::vector<uint8_t> is_recr_, is_ple_;
    std::map<std::pair<uint32_t, uint32_t>, slot> bound_;
    uint32_t current_layer_ = 0;
    std::string error_;

    static int tensor_cb(void *context, uint32_t role, const char *name, const int64_t *dims, size_t rank,
                         int required, int flat);
};

}  // namespace maya::loader
