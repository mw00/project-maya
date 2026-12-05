#include "maya/core/native_dense.hpp"
#include "maya/core/layout.hpp"
#include "maya/core/weights.hpp"
#include "maya/artifact/gguf_reader.hpp"
#include "maya/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>

namespace maya::core {
namespace {
constexpr int ggml_bf16 = 30;

bool eligible(const maya::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS and IQ4_XS. Other keys retain the packed BF16 fallback.
    if (name.ends_with(".ple_key.weight"))
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
struct DenseShard {
    std::unique_ptr<GgufFile> file;
    std::vector<TensorInfo> views;
};

std::vector<DenseShard> projection_shards(const std::vector<std::string>& paths, bool include_ple_key) {
    if (paths.empty()) throw std::runtime_error("at least one GGUF shard is required");
    std::vector<DenseShard> shards;
    std::set<std::string> seen_names;
    std::set<uint64_t> split_numbers;
    uint64_t split_count = 0, split_tensors = 0;
    ModelGeometry geometry;
    for (const auto& path : paths) {
        DenseShard shard{std::make_unique<GgufFile>(path), {}};
        const auto& gguf = *shard.file;
        const auto* count = gguf.get("split.count");
        const auto* number = gguf.get("split.no");
        const auto* tensors = gguf.get("split.tensors.count");
        if (shards.empty()) {
            geometry = ModelGeometry::from_gguf(gguf);
            if (count && number && tensors && number->u == 0) {
                split_count = count->u;
                split_tensors = tensors->u;
            }
        } else if (gguf.get("general.architecture")) {
            const auto err = check_architecture(gguf);
            if (!err.empty()) throw std::runtime_error(err);
        } else if (!split_count || !count || !number || !tensors || count->u != split_count ||
                   number->u == 0 || number->u >= split_count || tensors->u != split_tensors) {
            throw std::runtime_error("additional shard must match the architecture-validated first shard's split metadata");
        }
        if (number && !split_numbers.insert(number->u).second)
            throw std::runtime_error("duplicate split shard number");
        for (const auto& tensor : gguf.tensors()) {
            const auto& name = tensor.name;
            if (!name.starts_with("blk.") || std::atoi(name.c_str() + 4) >= geometry.n_layers) continue;
            const bool native = maya::kernels::native_mmvq_supported(tensor.type);
            if (!native && tensor.type != ggml_bf16) continue;
            if (name.ends_with(".attn_qkv_gate.weight")) {
                // conversion/qwen4exp.py::_merge_shared_input concatenates [qkv | gate] on output rows.
                const uint64_t cols = geometry.n_embd, qkv = geometry.ssm_conv_channels, gate = geometry.ssm_value_dim;
                if (tensor.shape.size() != 2 || tensor.shape[0] != cols || tensor.shape[1] != qkv + gate)
                    throw std::runtime_error("incompatible merged matrix " + name);
                if (!native) continue;  // The pack already has the two BF16 views.
                const auto qkv_bytes = maya::kernels::native_mmvq_weight_bytes(tensor.type, (int)cols, (int)qkv);
                if (qkv_bytes > UINT64_MAX - tensor.offset) throw std::runtime_error("offset overflow " + name);
                const auto prefix = name.substr(0, name.rfind(".attn_qkv_gate.weight"));
                shard.views.push_back({prefix + ".attn_qkv.weight", {cols, qkv}, tensor.type, tensor.offset});
                shard.views.push_back({prefix + ".attn_gate.weight", {cols, gate}, tensor.type, tensor.offset + qkv_bytes});
            } else if (eligible(tensor, include_ple_key)) {
                if (tensor.shape.size() != 2) throw std::runtime_error("incompatible matrix " + name);
                if (native) shard.views.push_back(tensor);
            }
        }
        for (const auto& view : shard.views) {
            if (!seen_names.insert(view.name).second) throw std::runtime_error("duplicate tensor " + view.name);
        }
        shards.push_back(std::move(shard));
    }
    return shards;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& shard : projection_shards(shards, include_ple_key))
            for (const auto& view : shard.views) out.insert(view.name);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

NativeDense::~NativeDense() {
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key) {
    if (loaded_) { err = "native dense: already loaded"; return false; }
    try {
        std::vector<Pending> pending;
        int max_in = 0;
        uint64_t total = 0;
        for (const auto& shard : projection_shards(shards, include_ple_key)) {
            const auto& gguf = *shard.file;
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !maya::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
            }
            for (const auto& tensor : shard.views) {
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached: " + tensor.name; return false; }
                if (!ref.quantized() ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = maya::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                void* allocation = nullptr;
                auto status = cudaMalloc(&allocation, bytes);
                DevicePtr data(allocation);
                if (status == cudaSuccess)
                    status = cudaMemcpy(data.get(), gguf.tensor_data(tensor), bytes, cudaMemcpyHostToDevice);
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data)});
            }
        }
        if (pending.empty()) {
            loaded_ = true;
            return true;
        }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, maya::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            weights_.push_back(item.data.release());
        }
        scratch_ = scratch.release();
        bytes_ = total;
        loaded_ = true;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
} // namespace maya::core
