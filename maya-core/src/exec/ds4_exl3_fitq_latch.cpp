// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// ds4_exl3_fitq_latch.cpp - Shared-core implementation of:
//   1. FirstFaultLatch (lock-free fast-path, mutex-safe first-fault capture)
//   2. Explicit clean FITQ refusal for non-Qwen4MoE plug-in modules
//   3. DS4 EXL3 2.9 bpw spec & heterogeneous mixed dense batch GPU dispatch
#include "ds4_exl3_fitq_latch.h"

#include "cpu/q4_cpu_exl3.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace maya::exec {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char &c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool starts_with(const std::string &s, const std::string &prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string &s, const std::string &suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string trim_ascii(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string make_fitq_refusal_message(const std::string &module_id, const char *kind_label,
                                      const std::string &offending_item, const std::string &reason) {
    const std::string mod = module_id.empty() ? std::string("unknown") : module_id;
    std::ostringstream os;
    os << "FITQ weight format is unsupported for plug-in module '" << mod << "' (offending "
       << kind_label << " '" << offending_item << "': " << reason
       << "). Use a GGUF or EXL3 checkpoint instead; FITQ is supported only by qwen4moe.";
    return os.str();
}

}  // namespace

// ============================================================================
// 1. FirstFaultLatch
// ============================================================================

const char *fault_code_name(FaultCode code) noexcept {
    switch (code) {
    case FaultCode::None:            return "None";
    case FaultCode::NonFinite:       return "NonFinite";
    case FaultCode::BoundsError:     return "BoundsError";
    case FaultCode::BackendError:    return "BackendError";
    case FaultCode::FitqUnsupported: return "FitqUnsupported";
    case FaultCode::Exl3Invalid:     return "Exl3Invalid";
    case FaultCode::ShapeMismatch:   return "ShapeMismatch";
    case FaultCode::RuntimeError:    return "RuntimeError";
    default:                         return "Unknown";
    }
}

std::string FaultRecord::format() const {
    if (!latched) return {};
    std::ostringstream os;
    os << "[first-fault layer=" << layer_idx
       << " chunk=" << chunk_idx
       << " tok_off=" << token_offset
       << " n_tok=" << n_tokens
       << " slot=" << seq_slot
       << " stage=" << (stage.empty() ? "unknown" : stage)
       << " op=" << (op_name.empty() ? "unknown" : op_name)
       << " code=" << error_code << "(" << fault_code_name(static_cast<FaultCode>(error_code)) << ")] "
       << detail;
    if (total_faults > 1u) {
        os << " (cascading_faults=" << (total_faults - 1u) << ")";
    }
    return os.str();
}

bool FirstFaultLatch::record(const FaultRecord &rec) {
    total_faults_.fetch_add(1u, std::memory_order_acq_rel);
    // Lock-free fast path once the first fault has been latched.
    if (tripped_.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (tripped_.load(std::memory_order_relaxed)) {
        return false;
    }
    first_              = rec;
    first_.latched      = true;
    first_.total_faults = 1u;
    tripped_.store(true, std::memory_order_release);
    return true;
}

bool FirstFaultLatch::record(const ExecutionContext &ctx, FaultCode code, const std::string &detail) {
    FaultRecord rec{};
    rec.latched      = true;
    rec.layer_idx    = ctx.layer_idx;
    rec.chunk_idx    = ctx.chunk_idx;
    rec.token_offset = ctx.token_offset;
    rec.n_tokens     = ctx.n_tokens;
    rec.seq_slot     = ctx.seq_slot;
    rec.stage        = ctx.stage;
    rec.op_name      = ctx.op_name;
    rec.error_code   = static_cast<int32_t>(code);
    rec.detail       = detail;
    return record(rec);
}

bool FirstFaultLatch::record(int32_t layer_idx, int32_t chunk_idx, uint32_t token_offset, uint32_t n_tokens,
                             uint32_t seq_slot, const std::string &stage, const std::string &op_name,
                             int32_t error_code, const std::string &detail) {
    FaultRecord rec{};
    rec.latched      = true;
    rec.layer_idx    = layer_idx;
    rec.chunk_idx    = chunk_idx;
    rec.token_offset = token_offset;
    rec.n_tokens     = n_tokens;
    rec.seq_slot     = seq_slot;
    rec.stage        = stage;
    rec.op_name      = op_name;
    rec.error_code   = error_code;
    rec.detail       = detail;
    return record(rec);
}

bool FirstFaultLatch::has_fault() const noexcept {
    return tripped_.load(std::memory_order_acquire);
}

uint64_t FirstFaultLatch::total_faults() const noexcept {
    return total_faults_.load(std::memory_order_acquire);
}

FaultRecord FirstFaultLatch::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    FaultRecord out = first_;
    out.total_faults = total_faults_.load(std::memory_order_acquire);
    return out;
}

std::string FirstFaultLatch::format() const {
    return snapshot().format();
}

void FirstFaultLatch::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    first_ = FaultRecord{};
    total_faults_.store(0u, std::memory_order_relaxed);
    tripped_.store(false, std::memory_order_release);
}

FaultCode classify_fault_message(const std::string &msg) noexcept {
    const std::string low = to_lower_ascii(msg);
    if (low.find("non-finite") != std::string::npos || low.find("nan") != std::string::npos ||
        low.find("inf") != std::string::npos) {
        return FaultCode::NonFinite;
    }
    if (low.find("fitq") != std::string::npos) {
        return FaultCode::FitqUnsupported;
    }
    if (low.find("exl3") != std::string::npos) {
        return FaultCode::Exl3Invalid;
    }
    if (low.find("out of range") != std::string::npos || low.find("overflow") != std::string::npos ||
        low.find("empty input") != std::string::npos || low.find("too long") != std::string::npos) {
        return FaultCode::BoundsError;
    }
    if (low.find("shape") != std::string::npos || low.find("mismatch") != std::string::npos) {
        return FaultCode::ShapeMismatch;
    }
    if (low.find("cuda") != std::string::npos || low.find("hip") != std::string::npos ||
        low.find("backend") != std::string::npos || low.find("device") != std::string::npos) {
        return FaultCode::BackendError;
    }
    return FaultCode::RuntimeError;
}

// ============================================================================
// 2. Explicit clean FITQ refusal
// ============================================================================

bool module_supports_fitq(const std::string &module_id) {
    return to_lower_ascii(module_id) == "qwen4moe";
}

bool is_fitq_filename(const std::string &path) {
    const std::string low = to_lower_ascii(path);
    return ends_with(low, ".fitq") || ends_with(low, ".fitq.json");
}

bool is_fitq_tensor_name(const std::string &name) {
    const std::string low = to_lower_ascii(name);
    return starts_with(low, "fitq.") || ends_with(low, ".fitq") || low.find(".fitq.") != std::string::npos;
}

bool is_fitq_metadata_kv(const q4::gguf_kv &kv) {
    const std::string low_k = to_lower_ascii(kv.key);
    if (starts_with(low_k, "fitq.") || ends_with(low_k, ".fitq") || low_k.find(".fitq.") != std::string::npos) {
        return true;
    }
    if (kv.type == q4::gv::str) {
        const std::string low_v = to_lower_ascii(kv.s);
        if (low_v == "fitq" &&
            (low_k == "format" || low_k == "maya.format" || low_k == "general.file_type" ||
             low_k == "general.quantization_format" || ends_with(low_k, ".format") ||
             ends_with(low_k, ".quant_format"))) {
            return true;
        }
    }
    return false;
}

FitqRefusalCheck check_fitq_tensor(const std::string &module_id, const q4::gguf_tensor &tensor) {
    FitqRefusalCheck out{};
    out.module_id = module_id;

    if (tensor.type == q4::T_FITQ || tensor.fq != nullptr) {
        out.detected       = true;
        out.offending_item = tensor.name;
        out.reason         = "tensor_type_T_FITQ";
    } else if (tensor.type == q4::T_FITQ_TABLE || tensor.fqt != nullptr) {
        out.detected       = true;
        out.offending_item = tensor.name;
        out.reason         = "tensor_type_T_FITQ_TABLE";
    } else if (is_fitq_tensor_name(tensor.name)) {
        out.detected       = true;
        out.offending_item = tensor.name;
        out.reason         = "tensor_name_fitq";
    }

    if (!out.detected || module_supports_fitq(module_id)) {
        out.allowed = true;
        return out;
    }
    out.allowed = false;
    out.message = make_fitq_refusal_message(module_id, "tensor", out.offending_item, out.reason);
    return out;
}

FitqRefusalCheck check_fitq_policy(const std::string &module_id, const q4::gguf_model_file &file) {
    FitqRefusalCheck out{};
    out.module_id = module_id;
    const char *kind_label = "file";

    if (file.is_fitq()) {
        out.detected       = true;
        out.offending_item = file.path();
        out.reason         = "container_fitq";
        kind_label         = "file";
    }
    if (!out.detected && is_fitq_filename(file.path())) {
        out.detected       = true;
        out.offending_item = file.path();
        out.reason         = "file_extension_fitq";
        kind_label         = "file";
    }
    if (!out.detected) {
        for (size_t i = 0; i < file.n_parts(); ++i) {
            if (is_fitq_filename(file.part_path(i))) {
                out.detected       = true;
                out.offending_item = file.part_path(i);
                out.reason         = "file_extension_fitq";
                kind_label         = "file";
                break;
            }
        }
    }
    if (!out.detected) {
        for (const q4::gguf_tensor &t : file.tensors()) {
            const FitqRefusalCheck tc = check_fitq_tensor(module_id, t);
            if (tc.detected) {
                return tc;
            }
        }
    }
    if (!out.detected) {
        for (const q4::gguf_kv &kv : file.kvs()) {
            if (is_fitq_metadata_kv(kv)) {
                out.detected       = true;
                out.offending_item = (kv.type == q4::gv::str && !kv.s.empty())
                                         ? (kv.key + "=" + kv.s)
                                         : kv.key;
                out.reason         = "metadata_fitq";
                kind_label         = "metadata";
                break;
            }
        }
    }

    if (!out.detected || module_supports_fitq(module_id)) {
        out.allowed = true;
        return out;
    }
    out.allowed = false;
    out.message = make_fitq_refusal_message(module_id, kind_label, out.offending_item, out.reason);
    return out;
}

void enforce_fitq_tensor(const std::string &module_id, const q4::gguf_tensor &tensor) {
    const FitqRefusalCheck chk = check_fitq_tensor(module_id, tensor);
    if (!chk.allowed) {
        throw q4::error(chk.message);
    }
}

void enforce_fitq_policy(const std::string &module_id, const q4::gguf_model_file &file) {
    const FitqRefusalCheck chk = check_fitq_policy(module_id, file);
    if (!chk.allowed) {
        throw q4::error(chk.message);
    }
}

// ============================================================================
// 3. DS4 EXL3 2.9 bpw specification & heterogeneous mixed dense batch dispatch
// ============================================================================

size_t Ds4Exl3TensorSpec::expected_bytes() const noexcept {
    if (n_out == 0u || n_in == 0u || (n_in & 255u) != 0u || !maya::exl3::valid_bits_x2(bits_x2)) {
        return 0u;
    }
    const size_t n_tiles = static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256u);
    return n_tiles * maya::exl3::tile_bytes(bits_x2);
}

void Ds4Exl3TensorSpec::validate() const {
    if (name.empty()) {
        throw std::invalid_argument("Ds4Exl3TensorSpec: tensor name must be non-empty");
    }
    if (n_out == 0u || n_in == 0u || (n_in & 255u) != 0u) {
        throw std::invalid_argument("Ds4Exl3TensorSpec(" + name +
                                    "): n_out must be > 0 and n_in must be a positive multiple of 256");
    }
    if (!maya::exl3::valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("Ds4Exl3TensorSpec(" + name + "): unsupported EXL3 bits_x2=" +
                                    std::to_string(bits_x2));
    }
    const size_t want = expected_bytes();
    if (!packed_bytes.empty() && packed_bytes.size() != want) {
        throw std::invalid_argument("Ds4Exl3TensorSpec(" + name + "): packed_bytes size " +
                                    std::to_string(packed_bytes.size()) + " != expected " +
                                    std::to_string(want));
    }
}

void Ds4Exl3Spec::clear() {
    tensors.clear();
    index_by_name.clear();
}

void Ds4Exl3Spec::add_tensor(Ds4Exl3TensorSpec spec) {
    spec.validate();
    auto it = index_by_name.find(spec.name);
    if (it != index_by_name.end()) {
        tensors[it->second] = std::move(spec);
    } else {
        index_by_name.emplace(spec.name, tensors.size());
        tensors.push_back(std::move(spec));
    }
}

const Ds4Exl3TensorSpec *Ds4Exl3Spec::find(const std::string &name) const {
    auto it = index_by_name.find(name);
    if (it == index_by_name.end()) return nullptr;
    return &tensors[it->second];
}

double Ds4Exl3Spec::effective_bpw() const noexcept {
    double total_bits  = 0.0;
    double total_elems = 0.0;
    for (const auto &t : tensors) {
        const double elems = static_cast<double>(t.n_out) * static_cast<double>(t.n_in);
        total_elems += elems;
        total_bits  += elems * t.bpw();
    }
    return total_elems > 0.0 ? (total_bits / total_elems) : 0.0;
}

bool Ds4Exl3Spec::is_heterogeneous() const noexcept {
    if (tensors.size() < 2u) return false;
    const uint32_t first = tensors[0].bits_x2;
    for (size_t i = 1; i < tensors.size(); ++i) {
        if (tensors[i].bits_x2 != first) return true;
    }
    return false;
}

void Ds4Exl3Spec::validate_all() const {
    if (!std::isfinite(target_bpw) || target_bpw < 1.5 || target_bpw > 8.0) {
        throw std::invalid_argument("Ds4Exl3Spec: target_bpw must be in [1.5, 8.0]");
    }
    for (const auto &t : tensors) {
        t.validate();
    }
}

Ds4Exl3Spec Ds4Exl3Spec::make_ds4_2p9bpw_profile(uint32_t n_layer, uint32_t n_embd, uint32_t q_lora_rank,
                                                 uint32_t kv_lora_rank, uint32_t n_head, uint32_t n_ff,
                                                 uint32_t n_expert) {
    Ds4Exl3Spec spec{};
    spec.target_bpw = 2.9;
    auto push = [&](int32_t il, const std::string &suffix, uint32_t n_out, uint32_t n_in,
                    uint32_t bits_x2, bool had, bool is_moe) {
        if (n_out == 0u || n_in == 0u || (n_in & 255u) != 0u) return;
        Ds4Exl3TensorSpec ts{};
        ts.name         = "blk." + std::to_string(il) + "." + suffix;
        ts.layer_idx    = il;
        ts.n_out        = n_out;
        ts.n_in         = n_in;
        ts.bits_x2      = bits_x2;
        ts.has_hadamard = had;
        ts.is_moe       = is_moe;
        spec.add_tensor(std::move(ts));
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        // Sensitive attention projections at higher precision (4.0..6.0 bpw)
        push(static_cast<int32_t>(il), "attn_q_a.weight", q_lora_rank, n_embd, 12u, true, false);
        push(static_cast<int32_t>(il), "attn_kv.weight", kv_lora_rank, n_embd, 8u, true, false);
        push(static_cast<int32_t>(il), "attn_q_b.weight", n_head * kv_lora_rank, q_lora_rank, 8u, true, false);
        push(static_cast<int32_t>(il), "attn_output.weight", n_embd, n_head * kv_lora_rank, 8u, false, false);
        // Shared experts at 3.5..4.0 bpw
        push(static_cast<int32_t>(il), "ffn_gate_shexp.weight", n_ff, n_embd, 7u, true, false);
        push(static_cast<int32_t>(il), "ffn_up_shexp.weight", n_ff, n_embd, 8u, false, false);
        push(static_cast<int32_t>(il), "ffn_down_shexp.weight", n_embd, n_ff, 7u, true, false);
        // Routed experts carry the bulk of weights at 2.5..3.0 bpw (pulling effective bpw to ~2.9)
        if (n_expert > 0u) {
            const uint32_t moe_gate_bx2 = (il % 3u == 0u) ? 6u : 5u;
            const uint32_t moe_up_bx2   = (il % 2u == 0u) ? 6u : 5u;
            const uint32_t moe_down_bx2 = 6u;
            push(static_cast<int32_t>(il), "ffn_gate_exps.weight", n_ff * n_expert, n_embd, moe_gate_bx2, true, true);
            push(static_cast<int32_t>(il), "ffn_up_exps.weight", n_ff * n_expert, n_embd, moe_up_bx2, true, true);
            push(static_cast<int32_t>(il), "ffn_down_exps.weight", n_embd * n_expert, n_ff, moe_down_bx2, true, true);
        }
    }
    return spec;
}

bool Ds4Exl3Spec::parse_from_gguf_metadata(const q4::gguf_model_file &file, Ds4Exl3Spec &out) {
    float bpw_f = 0.0f;
    bool found = false;
    if (file.get("deepseek41.exl3.target_bpw", bpw_f) || file.get("exl3.target_bpw", bpw_f)) {
        out.target_bpw = static_cast<double>(bpw_f);
        found = true;
    }
    std::string kmap;
    if (!file.get("deepseek41.exl3.k_map", kmap) && !file.get("exl3.k_map", kmap)) {
        return found;
    }
    found = true;
    // Format: semicolon- or newline-separated "tensor_name:bits_x2[:had]" entries.
    size_t pos = 0;
    while (pos < kmap.size()) {
        size_t end = kmap.find_first_of(";\n", pos);
        if (end == std::string::npos) end = kmap.size();
        const std::string entry = trim_ascii(kmap.substr(pos, end - pos));
        pos = end + 1;
        if (entry.empty()) continue;

        const size_t c1 = entry.find(':');
        if (c1 == std::string::npos) continue;
        const std::string tname = trim_ascii(entry.substr(0, c1));
        const size_t c2 = entry.find(':', c1 + 1);
        const std::string bx_s = trim_ascii(c2 == std::string::npos ? entry.substr(c1 + 1)
                                                                    : entry.substr(c1 + 1, c2 - c1 - 1));
        const std::string had_s = (c2 == std::string::npos) ? std::string() : trim_ascii(entry.substr(c2 + 1));

        uint32_t bx2 = 0u;
        try {
            bx2 = static_cast<uint32_t>(std::stoul(bx_s));
        } catch (...) {
            continue;
        }
        if (!maya::exl3::valid_bits_x2(bx2)) continue;
        const q4::gguf_tensor *gt = file.tensor(tname);
        if (!gt || gt->ne[0] <= 0 || gt->ne[1] <= 0 || (gt->ne[0] & 255) != 0) continue;

        Ds4Exl3TensorSpec ts{};
        ts.name         = tname;
        ts.n_in         = static_cast<uint32_t>(gt->ne[0]);
        ts.n_out        = static_cast<uint32_t>(gt->ne[1]);
        ts.bits_x2      = bx2;
        ts.has_hadamard = (had_s == "1" || to_lower_ascii(had_s) == "true" || to_lower_ascii(had_s) == "had");
        out.add_tensor(std::move(ts));
    }
    return found;
}

void Ds4Exl3MixedBatch::clear() {
    items_.clear();
}

void Ds4Exl3MixedBatch::reserve(size_t n) {
    items_.reserve(n);
}

void Ds4Exl3MixedBatch::add_exl3(const std::string &name, const uint8_t *d_exl3, uint32_t n_out, uint32_t n_in,
                                 uint32_t bits_x2, bool has_hadamard, float *d_y, int32_t epi, float alpha) {
    Ds4MixedBatchItem it{};
    it.kind         = Ds4DenseWeightKind::Exl3;
    it.name         = name;
    it.n_out        = n_out;
    it.n_in         = n_in;
    it.d_y          = d_y;
    it.epi          = epi;
    it.alpha        = alpha;
    it.d_exl3       = d_exl3;
    it.bits_x2      = bits_x2;
    it.has_hadamard = has_hadamard;
    items_.push_back(std::move(it));
}

void Ds4Exl3MixedBatch::add_gguf(const std::string &name, const q4_wdesc &w, float *d_y,
                                 int32_t epi, float alpha, const float *col_scale) {
    Ds4MixedBatchItem it{};
    it.kind      = Ds4DenseWeightKind::Gguf;
    it.name      = name;
    it.n_out     = w.n_out > 0 ? static_cast<uint32_t>(w.n_out) : 0u;
    it.n_in      = w.n_in > 0 ? static_cast<uint32_t>(w.n_in) : 0u;
    it.d_y       = d_y;
    it.epi       = epi;
    it.alpha     = alpha;
    it.col_scale = col_scale;
    it.gguf_w    = w;
    items_.push_back(std::move(it));
}

bool Ds4Exl3MixedBatch::has_exl3() const noexcept {
    for (const auto &it : items_) {
        if (it.kind == Ds4DenseWeightKind::Exl3) return true;
    }
    return false;
}

bool Ds4Exl3MixedBatch::is_mixed() const noexcept {
    bool seen_exl3 = false;
    bool seen_gguf = false;
    uint32_t first_bx2 = 0u;
    for (const auto &it : items_) {
        if (it.kind == Ds4DenseWeightKind::Exl3) {
            if (!seen_exl3) {
                seen_exl3 = true;
                first_bx2 = it.bits_x2;
            } else if (it.bits_x2 != first_bx2) {
                return true;
            }
        } else {
            seen_gguf = true;
        }
    }
    return seen_exl3 && seen_gguf;
}

void Ds4Exl3MixedBatch::validate(const float *d_x, uint32_t T) const {
    if (items_.empty()) return;
    if (T == 0u || d_x == nullptr) {
        throw std::invalid_argument("Ds4Exl3MixedBatch: T must be > 0 and d_x must be non-null");
    }
    const uint32_t common_in = items_[0].n_in;
    if (common_in == 0u) {
        throw std::invalid_argument("Ds4Exl3MixedBatch: n_in must be > 0");
    }
    for (size_t i = 0; i < items_.size(); ++i) {
        const auto &it = items_[i];
        if (it.d_y == nullptr) {
            throw std::invalid_argument("Ds4Exl3MixedBatch(" + it.name + "): null output pointer");
        }
        if (it.n_out == 0u || it.n_in != common_in) {
            throw std::invalid_argument("Ds4Exl3MixedBatch(" + it.name + "): shape mismatch (n_in=" +
                                        std::to_string(it.n_in) + " expected " + std::to_string(common_in) + ")");
        }
        if (it.kind == Ds4DenseWeightKind::Exl3) {
            if (it.d_exl3 == nullptr) {
                throw std::invalid_argument("Ds4Exl3MixedBatch(" + it.name + "): null EXL3 device weight");
            }
            if ((it.n_in & 255u) != 0u) {
                throw std::invalid_argument("Ds4Exl3MixedBatch(" + it.name +
                                            "): EXL3 n_in must be a multiple of 256");
            }
            if (!maya::exl3::valid_bits_x2(it.bits_x2)) {
                throw std::invalid_argument("Ds4Exl3MixedBatch(" + it.name + "): invalid EXL3 bits_x2=" +
                                            std::to_string(it.bits_x2));
            }
        } else {
            if (it.gguf_w.data == nullptr) {
                throw std::invalid_argument("Ds4Exl3MixedBatch(" + it.name + "): null GGUF weight data");
            }
            if (it.gguf_w.type == q4::T_FITQ || it.gguf_w.type == q4::T_FITQ_TABLE) {
                throw q4::error(make_fitq_refusal_message("ds4", "tensor", it.name, "tensor_type_T_FITQ"));
            }
        }
    }
}

Ds4MixedBatchStats Ds4Exl3MixedBatch::execute(q4_dev_ops &ops, const q4_launch &launch, const float *d_x,
                                              uint32_t T, bool repeatable, bool ds4_exact_prefill_t32,
                                              FirstFaultLatch *latch, const ExecutionContext *ctx) const {
    Ds4MixedBatchStats st{};
    if (items_.empty()) return st;

    auto record_err = [&](const std::string &op_suffix, const std::exception &e) {
        if (!latch) return;
        ExecutionContext c = ctx ? *ctx : ExecutionContext{};
        if (c.stage.empty()) c.stage = (T == 1u) ? "decode" : "prefill";
        c.op_name = op_suffix.empty() ? "ds4_exl3_mixed_batch" : op_suffix;
        latch->record(c, classify_fault_message(e.what()), e.what());
    };

    try {
        validate(d_x, T);
    } catch (const std::exception &e) {
        record_err("ds4_exl3_mixed_batch_validate", e);
        throw;
    }

    st.total_items = static_cast<uint32_t>(items_.size());
    std::set<uint32_t> bx2_set;

    q4_launch l_gguf = launch;
    if (ds4_exact_prefill_t32 && T >= 32u) {
        l_gguf.mode.fast        = 0;
        l_gguf.mode.prompt_fast = 0;
    }

    // Collect GGUF items that can be fused into mm_multi (up to 4 per launch)
    // while dispatching EXL3 items at their exact individual bit-widths.
    q4a_mm gguf_group[4]{};
    int    gguf_n = 0;
    auto flush_gguf_group = [&]() {
        if (gguf_n <= 0) return;
        if (!repeatable && gguf_n > 1) {
            ops.mm_multi(l_gguf, gguf_group, gguf_n);
            ++st.gguf_launches;
        } else {
            for (int k = 0; k < gguf_n; ++k) {
                ops.mm(l_gguf, gguf_group[k]);
                ++st.gguf_launches;
            }
        }
        gguf_n = 0;
    };

    for (const auto &it : items_) {
        try {
            if (it.kind == Ds4DenseWeightKind::Exl3) {
                ++st.exl3_items;
                bx2_set.insert(it.bits_x2);

                q4a_ds4 a{};
                a.op     = q4_ds4_exl3_gemm;
                a.T      = static_cast<int32_t>(T);
                a.E      = static_cast<int32_t>(it.n_out);
                a.D      = static_cast<int32_t>(it.n_in);
                a.kv_fmt = static_cast<int32_t>(it.bits_x2);
                a.mode   = it.has_hadamard ? 1 : 0;
                a.raw_u8 = it.d_exl3;
                a.x      = d_x;
                a.out    = it.d_y;
                ops.ds4_ext(launch, a);
                ++st.exl3_launches;

                if (it.epi == q4_epi_scale && it.alpha != 1.0f) {
                    q4a_elem sc{};
                    sc.op    = q4_elem_scale;
                    sc.a     = it.d_y;
                    sc.lda   = static_cast<int32_t>(it.n_out);
                    sc.y     = it.d_y;
                    sc.ldy   = static_cast<int32_t>(it.n_out);
                    sc.rows  = static_cast<int32_t>(T);
                    sc.n     = static_cast<int32_t>(it.n_out);
                    sc.alpha = it.alpha;
                    ops.elem(launch, sc);
                    ++st.exl3_launches;
                }
            } else {
                ++st.gguf_items;
                q4a_mm m{};
                m.w         = it.gguf_w;
                m.x         = d_x;
                m.ldx       = it.gguf_w.n_in;
                m.y         = it.d_y;
                m.ldy       = it.gguf_w.n_out;
                m.T         = static_cast<int32_t>(T);
                m.epi       = it.epi;
                m.alpha     = it.alpha;
                m.col_scale = it.col_scale;
                if (it.epi == q4_epi_none && it.col_scale == nullptr) {
                    gguf_group[gguf_n++] = m;
                    if (gguf_n == 4) flush_gguf_group();
                } else {
                    flush_gguf_group();
                    ops.mm(l_gguf, m);
                    ++st.gguf_launches;
                }
            }
        } catch (const std::exception &e) {
            record_err(it.name.empty() ? "ds4_exl3_mixed_batch" : ("ds4_exl3_mixed_batch:" + it.name), e);
            throw;
        }
    }
    try {
        flush_gguf_group();
    } catch (const std::exception &e) {
        record_err("ds4_exl3_mixed_batch_gguf_flush", e);
        throw;
    }

    st.distinct_exl3_bitwidths = static_cast<uint32_t>(bx2_set.size());
    return st;
}

void exl3_gemm_fp64_ref(const uint8_t *w_packed, const float *x, float *y,
                        uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2) {
    if (T == 0u || n_out == 0u || n_in == 0u) return;
    if ((n_in & 255u) != 0u || !maya::exl3::valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("exl3_gemm_fp64_ref: invalid n_in or bits_x2");
    }
    const uint32_t nt = n_in / 256u;
    const size_t   tb = maya::exl3::tile_bytes(bits_x2);
    std::vector<float> row_w(n_in);
    for (uint32_t o = 0; o < n_out; ++o) {
        for (uint32_t ti = 0; ti < nt; ++ti) {
            const uint8_t *tp = w_packed + (static_cast<size_t>(o) * nt + ti) * tb;
            maya::exl3::dequant_tile_scalar(tp, bits_x2, row_w.data() + static_cast<size_t>(ti) * 256u);
        }
        for (uint32_t t = 0; t < T; ++t) {
            const float *xr = x + static_cast<size_t>(t) * n_in;
            double acc = 0.0;
            for (uint32_t k = 0; k < n_in; ++k) {
                acc += static_cast<double>(row_w[k]) * static_cast<double>(xr[k]);
            }
            y[static_cast<size_t>(t) * n_out + o] = static_cast<float>(acc);
        }
    }
}

void f32_gemm_fp64_ref(const float *w_rowmajor, const float *x, float *y,
                       uint32_t T, uint32_t n_out, uint32_t n_in) {
    for (uint32_t t = 0; t < T; ++t) {
        const float *xr = x + static_cast<size_t>(t) * n_in;
        for (uint32_t o = 0; o < n_out; ++o) {
            const float *wr = w_rowmajor + static_cast<size_t>(o) * n_in;
            double acc = 0.0;
            for (uint32_t k = 0; k < n_in; ++k) {
                acc += static_cast<double>(wr[k]) * static_cast<double>(xr[k]);
            }
            y[static_cast<size_t>(t) * n_out + o] = static_cast<float>(acc);
        }
    }
}

}  // namespace maya::exec
