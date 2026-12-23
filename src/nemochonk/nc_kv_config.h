// Project Maya - nemochonk
#pragma once

#include "nc_model.h"

#include <charconv>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>

namespace nc {

// Only advertise routes linked into the CUDA backend.
constexpr bool cuda_kv_extended_available = true;

constexpr bool kvarn_pair(int k, int v) {
    return k >= 2 && k <= 8 && v >= 2 && v <= 8;
}

template<class Visit>
constexpr void for_each_kvarn_pair(Visit visit) {
    for (int k = 2; k <= 8; ++k) {
        for (int v = 2; v <= 8; ++v) {
            if (kvarn_pair(k, v)) { visit(k, v); }
        }
    }
}

inline void kv_capabilities(std::ostream & out, bool available) {
    out << R"({"packed_backend":)";
    if (available) {
        out << R"("cuda","packed_routes":{"trunk":["kvarn","q8+pt"],"index":"q8","mtp":"q8",)"
            << R"("attention":["contiguous","selected","split_k"]})";
    } else {
        out << R"(null,"packed_routes":{})";
    }
    out << R"(,"packed_head_dim":256,"tail_multiple":128,"fit_iters":[8,16],"kvarn_pairs":[)";
    if (available) {
        bool first = true;
        for_each_kvarn_pair([&](int k, int v) {
            out << (first ? "" : ",") << "[" << k << "," << v << "]";
            first = false;
        });
    }
    out << "]}\n";
}

constexpr uint64_t kv_tile_bytes(int bits) { return 768u + 2048u * bits; }

struct kv_buffer_bytes {
    uint64_t k, v, index, fp16_k, fp16_v;
    uint64_t total() const { return k + v + index + fp16_k + fp16_v; }
};

struct kv_config {
    std::string base = "f16";
    int k_bits = 0, v_bits = 0;
    int tail = 0, fit_iters = 16;

    bool packed() const { return base == "kvarn"; }
    bool extended() const { return packed() || tail != 0; }
    std::string identity() const {
        if (!extended()) { return base; }
        const auto name = packed() ? "kvarn" + std::to_string(k_bits) + "/kvarn" +
                          std::to_string(v_bits) + "-it" + std::to_string(fit_iters) : base;
        return name + "-pt" + std::to_string(tail) + "-d256-i4x128-g128";
    }
    int64_t tail_start(int64_t q) const {
        const int64_t end = packed() ? q - q % 128 : q + 1;
        return end > tail ? end - tail : 0;
    }
    int64_t ring_rows(int64_t context, int64_t rollback = 8) const {
        if (!extended()) { return 0; }
        // Attention reads the current append directly from the K/V workspace.
        // Retain the entire open group at the earliest rollback position.
        const int64_t n = rollback + tail + (packed() ? 127 : 0);
        const int64_t aligned = (n + 127) / 128 * 128;
        return aligned < context ? aligned : context;
    }

    // One 256-wide sparse layer, rank and slot. Count resident and backing
    // separately, passing zero ring rows for backing. MTP uses plain Q8.
    kv_buffer_bytes bytes(uint64_t rows, uint64_t ring, uint64_t auto_switch = 524288) const {
        if (packed()) {
            const uint64_t tiles = 2 * ((rows + 127) / 128);
            return {tiles * kv_tile_bytes(k_bits), tiles * kv_tile_bytes(v_bits),
                    rows * 136, ring * 512, ring * 512};
        }
        if (base == "q8") { return {rows * 272, rows * 272, rows * 136, ring * 512, ring * 512}; }
        const uint64_t index = rows * (base == "f32" ? 512 : 256);
        uint64_t side = index * 2;
        if (base == "auto" && rows > auto_switch && rows - auto_switch > 16) {
            const uint64_t half = (auto_switch + 16) * 512;
            side = half > rows * 272 ? half : rows * 272;
        }
        return {side, side, index, 0, 0};
    }

    std::string validate(int64_t context, const std::string & backend) const {
        if (!packed() && base != "q8" && base != "f16" && base != "auto" && base != "f32") {
            return "unsupported KV format";
        }
        if (!packed() && (k_bits || v_bits || fit_iters != 16)) { return "KV widths and fits require KVarN"; }
        if (packed() && !kvarn_pair(k_bits, v_bits)) { return "KVarN requires both --k and --v at 2 to 8 bits"; }
        if (fit_iters != 8 && fit_iters != 16) { return "--kv-kvarn-iters needs 8 or 16"; }
        if (tail < 0 || tail % 128 || tail > context) {
            return "--kv-tail needs a nonnegative multiple of 128 within context";
        }
        if (tail && !packed() && base != "q8") { return "--kv-tail requires q8 or KVarN"; }
        if (extended() && backend != "cuda") { return "KVarN and Q8 precision tails require CUDA"; }
        return {};
    }
};

inline std::string kv_validate_shape(const kv_config & cfg, const hparams & hp) {
    if (!cfg.extended()) { return {}; }
    if (hp.head_dim != 256 || hp.value_dim != 256 || hp.idx_head_dim != 128 ||
        hp.idx_n_head != 4 || hp.idx_top_k != 2048) {
        return "KVarN and Q8 precision tails require 256-wide K/V and a 4x128 top-2048 indexer";
    }
    bool sparse = false;
    if (hp.head_count_kv.size() < hp.n_layer) { return "missing KV head counts"; }
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (hp.head_count_kv[i] > 1) { return "KVarN and Q8 precision tails require sparse MQA"; }
        sparse |= hp.head_count_kv[i] == 1;
    }
    return sparse ? "" : "KVarN and Q8 precision tails require a sparse trunk layer";
}

struct kv_options {
    std::optional<std::string> base;
    std::optional<int> k, v, tail, fit_iters;

    std::string set(const std::string & flag, const std::string & value) {
        if (flag == "--kv") {
            if (value != "auto" && value != "f16" && value != "fp16" && value != "q8" && value != "f32") {
                return "--kv needs auto, f16, q8 or f32";
            }
            base = value == "fp16" ? "f16" : value;
        } else if (flag == "--k" || flag == "--v") {
            if (value.size() != 6 || value.compare(0, 5, "kvarn") || value[5] < '2' || value[5] > '8') {
                return flag + " needs kvarn2 through kvarn8";
            }
            (flag == "--k" ? k : v) = value[5] - '0';
        } else if (flag == "--kv-tail" || flag == "--kv-kvarn-iters") {
            int n = 0;
            const char * end = value.data() + value.size();
            const auto r = std::from_chars(value.data(), end, n);
            if (r.ec != std::errc() || r.ptr != end || n < 0) { return flag + " needs a nonnegative integer"; }
            (flag == "--kv-tail" ? tail : fit_iters) = n;
        } else { return "unknown KV option " + flag; }
        return {};
    }

    std::string resolve(int64_t context, const std::string & backend, kv_config & out) const {
        if ((k || v) && base) { return "--kv cannot be combined with --k or --v"; }
        if (!k && !v && fit_iters) { return "--kv-kvarn-iters requires KVarN"; }
        out = {k || v ? "kvarn" : base.value_or("f16"), k.value_or(0), v.value_or(0),
               tail.value_or(0), fit_iters.value_or(16)};
        return out.validate(context, backend);
    }
};

}  // namespace nc
