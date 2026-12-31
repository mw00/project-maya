// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace q4 {

// A single predicate for the kernel build, capability listing and argument checks.
constexpr bool kvarn_pair(int k, int v) {
    if (k < 2 || k > 8 || v < 2 || v > 8) {
        return false;
    }
#if defined(Q4_KVARN_ALL_PAIRS)
    return true;
#elif defined(Q4_KVARN_K_GE_V)
    return k >= v;
#else
    return k == v || k == v + 1 || (k == 8 && (v == 5 || v == 6)) || (k == 7 && v == 5) || (k == 6 && v == 4);
#endif
}

template <class Visit>
constexpr void for_each_kvarn_pair(Visit visit) {
    for (int k = 2; k <= 8; ++k) {
        for (int v = 2; v <= 8; ++v) {
            if (kvarn_pair(k, v)) {
                visit(k, v);
            }
        }
    }
}

enum class kv_format { f16, f32, q8, q4_0, nvfp4, rq4, seal4, kvarn2, kvarn3, kvarn4, kvarn5, kvarn6, kvarn7, kvarn8 };

constexpr int kvarn_bits(kv_format f) {
    return f < kv_format::kvarn2 ? 0 : 2 + int(f) - int(kv_format::kvarn2);
}

inline std::string kv_name(kv_format f) {
    switch (f) {
        case kv_format::f16:   return "f16";
        case kv_format::f32:   return "f32";
        case kv_format::q8:    return "q8";
        case kv_format::q4_0:  return "q4_0";
        case kv_format::nvfp4: return "nvfp4";
        case kv_format::rq4:   return "rq4";
        case kv_format::seal4: return "seal4";
        default:               return "kvarn" + std::to_string(kvarn_bits(f));
    }
}

struct kv_config {
    kv_format k = kv_format::f16;
    kv_format v = kv_format::f16;
    int tail = 0;
    int fit_iters = 16;

    // First position kept in half precision for zero-based query q. With KVarN,
    // the current group stays open even when the requested tail is zero.
    int64_t tail_start(int64_t q) const {
        const int64_t end = kvarn_bits(k) ? q - q % 128 : q + 1;
        return end > tail ? end - tail : 0;
    }
};

// Keep the side overrides separate until the full argument list and context are known.
struct kv_options {
    kv_format base_k = kv_format::f16;
    kv_format base_v = kv_format::f16;
    std::optional<kv_format> k, v;
    std::optional<int> tail;
    int fit_iters = 16;

    std::string set(const std::string & flag, std::string_view value) {
        if (flag == "--kv-tail" || flag == "--kv-tail-tokens") {
            int n = 0;
            if (value.empty()) {
                return flag + " needs a token count";
            }
            const auto end = value.data() + value.size();
            const auto r = std::from_chars(value.data(), end, n);
            if (r.ec != std::errc() || r.ptr != end || n < 0 || n % 128 != 0) {
                return flag + " needs a nonnegative multiple of 128";
            }
            tail = n;
            return {};
        }
        if (flag == "--kv" && value == "k8v4") {
            base_k = kv_format::q8;
            base_v = kv_format::q4_0;
            return {};
        }
        kv_format f;
        if (value == "f16" || value == "fp16") {
            f = kv_format::f16;
        } else if (value == "f32") {
            f = kv_format::f32;
        } else if (value == "q8" || value == "int8") {
            f = kv_format::q8;
        } else if (value == "q4_0" || value == "q4") {
            f = kv_format::q4_0;
        } else if (value == "nvfp4" || value == "mla_fp4" || value == "mlafp4") {
            f = kv_format::nvfp4;
        } else if (value == "rq4") {
            f = kv_format::rq4;
        } else if (value == "seal4") {
            f = kv_format::seal4;
        } else if (value.size() == 6 && value.substr(0, 5) == "kvarn" && value[5] >= '2' && value[5] <= '8') {
            f = kv_format(int(kv_format::kvarn2) + (value[5] - '2'));
        } else {
            return flag + " needs f16, f32, q8, q4_0, nvfp4, rq4, seal4 or kvarn2 through kvarn8" +
                   (flag == "--kv" ? " or k8v4" : "");
        }
        if (flag == "--kv") {
            base_k = base_v = f;
        } else if (flag == "--k") {
            k = f;
        } else if (flag == "--v") {
            v = f;
        } else {
            return "unknown KV option " + flag;
        }
        return {};
    }

    std::string resolve(int64_t context, kv_config & out) const {
        const auto key = k.value_or(base_k);
        const auto val = v.value_or(base_v);
        const int kb = kvarn_bits(key);
        const int vb = kvarn_bits(val);
        if (kb || vb) {
            if (!kb || !vb) {
                return "KVarN requires both --k and --v to use KVarN";
            }
            if (!kvarn_pair(kb, vb)) {
                return kv_name(key) + "/" + kv_name(val) + " is not built, enable " +
                       (kb >= vb ? "Q4_KVARN_K_GE_V" : "Q4_KVARN_ALL_PAIRS");
            }
        } else if (key != val && !(key == kv_format::q8 && val == kv_format::q4_0)) {
            return "unsupported KV pair " + kv_name(key) + "/" + kv_name(val);
        }
        if (fit_iters != 8 && fit_iters != 16) {
            return "KVarN fit requires 8 or 16 iterations";
        }
        const int n = tail.value_or(kb ? 128 : 0);
        if (n < 0 || n % 128 != 0 || n > context) {
            return "KV tail must be a nonnegative multiple of 128 within context";
        }
        if (n && (key == kv_format::f16 || key == kv_format::f32)) {
            return "a nonzero KV tail requires quantized KV";
        }
        out = {key, val, n, fit_iters};
        return {};
    }
};

}  // namespace q4
