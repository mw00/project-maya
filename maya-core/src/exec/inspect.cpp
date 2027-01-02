// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Header-only model inspection (--inspect), Phase 5B H1 production catalogue and
// variant identity verification, H2 explicit directory --module-check and functional
// backend probe, and H4 per-user calibration path and versioned key helpers.
#include "inspect.h"
#include "module_backend.h"

#include "cpu/q4_cpu.h"
#include "ds4_exl3_fitq_latch.h"
#include "gpu/q4a_norm.h"
#include "include/maya/variant_validate.h"
#include "q4_backend.h"
#include "q4_check.h"
#include "q4_exl3_load.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_os.h"
#include "q4_serve.h"
#include "src/backend/client.h"
#include "src/backend/pack_loader_h11.h"
#include "src/loader/gguf_model.h"
#include "src/loader/library.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#if defined(__linux__)
#include <link.h>
#endif
#include <pwd.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace maya::exec {
namespace {

namespace fs = std::filesystem;

constexpr const char *kV1245ReleaseUrl = "https://github.com/mw00/MayaEngine/releases/tag/v1.2.45";

std::string path_u8(const fs::path &p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::string to_lower_ascii(std::string s) {
    for (char &c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ascii(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool starts_with(const std::string &s, const std::string &p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with(const std::string &s, const std::string &suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string slug_token(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c <= 0x20 || c == '=' || c == '|' || c == ';' || c == ',') {
            out.push_back('_');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

// Per-call unique nonce so two uncertain devices or uncacheable runs NEVER alias.
std::string next_uncertain_nonce() {
    static std::atomic<uint64_t> seq{1};
#if defined(_WIN32)
    const uint64_t pid = static_cast<uint64_t>(_getpid());
#else
    const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
    const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t addr = reinterpret_cast<uintptr_t>(&seq);
    std::ostringstream os;
    os << "uncertain-" << std::hex << pid << "-" << (addr ^ 0x5b04a1c3u) << "-" << n;
    return os.str();
}

std::string detect_model_format(const q4::gguf_model_file &f) {
    if (f.is_fitq()) return "fitq";
    if (f.is_exl3()) return "exl3";
    return "gguf";
}

std::string classify_role(const std::string &path) {
    const std::string name = to_lower_ascii(path_u8(fs::u8path(path).filename()));
    if (starts_with(name, "mmproj")) return "mmproj";
    if (starts_with(name, "mtp-") || name == "mtp.gguf" || name.find(".mtp.") != std::string::npos) return "mtp";
    if (starts_with(name, "no-ple-") || name.find("-no-ple-") != std::string::npos || ends_with(name, "-no-ple.gguf")) {
        return "model";
    }
    if (starts_with(name, "ple-")) return "ple";
    if (name.find("engram") != std::string::npos) return "engram";
    if (name.find("drafter") != std::string::npos || name.find("draft") != std::string::npos ||
        starts_with(name, "dspark") || starts_with(name, "dflash") || starts_with(name, "dfly2")) {
        return "drafter";
    }
    if (ends_with(name, ".gguf") || ends_with(name, ".gguf_file") || ends_with(name, ".fitq")) return "model";
    return "other";
}

bool is_first_shard_name(const std::string &name) {
    return name.find("-00001-of-") != std::string::npos;
}

struct file_view_ctx {
    const q4::gguf_model_file *file = nullptr;
    mutable std::map<std::string, std::string> cache;
};

const char *file_view_meta_cb(const void *context, const char *key) {
    if (!context || !key) return nullptr;
    const auto &ctx = *static_cast<const file_view_ctx *>(context);
    if (!ctx.file) return nullptr;
    auto it = ctx.cache.find(key);
    if (it != ctx.cache.end()) return it->second.c_str();
    const q4::gguf_kv *kv = ctx.file->kv(key);
    if (!kv) return nullptr;
    std::string val;
    switch (kv->type) {
    case q4::gv::str:
        val = kv->s;
        break;
    case q4::gv::u8:
    case q4::gv::u16:
    case q4::gv::u32:
    case q4::gv::u64:
        val = std::to_string(kv->u);
        break;
    case q4::gv::i8:
    case q4::gv::i16:
    case q4::gv::i32:
    case q4::gv::i64:
        val = std::to_string(kv->i);
        break;
    case q4::gv::boolean:
        val = kv->u ? "true" : "false";
        break;
    default:
        return nullptr;
    }
    auto ins = ctx.cache.emplace(key, std::move(val));
    return ins.first->second.c_str();
}

// Lightweight read-only maya_gguf_view adapter over an already-opened q4::gguf_model_file
// so inspect.cpp invokes the EXACT SAME maya::variant::validate_*_view functions used by
// models/{ik2,glm53}/src/{tensor_map.h,module.cpp}.
struct gguf_view_adapter {
    const q4::gguf_model_file *file = nullptr;
    std::string fmt;
    std::string arch;
    maya_gguf_view view{};

    explicit gguf_view_adapter(const q4::gguf_model_file &f, const std::string &a)
        : file(&f), fmt(detect_model_format(f)), arch(a) {
        view.struct_size     = sizeof(maya_gguf_view);
        view.format          = fmt.c_str();
        view.architecture    = arch.c_str();
        view.context         = this;
        view.meta_u64        = &meta_u64_cb;
        view.meta_f32        = &meta_f32_cb;
        view.meta_str        = &meta_str_cb;
        view.meta_array      = &meta_array_cb;
        view.tensor          = &tensor_cb;
        view.has_key_prefix  = &has_key_prefix_cb;
        view.meta_bool       = &meta_bool_cb;
        view.meta_int_array  = &meta_int_array_cb;
        view.meta_bool_array = &meta_bool_array_cb;
    }

    static int meta_u64_cb(const void *ctx, const char *key, uint64_t *out) {
        if (!ctx || !key || !out) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        // P0-03: NEVER convert GGUF booleans to unsigned integers!
        switch (kv->type) {
        case q4::gv::u8: case q4::gv::u16: case q4::gv::u32: case q4::gv::u64:
            *out = kv->u;
            return 1;
        case q4::gv::i8: case q4::gv::i16: case q4::gv::i32: case q4::gv::i64:
            if (kv->i < 0) return -1;
            *out = static_cast<uint64_t>(kv->i);
            return 1;
        default:
            return -1;
        }
    }

    static int meta_bool_cb(const void *ctx, const char *key, int *out) {
        if (!ctx || !key || !out) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        if (kv->type != q4::gv::boolean) return -1;
        *out = kv->u ? 1 : 0;
        return 1;
    }

    static int has_key_prefix_cb(const void *ctx, const char *prefix) {
        if (!ctx || !prefix || !*prefix) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const std::string pfx_low = to_lower_ascii(prefix);
        for (const auto &kv : self.file->kvs()) {
            const std::string klow = to_lower_ascii(kv.key);
            if (starts_with(klow, pfx_low)) return 1;
        }
        return 0;
    }

    static int meta_f32_cb(const void *ctx, const char *key, float *out) {
        if (!ctx || !key || !out) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        if (kv->type == q4::gv::f32 || kv->type == q4::gv::f64) {
            *out = static_cast<float>(kv->f);
            return 1;
        }
        return -1;
    }

    static int meta_str_cb(const void *ctx, const char *key, const char **out, uint32_t *len) {
        if (!ctx || !key || !out || !len) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        if (kv->type != q4::gv::str) return -1;
        *out = kv->s.c_str();
        *len = static_cast<uint32_t>(kv->s.size());
        return 1;
    }

    static int meta_array_cb(const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *count) {
        if (!ctx || !key || !count) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        if (kv->type != q4::gv::arr) return -1;
        std::vector<uint64_t> vals;
        try {
            if (!self.file->get_arr_strict(key, vals)) return -1;
        } catch (...) {
            return -1;
        }
        *count = static_cast<uint32_t>(vals.size());
        const uint32_t take = std::min<uint32_t>(cap, *count);
        for (uint32_t i = 0; i < take; ++i) out[i] = vals[i];
        return 1;
    }

    // P0-03: Strictly integer-only array callback (NEVER accepts GGUF boolean arrays).
    static int meta_int_array_cb(const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *count) {
        if (!ctx || !key || !count) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        if (kv->type != q4::gv::arr) return -1;
        switch (kv->arr_type) {
        case q4::gv::u8: case q4::gv::u16: case q4::gv::u32: case q4::gv::u64:
        case q4::gv::i8: case q4::gv::i16: case q4::gv::i32: case q4::gv::i64:
            break;
        default:
            return -1;
        }
        std::vector<uint64_t> vals;
        try {
            if (!self.file->get_arr_strict(key, vals)) return -1;
        } catch (...) {
            return -1;
        }
        *count = static_cast<uint32_t>(vals.size());
        const uint32_t take = std::min<uint32_t>(cap, *count);
        for (uint32_t i = 0; i < take; ++i) out[i] = vals[i];
        return 1;
    }

    // P0-03: Strictly boolean-only array callback (GGUF gv::boolean arrays only).
    static int meta_bool_array_cb(const void *ctx, const char *key, uint8_t *out, uint32_t cap, uint32_t *count) {
        if (!ctx || !key || !count) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_kv *kv = self.file->kv(key);
        if (!kv) return 0;
        if (kv->type != q4::gv::arr || kv->arr_type != q4::gv::boolean) return -1;
        if (kv->raw.size() < static_cast<size_t>(kv->n)) return -1;
        *count = static_cast<uint32_t>(kv->n);
        if (cap > 0 && !out) return -1;
        const uint32_t take = std::min<uint32_t>(cap, *count);
        for (uint32_t i = 0; i < take; ++i) out[i] = kv->raw[i] ? 1u : 0u;
        return 1;
    }

    static int tensor_cb(const void *ctx, const char *name, maya_gguf_tensor *out) {
        if (!ctx || !name) return -1;
        const auto &self = *static_cast<const gguf_view_adapter *>(ctx);
        const q4::gguf_tensor *t = self.file->tensor(name);
        if (!t) return 0;
        if (out) {
            out->struct_size = sizeof(maya_gguf_tensor);
            out->n_dims = t->n_dims;
            for (uint32_t i = 0; i < 4; ++i) out->ne[i] = t->ne[i];
            out->type = t->type;
            out->nbytes = t->nbytes;
            out->data = t->data;
        }
        return 1;
    }
};

// Strict typed key reader: returns 1=found valid, 0=absent, -1=present but invalid/unreadable/inconsistent array.
int read_strict_u64_key(const q4::gguf_model_file &f, const std::string &key, uint64_t &out, std::string &err_out) {
    const q4::gguf_kv *kv = f.kv(key);
    if (!kv) return 0;
    // P0-03: Never coerce GGUF booleans to unsigned integers!
    if (kv->type == q4::gv::boolean) {
        err_out = "boolean metadata key '" + key + "' cannot be used as unsigned integer";
        return -1;
    }
    try {
        if (kv->type == q4::gv::arr) {
            if (kv->arr_type == q4::gv::boolean) {
                err_out = "boolean array metadata key '" + key + "' cannot be used as unsigned integer";
                return -1;
            }
            std::vector<uint64_t> arr;
            if (!f.get_arr_strict(key, arr) || arr.empty()) {
                err_out = "unreadable or empty array metadata key '" + key + "'";
                return -1;
            }
            for (size_t i = 1; i < arr.size(); ++i) {
                if (arr[i] != arr[0]) {
                    err_out = "inconsistent array elements in scalar metadata key '" + key + "' (" +
                              std::to_string(arr[0]) + " vs " + std::to_string(arr[i]) + " at index " +
                              std::to_string(i) + ")";
                    return -1;
                }
            }
            out = arr[0];
            return 1;
        }
        if (f.get(key, out)) return 1;
        err_out = "invalid non-unsigned metadata key '" + key + "'";
        return -1;
    } catch (const std::exception &e) {
        err_out = std::string("unreadable metadata key '") + key + "': " + e.what();
        return -1;
    }
}

// Checks a metadata key that may be a strict integer scalar or strict integer array (rejecting booleans/bool arrays).
bool validate_strict_int_key_or_arr(const q4::gguf_model_file &f,
                                    const std::string &key,
                                    bool allow_array,
                                    bool require_positive_first,
                                    std::string &err_out) {
    const q4::gguf_kv *kv = f.kv(key);
    if (!kv) return true;
    if (kv->type == q4::gv::boolean) {
        err_out = "boolean metadata key '" + key + "' cannot be used as an integer";
        return false;
    }
    try {
        if (kv->type == q4::gv::arr) {
            if (!allow_array) {
                err_out = "array metadata key '" + key + "' is invalid where a scalar integer is required";
                return false;
            }
            if (kv->arr_type == q4::gv::boolean) {
                err_out = "boolean array metadata key '" + key + "' cannot be used as an integer array";
                return false;
            }
            std::vector<uint64_t> arr;
            if (!f.get_arr_strict(key, arr) || arr.empty()) {
                err_out = "unreadable or empty integer array metadata key '" + key + "'";
                return false;
            }
            if (require_positive_first && arr[0] == 0) {
                err_out = "integer array metadata key '" + key + "' must have a positive value";
                return false;
            }
            return true;
        }
        uint64_t v = 0;
        if (!f.get(key, v)) {
            err_out = "invalid non-integer metadata key '" + key + "'";
            return false;
        }
        if (require_positive_first && v == 0) {
            err_out = "integer metadata key '" + key + "' must be positive";
            return false;
        }
        return true;
    } catch (const std::exception &e) {
        err_out = std::string("unreadable integer metadata key '") + key + "': " + e.what();
        return false;
    }
}

bool read_strict_aliased_u64(const q4::gguf_model_file &f,
                             const std::vector<std::string> &prefixes,
                             const std::vector<std::string> &suffixes,
                             const char *field_name,
                             uint64_t &out_val,
                             bool &found_out,
                             std::string &err_out) {
    found_out = false;
    std::set<std::string> visited;
    for (const auto &pfx : prefixes) {
        if (pfx.empty()) continue;
        for (const auto &suf : suffixes) {
            const std::string key = pfx + "." + suf;
            if (!visited.insert(key).second) continue;
            uint64_t cand = 0;
            const int rc = read_strict_u64_key(f, key, cand, err_out);
            if (rc < 0) return false;
            if (rc > 0) {
                if (found_out && cand != out_val) {
                    err_out = std::string("contradictory ") + field_name + " metadata (" +
                              std::to_string(out_val) + " vs " + std::to_string(cand) + " at '" + key + "')";
                    return false;
                }
                out_val = cand;
                found_out = true;
            }
        }
    }
    return true;
}

bool read_strict_aliased_u64_or_per_layer_pos(const q4::gguf_model_file &f,
                                            const std::vector<std::string> &prefixes,
                                            const std::vector<std::string> &suffixes,
                                            const char *field_name,
                                            uint64_t &out_first,
                                            bool &found_out,
                                            std::string &err_out) {
    found_out = false;
    std::vector<uint64_t> first_vec;
    std::set<std::string> visited;
    for (const auto &pfx : prefixes) {
        if (pfx.empty()) continue;
        for (const auto &suf : suffixes) {
            const std::string key = pfx + "." + suf;
            if (!visited.insert(key).second) continue;
            const q4::gguf_kv *kv = f.kv(key);
            if (!kv) continue;
            if (!validate_strict_int_key_or_arr(f, key, /*allow_array=*/true, /*require_positive_first=*/true, err_out)) {
                return false;
            }
            std::vector<uint64_t> cur;
            try {
                if (kv->type == q4::gv::arr) {
                    if (!f.get_arr_strict(key, cur) || cur.empty()) {
                        err_out = "unreadable or empty integer array metadata key '" + key + "'";
                        return false;
                    }
                    for (size_t i = 0; i < cur.size(); ++i) {
                        if (cur[i] == 0) {
                            err_out = "integer array metadata key '" + key + "' contains zero at index " +
                                      std::to_string(i);
                            return false;
                        }
                    }
                } else {
                    uint64_t v = 0;
                    if (!f.get(key, v) || v == 0) {
                        err_out = "invalid non-positive metadata key '" + key + "'";
                        return false;
                    }
                    cur.push_back(v);
                }
            } catch (const std::exception &e) {
                err_out = std::string("unreadable metadata key '") + key + "': " + e.what();
                return false;
            }
            if (found_out && cur != first_vec) {
                err_out = std::string("contradictory ") + field_name + " metadata at '" + key + "'";
                return false;
            }
            if (!found_out) {
                first_vec = std::move(cur);
                out_first = first_vec[0];
                found_out = true;
            }
        }
    }
    return true;
}

bool read_prefixed_u64_summary(const q4::gguf_model_file &f, const std::string &prefix, const std::string &arch,
                               const char *suffix, uint64_t &out) {
    std::string ignored;
    if (!prefix.empty() && read_strict_u64_key(f, prefix + "." + suffix, out, ignored) > 0) return true;
    if (!arch.empty() && arch != prefix && read_strict_u64_key(f, arch + "." + suffix, out, ignored) > 0) return true;
    return false;
}

bool highest_block_index_in_tensors(const q4::gguf_model_file &f, uint64_t &highest_out, bool &any_out) {
    highest_out = 0;
    any_out = false;
    for (const auto &t : f.tensors()) {
        size_t pos = std::string::npos;
        if (starts_with(t.name, "blk.")) pos = 4u;
        else if (starts_with(t.name, "layers.")) pos = 7u;
        if (pos == std::string::npos) continue;
        const size_t dot = t.name.find('.', pos);
        if (dot == std::string::npos || dot == pos) continue;
        const std::string num = t.name.substr(pos, dot - pos);
        if (num.find_first_not_of("0123456789") != std::string::npos) continue;
        const uint64_t idx = std::strtoull(num.c_str(), nullptr, 10);
        if (!any_out || idx > highest_out) highest_out = idx;
        any_out = true;
    }
    return any_out;
}

// P0-01: Strictly drive architecture/format mapping from production-catalogue.json
// (zero hardcoded out-of-catalogue aliases such as "ik2" or "mistral5" for GGUF!).
std::string canonical_module_for_arch(const std::string &arch_raw, const std::string &format_raw) {
    const std::string a = to_lower_ascii(arch_raw);
    const std::string fmt = to_lower_ascii(format_raw);
    for (const auto &entry : maya::loader::production_catalogue()) {
        bool fmt_ok = false;
        for (const auto &cf : entry.formats) {
            if (to_lower_ascii(cf) == fmt) {
                fmt_ok = true;
                break;
            }
        }
        if (!fmt_ok) continue;
        const auto &names = (fmt == "gguf") ? entry.gguf_architectures : entry.hf_model_types;
        for (const auto &ca : names) {
            if (to_lower_ascii(ca) == a) return entry.id;
        }
    }
    return {};
}

void json_escape(std::ostringstream &os, const std::string &s) {
    os << '"';
    for (unsigned char c : s) {
        switch (c) {
        case '"':  os << "\\\""; break;
        case '\\': os << "\\\\"; break;
        case '\b': os << "\\b";  break;
        case '\f': os << "\\f";  break;
        case '\n': os << "\\n";  break;
        case '\r': os << "\\r";  break;
        case '\t': os << "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                os << buf;
            } else {
                os << static_cast<char>(c);
            }
            break;
        }
    }
    os << '"';
}

bool is_ordinary_fs_entry(const fs::path &p, fs::file_type expected_kind) {
    std::error_code ec;
    const auto st = fs::symlink_status(p, ec);
    if (ec || st.type() != expected_kind) return false;
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
#endif
    return true;
}

bool verify_no_symlink_components(const fs::path &p) {
    std::error_code ec;
    fs::path cur;
    for (const auto &part : p) {
        cur /= part;
        if (cur == p.root_path() || cur == p.root_name()) continue;
        const auto st = fs::symlink_status(cur, ec);
        if (ec || st.type() == fs::file_type::symlink) return false;
#if defined(_WIN32)
        const DWORD attrs = GetFileAttributesW(cur.c_str());
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
#endif
    }
    return true;
}

uint16_t rd_le16(const unsigned char *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_le32(const unsigned char *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint32_t rd_be32(const unsigned char *p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

uint64_t rd_be64(const unsigned char *p) {
    return (static_cast<uint64_t>(rd_be32(p)) << 32) | static_cast<uint64_t>(rd_be32(p + 4));
}

bool check_macho_64_slice_hdr(const unsigned char *slice, size_t slice_len, uint32_t want_cpu, std::string &err_out) {
    // P0-05: A 64-bit Mach-O header (mach_header_64) is 32 bytes (28 bytes is truncated!).
    if (slice_len < 32u) {
        err_out = "Mach-O 64-bit header is truncated (32 bytes required)";
        return false;
    }
    const uint32_t m = rd_le32(slice);
    if (m != 0xfeedfacfu) {
        err_out = "Mach-O slice is not little-endian 64-bit (MH_MAGIC_64 required)";
        return false;
    }
    const uint32_t cputype  = rd_le32(slice + 4);
    const uint32_t filetype = rd_le32(slice + 12);
    if (want_cpu != 0u && cputype != want_cpu) {
        err_out = "Mach-O cputype mismatch in library header";
        return false;
    }
    if (filetype != 6u && filetype != 8u) {
        err_out = "Mach-O binary is not a dylib or bundle (MH_DYLIB/MH_BUNDLE required)";
        return false;
    }
    return true;
}

bool validate_binary_header_impl(const unsigned char *buf,
                                 size_t len,
                                 uint64_t file_size,
                                 const std::string &target_os,
                                 const std::string &target_arch,
                                 std::ifstream *file_stream,
                                 std::string &err_out) {
    err_out.clear();
    if (!buf || len < 64u || file_size < 256u) {
        err_out = "library file is missing or too small to be a valid native module";
        return false;
    }
    const std::string os_l   = to_lower_ascii(target_os);
    const std::string arch_l = to_lower_ascii(target_arch);

    if (os_l == "windows" || os_l == "win32") {
        if (!(buf[0] == 'M' && buf[1] == 'Z')) {
            err_out = "library file is not a valid Windows PE/DLL binary";
            return false;
        }
        const uint32_t pe_off = rd_le32(buf + 60);
        if (pe_off < 64u || static_cast<uint64_t>(pe_off) + 24u > file_size) {
            err_out = "invalid Windows PE header offset";
            return false;
        }
        unsigned char pe[24] = {};
        if (static_cast<uint64_t>(pe_off) + 24u <= len) {
            std::memcpy(pe, buf + pe_off, sizeof(pe));
        } else if (file_stream) {
            file_stream->clear();
            file_stream->seekg(static_cast<std::streamoff>(pe_off));
            if (!file_stream->read(reinterpret_cast<char *>(pe), sizeof(pe))) {
                err_out = "short read on Windows PE header";
                return false;
            }
        } else {
            err_out = "Windows PE header lies outside inspected header buffer";
            return false;
        }
        if (!(pe[0] == 'P' && pe[1] == 'E' && pe[2] == 0 && pe[3] == 0)) {
            err_out = "missing PE signature in DLL binary";
            return false;
        }
        const uint16_t machine = rd_le16(pe + 4);
        const uint16_t chars   = rd_le16(pe + 22);
        const uint16_t want_machine = (arch_l == "arm64" || arch_l == "aarch64") ? 0xAA64u : 0x8664u;
        if (machine != want_machine) {
            err_out = "PE machine architecture mismatch in library header";
            return false;
        }
        if ((chars & 0x2000u) == 0u) {
            err_out = "PE binary is not marked as a DLL (IMAGE_FILE_DLL missing)";
            return false;
        }
        return true;
    }

    if (os_l == "macos" || os_l == "darwin") {
        const uint32_t want_cpu =
            (arch_l == "arm64" || arch_l == "aarch64") ? 0x0100000cu : 0x01000007u;
        const uint32_t m_le = rd_le32(buf);
        const uint32_t m_be = rd_be32(buf);
        if (m_le == 0xfeedfacfu) {
            return check_macho_64_slice_hdr(buf, len, want_cpu, err_out);
        }
        if (m_le == 0xcffaedfeu || m_le == 0xfeedfaceu || m_le == 0xcefaedfeu) {
            err_out = "Mach-O binary has unsupported byte order or 32-bit format";
            return false;
        }
        // Universal Fat binaries ALWAYS use big-endian FAT_MAGIC (0xcafebabe) or FAT_MAGIC_64 (0xcafebabf).
        if (m_be == 0xcafebabeu || m_be == 0xcafebabfu) {
            const bool is_fat64 = (m_be == 0xcafebabfu);
            const uint32_t nfat = rd_be32(buf + 4);
            const size_t entry_sz = is_fat64 ? 32u : 20u;
            const uint64_t hdr_end = 8ull + static_cast<uint64_t>(nfat) * static_cast<uint64_t>(entry_sz);
            if (nfat == 0u || nfat > 16u || hdr_end > len || hdr_end > file_size) {
                err_out = "Mach-O universal fat header has invalid slice count";
                return false;
            }
            // P0-05: Bounds-check EVERY fat table entry (even non-host entries!), reject overlaps and
            // truncated 64-bit slices, and require all 32 bytes of mach_header_64 in the host slice.
            struct FatRange {
                uint64_t off = 0;
                uint64_t end = 0;
            };
            std::vector<FatRange> ranges;
            ranges.reserve(nfat);
            bool found_host = false;
            uint64_t host_off = 0;
            uint64_t host_sz = 0;
            for (uint32_t i = 0; i < nfat; ++i) {
                const unsigned char *ent = buf + 8u + static_cast<size_t>(i) * entry_sz;
                const uint32_t cputype = rd_be32(ent);
                const uint64_t off = is_fat64 ? rd_be64(ent + 8) : static_cast<uint64_t>(rd_be32(ent + 8));
                const uint64_t sz  = is_fat64 ? rd_be64(ent + 16) : static_cast<uint64_t>(rd_be32(ent + 12));
                const uint64_t min_slice = ((cputype & 0x01000000u) != 0u) ? 32u : 28u;
                if (off < hdr_end || sz < min_slice || off > file_size || sz > file_size - off) {
                    err_out = "Mach-O universal fat slice bounds are truncated, overlap header, or exceed file size";
                    return false;
                }
                const uint64_t end = off + sz;
                for (const auto &prev : ranges) {
                    if (off < prev.end && prev.off < end) {
                        err_out = "Mach-O universal fat table contains overlapping slices";
                        return false;
                    }
                }
                ranges.push_back({off, end});
                if (cputype == want_cpu) {
                    if (found_host) {
                        err_out = "Mach-O universal fat binary contains duplicate host architecture slices";
                        return false;
                    }
                    found_host = true;
                    host_off = off;
                    host_sz = sz;
                }
            }
            if (!found_host) {
                err_out = "Mach-O universal fat binary contains no matching host architecture slice";
                return false;
            }
            if (host_sz < 32u) {
                err_out = "Mach-O universal fat 64-bit host slice is truncated (< 32 bytes)";
                return false;
            }
            unsigned char shdr[32] = {};
            if (host_off <= len && 32u <= len - static_cast<size_t>(host_off)) {
                std::memcpy(shdr, buf + host_off, 32u);
                return check_macho_64_slice_hdr(shdr, 32u, want_cpu, err_out);
            }
            if (file_stream) {
                file_stream->clear();
                file_stream->seekg(static_cast<std::streamoff>(host_off));
                if (!file_stream->read(reinterpret_cast<char *>(shdr), 32)) {
                    err_out = "short read on Mach-O universal fat 64-bit slice header";
                    return false;
                }
                return check_macho_64_slice_hdr(shdr, 32u, want_cpu, err_out);
            }
            err_out = "Mach-O universal fat slice header lies outside inspected buffer";
            return false;
        }
        err_out = "library file is not a valid Mach-O shared library";
        return false;
    }

    // Default: Linux/ELF shared object check.
    if (!(buf[0] == 0x7fu && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F')) {
        err_out = "library file is not a valid ELF shared library (placeholder or corrupt file)";
        return false;
    }
    if (buf[4] != 2u || buf[5] != 1u) {
        err_out = "ELF library is not 64-bit little-endian";
        return false;
    }
    const uint16_t e_type    = rd_le16(buf + 16);
    const uint16_t e_machine = rd_le16(buf + 18);
    if (e_type != 3u) {
        err_out = "ELF binary is not a shared object (ET_DYN required)";
        return false;
    }
    uint16_t want_machine = 0u;
    if (arch_l == "arm64" || arch_l == "aarch64") want_machine = 183u;
    else if (arch_l == "x86_64" || arch_l == "amd64" || arch_l == "x64") want_machine = 62u;
    if (want_machine != 0u && e_machine != want_machine) {
        err_out = "ELF e_machine architecture mismatch (got " + std::to_string(e_machine) +
                  ", expected " + std::to_string(want_machine) + ")";
        return false;
    }
    return true;
}

bool validate_binary_header_file_impl(const fs::path &p,
                                      const std::string &target_os,
                                      const std::string &target_arch,
                                      std::string &err_out) {
    std::error_code ec;
    const uintmax_t sz = fs::file_size(p, ec);
    if (ec || sz < 256u) {
        err_out = "library file is missing or too small to be a valid native module (" +
                  std::to_string(ec ? 0ull : static_cast<unsigned long long>(sz)) + " bytes)";
        return false;
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        err_out = "cannot open library file for binary header check";
        return false;
    }
    unsigned char hdr[4096] = {};
    const size_t to_read = static_cast<size_t>(std::min<uintmax_t>(sizeof(hdr), sz));
    in.read(reinterpret_cast<char *>(hdr), static_cast<std::streamsize>(to_read));
    const size_t got = static_cast<size_t>(in.gcount());
    if (got < 64u) {
        err_out = "short read on library header";
        return false;
    }
    return validate_binary_header_impl(hdr, got, static_cast<uint64_t>(sz), target_os, target_arch, &in, err_out);
}

// Checks binary format magic, shared-library type, AND host platform/architecture machine header
// BEFORE dlopen/LoadLibraryExW (P0-05: validates ELF, PE/DLL, and ALL Mach-O thin/fat magics).
bool check_native_shared_library_binary(const fs::path &p, std::string &err_out) {
#if defined(_WIN32)
    const char *host_os = "windows";
#elif defined(__APPLE__)
    const char *host_os = "macos";
#else
    const char *host_os = "linux";
#endif
#if defined(_M_ARM64) || defined(__aarch64__)
    const char *host_arch = "arm64";
#elif defined(_M_X64) || defined(__x86_64__)
    const char *host_arch = "x86_64";
#else
    const char *host_arch = "";
#endif
    return validate_binary_header_file_impl(p, host_os, host_arch, err_out);
}

bool sorted_sets_equal(std::vector<std::string> a, std::vector<std::string> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

bool validate_manifest_against_catalogue(const maya::loader::Manifest &manifest, std::string &err_out) {
    const auto *cat = maya::loader::find_production_catalogue_entry(manifest.id);
    if (!cat) {
        err_out = "module id '" + manifest.id + "' is outside the 6-model production catalogue";
        return false;
    }
    if (manifest.major != MAYA_MODULE_ABI_MAJOR || manifest.minor > MAYA_MODULE_ABI_MINOR) {
        err_out = manifest.id + ": unsupported manifest ABI " + std::to_string(manifest.major) + "." +
                  std::to_string(manifest.minor) + " (expected " + std::to_string(MAYA_MODULE_ABI_MAJOR) + "." +
                  std::to_string(MAYA_MODULE_ABI_MINOR) + ")";
        return false;
    }
    if (manifest.module_version.empty() || manifest.module_version != cat->module_version) {
        err_out = manifest.id + ": manifest module_version '" + manifest.module_version +
                  "' does not match catalogue version '" + cat->module_version + "'";
        return false;
    }
    // P0-01 / P0-05: Enforce EXACT sorted-set equality on formats, gguf_architecture, AND hf_model_types!
    if (!sorted_sets_equal(manifest.formats, cat->formats)) {
        err_out = manifest.id + ": manifest formats do not match production catalogue exactly";
        return false;
    }
    if (!sorted_sets_equal(manifest.architectures, cat->gguf_architectures)) {
        err_out = manifest.id + ": manifest gguf_architecture does not match production catalogue exactly";
        return false;
    }
    if (!sorted_sets_equal(manifest.model_types, cat->hf_model_types)) {
        err_out = manifest.id + ": manifest hf_model_types do not match production catalogue exactly";
        return false;
    }
    return true;
}

ModuleProbeEntry verify_module_api_table(const maya::loader::Manifest &manifest,
                                         maya_module_entry_fn entry,
                                         const std::string &expected_path,
                                         const std::string &loaded_path,
                                         const std::string &manifest_path,
                                         const std::string &expected_build_id = "") {
    ModuleProbeEntry e;
    e.id = manifest.id;
    e.expected_path = expected_path;
    e.loaded_path = loaded_path;
    e.manifest_path = manifest_path;
    e.manifest_abi_major = manifest.major;
    e.manifest_abi_minor = manifest.minor;
    e.in_scope = is_in_scope_module(manifest.id);

    {
        std::string cat_err;
        if (!validate_manifest_against_catalogue(manifest, cat_err)) {
            e.error = cat_err;
            return e;
        }
    }
    if (!entry) {
        e.error = manifest.id + ": missing maya_module_entry symbol";
        return e;
    }
    if (entry(MAYA_MODULE_ABI_MAJOR + 99u) != nullptr) {
        e.error = manifest.id + ": maya_module_entry accepted an incompatible future ABI major";
        return e;
    }

    const maya_module_v1 *api = entry(MAYA_MODULE_ABI_MAJOR);
    if (!api) {
        e.error = manifest.id + ": maya_module_entry declined engine ABI " +
                  std::to_string(MAYA_MODULE_ABI_MAJOR) + "." + std::to_string(MAYA_MODULE_ABI_MINOR);
        return e;
    }
    e.runtime_abi_major = api->abi_major;
    e.runtime_abi_minor = api->abi_minor;
    e.struct_size = api->struct_size;

    if (api->abi_major != MAYA_MODULE_ABI_MAJOR || api->abi_minor > MAYA_MODULE_ABI_MINOR) {
        e.error = manifest.id + ": incompatible runtime ABI " + std::to_string(api->abi_major) + "." +
                  std::to_string(api->abi_minor);
        return e;
    }
    if (api->abi_major != manifest.major || api->abi_minor != manifest.minor) {
        e.error = manifest.id + ": runtime ABI does not match manifest ABI";
        return e;
    }
    if (api->struct_size < MAYA_MODULE_REQUIRED_SIZE) {
        e.error = manifest.id + ": short module table (" + std::to_string(api->struct_size) + " < " +
                  std::to_string(MAYA_MODULE_REQUIRED_SIZE) + ")";
        return e;
    }
    const size_t clamped_bytes = std::min<size_t>(api->struct_size, sizeof(maya_module_v1));
    if ((clamped_bytes - MAYA_MODULE_REQUIRED_SIZE) % sizeof(void *) != 0) {
        e.error = manifest.id + ": misaligned/partial trailing pointer field in module table";
        return e;
    }
    if (!api->id || !*api->id || manifest.id != api->id) {
        e.error = manifest.id + ": runtime module id mismatch";
        return e;
    }
    if (!api->module_version || !*api->module_version || !api->build_info || !*api->build_info) {
        e.error = manifest.id + ": missing module_version or build_info";
        return e;
    }
    e.module_version = api->module_version;
    e.build_info = api->build_info;
    if (e.module_version != manifest.module_version) {
        e.error = manifest.id + ": runtime module_version '" + e.module_version +
                  "' disagrees with manifest module_version '" + manifest.module_version + "'";
        return e;
    }
    if (!manifest.build_id.empty() && e.build_info != manifest.build_id) {
        e.error = manifest.id + ": runtime build_info '" + e.build_info +
                  "' disagrees with manifest build_id '" + manifest.build_id + "'";
        return e;
    }
    if (!expected_build_id.empty() && e.build_info != expected_build_id) {
        e.error = manifest.id + ": runtime build_info '" + e.build_info +
                  "' does not equal expected build '" + expected_build_id + "'";
        return e;
    }
    if (!api->probe || !api->create || !api->destroy || !api->geometry ||
        !api->bind || !api->state || !api->forward) {
        e.error = manifest.id + ": incomplete required callbacks in module table";
        return e;
    }

    // P0-05: Probe format-specific names matching Manifest::matches (gguf -> architectures, non-gguf -> model_types).
    bool all_pos = true;
    for (const std::string &fmt : manifest.formats) {
        const auto &names = (fmt == "gguf") ? manifest.architectures : manifest.model_types;
        if (names.empty()) {
            all_pos = false;
            e.positive_probe_ok = false;
            e.error = manifest.id + ": manifest declares no names for format '" + fmt + "'";
            return e;
        }
        for (const std::string &arch : names) {
            maya_file_view fv{};
            fv.struct_size = sizeof(fv);
            fv.format = fmt.c_str();
            fv.architecture = arch.c_str();
            if (!manifest.matches(fv)) {
                all_pos = false;
                e.positive_probe_ok = false;
                e.error = manifest.id + ": Manifest::matches rejected declared pair format='" + fmt +
                          "' arch='" + arch + "'";
                return e;
            }
            maya_probe_result pr{};
            pr.struct_size = sizeof(pr);
            const int rc = api->probe(&fv, &pr);
            if (!(rc == 0 && pr.score > 0)) {
                all_pos = false;
                e.positive_probe_ok = false;
                e.error = manifest.id + ": positive probe failed for format='" + fmt + "' arch='" + arch +
                          "' (rc=" + std::to_string(rc) + ", score=" + std::to_string(pr.score) + ")";
                return e;
            }
        }
    }
    e.positive_probe_ok = all_pos;

    {
        const std::string fmt = manifest.formats.front();
        maya_file_view fv{};
        fv.struct_size = sizeof(fv);
        fv.format = fmt.c_str();
        fv.architecture = "__maya_invalid_probe_arch__";
        maya_probe_result pr{};
        pr.struct_size = sizeof(pr);
        const int rc = api->probe(&fv, &pr);
        if (!(rc == 0 && pr.score == 0)) {
            e.negative_probe_ok = false;
            e.error = manifest.id + ": negative probe accepted bogus architecture (rc=" +
                      std::to_string(rc) + ", score=" + std::to_string(pr.score) + ")";
            return e;
        }
    }
    {
        const std::string arch = manifest.architectures.front();
        maya_file_view fv{};
        fv.struct_size = sizeof(fv);
        fv.format = "__maya_invalid_format__";
        fv.architecture = arch.c_str();
        maya_probe_result pr{};
        pr.struct_size = sizeof(pr);
        const int rc = api->probe(&fv, &pr);
        if (!(rc == 0 && pr.score == 0)) {
            e.negative_probe_ok = false;
            e.error = manifest.id + ": negative probe accepted bogus format (rc=" +
                      std::to_string(rc) + ", score=" + std::to_string(pr.score) + ")";
            return e;
        }
    }
    e.negative_probe_ok = true;
    e.ok = true;
    return e;
}

std::string read_first_line(const std::string &path) {
    std::ifstream in(fs::u8path(path), std::ios::binary);
    if (!in) return {};
    std::string line;
    if (!std::getline(in, line)) return {};
    return trim_ascii(line);
}

#if defined(_WIN32)
std::string narrow_win_utf8(const wchar_t *w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), n, nullptr, nullptr);
    out.resize(static_cast<size_t>(n) - 1u);
    return out;
}

std::string get_env_wide_utf8(const wchar_t *name) {
    const wchar_t *v = ::_wgetenv(name);
    return v ? narrow_win_utf8(v) : std::string();
}

// Dynamically resolves SHGetKnownFolderPath (shell32.dll) + CoTaskMemFree (ole32.dll)
// without linking shell32/ole32 or including shlobj.h.
std::string query_win_known_folder(const GUID &rfid) {
    using sh_get_known_fn = HRESULT(WINAPI *)(const GUID *, DWORD, HANDLE, PWSTR *);
    using co_task_free_fn = void(WINAPI *)(LPVOID);
    HMODULE sh = LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    HMODULE ol = LoadLibraryExW(L"ole32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    std::string out;
    if (sh && ol) {
        FARPROC p1 = GetProcAddress(sh, "SHGetKnownFolderPath");
        FARPROC p2 = GetProcAddress(ol, "CoTaskMemFree");
        sh_get_known_fn fn_get = nullptr;
        co_task_free_fn fn_free = nullptr;
        if (p1 && p2) {
            std::memcpy(&fn_get, &p1, sizeof(fn_get));
            std::memcpy(&fn_free, &p2, sizeof(fn_free));
            PWSTR wpath = nullptr;
            if (SUCCEEDED(fn_get(&rfid, 0u, nullptr, &wpath)) && wpath) {
                out = narrow_win_utf8(wpath);
                fn_free(wpath);
            }
        }
    }
    if (ol) FreeLibrary(ol);
    if (sh) FreeLibrary(sh);
    return out;
}

// Dynamically queries a Windows DLL's fixed file version via version.dll (System32).
std::string query_win_dll_version(const wchar_t *dll_name) {
    using get_size_fn = DWORD(WINAPI *)(LPCWSTR, LPDWORD);
    using get_info_fn = BOOL(WINAPI *)(LPCWSTR, DWORD, DWORD, LPVOID);
    using ver_q_fn    = BOOL(WINAPI *)(LPCVOID, LPCWSTR, LPVOID *, PUINT);
    HMODULE ver = LoadLibraryExW(L"version.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!ver) return {};
    FARPROC p1 = GetProcAddress(ver, "GetFileVersionInfoSizeW");
    FARPROC p2 = GetProcAddress(ver, "GetFileVersionInfoW");
    FARPROC p3 = GetProcAddress(ver, "VerQueryValueW");
    get_size_fn fn_sz = nullptr;
    get_info_fn fn_in = nullptr;
    ver_q_fn    fn_qv = nullptr;
    std::string out;
    if (p1 && p2 && p3) {
        std::memcpy(&fn_sz, &p1, sizeof(fn_sz));
        std::memcpy(&fn_in, &p2, sizeof(fn_in));
        std::memcpy(&fn_qv, &p3, sizeof(fn_qv));
        DWORD handle = 0;
        const DWORD sz = fn_sz(dll_name, &handle);
        if (sz > 0 && sz <= (4u << 20)) {
            std::vector<uint8_t> buf(sz);
            if (fn_in(dll_name, 0, sz, buf.data())) {
                VS_FIXEDFILEINFO *ffi = nullptr;
                UINT flen = 0;
                if (fn_qv(buf.data(), L"\\", reinterpret_cast<LPVOID *>(&ffi), &flen) &&
                    ffi && flen >= sizeof(VS_FIXEDFILEINFO)) {
                    std::ostringstream os;
                    os << HIWORD(ffi->dwFileVersionMS) << "." << LOWORD(ffi->dwFileVersionMS) << "."
                       << HIWORD(ffi->dwFileVersionLS) << "." << LOWORD(ffi->dwFileVersionLS);
                    out = os.str();
                }
            }
        }
    }
    FreeLibrary(ver);
    return out;
}
#endif

std::string get_env_str(const char *name) {
#if defined(_WIN32)
    std::wstring wname;
    for (const char *p = name; p && *p; ++p) wname.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*p)));
    return get_env_wide_utf8(wname.c_str());
#else
    const char *v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
#endif
}

bool expand_leading_tilde(const std::string &raw, const std::string &home_dir, bool is_win,
                          std::string &out, std::string *err_out = nullptr) {
    out = raw;
    if (err_out) err_out->clear();
    if (raw.empty() || raw[0] != '~') return true;
    // P1-07: Match maya_app/paths.py (Python Path.expanduser()):
    // - On POSIX, ONLY '/' is a separator (backslash is a literal filename character).
    // - On Windows, both '/' and '\\' are separators.
    // - Unresolved ~user MUST fail (returning false + explicit error, matching Python RuntimeError!).
    // - Repeated separators (~//dir or ~\\dir) strip leading separators from suffix so base home is NEVER discarded!
    size_t sep = std::string::npos;
    for (size_t i = 1; i < raw.size(); ++i) {
        if (raw[i] == '/' || (is_win && raw[i] == '\\')) {
            sep = i;
            break;
        }
    }
    const std::string user = (sep == std::string::npos) ? raw.substr(1) : raw.substr(1, sep - 1);
    std::string rest = (sep == std::string::npos) ? std::string() : raw.substr(sep + 1);
    // Strip repeated leading separators so fs::path(base) / fs::path(rest) never discards base!
    size_t lead = 0;
    while (lead < rest.size() && (rest[lead] == '/' || (is_win && rest[lead] == '\\'))) {
        ++lead;
    }
    if (lead > 0) rest.erase(0, lead);

    std::string base;
    if (user.empty()) {
        if (home_dir.empty()) {
            if (err_out) *err_out = "cannot expand '~' in path '" + raw + "': home directory is unavailable";
            return false;
        }
        base = home_dir;
    } else if (!is_win) {
#if !defined(_WIN32)
        long buflen = ::sysconf(_SC_GETPW_R_SIZE_MAX);
        if (buflen <= 0 || buflen > (1 << 20)) buflen = 16384;
        std::vector<char> buf(static_cast<size_t>(buflen));
        struct passwd pwd{};
        struct passwd *res = nullptr;
        if (::getpwnam_r(user.c_str(), &pwd, buf.data(), buf.size(), &res) == 0 &&
            res && res->pw_dir && *res->pw_dir) {
            base = res->pw_dir;
        } else {
            if (err_out) *err_out = "cannot expand unknown user account '~" + user + "' in path '" + raw + "'";
            return false;
        }
#else
        if (err_out) *err_out = "cannot expand POSIX user account '~" + user + "' on this host";
        return false;
#endif
    } else {
        if (home_dir.empty()) {
            if (err_out) *err_out = "cannot expand '~" + user + "' in path '" + raw + "': user profile directory is unavailable";
            return false;
        }
        const fs::path hp = fs::u8path(home_dir);
        const fs::path parent = hp.parent_path();
        if (parent.empty()) {
            if (err_out) *err_out = "cannot expand '~" + user + "' in path '" + raw + "': home directory has no parent";
            return false;
        }
        base = path_u8(parent / fs::u8path(user));
    }
    if (rest.empty()) {
        out = base;
        return true;
    }
    // Keep un-normalized so resolve_path_like_app follows symlinks before resolving '..' (matching Path.resolve()).
    out = path_u8(fs::u8path(base) / fs::u8path(rest));
    return true;
}

std::string resolve_path_like_app(const fs::path &p, bool is_win = false, std::string *err_out = nullptr) {
    if (err_out) err_out->clear();
#if !defined(_WIN32)
    if (is_win) {
        // Cross-platform evaluation of Windows paths on POSIX host: do not let POSIX
        // fs::absolute() prepend Linux cwd to a Windows drive or UNC path.
        const std::string s = path_u8(p);
        const bool has_win_drive = (s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':');
        const bool has_unc = (s.size() >= 2 && ((s[0] == '\\' && s[1] == '\\') || (s[0] == '/' && s[1] == '/')));
        if (has_win_drive || has_unc) {
            return path_u8(p.lexically_normal());
        }
    }
#else
    (void)is_win;
#endif
    std::error_code ec;
    const fs::path ab = fs::absolute(p, ec);
    if (ec || ab.empty()) {
        if (err_out) *err_out = ec ? ec.message() : "failed to resolve absolute path";
        return {};
    }
    ec.clear();
    // P1-07: Preserve genuine weakly_canonical errors (e.g. symlink loops + '..', permission errors,
    // non-directory traversal) instead of silently falling back to lexical normalization!
    const fs::path wc = fs::weakly_canonical(ab, ec);
    if (ec || wc.empty()) {
        if (err_out) *err_out = ec ? ec.message() : "failed to canonicalize path";
        return {};
    }
    return path_u8(wc);
}

// R6-P2-01: Remove only redundant trailing path separators while preserving filesystem root
// ("/" on POSIX; "C:\\" / "C:/" / "\\" on Windows). Call AFTER symlink checks.
fs::path trim_trailing_separators_keep_root(const fs::path &p) {
    std::string s = path_u8(p);
    while (s.size() > 1u) {
        const char back = s.back();
        const bool is_sep = (back == '/')
#ifdef _WIN32
                            || (back == '\\')
#endif
            ;
        if (!is_sep) break;
#ifdef _WIN32
        if (s.size() == 3u && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':') {
            break;
        }
#endif
        s.pop_back();
    }
    return fs::u8path(s);
}

maya::loader::Registry open_inspect_registry(const std::string &explicit_modules_dir, bool &strict_modular_out) {
    strict_modular_out = false;
    maya::loader::Paths paths;
    if (!explicit_modules_dir.empty()) {
        paths.staged_models = fs::u8path(explicit_modules_dir);
        strict_modular_out = true;
        return maya::loader::open_production_registry(paths);
    }
#ifdef MAYA_MONOLITH
    // P0-01: Monolith builds use compiled-in production modules and NEVER consult leftover sibling stages.
    return maya::loader::builtin_registry({});
#else
    // P0-01: Modular builds MUST load from `<exe_dir>/modules` and fail CLOSED if missing/inaccessible/unsuitable
    // (NEVER silently falling back to built-ins!).
    strict_modular_out = true;
    const std::string exe_str = q4::os::executable_path();
    if (exe_str.empty()) {
        throw std::runtime_error("modular build cannot locate executable directory to open staged modules");
    }
    const fs::path exe = fs::u8path(exe_str);
    if (!exe.is_absolute()) {
        throw std::runtime_error("modular build requires absolute executable path to open staged modules");
    }
    const fs::path staged_dir = exe.parent_path() / "modules";
    std::error_code ec;
    const auto st = fs::symlink_status(staged_dir, ec);
    if (ec || !fs::exists(st)) {
        throw std::runtime_error("modular build requires staged modules directory beside executable (no built-in fallback): " +
                                 path_u8(staged_dir));
    }
    if (!verify_no_symlink_components(staged_dir) || !is_ordinary_fs_entry(staged_dir, fs::file_type::directory)) {
        throw std::runtime_error("staged modules directory is symlinked, reparse-point, or not a regular directory: " +
                                 path_u8(staged_dir));
    }
    paths.staged_models = staged_dir;
    return maya::loader::open_production_registry(paths);
#endif
}

inspect_result inspect_opened_model_impl(std::unique_ptr<q4::gguf_model_file> f,
                                         std::unique_ptr<q4::gguf_model_file> opened_ple,
                                         const std::string &resolved_display_path,
                                         const std::string &ple_path,
                                         const std::string &verification_mode,
                                         const std::vector<std::string> &available_backends,
                                         const std::string &modules_dir,
                                         const std::string &expected_module_id = "") {
    inspect_result r;
    r.format = detect_model_format(*f);
    r.verification_mode = verification_mode.empty() ? "local-unapproved" : verification_mode;
    r.backing_immutability = q4::backing_immutability_name(f->immutability());
    r.lifetime_immutable = f->has_lifetime_immutability();
    r.available_backends = available_backends;
    if (r.available_backends.empty()) r.available_backends.push_back("cpu");

    if (!f->get("general.architecture", r.architecture) || r.architecture.empty()) {
        throw std::runtime_error(resolved_display_path + ": missing general.architecture metadata");
    }
    r.metadata["general.architecture"] = r.architecture;

    std::string meta_prefix;
    if (f->get("maya.meta_prefix", meta_prefix) && !meta_prefix.empty()) {
        r.metadata["maya.meta_prefix"] = meta_prefix;
    }

    f->get("general.name", r.name);
    f->get("general.size_label", r.size_label);

    std::string tok_pre;
    if (f->get("tokenizer.ggml.pre", tok_pre) && !tok_pre.empty()) {
        r.metadata["tokenizer.ggml.pre"] = tok_pre;
    }

    std::string tmpl;
    r.template_present = f->get("tokenizer.chat_template", tmpl) && !tmpl.empty();

    auto rebuild_tensor_types = [&](const q4::gguf_model_file &mf) {
        r.tensor_types.clear();
        for (const q4::gguf_tensor &t : mf.tensors()) {
            const char *tn = q4::type_name(t.type);
            std::string key = tn ? std::string(tn) : ("TYPE_" + std::to_string(t.type));
            ++r.tensor_types[key];
        }
    };
    rebuild_tensor_types(*f);

    for (size_t i = 0; i < f->n_parts(); ++i) {
        inspect_file_entry fe;
        fe.path = f->part_path(i);
        fe.role = (i == 0 || ple_path.empty() || fe.path != ple_path) ? "model" : "ple";
        std::error_code ec;
        const uintmax_t sz = fs::file_size(fs::u8path(fe.path), ec);
        if (!ec) {
            fe.size = static_cast<uint64_t>(sz);
            fe.has_size = true;
        }
        fe.first_shard = (i == 0);
        r.files.push_back(std::move(fe));
    }
    if (opened_ple && !ple_path.empty()) {
        inspect_file_entry fe;
        fe.path = ple_path;
        fe.role = "ple";
        std::error_code ec;
        const uintmax_t sz = fs::file_size(fs::u8path(ple_path), ec);
        if (!ec) {
            fe.size = static_cast<uint64_t>(sz);
            fe.has_size = true;
        }
        fe.first_shard = false;
        r.files.push_back(std::move(fe));
    }

    r.tensor_map.total_tensors = f->tensors().size();

    // Step 1 (P0-02 + P0-03): Positively verify production identity & variant FIRST, then derive
    // inspection summary fields from the SAME validated typed result so an unvalidated
    // maya.meta_prefix or maya.layer_is_recurrent mask can NEVER diverge from validated geometry!
    const ProductionIdentityResult id_res = verify_production_model_identity(*f, expected_module_id);
    const std::string summary_prefix = id_res.ok && !id_res.canonical_prefix.empty()
                                           ? id_res.canonical_prefix
                                           : r.architecture;
    const std::string fallback_prefix = id_res.ok ? id_res.canonical_prefix
                                                  : (!meta_prefix.empty() ? meta_prefix : r.architecture);

    uint64_t v = 0;
    if (id_res.ok && id_res.logical_layers > 0) {
        r.has_n_layer = true;
        r.n_layer = id_res.logical_layers;
    } else if (read_prefixed_u64_summary(*f, summary_prefix, fallback_prefix, "block_count", v)) {
        r.has_n_layer = true;
        r.n_layer = v;
    } else if (f->arr_len("maya.layer_is_recurrent", v) && v > 0) {
        r.has_n_layer = true;
        r.n_layer = v;
    }

    if (read_prefixed_u64_summary(*f, summary_prefix, fallback_prefix, "embedding_length", v)) {
        r.has_n_embd = true;
        r.n_embd = v;
    }
    if (read_prefixed_u64_summary(*f, summary_prefix, fallback_prefix, "expert_count", v)) {
        r.has_n_expert = true;
        r.n_expert = v;
    }
    if (read_prefixed_u64_summary(*f, summary_prefix, fallback_prefix, "expert_used_count", v)) {
        r.has_n_expert_used = true;
        r.n_expert_used = v;
    }
    if (read_prefixed_u64_summary(*f, summary_prefix, fallback_prefix, "context_length", v)) {
        r.has_context_length = true;
        r.context_length = v;
    }

    if (read_prefixed_u64_summary(*f, summary_prefix, fallback_prefix, "vocab_size", v) && v > 0) {
        r.has_n_vocab = true;
        r.n_vocab = v;
    } else if (f->arr_len("tokenizer.ggml.tokens", v) && v > 0) {
        r.has_n_vocab = true;
        r.n_vocab = v;
    } else if (const q4::gguf_tensor *emb = f->tensor("token_embd.weight"); emb && emb->ne[1] > 0) {
        r.has_n_vocab = true;
        r.n_vocab = static_cast<uint64_t>(emb->ne[1]);
    }

    if (!id_res.ok) {
        r.module.matched = false;
        r.module.in_scope = false;
        r.module.error = id_res.error;
        r.tensor_map.ok = false;
        r.tensor_map.unmapped_tensors = r.tensor_map.total_tensors;
        r.tensor_map.error = id_res.error;
        return r;
    }

    // Step 2 (P0-01 + P0-02): Open the production registry (staged modular libraries when modular or explicit)
    // and select the verified catalogue provider via the SAME shared helper used by run/serve.
    struct SelectedProductionModule {
        maya::loader::Module mod;
        inspect_module_info info;
    };
    auto select_internal = [&](const q4::gguf_model_file &mf,
                               const ProductionIdentityResult &idr,
                               const std::string &mdir) -> SelectedProductionModule {
        if (!idr.ok || idr.module_id.empty()) {
            throw std::runtime_error(idr.error.empty() ? "unverified production model identity" : idr.error);
        }
        bool strict_modular = false;
        const auto registry = open_inspect_registry(mdir, strict_modular);
        file_view_ctx fv_ctx{&mf, {}};
        maya_file_view view{};
        view.struct_size = sizeof view;
        view.format = idr.format.c_str();
        view.architecture = idr.architecture.c_str();
        view.context = &fv_ctx;
        view.metadata = &file_view_meta_cb;

        std::string observed_loaded_path;
        maya::loader::Module selected = registry.select(view, &observed_loaded_path);
        const auto &manifest = registry.manifest(selected->id);
        if (manifest.id != idr.module_id) {
            throw std::runtime_error("registry selected '" + manifest.id + "' but verified identity is '" +
                                     idr.module_id + "'");
        }
        if (strict_modular && (observed_loaded_path.empty() || starts_with(observed_loaded_path, "builtin:"))) {
            throw std::runtime_error("modular execution requires staged module library, refusing built-in fallback");
        }
        SelectedProductionModule out;
        out.mod = std::move(selected);
        out.info.matched        = true;
        out.info.id             = manifest.id;
        out.info.display_name   = manifest.display_name;
        out.info.variant        = idr.variant;
        out.info.module_version = out.mod->module_version ? out.mod->module_version : "";
        out.info.build_info     = out.mod->build_info ? out.mod->build_info : "";
        out.info.loaded_path    = observed_loaded_path;
        out.info.abi_major      = manifest.major;
        out.info.abi_minor      = manifest.minor;
        out.info.in_scope       = is_in_scope_module(manifest.id);
        if (const auto *hw = manifest.fields.get("hardware")) {
            if (const auto *be = hw->get("backends"); be && be->is_arr()) {
                for (const auto &item : be->arr) {
                    if (item.is_str()) out.info.backends.push_back(item.s);
                }
            }
        }
        return out;
    };

    SelectedProductionModule sel_mod;
    try {
        sel_mod = select_internal(*f, id_res, modules_dir);
        r.module = sel_mod.info;
    } catch (const std::exception &e) {
        r.module.matched = false;
        r.module.in_scope = false;
        r.module.error = e.what();
        r.tensor_map.ok = false;
        r.tensor_map.unmapped_tensors = r.tensor_map.total_tensors;
        r.tensor_map.error = e.what();
        return r;
    }

    // Step 3 (P0-02 + N-P0-02 + P1-01 + R3-P2-01): Bind tensors using the ALREADY-OPENED gguf_model_file
    // (ZERO pathname reopen), running full PLE compatibility before merging companions,
    // rebuilding tensor_types from the final merged tensor table, and measuring actual bound tensor names.
    if (r.module.id == "qwen4moe") {
        try {
            q4::load_options lopt;
            lopt.require_production_qwen4 = true;
            lopt.has_validated_identity = true;
            lopt.validated_variant = id_res.variant;
            lopt.validated_prefix = id_res.canonical_prefix;
            std::unique_ptr<q4::model> m = q4::model::load_from_opened(
                std::move(f), nullptr, "", lopt, std::move(opened_ple), ple_path);
            rebuild_tensor_types(m->file());
            // P1-03: Recompute weakest backing AFTER final PLE companion merge across ALL effective owners!
            r.backing_immutability = q4::backing_immutability_name(m->file().immutability());
            r.lifetime_immutable   = m->file().has_lifetime_immutability();
            r.tensor_map.ok = true;
            r.tensor_map.total_tensors = m->file().tensors().size();
            r.tensor_map.bound_slots = m->bound_slot_count();
            const auto &bound_names = m->bound_tensor_names();
            std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
            uint64_t mapped = 0;
            for (const auto &t : m->file().tensors()) {
                if (bound_set.find(t.name) != bound_set.end()) ++mapped;
            }
            r.tensor_map.bound_unique_tensors = mapped;
            r.tensor_map.unmapped_tensors =
                r.tensor_map.total_tensors >= mapped ? (r.tensor_map.total_tensors - mapped) : 0;
        } catch (const std::exception &e) {
            r.tensor_map.ok = false;
            r.tensor_map.unmapped_tensors = r.tensor_map.total_tensors;
            r.tensor_map.error = e.what();
            // P0-02: Never report a matched, in-scope module when tensor map fails!
            r.module.matched = false;
            r.module.in_scope = false;
            r.module.error = e.what();
        }
        return r;
    }

    if (opened_ple) {
        r.tensor_map.ok = false;
        r.tensor_map.unmapped_tensors = r.tensor_map.total_tensors;
        r.tensor_map.error = r.module.id + ": unexpected PLE companion provided for non-qwen4moe model";
        r.module.matched = false;
        r.module.in_scope = false;
        r.module.error = r.tensor_map.error;
        return r;
    }

    try {
        auto source = maya::loader::gguf_source::from_opened(std::move(f), id_res.canonical_prefix);
        auto files = maya::loader::make_model_files(*source);
        auto inst = maya::loader::create(sel_mod.mod, nullptr, &files->files);
        const auto geom = maya::loader::read_geometry(*source);
        maya::loader::role_binder binder(*source, files->files.n_layer);
        const int rc = binder.bind(sel_mod.mod, inst.get(), geom);
        rebuild_tensor_types(source->file());
        // P1-03: Recompute weakest backing across all effective owners after final bind.
        r.backing_immutability = q4::backing_immutability_name(source->file().immutability());
        r.lifetime_immutable   = source->file().has_lifetime_immutability();
        r.tensor_map.total_tensors = source->file().tensors().size();
        r.tensor_map.bound_slots = binder.bound_slot_count();
        const auto bound_names = binder.bound_tensor_names();
        std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
        uint64_t mapped = 0;
        for (const auto &t : source->file().tensors()) {
            if (bound_set.find(t.name) != bound_set.end()) ++mapped;
        }
        r.tensor_map.bound_unique_tensors = mapped;
        r.tensor_map.unmapped_tensors =
            r.tensor_map.total_tensors >= mapped ? (r.tensor_map.total_tensors - mapped) : 0;
        r.tensor_map.ok = (rc == 0);
        if (rc != 0) {
            r.tensor_map.error = binder.error();
            r.module.matched = false;
            r.module.in_scope = false;
            r.module.error = binder.error();
        } else if (r.module.id == "ds4") {
            // Fail loudly if any DS4 Engram tensor remains unbound.
            for (const auto &t : source->file().tensors()) {
                const bool is_engram_t = (t.name == "per_layer_token_embd.weight") ||
                                         ends_with(t.name, ".engram_kv.weight") ||
                                         ends_with(t.name, ".engram_gate.weight") ||
                                         ends_with(t.name, ".engram_embd.weight");
                if (is_engram_t && bound_set.find(t.name) == bound_set.end()) {
                    r.tensor_map.ok = false;
                    r.tensor_map.error = "ds4: unbound Engram tensor '" + t.name + "'";
                    r.module.matched = false;
                    r.module.in_scope = false;
                    r.module.error = r.tensor_map.error;
                    break;
                }
            }
        }
    } catch (const std::exception &e) {
        r.tensor_map.ok = false;
        r.tensor_map.unmapped_tensors = r.tensor_map.total_tensors;
        r.tensor_map.error = e.what();
        r.module.matched = false;
        r.module.in_scope = false;
        r.module.error = e.what();
    }
    return r;
}

}  // namespace

inspect_module_info select_production_module_for_opened(const q4::gguf_model_file &f,
                                                        const ProductionIdentityResult &id_res,
                                                        const std::string &modules_dir) {
    if (!id_res.ok || id_res.module_id.empty()) {
        throw std::runtime_error(id_res.error.empty() ? "unverified production model identity" : id_res.error);
    }
    bool strict_modular = false;
    const auto registry = open_inspect_registry(modules_dir, strict_modular);
    file_view_ctx fv_ctx{&f, {}};
    maya_file_view view{};
    view.struct_size = sizeof view;
    view.format = id_res.format.c_str();
    view.architecture = id_res.architecture.c_str();
    view.context = &fv_ctx;
    view.metadata = &file_view_meta_cb;

    std::string observed_loaded_path;
    maya::loader::Module selected = registry.select(view, &observed_loaded_path);
    const auto &manifest = registry.manifest(selected->id);
    if (manifest.id != id_res.module_id) {
        throw std::runtime_error("registry selected '" + manifest.id + "' but verified identity is '" +
                                 id_res.module_id + "'");
    }
    if (strict_modular && (observed_loaded_path.empty() || starts_with(observed_loaded_path, "builtin:"))) {
        throw std::runtime_error("modular execution requires staged module library, refusing built-in fallback");
    }
    inspect_module_info out;
    out.matched = true;
    out.id = manifest.id;
    out.display_name = manifest.display_name;
    out.variant = id_res.variant;
    out.module_version = selected->module_version ? selected->module_version : "";
    out.build_info = selected->build_info ? selected->build_info : "";
    out.loaded_path = observed_loaded_path;
    out.abi_major = manifest.major;
    out.abi_minor = manifest.minor;
    out.in_scope = is_in_scope_module(manifest.id);
    if (const auto *hw = manifest.fields.get("hardware")) {
        if (const auto *be = hw->get("backends"); be && be->is_arr()) {
            for (const auto &item : be->arr) {
                if (item.is_str()) out.backends.push_back(item.s);
            }
        }
    }
    return out;
}

const std::vector<std::string> &in_scope_module_ids() {
    static const std::vector<std::string> ids = []() {
        std::vector<std::string> out;
        for (const auto &e : maya::loader::production_catalogue()) {
            out.push_back(e.id);
        }
        return out;
    }();
    return ids;
}

bool is_in_scope_module(const std::string &module_id) {
    return maya::loader::is_production_catalogue_model(module_id);
}

std::string retired_variant_error(const std::string &arch,
                                  uint64_t n_layer,
                                  uint64_t n_embd,
                                  uint64_t n_expert,
                                  uint64_t num_loops,
                                  bool has_num_loops,
                                  const std::string &qwen_signal_err) {
    const std::string a = to_lower_ascii(arch);
    const std::string suffix = std::string(" Use v1.2.45 (") + kV1245ReleaseUrl + "). Your files remain intact.";

    if (a == "mm3" || a == "minimax" || a == "minimax-m3" || a == "minimax_m3" ||
        a == "minimax_m3_1" || a == "minimaxm2" || a == "minimax-m2" || starts_with(a, "minimax")) {
        return "MiniMax M3.1 is out of scope and retired in v2.0.0." + suffix;
    }
    if (a == "ling" || a == "ling3_2" || a == "ling3-2" || a == "ling3.2" || a == "ling_3_2" || a == "ling-3-2" ||
        a == "bailingmoe" || a == "bailing_moe" || a == "bailingmoe2" ||
        a == "ling_air" || a == "ling-air" || starts_with(a, "bailing")) {
        return "Ling Air (ling / ling3_2) is out of scope and retired in v2.0.0." + suffix;
    }
    if (a == "qwen38" || a == "qwen35" || a == "qwen3_5" || a == "qwen35moe" || a == "qwen3_5_moe") {
        return "Qwen-3.8-Flash-Next is out of scope and retired in v2.0.0." + suffix;
    }
    if (a == "qwen4exp" || a == "qwen4_moe" || a == "qwen4moe") {
        if (n_expert == 0) {
            return "Dense Qwen4 (expert_count 0) is not supported by qwen4moe." + suffix;
        }
        if (!qwen_signal_err.empty()) {
            return "Qwen-3.8-Flash-Next detected under qwen4exp (" + qwen_signal_err +
                   ") and is retired in v2.0.0." + suffix;
        }
    }
    if (a == "glm-dsa" || a == "glm_dsa") {
        return "GLM-5.3 (744B / glm-dsa) is out of scope and retired in v2.0.0; only GLM-5.3-Flash "
               "(45L / 4096 dim / 288 experts) is supported." + suffix;
    }
    if (a == "glm5-next" || a == "glm5next" || a == "glm53") {
        if (n_layer >= 70u || n_embd >= 6144u) {
            return "GLM-5.3 (744B) is out of scope and retired in v2.0.0; only GLM-5.3-Flash "
                   "(45L / 4096 dim / 288 experts) is supported." + suffix;
        }
    }
    if (a == "inkling2" || a == "inkling2_loop" || a == "ik2") {
        if (n_embd >= 4096u || (n_layer >= 40u && (!has_num_loops || num_loops <= 1u))) {
            return "Inkling 2 Small (48L / 4608 dim / 1 loop) is out of scope and retired in v2.0.0; "
                   "only Inkling 2 Mini (24 physical layers / 2304 dim / 3 loops / 128 experts / [6,18)) is supported." +
                   suffix;
        }
    }
    return {};
}

ProductionIdentityResult verify_production_model_identity(const q4::gguf_model_file &f,
                                                          const std::string &expected_module_id) {
    ProductionIdentityResult res;
    res.format = detect_model_format(f);

    if (!f.get("general.architecture", res.architecture) || res.architecture.empty()) {
        res.error = "missing general.architecture metadata";
        return res;
    }

    const std::string arch_low = to_lower_ascii(res.architecture);

    // Check immediate retired architectures (including ling3_2) before module lookup.
    if (arch_low == "mm3" || starts_with(arch_low, "minimax") ||
        arch_low == "ling" || arch_low == "ling3_2" || arch_low == "ling3-2" || arch_low == "ling3.2" ||
        arch_low == "ling_3_2" || arch_low == "ling-3-2" ||
        starts_with(arch_low, "bailing") || arch_low == "ling_air" || arch_low == "ling-air" ||
        arch_low == "qwen38" || arch_low == "qwen35" || arch_low == "qwen3_5" ||
        arch_low == "qwen35moe" || arch_low == "qwen3_5_moe" ||
        arch_low == "glm-dsa" || arch_low == "glm_dsa") {
        res.retired = true;
        res.error = retired_variant_error(res.architecture, 0, 0, 0, 1, false);
        return res;
    }

    const std::string mod = canonical_module_for_arch(res.architecture, res.format);
    if (mod.empty() || !is_in_scope_module(mod)) {
        res.error = "unsupported or out-of-scope architecture '" + res.architecture + "' for format '" +
                    res.format + "'";
        return res;
    }
    res.module_id = mod;

    {
        std::string id_err;
        if (!q4::check::validate_canonical_bound_model_id(expected_module_id, mod, id_err)) {
            res.error = "module identity mismatch: " + id_err + " (file architecture '" + res.architecture + "')";
            return res;
        }
    }

    // Strict FITQ scope: allowed only for qwen4moe.
    if (mod != "qwen4moe") {
        const FitqRefusalCheck fitq = check_fitq_policy(mod, f);
        if (!fitq.allowed) {
            res.error = fitq.message;
            return res;
        }
    }

    if (mod == "qwen4moe") {
        const std::vector<std::string> pfxs = {res.architecture, "qwen4exp"};
        uint64_t blocks = 0, embd = 0, experts = 0, heads = 0, nextn = 0;
        bool has_blocks = false, has_embd = false, has_experts = false, has_heads = false, has_nextn = false;
        std::string err;
        if (!read_strict_aliased_u64(f, pfxs, {"block_count"}, "block_count", blocks, has_blocks, err) ||
            !read_strict_aliased_u64(f, pfxs, {"embedding_length"}, "embedding_length", embd, has_embd, err) ||
            !read_strict_aliased_u64(f, pfxs, {"expert_count"}, "expert_count", experts, has_experts, err) ||
            !read_strict_aliased_u64(f, pfxs, {"attention.head_count"}, "attention.head_count", heads, has_heads, err) ||
            !read_strict_aliased_u64(f, pfxs, {"nextn_predict_layers"}, "nextn_predict_layers", nextn, has_nextn, err)) {
            res.error = "qwen4moe: " + err;
            return res;
        }
        if (!has_blocks || blocks == 0 || !has_embd || embd == 0 || !has_experts || !has_heads || heads == 0) {
            res.error = "qwen4moe: missing required explicit metadata "
                        "(block_count, embedding_length, attention.head_count, or expert_count)";
            return res;
        }
        // P0-03: Strictly validate EVERY Qwen4 integer geometry field (scalar and per-layer array),
        // specifically rejecting boolean scalars/arrays on attention.head_count_kv and all sibling geometry keys!
        {
            static const char *const kArrayOrScalarPos[] = {
                "attention.head_count_kv",
                "expert_used_count",
            };
            static const char *const kArrayOrScalarNonNeg[] = {
                "feed_forward_length",
                "expert_feed_forward_length",
                "rope.dimension_sections",
                "attention.compress_ratios",
                "ple.layers",
                "ple.layer_multipliers",
                "ple.head_offsets",
                "ple.head_vocab_sizes",
            };
            static const char *const kScalarOnlyGeom[] = {
                "context_length",
                "expert_shared_feed_forward_length",
                "expert_group_count",
                "expert_group_used_count",
                "attention.key_length",
                "attention.value_length",
                "rope.dimension_count",
                "rope.scaling.original_context_length",
                "ssm.conv_kernel",
                "ssm.inner_size",
                "ssm.state_size",
                "ssm.time_step_rank",
                "ssm.group_count",
                "hyper_connection.count",
                "hyper_connection.low_rank",
                "attention.indexer.head_count",
                "attention.indexer.key_length",
                "attention.indexer.top_k",
                "full_attention_interval",
                "ple.ngram_size",
                "ple.heads_per_ngram",
                "ple.conv_kernel",
                "ple.eos_token_id",
                "ple.image_token_id",
                "embedding_length_per_layer_input",
            };
            std::set<std::string> checked;
            for (const auto &pfx : pfxs) {
                if (pfx.empty()) continue;
                for (const char *suf : kArrayOrScalarPos) {
                    const std::string k = pfx + "." + suf;
                    if (!checked.insert(k).second) continue;
                    if (!validate_strict_int_key_or_arr(f, k, /*allow_array=*/true, /*require_positive_first=*/true, err)) {
                        res.error = "qwen4moe: " + err;
                        return res;
                    }
                }
                for (const char *suf : kArrayOrScalarNonNeg) {
                    const std::string k = pfx + "." + suf;
                    if (!checked.insert(k).second) continue;
                    if (!validate_strict_int_key_or_arr(f, k, /*allow_array=*/true, /*require_positive_first=*/false, err)) {
                        res.error = "qwen4moe: " + err;
                        return res;
                    }
                }
                for (const char *suf : kScalarOnlyGeom) {
                    const std::string k = pfx + "." + suf;
                    if (!checked.insert(k).second) continue;
                    if (!validate_strict_int_key_or_arr(f, k, /*allow_array=*/false, /*require_positive_first=*/false, err)) {
                        res.error = "qwen4moe: " + err;
                        return res;
                    }
                }
            }
        }
        if (experts == 0) {
            res.retired = true;
            res.error = retired_variant_error(res.architecture, blocks, embd, 0, 1, false);
            return res;
        }
        if (has_nextn && nextn >= blocks) {
            res.error = "qwen4moe: invalid nextn_predict_layers >= block_count";
            return res;
        }

        // P0-03: Unified Qwen4 signal check shared identically with q4_model.cpp!
        std::string tok_pre, tmpl, gname;
        f.get("tokenizer.ggml.pre", tok_pre);
        f.get("tokenizer.chat_template", tmpl);
        f.get("general.name", gname);
        bool sig_retired = false;
        std::string sig_reason;
        if (!maya::variant::classify_qwen4_signal(tok_pre, tmpl, gname, sig_retired, sig_reason)) {
            res.retired = sig_retired;
            res.error = retired_variant_error(res.architecture, blocks, embd, experts, 1, false, sig_reason);
            return res;
        }

        // Corroborate blk.0 norm width, final trunk block, and no out-of-range blocks.
        uint64_t hc = 0;
        bool has_hc = false;
        if (!read_strict_aliased_u64(f, pfxs, {"hyper_connection.count"}, "hyper_connection.count", hc, has_hc, err)) {
            res.error = "qwen4moe: " + err;
            return res;
        }
        const uint64_t trunk = blocks - (has_nextn ? nextn : 0u);
        const q4::gguf_tensor *hc_n0 = f.tensor("blk.0.hc_attn_norm.weight");
        const q4::gguf_tensor *n0 = hc_n0 ? hc_n0 : f.tensor("blk.0.attn_norm.weight");
        if (!n0 && !f.tensor("token_embd.weight")) {
            res.error = "qwen4moe: missing corroborating blk.0 norm or token_embd.weight tensors";
            return res;
        }
        if (n0 && n0->ne[0] > 0) {
            const uint64_t w0 = static_cast<uint64_t>(n0->ne[0]);
            const bool flat_hc_ok = (hc_n0 != nullptr) && (n0->n_dims == 1u) && has_hc && (hc > 0u) &&
                                    (embd <= (UINT64_MAX / hc)) && (w0 == embd * hc);
            if (w0 != embd && !flat_hc_ok) {
                res.error = "qwen4moe: blk.0 norm width " + std::to_string(n0->ne[0]) +
                            " disagrees with embedding_length " + std::to_string(embd);
                return res;
            }
        }
        const std::string last_bp = "blk." + std::to_string(trunk - 1u) + ".";
        if (trunk > 1u && !f.tensor(last_bp + "hc_attn_norm.weight") && !f.tensor(last_bp + "attn_norm.weight")) {
            res.error = "qwen4moe: missing final trunk block blk." + std::to_string(trunk - 1u);
            return res;
        }
        uint64_t hi = 0;
        bool any_blk = false;
        if (highest_block_index_in_tensors(f, hi, any_blk) && hi >= blocks) {
            res.error = "qwen4moe: out-of-range block tensor blk." + std::to_string(hi) +
                        " exceeds block_count " + std::to_string(blocks);
            return res;
        }

        res.ok = true;
        res.variant = "moe";
        res.canonical_prefix = "qwen4exp";
        res.physical_layers = trunk;
        res.logical_layers = blocks;
        return res;
    }

    if (mod == "ik2") {
        // Unified P0-03 validator shared with models/ik2/src/{tensor_map.h,module.cpp}.
        gguf_view_adapter adapter(f, res.architecture);
        const maya::variant::Ik2MiniValidation vr = maya::variant::validate_ik2_mini_view(adapter.view);
        if (!vr.ok) {
            res.retired = vr.retired;
            res.error = vr.retired
                            ? retired_variant_error(res.architecture, std::max(vr.physical_layers, vr.logical_visits),
                                                    vr.n_embd, vr.n_expert, vr.num_loops, vr.num_loops > 0)
                            : vr.error;
            if (res.error.empty()) res.error = vr.error;
            return res;
        }
        uint64_t hi = 0;
        bool any_blk = false;
        if (highest_block_index_in_tensors(f, hi, any_blk) && hi >= 24u) {
            res.retired = (hi >= 40u);
            res.error = res.retired
                            ? retired_variant_error(res.architecture, hi + 1u, vr.n_embd, vr.n_expert, vr.num_loops, true)
                            : ("ik2: contradictory physical block tensor blk." + std::to_string(hi) + " above blk.23");
            return res;
        }
        res.ok = true;
        res.variant = "mini";
        res.canonical_prefix = vr.canonical_prefix.empty() ? "inkling2" : vr.canonical_prefix;
        res.physical_layers = vr.physical_layers;
        res.logical_layers = vr.logical_visits;
        res.num_loops = vr.num_loops;
        return res;
    }

    if (mod == "glm53") {
        // P0-03: Unified DSA prefix scan and Flash validation via gguf_view_adapter::has_key_prefix
        // and maya::variant::validate_glm53_flash_view (identical in inspect.cpp and models/glm53!).
        gguf_view_adapter adapter(f, res.architecture);
        const maya::variant::Glm53FlashValidation vr = maya::variant::validate_glm53_flash_view(adapter.view);
        if (!vr.ok) {
            res.retired = vr.retired;
            res.error = vr.retired
                            ? retired_variant_error(res.architecture, std::max(vr.trunk_layers, vr.block_count),
                                                    vr.n_embd, vr.n_expert, 1, false)
                            : vr.error;
            if (res.error.empty()) res.error = vr.error;
            return res;
        }
        uint64_t hi = 0;
        bool any_blk = false;
        if (highest_block_index_in_tensors(f, hi, any_blk)) {
            if (hi >= vr.block_count) {
                res.retired = (hi >= 70u);
                res.error = res.retired
                                ? retired_variant_error(res.architecture, hi + 1u, vr.n_embd, vr.n_expert, 1, false)
                                : ("glm53: unexpected block tensor blk." + std::to_string(hi) +
                                   " above declared block_count " + std::to_string(vr.block_count));
                return res;
            }
        }
        res.ok = true;
        res.variant = "flash";
        res.canonical_prefix = vr.canonical_prefix.empty() ? "glm53" : vr.canonical_prefix;
        res.physical_layers = vr.trunk_layers;
        res.logical_layers = vr.block_count;
        return res;
    }

    if (mod == "nemochonk") {
        const std::vector<std::string> pfxs = {"nemochonk", res.architecture};
        uint64_t n_layer = 0, n_embd = 0, n_head = 0;
        bool has_layer = false, has_embd = false, has_head = false;
        std::string err;
        if (!read_strict_aliased_u64(f, pfxs, {"block_count"}, "block_count", n_layer, has_layer, err) ||
            !read_strict_aliased_u64(f, pfxs, {"embedding_length"}, "embedding_length", n_embd, has_embd, err) ||
            !read_strict_aliased_u64(f, pfxs, {"attention.head_count"}, "attention.head_count", n_head, has_head, err)) {
            res.error = "nemochonk: " + err;
            return res;
        }
        if (!has_layer || n_layer == 0 || !has_embd || n_embd == 0 || !has_head || n_head == 0) {
            res.error = "nemochonk: missing required explicit metadata (block_count, embedding_length, or head_count)";
            return res;
        }
        std::string hpat, pjson;
        const bool has_pat = (f.get("nemochonk.hybrid_layer_pattern", hpat) && !hpat.empty()) ||
                             (f.get("nemochonk.params_json", pjson) && !pjson.empty());
        if (!has_pat) {
            res.error = "nemochonk: missing corroborating hybrid_layer_pattern or params_json metadata";
            return res;
        }
        const q4::gguf_tensor *n0 = f.tensor("layers.0.attention_norm.weight");
        if (!n0) n0 = f.tensor("layers.0.ffn_norm.weight");
        if (!n0) n0 = f.tensor("blk.0.attn_norm.weight");
        if (!n0 && !f.tensor("tok_embeddings.weight") && !f.tensor("token_embd.weight")) {
            res.error = "nemochonk: missing corroborating model tensors";
            return res;
        }
        if (n0 && n0->ne[0] > 0 && static_cast<uint64_t>(n0->ne[0]) != n_embd) {
            res.error = "nemochonk: layer 0 norm width disagrees with embedding_length";
            return res;
        }
        uint64_t hi = 0;
        bool any_blk = false;
        if (highest_block_index_in_tensors(f, hi, any_blk) && hi >= n_layer + 2u) {
            res.error = "nemochonk: out-of-range layer index " + std::to_string(hi) +
                        " for block_count " + std::to_string(n_layer);
            return res;
        }
        res.ok = true;
        res.variant = "nano";
        res.canonical_prefix = "nemochonk";
        res.physical_layers = n_layer;
        res.logical_layers = n_layer;
        return res;
    }

    if (mod == "ds4") {
        const std::vector<std::string> pfxs = {"deepseek41", "deepseek4"};
        uint64_t n_layer = 0, n_embd = 0, n_exp = 0, n_head = 0, nextn = 0;
        bool has_layer = false, has_embd = false, has_exp = false, has_head = false, has_nextn = false;
        std::string err;
        if (!read_strict_aliased_u64(f, pfxs, {"block_count"}, "block_count", n_layer, has_layer, err) ||
            !read_strict_aliased_u64(f, pfxs, {"embedding_length"}, "embedding_length", n_embd, has_embd, err) ||
            !read_strict_aliased_u64(f, pfxs, {"expert_count"}, "expert_count", n_exp, has_exp, err) ||
            !read_strict_aliased_u64(f, pfxs, {"attention.head_count"}, "attention.head_count", n_head, has_head, err) ||
            !read_strict_aliased_u64(f, pfxs, {"nextn_predict_layers"}, "nextn_predict_layers", nextn, has_nextn, err)) {
            res.error = "ds4: " + err;
            return res;
        }
        if (!has_layer || n_layer == 0 || !has_embd || n_embd == 0 || !has_exp || n_exp == 0 || !has_head || n_head == 0) {
            res.error = "ds4: missing required explicit metadata (block_count, embedding_length, head_count, or expert_count)";
            return res;
        }
        // P0-02: Require real DS4 model tensors (reject bare 4-layer recipe fixtures).
        const q4::gguf_tensor *n0 = f.tensor("blk.0.attn_norm.weight");
        if (!n0 && !f.tensor("blk.0.attn_q_a.weight")) {
            res.error = "ds4: missing corroborating real DS4 block tensors (blk.0.attn_norm.weight / blk.0.attn_q_a.weight)";
            return res;
        }
        if (n0 && n0->ne[0] > 0 && static_cast<uint64_t>(n0->ne[0]) != n_embd) {
            res.error = "ds4: blk.0.attn_norm.weight width disagrees with embedding_length";
            return res;
        }
        const uint64_t max_blk = n_layer + (has_nextn ? nextn : 0u);
        uint64_t hi = 0;
        bool any_blk = false;
        if (highest_block_index_in_tensors(f, hi, any_blk) && hi >= max_blk) {
            res.error = "ds4: out-of-range block tensor blk." + std::to_string(hi) +
                        " exceeds block_count " + std::to_string(max_blk);
            return res;
        }
        res.ok = true;
        res.variant = "v4.1-flash";
        res.canonical_prefix = f.kv("deepseek41.block_count") ? "deepseek41" : "deepseek4";
        res.physical_layers = n_layer;
        res.logical_layers = n_layer;
        return res;
    }

    if (mod == "hy4") {
        const std::vector<std::string> pfxs = {"hy_v4_flash", "hy4_flash", "hy4"};
        uint64_t n_layer = 0, n_embd = 0, n_exp = 0, n_head = 0;
        bool has_layer = false, has_embd = false, has_exp = false, has_head = false;
        std::string err;
        if (!read_strict_aliased_u64(f, pfxs, {"block_count"}, "block_count", n_layer, has_layer, err) ||
            !read_strict_aliased_u64(f, pfxs, {"embedding_length"}, "embedding_length", n_embd, has_embd, err) ||
            !read_strict_aliased_u64(f, pfxs, {"expert_count"}, "expert_count", n_exp, has_exp, err) ||
            !read_strict_aliased_u64_or_per_layer_pos(f, pfxs, {"attention.head_count"}, "attention.head_count",
                                                     n_head, has_head, err)) {
            res.error = "hy4: " + err;
            return res;
        }
        if (!has_layer || n_layer == 0 || !has_embd || n_embd == 0 || !has_exp || n_exp == 0 || !has_head || n_head == 0) {
            res.error = "hy4: missing required explicit metadata (block_count, embedding_length, head_count, or expert_count)";
            return res;
        }
        // P0-02: Require real Hy4 model tensors (reject bare 4-layer recipe fixtures).
        const q4::gguf_tensor *n0 = f.tensor("blk.0.attn_norm.weight");
        if (!n0 && !f.tensor("blk.0.hc_attn_fn.weight")) {
            res.error = "hy4: missing corroborating real Hy4 block tensors (blk.0.attn_norm.weight / blk.0.hc_attn_fn.weight)";
            return res;
        }
        if (n0 && n0->ne[0] > 0 && static_cast<uint64_t>(n0->ne[0]) != n_embd) {
            res.error = "hy4: blk.0.attn_norm.weight width disagrees with embedding_length";
            return res;
        }
        uint64_t hi = 0;
        bool any_blk = false;
        if (highest_block_index_in_tensors(f, hi, any_blk) && hi >= n_layer) {
            res.error = "hy4: out-of-range block tensor blk." + std::to_string(hi) +
                        " exceeds block_count " + std::to_string(n_layer);
            return res;
        }
        res.ok = true;
        res.variant = "v4-flash";
        res.canonical_prefix = f.kv("hy_v4_flash.block_count") ? "hy_v4_flash"
                                                               : (f.kv("hy4_flash.block_count") ? "hy4_flash" : "hy4");
        res.physical_layers = n_layer;
        res.logical_layers = n_layer;
        return res;
    }

    res.error = "unhandled production module: " + mod;
    return res;
}

std::string resolve_model_input_path(const std::string &path) {
    if (path.empty()) throw std::runtime_error("empty model path");
    std::string fp, dp;
    if (q4::fitq_resolve_path(path, fp, dp)) {
        return path;
    }
    std::string ed;
    if (q4::exl3_safetensors_resolve_dir(path, ed)) {
        return ed;
    }
    std::error_code ec;
    const fs::path raw_p = fs::u8path(path);
    const fs::path abs_p = fs::absolute(raw_p, ec);
    if (ec || abs_p.empty()) {
        throw std::runtime_error("cannot resolve model path: " + path);
    }
    const auto st = fs::symlink_status(abs_p, ec);
    if (ec || !fs::exists(st)) {
        return path; // Let downstream report exact missing-file error
    }
    if (st.type() == fs::file_type::symlink) {
        throw std::runtime_error("refusing symlinked model input path: " + path);
    }
    if (!verify_no_symlink_components(abs_p)) {
        throw std::runtime_error("refusing symlink or reparse point in model path ancestry: " + path);
    }
    if (st.type() != fs::file_type::directory) {
        return path;
    }
    if (!is_ordinary_fs_entry(abs_p, fs::file_type::directory)) {
        throw std::runtime_error("refusing non-ordinary or reparse-point model directory: " + path);
    }

    // Strict containment for `<dir>/.gguf_file`: must be ordinary regular file whose trimmed
    // contents normalize as a safe relative path staying strictly inside `abs_p` (no `..`, no absolute, no symlink).
    {
        const fs::path ptr_path = abs_p / ".gguf_file";
        std::error_code pec;
        const auto pst = fs::symlink_status(ptr_path, pec);
        if (!pec && fs::exists(pst)) {
            if (!is_ordinary_fs_entry(ptr_path, fs::file_type::regular)) {
                throw std::runtime_error("refusing symlinked or non-regular .gguf_file pointer in " + path);
            }
            std::ifstream pf(ptr_path, std::ios::binary);
            std::string target;
            if (!pf || !std::getline(pf, target)) {
                throw std::runtime_error("cannot read .gguf_file pointer in " + path);
            }
            target = trim_ascii(target);
            std::string norm_rel, nerr;
            if (!q4::check::normalize_relative_path(target, norm_rel, &nerr)) {
                throw std::runtime_error("refusing .gguf_file pointer escaping model directory (" + nerr + "): " + target);
            }
            const fs::path tp = abs_p / fs::u8path(norm_rel);
            if (!verify_no_symlink_components(tp) || !is_ordinary_fs_entry(tp, fs::file_type::regular)) {
                throw std::runtime_error(".gguf_file pointer target is missing, symlinked, or not a regular file: " + norm_rel);
            }
            return path_u8(tp);
        }
    }

    std::vector<std::string> model_ggufs;
    std::error_code it_ec;
    fs::directory_iterator it(abs_p, it_ec);
    if (it_ec) {
        throw std::runtime_error("cannot enumerate model directory '" + path + "': " + it_ec.message());
    }
    for (const fs::directory_iterator end; it != end; it.increment(it_ec)) {
        if (it_ec) {
            throw std::runtime_error("directory enumeration error in '" + path + "': " + it_ec.message());
        }
        const fs::path child = it->path();
        std::error_code cec;
        const auto cst = fs::symlink_status(child, cec);
        if (cec) {
            throw std::runtime_error("cannot inspect entry in model directory '" + path + "': " + cec.message());
        }
        if (cst.type() == fs::file_type::symlink) {
            throw std::runtime_error("refusing symlink inside model directory: " + path_u8(child));
        }
        if (!is_ordinary_fs_entry(child, fs::file_type::regular)) continue;
        const std::string full = path_u8(child);
        const std::string low = to_lower_ascii(full);
        if (classify_role(full) == "model" &&
            (ends_with(low, ".gguf") || ends_with(low, ".gguf_file"))) {
            model_ggufs.push_back(full);
        }
    }
    if (it_ec) {
        throw std::runtime_error("directory enumeration error in '" + path + "': " + it_ec.message());
    }
    if (model_ggufs.empty()) {
        throw std::runtime_error(path + ": directory holds no model .gguf, .gguf_file, or .fitq file");
    }
    std::sort(model_ggufs.begin(), model_ggufs.end(), [](const std::string &a, const std::string &b) {
        const bool fa = is_first_shard_name(a);
        const bool fb = is_first_shard_name(b);
        if (fa != fb) return fa;
        const bool ga = ends_with(to_lower_ascii(a), ".gguf");
        const bool gb = ends_with(to_lower_ascii(b), ".gguf");
        if (ga != gb) return ga;
        return a < b;
    });
    return model_ggufs.front();
}

static inspect_result inspect_verified_model_impl(
    const std::shared_ptr<const q4::check::verified_shard_set> &verified,
    const std::vector<std::string> &available_backends,
    const std::string &modules_dir,
    bool already_just_verified) {
    if (!verified || !verified->ok) {
        throw std::runtime_error("inspect_verified_model: unverified shard set");
    }
    // P1-02 + R4-P1-03 + R5-P1-03: Open primary (GGUF, FITQ including non-.fitq direct files,
    // or EXL3) AND verified companions in ONE bundle operation (zero suffix-only routing and
    // zero repeated whole-set hashing!).
    auto bundle = q4::gguf_model_file::open_verified_bundle(
        verified, /*merge_ple=*/false, /*open_drafter_as_gguf=*/false, already_just_verified);
    std::unique_ptr<q4::gguf_model_file> f = std::move(bundle.model);
    std::unique_ptr<q4::gguf_model_file> opened_ple = std::move(bundle.ple);
    std::string ple_path = std::move(bundle.ple_label);
    const std::string display = f->path();
    const std::string vmode = q4::h3::proof_kind_name(verified->kind);
    return inspect_opened_model_impl(std::move(f), std::move(opened_ple), display, ple_path,
                                     vmode, available_backends, modules_dir, verified->model_id);
}

inspect_result inspect_verified_model(const std::shared_ptr<const q4::check::verified_shard_set> &verified,
                                      const std::vector<std::string> &available_backends,
                                      const std::string &modules_dir) {
    return inspect_verified_model_impl(verified, available_backends, modules_dir, /*already_just_verified=*/false);
}

inspect_result validate_plugin_opened_model(std::unique_ptr<q4::gguf_model_file> f,
                                            const std::string &resolved_display_path,
                                            const std::string &verification_mode,
                                            const std::vector<std::string> &available_backends,
                                            const std::string &modules_dir,
                                            const std::string &expected_module_id) {
    if (!f) throw std::runtime_error("validate_plugin_opened_model: null file");
    return inspect_opened_model_impl(std::move(f), nullptr, resolved_display_path, "",
                                     verification_mode, available_backends, modules_dir, expected_module_id);
}

bool validate_binary_header_bytes(const unsigned char *buf,
                                  size_t len,
                                  uint64_t file_size,
                                  const std::string &target_os,
                                  const std::string &target_arch,
                                  std::string &err_out) {
    return validate_binary_header_impl(buf, len, file_size, target_os, target_arch, nullptr, err_out);
}

bool validate_binary_header_file(const std::string &path,
                                 const std::string &target_os,
                                 const std::string &target_arch,
                                 std::string &err_out) {
    return validate_binary_header_file_impl(fs::u8path(path), target_os, target_arch, err_out);
}

inspect_result inspect_model(const std::string &path,
                             const std::string &ple_path,
                             const std::vector<std::string> &available_backends,
                             const std::string &modules_dir) {
    const std::string resolved = resolve_model_input_path(path);
    std::string fp, dp, ed;
    if (q4::fitq_resolve_path(resolved, fp, dp) || q4::exl3_safetensors_resolve_dir(resolved, ed)) {
        // P1-01: Verify FITQ/EXL3 container via H3 rooted handle-backed container proof and open
        // EXCLUSIVELY from its pinned OS handles (zero pathname reopen!).
        auto cset = std::make_shared<q4::check::verified_shard_set>(
            q4::check::verify_local_container_files(resolved, ple_path, "", "", "", "", "local-inspect"));
        if (!cset->ok) {
            throw std::runtime_error(resolved + ": " + cset->error);
        }
        return inspect_verified_model_impl(cset, available_backends, modules_dir, /*already_just_verified=*/true);
    }

    // GGUF files pass through H3 handle-backed verification (rooted no-follow open + full SHA-256)
    // and open_verified_bundle (already_just_verified=true) so live inspect hashes ONCE and consumes
    // pinned verified handles with zero double hashing!
    auto vset = std::make_shared<q4::check::verified_shard_set>(
        q4::check::verify_local_model_files(resolved, {}, ple_path, "", "", "", "local-inspect"));
    if (!vset->ok) {
        throw std::runtime_error(resolved + ": " + vset->error);
    }
    return inspect_verified_model_impl(vset, available_backends, modules_dir, /*already_just_verified=*/true);
}

std::string inspect_to_json(const inspect_result &r) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"format\": ";
    json_escape(os, r.format);
    os << ",\n  \"architecture\": ";
    json_escape(os, r.architecture);
    os << ",\n  \"verification_mode\": ";
    json_escape(os, r.verification_mode);
    os << ",\n  \"backing_immutability\": ";
    json_escape(os, r.backing_immutability);
    os << ",\n  \"lifetime_immutable\": " << (r.lifetime_immutable ? "true" : "false");
    if (!r.name.empty()) {
        os << ",\n  \"name\": ";
        json_escape(os, r.name);
    }
    if (!r.size_label.empty()) {
        os << ",\n  \"size_label\": ";
        json_escape(os, r.size_label);
    }
    if (r.has_n_layer) os << ",\n  \"n_layer\": " << r.n_layer;
    if (r.has_n_embd) os << ",\n  \"n_embd\": " << r.n_embd;
    if (r.has_n_expert) os << ",\n  \"n_expert\": " << r.n_expert;
    if (r.has_n_expert_used) os << ",\n  \"n_expert_used\": " << r.n_expert_used;
    if (r.has_context_length) os << ",\n  \"context_length\": " << r.context_length;
    if (r.has_n_vocab) os << ",\n  \"n_vocab\": " << r.n_vocab;
    os << ",\n  \"template_present\": " << (r.template_present ? "true" : "false");

    os << ",\n  \"tensor_types\": {";
    bool first = true;
    for (const auto &kv : r.tensor_types) {
        if (!first) os << ", ";
        first = false;
        json_escape(os, kv.first);
        os << ": " << kv.second;
    }
    os << "}";

    os << ",\n  \"files\": [";
    for (size_t i = 0; i < r.files.size(); ++i) {
        const auto &fe = r.files[i];
        if (i > 0) os << ",";
        os << "\n    {\"path\": ";
        json_escape(os, fe.path);
        os << ", \"role\": ";
        json_escape(os, fe.role);
        if (fe.has_size) os << ", \"size\": " << fe.size;
        os << ", \"first_shard\": " << (fe.first_shard ? "true" : "false") << "}";
    }
    if (!r.files.empty()) os << "\n  ";
    os << "]";

    os << ",\n  \"metadata\": {";
    first = true;
    for (const auto &kv : r.metadata) {
        if (!first) os << ", ";
        first = false;
        json_escape(os, kv.first);
        os << ": ";
        json_escape(os, kv.second);
    }
    os << "}";

    os << ",\n  \"module\": ";
    if (!r.module.matched || !r.tensor_map.ok) {
        os << "null";
        const std::string err = !r.module.error.empty() ? r.module.error : r.tensor_map.error;
        if (!err.empty()) {
            os << ",\n  \"module_error\": ";
            json_escape(os, err);
        }
    } else {
        os << "{\n";
        os << "    \"id\": ";
        json_escape(os, r.module.id);
        os << ",\n    \"display_name\": ";
        json_escape(os, r.module.display_name);
        if (!r.module.variant.empty()) {
            os << ",\n    \"variant\": ";
            json_escape(os, r.module.variant);
        }
        if (!r.module.module_version.empty()) {
            os << ",\n    \"module_version\": ";
            json_escape(os, r.module.module_version);
        }
        if (!r.module.build_info.empty()) {
            os << ",\n    \"build_info\": ";
            json_escape(os, r.module.build_info);
        }
        if (!r.module.loaded_path.empty()) {
            os << ",\n    \"loaded_path\": ";
            json_escape(os, r.module.loaded_path);
        }
        os << ",\n    \"abi\": {\"major\": " << r.module.abi_major << ", \"minor\": " << r.module.abi_minor << "}";
        os << ",\n    \"in_scope\": " << (r.module.in_scope ? "true" : "false");
        os << ",\n    \"backends\": [";
        for (size_t i = 0; i < r.module.backends.size(); ++i) {
            if (i > 0) os << ", ";
            json_escape(os, r.module.backends[i]);
        }
        os << "]";
        if (!r.module.error.empty()) {
            os << ",\n    \"error\": ";
            json_escape(os, r.module.error);
        }
        os << "\n  }";
    }

    os << ",\n  \"tensor_map\": {\n";
    os << "    \"ok\": " << (r.tensor_map.ok ? "true" : "false") << ",\n";
    os << "    \"total_tensors\": " << r.tensor_map.total_tensors << ",\n";
    os << "    \"bound_slots\": " << r.tensor_map.bound_slots << ",\n";
    os << "    \"bound_unique_tensors\": " << r.tensor_map.bound_unique_tensors << ",\n";
    os << "    \"unmapped_tensors\": " << r.tensor_map.unmapped_tensors;
    if (!r.tensor_map.error.empty()) {
        os << ",\n    \"error\": ";
        json_escape(os, r.tensor_map.error);
    }
    os << "\n  }";

    os << ",\n  \"backends\": {\n";
    os << "    \"declared\": [";
    for (size_t i = 0; i < r.module.backends.size(); ++i) {
        if (i > 0) os << ", ";
        json_escape(os, r.module.backends[i]);
    }
    os << "],\n    \"available\": [";
    for (size_t i = 0; i < r.available_backends.size(); ++i) {
        if (i > 0) os << ", ";
        json_escape(os, r.available_backends[i]);
    }
    os << "]\n  }\n}\n";
    return os.str();
}

// =============================================================================
// Phase 5B H2: Explicit directory --module-check <dir> & functional backend probe
// =============================================================================

ModuleCheckResult run_builtin_module_inventory(const std::string &expected_module_build_id) {
    ModuleCheckResult res;
    res.mode = "builtin_inventory";
    res.expected_dir = "builtin";
    res.verified_dir = "builtin";

    const auto reg = maya::loader::builtin_registry({});
    bool all_ok = true;
    for (const std::string &id : in_scope_module_ids()) {
        ModuleProbeEntry e;
        e.id = id;
        e.expected_path = "builtin:" + id;
        e.loaded_path = "builtin:" + id;
        e.manifest_path = "builtin:" + id + "/manifest.json";
        e.in_scope = true;
        try {
            const auto &manifest = reg.manifest(id);
            std::string cat_err;
            if (!validate_manifest_against_catalogue(manifest, cat_err)) {
                e.error = cat_err;
                all_ok = false;
            } else {
                const auto mod = reg.open(id);
                e.manifest_abi_major = manifest.major;
                e.manifest_abi_minor = manifest.minor;
                e.runtime_abi_major = mod->abi_major;
                e.runtime_abi_minor = mod->abi_minor;
                e.struct_size = mod->struct_size;
                e.module_version = mod->module_version ? mod->module_version : "";
                e.build_info = mod->build_info ? mod->build_info : "";
                if (e.runtime_abi_major != MAYA_MODULE_ABI_MAJOR || e.runtime_abi_minor > MAYA_MODULE_ABI_MINOR ||
                    e.module_version != manifest.module_version || e.build_info.empty()) {
                    e.error = id + ": built-in module failed ABI/version check";
                    all_ok = false;
                } else if (!manifest.build_id.empty() && e.build_info != manifest.build_id) {
                    e.error = id + ": built-in build_info '" + e.build_info +
                              "' disagrees with manifest build_id '" + manifest.build_id + "'";
                    all_ok = false;
                } else if (!expected_module_build_id.empty() && e.build_info != expected_module_build_id) {
                    e.error = id + ": built-in build_info '" + e.build_info +
                              "' does not equal expected build_id '" + expected_module_build_id + "'";
                    all_ok = false;
                } else {
                    bool pos_ok = true;
                    for (const std::string &fmt : manifest.formats) {
                        const auto &names = (fmt == "gguf") ? manifest.architectures : manifest.model_types;
                        if (names.empty()) {
                            pos_ok = false;
                            break;
                        }
                        for (const std::string &arch : names) {
                            maya_file_view fv{sizeof(fv), fmt.c_str(), arch.c_str(), nullptr, nullptr};
                            maya_probe_result pr{sizeof(pr), 0, nullptr};
                            if (!manifest.matches(fv) || !(mod->probe(&fv, &pr) == 0 && pr.score > 0)) {
                                pos_ok = false;
                                break;
                            }
                        }
                        if (!pos_ok) break;
                    }
                    maya_file_view fv_neg{sizeof(fv_neg), manifest.formats.front().c_str(),
                                          "__maya_invalid_probe_arch__", nullptr, nullptr};
                    maya_probe_result pr_neg{sizeof(pr_neg), 0, nullptr};
                    e.positive_probe_ok = pos_ok;
                    e.negative_probe_ok = (mod->probe(&fv_neg, &pr_neg) == 0 && pr_neg.score == 0);
                    if (!e.positive_probe_ok || !e.negative_probe_ok) {
                        e.error = id + ": built-in probe sanity failed";
                        all_ok = false;
                    } else {
                        e.ok = true;
                    }
                }
            }
        } catch (const std::exception &ex) {
            e.error = ex.what();
            all_ok = false;
        }
        res.modules.push_back(std::move(e));
    }

    for (const char *retired : {"mm3", "ling", "qwen38"}) {
        try {
            (void)reg.manifest(retired);
            all_ok = false;
            res.error = std::string("retired stub '") + retired + "' leaked into production built-in registry";
        } catch (...) {
        }
    }

    res.ok = all_ok && res.modules.size() == in_scope_module_ids().size() && res.error.empty();
    return res;
}

BackendProbeResult run_functional_backend_probe(const ModuleCheckOptions &opt) {
    BackendProbeResult r;
    r.result = "fail";
    r.operation = "vec_add_mul_f32_n64";
    constexpr uint32_t kN = 64u;
    r.elements = kN;

    // P0-04: Resolve ONE unified installed-certification eligibility rule on entry and apply it
    // identically at BOTH the built-in CPU probe return and the disk-pack return!
    // Monolith builds and non-empty installed_packs_root_override are NEVER certifying.
    const bool diagnostic_mode = opt.allow_diagnostic_override || opt.allow_fixture_pack_id;
    const bool has_override_root = !opt.installed_packs_root_override.empty();
#ifdef MAYA_MONOLITH
    const bool installed_cert_eligible = false;
#else
    const bool installed_cert_eligible = !diagnostic_mode && !has_override_root;
#endif
    auto apply_final_certification = [&](bool installed_pack_match) {
        const bool certified = r.ok && installed_cert_eligible && installed_pack_match;
        if (!diagnostic_mode) {
            r.certification_mode = certified ? "installed" : "staged";
        }
        r.installed_certified = certified;
    };
    r.certification_mode = diagnostic_mode ? "diagnostic" : (installed_cert_eligible ? "installed" : "staged");
    r.installed_certified = false;

    // Exact dyadic binary fractions -> exact IEEE-754 float32 outputs (0.0 error required; P2-01).
    std::vector<float> h_a(kN), h_b(kN), h_c(kN), h_ref(kN);
    const std::vector<float> h_nan(kN, std::numeric_limits<float>::quiet_NaN());
    double ref_dot = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
        h_a[i] = 0.25f * static_cast<float>(static_cast<int>(i) - 31);
        h_b[i] = 0.125f * static_cast<float>(static_cast<int>((i * 3u) % 17u) - 8);
        h_c[i] = 0.5f * static_cast<float>(static_cast<int>(i % 7u) - 3) + 0.25f;
        const double y_ref = static_cast<double>(h_a[i]) + static_cast<double>(h_b[i]);
        h_ref[i] = static_cast<float>(y_ref * static_cast<double>(h_c[i]));
        ref_dot += static_cast<double>(h_a[i]) * static_cast<double>(h_b[i]);
    }

    const std::string target = trim_ascii(opt.backend_probe);
    if (target.empty()) {
        r.error = "empty backend probe target";
        return r;
    }

    if (to_lower_ascii(target) == "cpu") {
        r.mode = "cpu";
        r.expected_path = "builtin:cpu";
        r.loaded_path = "builtin:cpu";
        r.pack_id = "cpu-builtin";
        r.vendor_id = "cpu";
        r.build_id = q4::engine_version();
        r.pack_abi_major = MAYA_PACK_ABI_MAJOR;
        r.pack_abi_minor = MAYA_PACK_ABI_MINOR;
        r.ops_abi_major = MAYA_BACKEND_ABI_MAJOR;
        r.operation = "vec_add_mul_and_dot_f32_n64";
        r.context_device_count = 1;

        if (diagnostic_mode) {
            r.error = "--diagnostic-pack-probe is invalid for builtin CPU backend probe";
            return r;
        }

        if (!opt.expected_vendor.empty() && to_lower_ascii(opt.expected_vendor) != "cpu") {
            r.error = "expected vendor '" + opt.expected_vendor + "' but CPU probe was requested";
            return r;
        }
        if (!opt.expected_pack_id.empty() && opt.expected_pack_id != r.pack_id) {
            r.error = "expected pack_id '" + opt.expected_pack_id + "' but CPU probe has '" + r.pack_id + "'";
            return r;
        }
        if (!opt.expected_build_id.empty() && opt.expected_build_id != r.build_id) {
            r.error = "expected build_id '" + opt.expected_build_id + "' but CPU probe has '" + r.build_id + "'";
            return r;
        }

        const q4::cpu::lane &lane = q4::cpu::default_lane();
        r.device_backend = "cpu";
        r.device_name = "CPU";
        r.device_arch = q4::cpu::lane_name(lane);
        r.device_physical_id = "cpu:0";
        r.physical_id_verified = false;
        r.effective_device = "cpu:" + r.device_arch;
        // P0-06: Reject incompatible CPU index or device-ID pins BEFORE setting physical_id_verified=true!
        if (opt.expected_device_index > 0) {
            r.error = "CPU probe only has device index 0; incompatible device index " +
                      std::to_string(opt.expected_device_index) + " requested";
            return r;
        }
        if (!opt.expected_device_id.empty() && opt.expected_device_id != r.device_physical_id) {
            r.error = "CPU physical device ID '" + r.device_physical_id +
                      "' does not match expected '" + opt.expected_device_id + "'";
            return r;
        }
        r.physical_id_verified = true;
        r.init_ok = true;

        std::vector<float> buf_a(kN, 0.0f), buf_b(kN, 0.0f), buf_c(kN, 0.0f);
        std::vector<float> buf_y = h_nan;
        std::vector<float> buf_z = h_nan;
        r.alloc_ok = true;

        std::memcpy(buf_a.data(), h_a.data(), kN * sizeof(float));
        std::memcpy(buf_b.data(), h_b.data(), kN * sizeof(float));
        std::memcpy(buf_c.data(), h_c.data(), kN * sizeof(float));
        r.transfer_ok = true;

        for (uint32_t i = 0; i < kN; ++i) {
            buf_y[i] = buf_a[i] + buf_b[i];
            buf_z[i] = buf_y[i] * buf_c[i];
        }
        q4::cpu::act_rows ar;
        ar.set(lane, q4::cpu::act_format::f32, buf_b.data(), static_cast<int64_t>(kN), 1, static_cast<int64_t>(kN));
        const float got_dot = q4::cpu::vec_dot(lane, q4::T_F32, buf_a.data(), ar.row(0), static_cast<int64_t>(kN));
        r.compute_ok = true;
        r.sync_ok = true;

        double max_err = 0.0;
        for (uint32_t i = 0; i < kN; ++i) {
            if (!std::isfinite(buf_z[i])) {
                r.error = "non-finite CPU probe output at index " + std::to_string(i);
                return r;
            }
            const double err = std::fabs(static_cast<double>(buf_z[i]) - static_cast<double>(h_ref[i]));
            if (err > max_err) max_err = err;
            if (err != 0.0) {
                r.error = "CPU exact arithmetic mismatch at index " + std::to_string(i);
                r.max_abs_err = max_err;
                return r;
            }
        }
        const double dot_err = std::fabs(static_cast<double>(got_dot) - ref_dot);
        if (!std::isfinite(got_dot) || dot_err != 0.0) {
            r.error = "CPU lane vec_dot exact mismatch vs FP64 reference";
            r.max_abs_err = std::max(max_err, dot_err);
            return r;
        }
        r.max_abs_err = std::max(max_err, dot_err);
        r.compare_ok = true;

        buf_a.clear();
        buf_b.clear();
        buf_c.clear();
        buf_y.clear();
        buf_z.clear();
        r.teardown_ok = true;
        r.ok = r.init_ok && r.alloc_ok && r.transfer_ok && r.compute_ok &&
               r.sync_ok && r.compare_ok && r.teardown_ok;
        apply_final_certification(/*installed_pack_match=*/true);
        r.result = r.ok ? "pass" : "fail";
        return r;
    }

    // Explicit staged backend pack mode (no global search, no CPU fallback).
    r.mode = "pack";
    std::error_code ec;
    fs::path raw_p = fs::u8path(target);
    fs::path abs_p = fs::absolute(raw_p, ec);
    if (ec || abs_p.empty()) {
        r.expected_path = target;
        r.error = "cannot resolve backend pack path: " + target;
        return r;
    }
    if (!verify_no_symlink_components(abs_p)) {
        r.expected_path = path_u8(abs_p);
        r.error = "refusing symlinked or reparse-point backend pack path: " + path_u8(abs_p);
        return r;
    }

    fs::path pack_file = abs_p;
    if (is_ordinary_fs_entry(abs_p, fs::file_type::directory)) {
        std::vector<fs::path> found;
        std::error_code it_ec;
        fs::directory_iterator it(abs_p, it_ec);
        if (it_ec) {
            r.expected_path = path_u8(abs_p);
            r.error = "cannot enumerate backend pack directory: " + it_ec.message();
            return r;
        }
        for (const fs::directory_iterator end; it != end; it.increment(it_ec)) {
            if (it_ec) {
                r.expected_path = path_u8(abs_p);
                r.error = "error enumerating backend pack directory: " + it_ec.message();
                return r;
            }
            const fs::path child = it->path();
            std::error_code cec;
            const auto cst = fs::symlink_status(child, cec);
            if (cec || cst.type() == fs::file_type::symlink) {
                r.expected_path = path_u8(abs_p);
                r.error = "refusing symlink or unreadable entry inside backend pack directory: " + path_u8(child);
                return r;
            }
            // P0-05: Reject non-regular children (subdirectories, FIFOs, sockets, reparse points) during pack enumeration!
            if (!is_ordinary_fs_entry(child, fs::file_type::regular)) {
                r.expected_path = path_u8(abs_p);
                r.error = "refusing non-regular or reparse-point entry inside backend pack directory: " + path_u8(child);
                return r;
            }
            const std::string fn = path_u8(child.filename());
            if (starts_with(fn, "maya-backend-") && ends_with(fn, maya::loader::suffix)) {
                found.push_back(child);
            }
        }
        if (it_ec) {
            r.expected_path = path_u8(abs_p);
            r.error = "error enumerating backend pack directory: " + it_ec.message();
            return r;
        }
        std::sort(found.begin(), found.end());
        if (found.empty()) {
            r.expected_path = path_u8(abs_p);
            r.error = "no maya-backend-*" + std::string(maya::loader::suffix) + " pack found in " + path_u8(abs_p);
            return r;
        }
        if (found.size() > 1) {
            r.expected_path = path_u8(abs_p);
            r.error = "ambiguous backend pack directory: multiple backend packs found in " + path_u8(abs_p);
            return r;
        }
        pack_file = found.front();
    } else if (!is_ordinary_fs_entry(abs_p, fs::file_type::regular)) {
        r.expected_path = path_u8(abs_p);
        r.error = "backend pack path is missing, symlinked, or not a regular file: " + path_u8(abs_p);
        return r;
    }

    r.expected_path = path_u8(pack_file);
    {
        std::string bin_err;
        if (!check_native_shared_library_binary(pack_file, bin_err)) {
            r.error = bin_err;
            return r;
        }
    }

    // P0-04: Share resolved discovery root and vendor selection with packs.cpp BEFORE mapping!
    // - Pin Q4_PACK_BUILD (fail closed if override disagrees unless diagnostic mode is requested).
    // - Validate local staged packs/<id>/maya-backend-<id><suffix> layout + single vendor selection pre-dlopen.
    // - Compare supplied root against the executable's own <exe_dir>/packs discovery root pre-dlopen:
    //   * Exact match with executable's selected installed pack -> certification_mode="installed", installed_certified=true on pass.
    //   * Conflict in executable's root when probing inside it -> fail closed pre-dlopen.
    //   * Separately supplied stage -> certification_mode="staged", installed_certified=false.
    // - Keep allow_pack_v1 strictly decoupled from location/build pins on v2 packs.
    const std::string compiled_build_id = Q4_PACK_BUILD;
    std::string layout_pack_id;
    std::string layout_vendor;
    bool is_exe_installed_pack = false;
    if (!diagnostic_mode) {
        if (!opt.expected_build_id.empty() && opt.expected_build_id != compiled_build_id) {
            r.error = "installed backend probe requires engine build_id '" + compiled_build_id +
                      "', got '" + opt.expected_build_id +
                      "' (use --diagnostic-pack-probe for non-certifying diagnostic overrides)";
            return r;
        }
        fs::path staged_packs_root;
        std::string layout_err;
        if (!maya::backend::validate_staged_pack_file_pre_load(
                pack_file, layout_pack_id, layout_vendor, staged_packs_root, layout_err)) {
            r.error = layout_err;
            return r;
        }
        if (!opt.expected_pack_id.empty() && opt.expected_pack_id != layout_pack_id) {
            r.error = "expected pack_id '" + opt.expected_pack_id + "' disagrees with staged pack '" +
                      layout_pack_id + "'";
            return r;
        }
        if (!opt.expected_vendor.empty() && to_lower_ascii(opt.expected_vendor) != layout_vendor) {
            r.error = "expected vendor '" + opt.expected_vendor + "' disagrees with staged pack vendor '" +
                      layout_vendor + "'";
            return r;
        }

        const fs::path exe_root_override =
            has_override_root ? fs::u8path(opt.installed_packs_root_override) : fs::path{};
        const auto exe_disc = maya::backend::inspect_installed_packs_root(exe_root_override, layout_vendor);
        // P0-04: Check root_error / !root_ok UNCONDITIONALLY (not only when root_exists!) so unresolved
        // executable paths, relative/bad overrides, and status errors fail closed just like discovery.
        if (!exe_disc.root_error.empty() || !exe_disc.root_ok) {
            r.error = exe_disc.root_error.empty()
                          ? ("executable packs root is unsafe or unreadable: " + path_u8(exe_disc.packs_root))
                          : exe_disc.root_error;
            return r;
        }
        if (exe_disc.root_exists) {
            const auto verr = exe_disc.vendor_errors.find(layout_vendor);
            if (verr != exe_disc.vendor_errors.end()) {
                r.error = verr->second;
                return r;
            }
        }
        bool same_root = false;
        if (!exe_disc.packs_root.empty()) {
            std::error_code eq_ec;
            if (exe_disc.root_exists && fs::equivalent(staged_packs_root, exe_disc.packs_root, eq_ec) && !eq_ec) {
                same_root = true;
            } else {
                const fs::path norm_stage = staged_packs_root.lexically_normal();
                const fs::path norm_exe = exe_disc.packs_root.lexically_normal();
                same_root = (path_u8(norm_stage) == path_u8(norm_exe));
            }
        }
        if (same_root) {
            const auto sel = exe_disc.by_vendor.find(layout_vendor);
            std::error_code eq_ec;
            if (sel == exe_disc.by_vendor.end() || sel->second.pack_id != layout_pack_id ||
                !fs::equivalent(sel->second.library_path, pack_file, eq_ec) || eq_ec) {
                r.error = "supplied pack '" + path_u8(pack_file) +
                          "' does not match the executable's installed discovery choice under '" +
                          path_u8(exe_disc.packs_root) + "'";
                return r;
            }
            // P0-04: NEVER grant installed_certified=true in MAYA_MONOLITH builds (which only discover
            // compiled-in built-ins and never select disk packs) or when installed_packs_root_override
            // was injected!
            is_exe_installed_pack = installed_cert_eligible;
            r.certification_mode = is_exe_installed_pack ? "installed" : "staged";
        } else {
            is_exe_installed_pack = false;
            r.certification_mode = "staged";
        }
    }

    maya::backend::PackLoadPolicy policy;
    policy.expected_abi_major = MAYA_PACK_ABI_MAJOR;
    policy.min_abi_minor = MAYA_PACK_ABI_MINOR;
    policy.expected_pack_id = !opt.expected_pack_id.empty() ? opt.expected_pack_id
                                                            : (diagnostic_mode ? std::string() : layout_pack_id);
    policy.expected_vendor_id = !opt.expected_vendor.empty() ? opt.expected_vendor
                                                             : (diagnostic_mode ? std::string() : layout_vendor);
    policy.expected_build_id = diagnostic_mode ? opt.expected_build_id : compiled_build_id;
    policy.require_installed_pack_id = !diagnostic_mode;
    policy.require_regular_file = true;
    policy.validate_ops_table = true;
    policy.allow_v1_fallback = opt.allow_pack_v1;

    const auto loaded = maya::backend::load_backend_pack(pack_file, policy);
    if (!loaded.ok()) {
        r.error = std::string(maya::backend::pack_load_error_name(loaded.error)) + ": " + loaded.detail;
        return r;
    }

    // OS-observed mapped image path from dladdr / GetModuleFileNameW.
    r.loaded_path = path_u8(loaded.pack.meta.library_path);
    r.pack_id = loaded.pack.meta.pack_id;
    r.vendor_id = loaded.pack.meta.vendor_id;
    r.build_id = loaded.pack.meta.build_id;
    r.pack_abi_major = loaded.pack.meta.abi_major;
    r.pack_abi_minor = loaded.pack.meta.abi_minor;
    r.ops_abi_major = loaded.pack.ops ? loaded.pack.ops->abi_major : 0u;

    {
        std::error_code obs_ec;
        if (loaded.pack.meta.library_path.empty() ||
            !fs::equivalent(loaded.pack.meta.library_path, pack_file, obs_ec) || obs_ec) {
            r.error = "OS-observed mapped backend image '" + r.loaded_path +
                      "' does not match selected pack file '" + path_u8(pack_file) + "'";
            return r;
        }
    }

    const bool legacy_v1_loaded = (r.pack_abi_minor < MAYA_PACK_ABI_MINOR);
    if (legacy_v1_loaded) {
        r.certification_mode = "diagnostic";
    }

    if (!diagnostic_mode) {
        std::string layout_err;
        if (!maya::backend::validate_installed_pack_layout(pack_file, r.pack_id, r.vendor_id, layout_err)) {
            r.error = layout_err;
            return r;
        }
    }

    const maya_backend_ops_v1 *ops = loaded.pack.ops;
    if (!ops || !ops->probe || !ops->create || !ops->destroy || !ops->n_devices || !ops->info ||
        !ops->alloc || !ops->release || !ops->copy || !ops->fill || !ops->sync || !ops->elem) {
        r.error = "backend pack ops table is missing required functional probe callbacks";
        return r;
    }

    // Probe devices and select requested physical device (no silent CPU fallback).
    std::vector<q4_dev_info> devs;
    try {
        devs = q4::probe_backend(ops);
    } catch (const std::exception &ex) {
        r.error = std::string("backend probe() failed: ") + ex.what();
        return r;
    }
    if (devs.empty()) {
        r.error = "backend pack reported zero devices; refusing CPU fallback";
        return r;
    }

    const std::string pack_vendor = to_lower_ascii(r.vendor_id);
    if (pack_vendor == "cpu" && to_lower_ascii(opt.expected_vendor) != "cpu") {
        r.error = "refusing unpinned CPU-vendor pack '" + r.pack_id + "' without --expected-vendor cpu";
        return r;
    }

    // N-P0-01 + R3-P1-01 + P0-06: Handle unknown enumeration PCI PER CANDIDATE (never one global
    // any_enum_pci flag!). Exclude only candidates whose populated enum PCI conflicts with
    // expected_device_id; retain empty-PCI candidates for live verification even when another device
    // has PCI populated; preserve index constraints!
    std::vector<const q4_dev_info *> candidates;
    for (const auto &cand : devs) {
        if (opt.expected_device_index >= 0 && cand.index != opt.expected_device_index) continue;
        if (!opt.expected_device_id.empty() && !cand.pci.empty() && cand.pci != opt.expected_device_id) continue;
        candidates.push_back(&cand);
    }
    if (candidates.empty()) {
        r.error = "requested physical device not found in backend probe results";
        return r;
    }

    // Helper capturing post-create ops->info(ctx, 0, ...), copying all strings inside callback lifetime.
    struct LiveInfoCapture {
        bool called = false;
        int count = 0;
        std::string backend;
        std::string name;
        std::string arch;
        std::string pci;
        int32_t index = -1;
    };
    auto info_sink = [](void *user, const maya_device_info_v1 *di) -> int {
        auto *cap = static_cast<LiveInfoCapture *>(user);
        if (!cap || !di) return 1;
        cap->called = true;
        ++cap->count;
        cap->index   = di->index;
        cap->backend = di->backend ? std::string(di->backend) : std::string();
        cap->name    = di->name ? std::string(di->name) : std::string();
        cap->arch    = di->arch ? std::string(di->arch) : std::string();
        cap->pci     = di->pci ? std::string(di->pci) : std::string();
        return 0;
    };

    const q4_dev_info *selected_dev = nullptr;
    void *ctx = nullptr;
    LiveInfoCapture live{};
    const size_t bytes = static_cast<size_t>(kN) * sizeof(float);
    void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_y = nullptr, *d_z = nullptr;
    bool teardown_err = false;
    std::string teardown_msg;

    auto cleanup = [&]() {
        auto rel = [&](void *&p) {
            if (p && ctx) {
                if (const char *e = ops->release(ctx, 0, p, static_cast<uint8_t>(q4_mem::device))) {
                    teardown_err = true;
                    if (teardown_msg.empty()) teardown_msg = std::string("release failed: ") + e;
                }
                p = nullptr;
            }
        };
        rel(d_z);
        rel(d_y);
        rel(d_c);
        rel(d_b);
        rel(d_a);
        if (ctx) {
            ops->destroy(ctx);
            ctx = nullptr;
        }
    };

    // R3-P1-01: When unpinned across multiple candidates, continue past nonmatching live IDs or
    // failing earlier candidates (recording the last failure if none succeeds).
    const bool allow_continue = (opt.expected_device_index < 0 && candidates.size() > 1u);
    std::string last_scan_err;

    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        const q4_dev_info &cand = *candidates[ci];
        const bool more_left = allow_continue && (ci + 1u < candidates.size());
        const std::string dev_be = to_lower_ascii(cand.backend);
        if (dev_be.empty()) {
            r.error = "device reported empty backend name";
            return r;
        }
        if (pack_vendor != "cpu" && dev_be == "cpu") {
            r.error = "selected GPU pack '" + r.pack_id + "' fell back to CPU device";
            return r;
        }
        if (!pack_vendor.empty() && dev_be != pack_vendor) {
            r.error = "wrong device backend: pack vendor is '" + r.vendor_id +
                      "' but device reported '" + cand.backend + "'";
            return r;
        }
        if (!opt.expected_vendor.empty() && dev_be != to_lower_ascii(opt.expected_vendor)) {
            r.error = "wrong device backend: expected '" + opt.expected_vendor +
                      "' but device reported '" + cand.backend + "'";
            return r;
        }

        const int32_t dev_id = cand.index;
        void *cand_ctx = nullptr;
        if (const char *e = ops->create(&dev_id, 1, /*repeatable=*/1u, &cand_ctx)) {
            const std::string err = std::string("backend create() failed: ") + e;
            if (more_left) {
                last_scan_err = err;
                continue;
            }
            r.error = err;
            return r;
        }
        if (!cand_ctx) {
            const std::string err = "backend create() returned null context";
            if (more_left) {
                last_scan_err = err;
                continue;
            }
            r.error = err;
            return r;
        }
        int32_t ctx_ndevs = 0;
        if (const char *e = ops->n_devices(cand_ctx, &ctx_ndevs)) {
            ops->destroy(cand_ctx);
            const std::string err = std::string("backend n_devices() failed: ") + e;
            if (more_left) {
                last_scan_err = err;
                continue;
            }
            r.error = err;
            return r;
        }
        if (ctx_ndevs != 1) {
            ops->destroy(cand_ctx);
            r.context_device_count = ctx_ndevs;
            const std::string err = "backend context topology mismatch: requested 1 device, context reported " +
                                    std::to_string(ctx_ndevs);
            if (more_left) {
                last_scan_err = err;
                continue;
            }
            r.error = err;
            return r;
        }
        LiveInfoCapture cand_live{};
        if (const char *e = ops->info(cand_ctx, 0, &cand_live, info_sink)) {
            ops->destroy(cand_ctx);
            const std::string err = std::string("post-create ops->info(ctx, 0) failed: ") + e;
            if (more_left) {
                last_scan_err = err;
                continue;
            }
            r.error = err;
            return r;
        }
        if (!cand_live.called || cand_live.count != 1) {
            ops->destroy(cand_ctx);
            const std::string err = "post-create ops->info(ctx, 0) did not deliver device metadata";
            if (more_left) {
                last_scan_err = err;
                continue;
            }
            r.error = err;
            return r;
        }
        if (allow_continue && !opt.expected_device_id.empty() && cand.pci.empty() &&
            cand_live.pci != opt.expected_device_id) {
            ops->destroy(cand_ctx);
            last_scan_err = "candidate live persistent device ID '" + cand_live.pci +
                            "' did not match expected '" + opt.expected_device_id + "'";
            continue;
        }
        selected_dev = &cand;
        ctx = cand_ctx;
        r.context_device_count = ctx_ndevs;
        live = std::move(cand_live);
        break;
    }

    if (!selected_dev || !ctx) {
        r.error = !opt.expected_device_id.empty()
                      ? ("requested persistent device ID '" + opt.expected_device_id + "' not found in live ops->info")
                      : (last_scan_err.empty() ? "no usable device candidate succeeded in backend probe" : last_scan_err);
        return r;
    }

    const q4_dev_info &d0 = *selected_dev;
    const std::string dev_be = to_lower_ascii(d0.backend);
    const std::string live_be = to_lower_ascii(live.backend);
    const bool have_live_pci = !live.pci.empty() && to_lower_ascii(live.pci) != "unknown";

    // P0-06: Record reported live identity fields, keeping physical_id_verified=false until ALL
    // backend, arch, name, enum-PCI, and requested-ID checks pass!
    r.device_backend       = live.backend;
    r.device_name          = live.name;
    r.device_arch          = live.arch;
    r.device_physical_id   = live.pci;
    r.physical_id_verified = false;
    r.effective_device     = live.backend + ":" + std::to_string(live.index) +
                             (live.pci.empty() ? "" : ("[" + live.pci + "]")) +
                             (live.name.empty() ? "" : (" (" + live.name + ")"));

    if (live_be.empty() || live_be != dev_be) {
        r.error = "post-create device substitution detected: probed backend '" + d0.backend +
                  "' but live context reported '" + live.backend + "'";
        cleanup();
        return r;
    }
    if (pack_vendor != "cpu" && live_be == "cpu") {
        r.error = "post-create context fell back to CPU for GPU pack '" + r.pack_id + "'";
        cleanup();
        return r;
    }
    // N-P0-01: Require exact equality whenever enum populated arch/name/pci; ALLOW empty enum + populated live!
    if (!d0.arch.empty() && live.arch != d0.arch) {
        r.error = "post-create device arch mismatch: probed '" + d0.arch + "' vs live '" + live.arch + "'";
        cleanup();
        return r;
    }
    if (!d0.name.empty() && live.name != d0.name) {
        r.error = "post-create device name mismatch: probed '" + d0.name + "' vs live '" + live.name + "'";
        cleanup();
        return r;
    }
    if (!d0.pci.empty() && live.pci != d0.pci) {
        r.error = "post-create persistent device ID mismatch: probed '" + d0.pci + "' vs live '" + live.pci + "'";
        cleanup();
        return r;
    }
    if (!opt.expected_device_id.empty()) {
        if (!have_live_pci || live.pci != opt.expected_device_id) {
            r.error = have_live_pci
                          ? ("live persistent device ID '" + live.pci + "' does not match expected '" +
                             opt.expected_device_id + "'")
                          : ("cannot verify requested persistent device ID '" + opt.expected_device_id +
                             "': backend did not supply a live physical PCI/UUID");
            cleanup();
            return r;
        }
    }
    // P0-06: For an index-only pin (empty enum PCI and no expected_device_id):
    // - Reject actual ordinal contradiction when a 1-device context reports a positive nonzero ordinal
    //   that differs from the requested index (context-local ordinal can only be 0).
    // - For EVERY remaining local/matching/unknown index (0, matching nonzero, or negative/unknown),
    //   leave physical_id_verified=false because no independent physical mapping evidence binds
    //   the requested index to live.pci, while keeping arithmetic ok=true!
    if (d0.pci.empty() && opt.expected_device_id.empty() && opt.expected_device_index >= 0) {
        if (live.index > 0 && live.index != opt.expected_device_index) {
            r.error = "post-create device ordinal mismatch: requested index " +
                      std::to_string(opt.expected_device_index) +
                      " but live context reported conflicting nonzero index " +
                      std::to_string(live.index);
            cleanup();
            return r;
        }
    }
    const bool index_only_unprovable =
        d0.pci.empty() && opt.expected_device_id.empty() && opt.expected_device_index >= 0;
    r.physical_id_verified = have_live_pci && !index_only_unprovable;
    r.init_ok = true;

    auto alloc_buf = [&](void *&dst, const char *label) -> bool {
        if (const char *e = ops->alloc(ctx, 0, bytes, static_cast<uint8_t>(q4_mem::device), &dst)) {
            r.error = std::string("alloc(") + label + ") failed: " + e;
            return false;
        }
        if (!dst) {
            r.error = std::string("alloc(") + label + ") returned null pointer";
            return false;
        }
        return true;
    };
    if (!alloc_buf(d_a, "a") || !alloc_buf(d_b, "b") || !alloc_buf(d_c, "c") ||
        !alloc_buf(d_y, "y") || !alloc_buf(d_z, "z")) {
        cleanup();
        return r;
    }
    r.alloc_ok = true;

    q4_launch launch{};
    launch.dev = 0;
    launch.queue = q4_queue_compute;

    // P2-01: Poison output buffers with NaN sentinel (0xFF fill + canonical quiet_NaN copy)
    // so an unwritten zero-result lane (e.g. index 31) NEVER passes as finite zero!
    if (const char *e = ops->fill(ctx, &launch, d_y, 0xFF, bytes)) {
        r.error = std::string("fill(y) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->fill(ctx, &launch, d_z, 0xFF, bytes)) {
        r.error = std::string("fill(z) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->copy(ctx, &launch, d_y, h_nan.data(), bytes)) {
        r.error = std::string("H2D NaN poison copy(y) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->copy(ctx, &launch, d_z, h_nan.data(), bytes)) {
        r.error = std::string("H2D NaN poison copy(z) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->copy(ctx, &launch, d_a, h_a.data(), bytes)) {
        r.error = std::string("H2D copy(a) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->copy(ctx, &launch, d_b, h_b.data(), bytes)) {
        r.error = std::string("H2D copy(b) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->copy(ctx, &launch, d_c, h_c.data(), bytes)) {
        r.error = std::string("H2D copy(c) failed: ") + e;
        cleanup();
        return r;
    }
    r.transfer_ok = true;

    q4a_elem op_add{};
    op_add.op = q4_elem_add;
    op_add.a = static_cast<const float *>(d_a);
    op_add.lda = static_cast<int32_t>(kN);
    op_add.b = static_cast<const float *>(d_b);
    op_add.ldb = static_cast<int32_t>(kN);
    op_add.y = static_cast<float *>(d_y);
    op_add.ldy = static_cast<int32_t>(kN);
    op_add.rows = 1;
    op_add.n = static_cast<int32_t>(kN);
    if (const char *e = ops->elem(ctx, &launch, &op_add)) {
        r.error = std::string("elem(add) failed: ") + e;
        cleanup();
        return r;
    }

    q4a_elem op_mul{};
    op_mul.op = q4_elem_mul;
    op_mul.a = static_cast<const float *>(d_y);
    op_mul.lda = static_cast<int32_t>(kN);
    op_mul.b = static_cast<const float *>(d_c);
    op_mul.ldb = static_cast<int32_t>(kN);
    op_mul.y = static_cast<float *>(d_z);
    op_mul.ldy = static_cast<int32_t>(kN);
    op_mul.rows = 1;
    op_mul.n = static_cast<int32_t>(kN);
    if (const char *e = ops->elem(ctx, &launch, &op_mul)) {
        r.error = std::string("elem(mul) failed: ") + e;
        cleanup();
        return r;
    }
    r.compute_ok = true;

    if (const char *e = ops->sync(ctx, &launch)) {
        r.error = std::string("sync() failed: ") + e;
        cleanup();
        return r;
    }
    r.sync_ok = true;

    std::vector<float> h_out(kN, std::numeric_limits<float>::quiet_NaN());
    if (const char *e = ops->copy(ctx, &launch, h_out.data(), d_z, bytes)) {
        r.error = std::string("D2H copy(z) failed: ") + e;
        cleanup();
        return r;
    }
    if (const char *e = ops->sync(ctx, &launch)) {
        r.error = std::string("post-D2H sync() failed: ") + e;
        cleanup();
        return r;
    }

    // P2-01: Require exact equality (err == 0.0) on exact dyadic vectors.
    double max_err = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
        if (!std::isfinite(h_out[i])) {
            r.error = "non-finite (unwritten NaN sentinel or NaN) output at element " + std::to_string(i);
            cleanup();
            return r;
        }
        const double err = std::fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        if (err > max_err) max_err = err;
        if (err != 0.0) {
            std::ostringstream oss;
            oss << "exact arithmetic mismatch at element " << i << ": got " << h_out[i]
                << ", expected " << h_ref[i] << " (abs err " << err << ")";
            r.error = oss.str();
            r.max_abs_err = max_err;
            cleanup();
            return r;
        }
    }
    r.max_abs_err = max_err;
    r.compare_ok = true;

    cleanup();
    if (teardown_err) {
        r.error = teardown_msg;
        return r;
    }
    r.teardown_ok = true;
    r.ok = r.init_ok && r.alloc_ok && r.transfer_ok && r.compute_ok &&
           r.sync_ok && r.compare_ok && r.teardown_ok;
    if (legacy_v1_loaded) {
        r.certification_mode = "diagnostic";
        r.installed_certified = false;
    } else {
        apply_final_certification(is_exe_installed_pack);
    }
    r.result = r.ok ? "pass" : "fail";
    return r;
}

ModuleCheckResult run_installed_module_check(const ModuleCheckOptions &opt) {
    ModuleCheckResult res;
    res.mode = "installed_dir";
    res.expected_dir = opt.dir;

    if (opt.dir.empty()) {
        res.error = "--module-check <dir> requires an explicit verified directory path";
        return res;
    }

    std::error_code ec;
    const fs::path raw_dir = fs::u8path(opt.dir);
    const fs::path abs_dir = fs::absolute(raw_dir, ec);
    if (ec || abs_dir.empty()) {
        res.error = "cannot resolve module directory: " + opt.dir;
        return res;
    }
    if (!verify_no_symlink_components(abs_dir) || !is_ordinary_fs_entry(abs_dir, fs::file_type::directory)) {
        res.error = "module directory is missing, symlinked, reparse-point, or not a directory: " + path_u8(abs_dir);
        return res;
    }
    // R6-P2-01: Remove redundant trailing separators after link checks while preserving filesystem root
    // so /stage/modules/ compares equal to immediate child parents /stage/modules.
    const fs::path clean_dir = trim_trailing_separators_keep_root(abs_dir);
    res.verified_dir = path_u8(clean_dir);

    const fs::path direct_manifest = clean_dir / "manifest.json";
    const fs::path nested_modules = clean_dir / "modules";
    std::error_code d_ec, n_ec;
    const auto d_st = fs::symlink_status(direct_manifest, d_ec);
    const bool has_direct_manifest = !d_ec && fs::exists(d_st);
    const auto n_st = fs::symlink_status(nested_modules, n_ec);
    const bool has_nested_modules = !n_ec && fs::exists(n_st);

    if (has_direct_manifest && has_nested_modules) {
        res.error = "ambiguous module directory layout (both manifest.json and modules/ exist): " + res.verified_dir;
        return res;
    }

    fs::path scan_root = clean_dir;
    bool single_module_mode = false;
    if (opt.expected_id.empty()) {
        // R4-P0-01: Unpinned check NEVER infers single-module mode from a direct manifest.json,
        // and in exact_stage_root mode (the default used by CLI --module-check <stage_dir> --json)
        // NEVER silently descends from <dir> into <dir>/modules/.
        if (has_direct_manifest) {
            res.error = "unpinned --module-check requires a full staged modules root, not a direct single-module manifest "
                        "(pass --expected-module <id> to check a single module): " +
                        path_u8(clean_dir);
            return res;
        }
        if (has_nested_modules) {
            if (opt.exact_stage_root) {
                res.error = "refusing nested modules/ directory inside exact stage root "
                            "(check the exact modules root that startup opens): " +
                            path_u8(clean_dir);
                return res;
            }
            if (!is_ordinary_fs_entry(nested_modules, fs::file_type::directory)) {
                res.error = "modules subdirectory is symlinked, reparse-point, or not a directory: " +
                            path_u8(nested_modules);
                return res;
            }
            // Even in explicit parent-convenience mode, reject ambiguity (outer catalogue/siblings)
            // or double nesting (modules/modules/).
            std::error_code c_ec;
            const auto outer_cat = fs::symlink_status(clean_dir / "production-catalogue.json", c_ec);
            if (!c_ec && fs::exists(outer_cat)) {
                res.error = "ambiguous stage wrapper contains both production-catalogue.json and modules/: " +
                            path_u8(clean_dir);
                return res;
            }
            const auto double_nested = fs::symlink_status(nested_modules / "modules", c_ec);
            if (!c_ec && fs::exists(double_nested)) {
                res.error = "refusing double-nested modules/modules/ directory: " + path_u8(nested_modules / "modules");
                return res;
            }
            const auto nested_direct = fs::symlink_status(nested_modules / "manifest.json", c_ec);
            if (!c_ec && fs::exists(nested_direct)) {
                res.error = "ambiguous nested modules/ contains direct manifest.json: " + path_u8(nested_modules);
                return res;
            }
            scan_root = nested_modules;
            res.verified_dir = path_u8(scan_root);
        }
    } else {
        // Pinned --expected-module <id>: accept exact direct child dir OR exact stage root containing <id>/,
        // never silent descent into a nested modules/ directory.
        if (has_nested_modules) {
            res.error = "refusing nested modules/ directory during pinned --module-check (pass the exact module or stage root): " +
                        path_u8(clean_dir);
            return res;
        }
        single_module_mode = has_direct_manifest;
        scan_root = clean_dir;
        res.verified_dir = path_u8(scan_root);
    }

    // P0-01 + P0-05 + R4-P0-01 (A23): Share ONE external-stage preflight with Registry::scan(),
    // completing ALL stage, catalogue, child-inventory, manifest, non-empty build_id, immediate-child
    // path enforcement, and native binary header checks BEFORE dlopen()ing ANY module!
    const auto pre = maya::loader::preflight_production_stage(
        scan_root, opt.expected_id, opt.expected_module_build_id, single_module_mode);
    if (!pre.stage_error.empty()) {
        res.error = pre.stage_error;
    }
    bool pre_ok = pre.ok;
    for (const auto &me : pre.module_errors) {
        ModuleProbeEntry entry;
        entry.id = me.first;
        entry.in_scope = is_in_scope_module(me.first);
        entry.error = me.second;
        res.modules.push_back(std::move(entry));
        pre_ok = false;
    }

    struct ValidatedCandidate {
        fs::path mfile;
        fs::path lib_path;
        maya::loader::Manifest manifest;
    };
    std::vector<ValidatedCandidate> ready_to_load;
    for (const auto &cand : pre.candidates) {
        // R4-P0-01: Require candidate directories and libraries to be immediate children of the checked root.
        const bool layout_immediate =
            single_module_mode
                ? (cand.mdir == scan_root && cand.library_file.parent_path() == scan_root)
                : (cand.mdir.parent_path() == scan_root && cand.library_file.parent_path() == cand.mdir);
        if (!layout_immediate) {
            ModuleProbeEntry entry;
            entry.id = cand.id;
            entry.manifest_path = path_u8(cand.manifest_file);
            entry.expected_path = path_u8(cand.library_file);
            entry.manifest_abi_major = cand.manifest.major;
            entry.manifest_abi_minor = cand.manifest.minor;
            entry.in_scope = true;
            entry.error = "candidate module path is not an immediate child of checked root '" + path_u8(scan_root) + "'";
            res.modules.push_back(std::move(entry));
            pre_ok = false;
            continue;
        }
        std::string bin_err;
        if (!check_native_shared_library_binary(cand.library_file, bin_err)) {
            ModuleProbeEntry entry;
            entry.id = cand.id;
            entry.manifest_path = path_u8(cand.manifest_file);
            entry.expected_path = path_u8(cand.library_file);
            entry.manifest_abi_major = cand.manifest.major;
            entry.manifest_abi_minor = cand.manifest.minor;
            entry.in_scope = true;
            entry.error = bin_err;
            res.modules.push_back(std::move(entry));
            pre_ok = false;
            continue;
        }
        ready_to_load.push_back(ValidatedCandidate{cand.manifest_file, cand.library_file, cand.manifest});
    }

    if (!pre_ok || !res.error.empty()) {
        if (res.error.empty()) {
            for (const auto &m : res.modules) {
                if (!m.ok && !m.error.empty()) {
                    res.error = m.error;
                    break;
                }
            }
        }
        res.ok = false;
        return res;
    }

    // Phase 2: All inventory, catalogue, manifest, build-ID, and binary header checks passed.
    // Now load each validated module and verify runtime entry/ABI/build_info/probes.
    bool all_ok = true;
    for (const auto &cand : ready_to_load) {
        ModuleProbeEntry entry;
        entry.id = cand.manifest.id;
        entry.manifest_path = path_u8(cand.mfile);
        entry.expected_path = path_u8(cand.lib_path);
        entry.in_scope = true;
        try {
            maya::loader::Library lib;
            auto sym = lib.load<maya_module_entry_fn>(cand.lib_path, "maya_module_entry");
            const std::string obs_path = lib.observed_path().empty() ? path_u8(cand.lib_path) : lib.observed_path();
            entry = verify_module_api_table(cand.manifest, sym, path_u8(cand.lib_path), obs_path, path_u8(cand.mfile),
                                            opt.expected_module_build_id);
            if (!entry.ok) all_ok = false;
            res.modules.push_back(std::move(entry));
        } catch (const std::exception &ex) {
            entry.error = ex.what();
            res.modules.push_back(std::move(entry));
            all_ok = false;
        }
    }

    if (!opt.backend_probe.empty() || opt.require_backend_probe) {
        res.has_backend_probe = true;
        res.backend_probe = run_functional_backend_probe(opt);
        if (!res.backend_probe.ok) {
            all_ok = false;
            if (res.error.empty()) res.error = res.backend_probe.error;
        }
    }

    if (!all_ok && res.error.empty()) {
        for (const auto &m : res.modules) {
            if (!m.ok && !m.error.empty()) {
                res.error = m.error;
                break;
            }
        }
    }
    res.ok = all_ok && !res.modules.empty() && res.error.empty();
    return res;
}

std::string backend_probe_to_json(const BackendProbeResult &r) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"ok\": " << (r.ok ? "true" : "false") << ",\n";
    os << "  \"mode\": "; json_escape(os, r.mode); os << ",\n";
    os << "  \"certification_mode\": "; json_escape(os, r.certification_mode); os << ",\n";
    os << "  \"installed_certified\": " << (r.installed_certified ? "true" : "false") << ",\n";
    os << "  \"expected_path\": "; json_escape(os, r.expected_path); os << ",\n";
    os << "  \"loaded_path\": "; json_escape(os, r.loaded_path); os << ",\n";
    os << "  \"pack_id\": "; json_escape(os, r.pack_id); os << ",\n";
    os << "  \"vendor_id\": "; json_escape(os, r.vendor_id); os << ",\n";
    os << "  \"build_id\": "; json_escape(os, r.build_id); os << ",\n";
    os << "  \"abi\": {\"pack_major\": " << r.pack_abi_major
       << ", \"pack_minor\": " << r.pack_abi_minor
       << ", \"ops_major\": " << r.ops_abi_major << "},\n";
    os << "  \"effective_device\": "; json_escape(os, r.effective_device); os << ",\n";
    os << "  \"device_backend\": "; json_escape(os, r.device_backend); os << ",\n";
    os << "  \"device_name\": "; json_escape(os, r.device_name); os << ",\n";
    os << "  \"device_arch\": "; json_escape(os, r.device_arch); os << ",\n";
    os << "  \"device_physical_id\": "; json_escape(os, r.device_physical_id); os << ",\n";
    os << "  \"physical_id_verified\": " << (r.physical_id_verified ? "true" : "false") << ",\n";
    os << "  \"context_device_count\": " << r.context_device_count << ",\n";
    os << "  \"operation\": "; json_escape(os, r.operation); os << ",\n";
    os << "  \"elements\": " << r.elements << ",\n";
    os << "  \"max_abs_err\": " << std::setprecision(9) << (std::isfinite(r.max_abs_err) ? r.max_abs_err : 0.0) << ",\n";
    os << "  \"steps\": {\"init\": " << (r.init_ok ? "true" : "false")
       << ", \"alloc\": " << (r.alloc_ok ? "true" : "false")
       << ", \"transfer\": " << (r.transfer_ok ? "true" : "false")
       << ", \"compute\": " << (r.compute_ok ? "true" : "false")
       << ", \"sync\": " << (r.sync_ok ? "true" : "false")
       << ", \"compare\": " << (r.compare_ok ? "true" : "false")
       << ", \"teardown\": " << (r.teardown_ok ? "true" : "false") << "},\n";
    os << "  \"result\": "; json_escape(os, r.result); os << ",\n";
    os << "  \"error\": "; json_escape(os, r.error); os << "\n";
    os << "}\n";
    return os.str();
}

std::string module_check_to_json(const ModuleCheckResult &r) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"ok\": " << (r.ok ? "true" : "false") << ",\n";
    os << "  \"mode\": "; json_escape(os, r.mode); os << ",\n";
    os << "  \"expected_dir\": "; json_escape(os, r.expected_dir); os << ",\n";
    os << "  \"verified_dir\": "; json_escape(os, r.verified_dir); os << ",\n";
    os << "  \"modules\": [";
    for (size_t i = 0; i < r.modules.size(); ++i) {
        const auto &m = r.modules[i];
        if (i > 0) os << ",";
        os << "\n    {\n";
        os << "      \"ok\": " << (m.ok ? "true" : "false") << ",\n";
        os << "      \"id\": "; json_escape(os, m.id); os << ",\n";
        os << "      \"expected_path\": "; json_escape(os, m.expected_path); os << ",\n";
        os << "      \"loaded_path\": "; json_escape(os, m.loaded_path); os << ",\n";
        os << "      \"manifest_path\": "; json_escape(os, m.manifest_path); os << ",\n";
        os << "      \"module_version\": "; json_escape(os, m.module_version); os << ",\n";
        os << "      \"build_info\": "; json_escape(os, m.build_info); os << ",\n";
        os << "      \"abi\": {\"major\": " << m.runtime_abi_major << ", \"minor\": " << m.runtime_abi_minor << "},\n";
        os << "      \"manifest_abi\": {\"major\": " << m.manifest_abi_major << ", \"minor\": " << m.manifest_abi_minor << "},\n";
        os << "      \"struct_size\": " << m.struct_size << ",\n";
        os << "      \"in_scope\": " << (m.in_scope ? "true" : "false") << ",\n";
        os << "      \"positive_probe_ok\": " << (m.positive_probe_ok ? "true" : "false") << ",\n";
        os << "      \"negative_probe_ok\": " << (m.negative_probe_ok ? "true" : "false") << ",\n";
        os << "      \"error\": "; json_escape(os, m.error); os << "\n";
        os << "    }";
    }
    if (!r.modules.empty()) os << "\n  ";
    os << "]";
    if (r.has_backend_probe) {
        os << ",\n  \"backend_probe\": ";
        std::string bp = backend_probe_to_json(r.backend_probe);
        while (!bp.empty() && (bp.back() == '\n' || bp.back() == '\r')) bp.pop_back();
        for (size_t i = 0; i < bp.size(); ++i) {
            os << bp[i];
            if (bp[i] == '\n') os << "  ";
        }
    }
    os << ",\n  \"error\": "; json_escape(os, r.error); os << "\n";
    os << "}\n";
    return os.str();
}

// =============================================================================
// Phase 5B H4: Per-user Maya data root & versioned calibration key helpers
// =============================================================================

namespace {
std::string default_home_dir_for_platform() {
#if defined(_WIN32)
    std::string prof = get_env_wide_utf8(L"USERPROFILE");
    if (!prof.empty()) return prof;
    const std::string hd = get_env_wide_utf8(L"HOMEDRIVE");
    const std::string hp = get_env_wide_utf8(L"HOMEPATH");
    if (!hd.empty() && !hp.empty()) return hd + hp;
    static const GUID kProfile = {0x5E6C858Fu, 0x0E22u, 0x4760u, {0x9A, 0xFE, 0xEA, 0x33, 0x17, 0xB6, 0x71, 0x73}};
    prof = query_win_known_folder(kProfile);
    if (!prof.empty()) return prof;
    return get_env_wide_utf8(L"HOME");
#else
    if (const std::string h = get_env_str("HOME"); !h.empty()) return h;
    // P1-07: Match Python Path.home() / os.path.expanduser("~") via getpwuid_r when HOME is unset.
    long buflen = ::sysconf(_SC_GETPW_R_SIZE_MAX);
    if (buflen <= 0 || buflen > (1 << 20)) buflen = 16384;
    std::vector<char> buf(static_cast<size_t>(buflen));
    struct passwd pwd{};
    struct passwd *res = nullptr;
    if (::getpwuid_r(::getuid(), &pwd, buf.data(), buf.size(), &res) == 0 && res && res->pw_dir && *res->pw_dir) {
        return std::string(res->pw_dir);
    }
    return {};
#endif
}
}  // namespace

CalibrationPathResolution resolve_maya_data_dir_status(const std::string &env_maya_data_dir,
                                                       const std::string &env_localappdata,
                                                       const std::string &env_userprofile,
                                                       const std::string &env_xdg_data_home,
                                                       const std::string &env_home,
                                                       const std::string &platform) {
    CalibrationPathResolution out;
    auto has_nul = [](const std::string &s) { return s.find('\0') != std::string::npos; };
    if (has_nul(env_maya_data_dir) || has_nul(env_localappdata) || has_nul(env_userprofile) ||
        has_nul(env_xdg_data_home) || has_nul(env_home)) {
        out.status = cal_path_status::resolution_error;
        out.error  = "path must not contain NUL bytes";
        return out;
    }
    const std::string plat = to_lower_ascii(trim_ascii(platform));
    const bool is_win = (plat == "windows" || plat == "win32");
    const std::string eff_home = is_win
        ? (!env_userprofile.empty() ? env_userprofile : env_home)
        : (!env_home.empty() ? env_home : env_userprofile);

    if (!env_maya_data_dir.empty()) {
        std::string exp, terr;
        if (!expand_leading_tilde(env_maya_data_dir, eff_home, is_win, exp, &terr) || exp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = terr.empty() ? ("cannot resolve MAYA_DATA_DIR '" + env_maya_data_dir + "'") : terr;
            return out;
        }
        std::string cerr;
        const std::string rp = resolve_path_like_app(fs::u8path(exp), is_win, &cerr);
        if (rp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = "cannot canonicalize MAYA_DATA_DIR '" + env_maya_data_dir + "'" +
                         (cerr.empty() ? std::string() : (": " + cerr));
            return out;
        }
        out.status = cal_path_status::resolved;
        out.path   = rp;
        return out;
    }
    if (is_win) {
        if (!env_localappdata.empty()) {
            const std::string rp = resolve_path_like_app(fs::u8path(env_localappdata) / "MayaEngine", true);
            if (rp.empty()) {
                out.status = cal_path_status::resolution_error;
                out.error  = "cannot canonicalize LOCALAPPDATA MayaEngine path";
                return out;
            }
            out.status = cal_path_status::resolved;
            out.path   = rp;
            return out;
        }
        if (!env_userprofile.empty()) {
            const std::string rp = resolve_path_like_app(fs::u8path(env_userprofile) / "AppData" / "Local" / "MayaEngine", true);
            if (rp.empty()) {
                out.status = cal_path_status::resolution_error;
                out.error  = "cannot canonicalize USERPROFILE MayaEngine path";
                return out;
            }
            out.status = cal_path_status::resolved;
            out.path   = rp;
            return out;
        }
        if (!eff_home.empty()) {
            const std::string rp = resolve_path_like_app(fs::u8path(eff_home) / "AppData" / "Local" / "MayaEngine", true);
            if (rp.empty()) {
                out.status = cal_path_status::resolution_error;
                out.error  = "cannot canonicalize home MayaEngine path";
                return out;
            }
            out.status = cal_path_status::resolved;
            out.path   = rp;
            return out;
        }
        out.status = cal_path_status::resolution_error;
        out.error  = "cannot determine Maya data directory on Windows (LOCALAPPDATA/USERPROFILE/HOME unset)";
        return out;
    }
    if (plat == "macos" || plat == "darwin") {
        if (!eff_home.empty()) {
            const std::string rp = resolve_path_like_app(fs::u8path(eff_home) / "Library" / "Application Support" / "MayaEngine");
            if (rp.empty()) {
                out.status = cal_path_status::resolution_error;
                out.error  = "cannot canonicalize macOS Application Support MayaEngine path";
                return out;
            }
            out.status = cal_path_status::resolved;
            out.path   = rp;
            return out;
        }
        out.status = cal_path_status::resolution_error;
        out.error  = "cannot determine Maya data directory on macOS (HOME unset)";
        return out;
    }
    if (!env_xdg_data_home.empty()) {
        const std::string rp = resolve_path_like_app(fs::u8path(env_xdg_data_home) / "maya-engine");
        if (rp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = "cannot canonicalize XDG_DATA_HOME maya-engine path";
            return out;
        }
        out.status = cal_path_status::resolved;
        out.path   = rp;
        return out;
    }
    if (!eff_home.empty()) {
        const std::string rp = resolve_path_like_app(fs::u8path(eff_home) / ".local" / "share" / "maya-engine");
        if (rp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = "cannot canonicalize ~/.local/share/maya-engine path";
            return out;
        }
        out.status = cal_path_status::resolved;
        out.path   = rp;
        return out;
    }
    out.status = cal_path_status::resolution_error;
    out.error  = "cannot determine Maya data directory (MAYA_DATA_DIR, XDG_DATA_HOME, and HOME unavailable)";
    return out;
}

std::string resolve_maya_data_dir(const std::string &env_maya_data_dir,
                                  const std::string &env_localappdata,
                                  const std::string &env_userprofile,
                                  const std::string &env_xdg_data_home,
                                  const std::string &env_home,
                                  const std::string &platform) {
    const auto r = resolve_maya_data_dir_status(
        env_maya_data_dir, env_localappdata, env_userprofile, env_xdg_data_home, env_home, platform);
    return r.status == cal_path_status::resolved ? r.path : std::string();
}

namespace {
CalibrationPathResolution default_maya_data_dir_status() {
#if defined(_WIN32)
    std::string override_dir = get_env_wide_utf8(L"MAYA_DATA_DIR");
    std::string local_app    = get_env_wide_utf8(L"LOCALAPPDATA");
    std::string user_prof    = get_env_wide_utf8(L"USERPROFILE");
    if (user_prof.empty()) {
        const std::string hd = get_env_wide_utf8(L"HOMEDRIVE");
        const std::string hp = get_env_wide_utf8(L"HOMEPATH");
        if (!hd.empty() && !hp.empty()) user_prof = hd + hp;
    }
    if (user_prof.empty()) {
        static const GUID kProfile = {0x5E6C858Fu, 0x0E22u, 0x4760u, {0x9A, 0xFE, 0xEA, 0x33, 0x17, 0xB6, 0x71, 0x73}};
        user_prof = query_win_known_folder(kProfile);
    }
    return resolve_maya_data_dir_status(override_dir, local_app, user_prof, "", get_env_wide_utf8(L"HOME"), "windows");
#elif defined(__APPLE__)
    return resolve_maya_data_dir_status(get_env_str("MAYA_DATA_DIR"), "", "", "", default_home_dir_for_platform(), "macos");
#else
    return resolve_maya_data_dir_status(get_env_str("MAYA_DATA_DIR"), "", "",
                                        get_env_str("XDG_DATA_HOME"), default_home_dir_for_platform(), "linux");
#endif
}

CalibrationPathResolution resolve_cal_path_impl(const std::string &explicit_cal_file,
                                                const std::string &data_dir_override,
                                                const char *default_leaf,
                                                bool disabled) {
    CalibrationPathResolution out;
    if (disabled) {
        out.status = cal_path_status::disabled;
        return out;
    }
    if (!explicit_cal_file.empty()) {
        if (explicit_cal_file.find('\0') != std::string::npos) {
            out.status = cal_path_status::resolution_error;
            out.error  = "calibration file path must not contain NUL bytes";
            return out;
        }
#if defined(_WIN32)
        constexpr bool kIsWin = true;
#else
        constexpr bool kIsWin = false;
#endif
        std::string exp, terr;
        if (!expand_leading_tilde(explicit_cal_file, default_home_dir_for_platform(), kIsWin, exp, &terr) || exp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = terr.empty() ? ("cannot resolve calibration path '" + explicit_cal_file + "'") : terr;
            return out;
        }
        std::string cerr;
        const std::string rp = resolve_path_like_app(fs::u8path(exp), kIsWin, &cerr);
        if (rp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = "cannot canonicalize calibration path '" + explicit_cal_file + "'" +
                         (cerr.empty() ? std::string() : (": " + cerr));
            return out;
        }
        out.status = cal_path_status::resolved;
        out.path   = rp;
        return out;
    }
    std::string root;
    if (!data_dir_override.empty()) {
        if (data_dir_override.find('\0') != std::string::npos) {
            out.status = cal_path_status::resolution_error;
            out.error  = "data directory override must not contain NUL bytes";
            return out;
        }
#if defined(_WIN32)
        constexpr bool kIsWin = true;
#else
        constexpr bool kIsWin = false;
#endif
        std::string exp, terr;
        if (!expand_leading_tilde(data_dir_override, default_home_dir_for_platform(), kIsWin, exp, &terr) || exp.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = terr.empty() ? ("cannot resolve data directory override '" + data_dir_override + "'") : terr;
            return out;
        }
        std::string cerr;
        root = resolve_path_like_app(fs::u8path(exp), kIsWin, &cerr);
        if (root.empty()) {
            out.status = cal_path_status::resolution_error;
            out.error  = "cannot canonicalize data directory override '" + data_dir_override + "'" +
                         (cerr.empty() ? std::string() : (": " + cerr));
            return out;
        }
    } else {
        const auto dr = default_maya_data_dir_status();
        if (dr.status != cal_path_status::resolved) {
            out.status = cal_path_status::resolution_error;
            out.error  = dr.error.empty() ? "cannot determine default Maya data directory" : dr.error;
            return out;
        }
        root = dr.path;
    }
    out.status = cal_path_status::resolved;
    out.path   = path_u8((fs::u8path(root) / "calibration" / default_leaf).lexically_normal());
    return out;
}
}  // namespace

std::string default_maya_data_dir() {
    const auto r = default_maya_data_dir_status();
    return r.status == cal_path_status::resolved ? r.path : std::string();
}

CalibrationPathResolution resolve_calibration_file_status(const std::string &explicit_cal_file,
                                                          const std::string &data_dir_override,
                                                          bool disabled) {
    return resolve_cal_path_impl(explicit_cal_file, data_dir_override, "drafting-v2.cal", disabled);
}

CalibrationPathResolution resolve_run_calibration_file_status(const std::string &explicit_cal_file,
                                                              const std::string &data_dir_override,
                                                              bool disabled) {
    return resolve_cal_path_impl(explicit_cal_file, data_dir_override, "run-v1.cal", disabled);
}

std::string default_calibration_file(const std::string &explicit_cal_file,
                                     const std::string &data_dir_override) {
    const auto r = resolve_calibration_file_status(explicit_cal_file, data_dir_override, /*disabled=*/false);
    return r.status == cal_path_status::resolved ? r.path : std::string();
}

std::string default_run_calibration_file(const std::string &explicit_cal_file,
                                         const std::string &data_dir_override) {
    const auto r = resolve_run_calibration_file_status(explicit_cal_file, data_dir_override, /*disabled=*/false);
    return r.status == cal_path_status::resolved ? r.path : std::string();
}

cal_store_state inspect_calibration_store_path(const std::string &path, std::string *err_out) {
    if (err_out) err_out->clear();
    if (path.empty()) return cal_store_state::absent;
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    const auto st = fs::symlink_status(p, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return cal_store_state::absent;
        if (err_out) *err_out = "cannot inspect calibration store '" + path + "': " + ec.message();
        return cal_store_state::unreadable;
    }
    if (!fs::exists(st)) return cal_store_state::absent;
    if (st.type() != fs::file_type::regular) {
        if (err_out) *err_out = "calibration store path is a symlink or non-regular object: " + path;
        return cal_store_state::unreadable;
    }
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        if (err_out) *err_out = "calibration store path is a Windows reparse point: " + path;
        return cal_store_state::unreadable;
    }
#endif
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        if (err_out) *err_out = "calibration store exists but is unreadable: " + path;
        return cal_store_state::unreadable;
    }
    return cal_store_state::ready;
}

std::string classify_device_memory_class(const CalibrationDeviceIdentity &dev) {
    if (!dev.memory_class.empty()) return slug_token(to_lower_ascii(dev.memory_class));
    const std::string be = to_lower_ascii(dev.backend);
    const std::string nm = to_lower_ascii(dev.name);
    const std::string ar = to_lower_ascii(dev.arch);
    constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

    if (be == "cpu") return "host-ram";
    if (be == "hip" || nm.find("radeon") != std::string::npos || starts_with(ar, "gfx")) {
        if (dev.integrated || ar == "gfx1151" || nm.find("8060s") != std::string::npos ||
            nm.find("gorgon") != std::string::npos) {
            // P1-04: Measure actual capacity: NEVER force 192g from arch alone!
            if (dev.mem_total >= 160ull * kGiB) {
                return "amd-unified-gorgon-192g";
            }
            const uint64_t gib = dev.mem_total / kGiB;
            return gib > 0 ? ("amd-unified-" + std::to_string(gib) + "g") : "unknown-memclass";
        }
        if (dev.mem_total == 0) return "unknown-memclass";
        return "amd-discrete-radeon";
    }
    if (be == "cuda" || nm.find("nvidia") != std::string::npos || nm.find("rtx") != std::string::npos ||
        starts_with(ar, "sm_")) {
        if (dev.mem_total == 0) return "unknown-memclass";
        return dev.integrated ? "nvidia-unified" : "nvidia-discrete";
    }
    if (be == "sycl" || nm.find("intel") != std::string::npos || nm.find("arc") != std::string::npos ||
        starts_with(ar, "bmg_") || starts_with(ar, "dg2")) {
        if (dev.mem_total == 0) return "unknown-memclass";
        return dev.integrated ? "intel-integrated" : "intel-discrete";
    }
    if (be == "metal" || starts_with(ar, "apple")) {
        if (dev.mem_total == 0) return "unknown-memclass";
        return "apple-unified";
    }
    return "unknown-memclass";
}

std::string detect_host_driver_version(const std::string &backend) {
    const std::string be = to_lower_ascii(backend);
    if (const std::string env_drv = get_env_str("MAYA_HOST_DRIVER_OVERRIDE"); !env_drv.empty()) {
        return env_drv;
    }
#if defined(_WIN32)
    if (be == "cpu") {
        const std::string kv = query_win_dll_version(L"kernel32.dll");
        return kv.empty() ? std::string("windows-cpu") : ("windows-" + kv);
    }
    if (be == "cuda") {
        const std::string v = query_win_dll_version(L"nvcuda.dll");
        return v.empty() ? std::string() : ("nvcuda-" + v);
    }
    if (be == "hip") {
        const std::string v = query_win_dll_version(L"amdhip64.dll");
        return v.empty() ? std::string() : ("amdhip64-" + v);
    }
    if (be == "sycl") {
        const std::string v = query_win_dll_version(L"ze_loader.dll");
        if (!v.empty()) return "l0-" + v;
        const std::string v2 = query_win_dll_version(L"igdrcl64.dll");
        return v2.empty() ? std::string() : ("igdrcl-" + v2);
    }
    if (be == "cuda+sycl") {
        const std::string d1 = detect_host_driver_version("cuda");
        const std::string d2 = detect_host_driver_version("sycl");
        if (!d1.empty() && !d2.empty()) return d1 + "+" + d2;
        return {};
    }
    return {};
#else
    struct utsname u{};
    const std::string kernel = (::uname(&u) == 0 && u.release[0]) ? std::string(u.release) : std::string();
    if (be == "cpu") {
        return kernel.empty() ? std::string() : ("kernel-" + kernel);
    }
    if (be == "cuda") {
        if (const std::string v = read_first_line("/sys/module/nvidia/version"); !v.empty()) return "nvidia-" + v;
        if (const std::string v = read_first_line("/proc/driver/nvidia/version"); !v.empty()) return "nvidia-" + v;
        return {};
    }
    if (be == "hip") {
        std::string kmod = read_first_line("/sys/module/amdgpu/version");
        if (kmod.empty()) {
            std::error_code ec;
            if (fs::is_directory("/sys/module/amdgpu", ec)) {
                const std::string srcv = read_first_line("/sys/module/amdgpu/srcversion");
                if (!srcv.empty()) {
                    kmod = "src-" + srcv;
                } else if (!kernel.empty()) {
                    kmod = "kernel-" + kernel;
                }
            }
        }
        std::string rocm = read_first_line("/opt/rocm/.info/version");
        if (rocm.empty()) {
            rocm = read_first_line("/opt/rocm/core/.info/version");
        }
        if (rocm.empty()) {
            std::error_code ec;
            std::vector<std::string> core_dirs;
            if (fs::is_directory("/opt/rocm", ec)) {
                for (const auto &ent : fs::directory_iterator("/opt/rocm", ec)) {
                    if (ec) break;
                    const std::string nm = path_u8(ent.path().filename());
                    if (starts_with(nm, "core-") && ent.is_directory(ec)) {
                        core_dirs.push_back(nm);
                    }
                }
            }
            std::sort(core_dirs.begin(), core_dirs.end());
            for (auto it = core_dirs.rbegin(); it != core_dirs.rend(); ++it) {
                rocm = read_first_line("/opt/rocm/" + *it + "/.info/version");
                if (!rocm.empty()) break;
            }
        }
        if (!rocm.empty() && !kmod.empty()) return "rocm-" + rocm + "+amdgpu-" + kmod;
        if (!kmod.empty()) return "amdgpu-" + kmod;
        if (!rocm.empty()) return "rocm-" + rocm;
        return {};
    }
    if (be == "sycl") {
        if (const std::string v = read_first_line("/sys/module/xe/version"); !v.empty()) return "xe-" + v;
        if (const std::string v = read_first_line("/sys/module/i915/version"); !v.empty()) return "i915-" + v;
        return {};
    }
    if (be == "cuda+sycl") {
        const std::string d1 = detect_host_driver_version("cuda");
        const std::string d2 = detect_host_driver_version("sycl");
        if (!d1.empty() && !d2.empty()) return d1 + "+" + d2;
        return {};
    }
    return kernel.empty() ? std::string() : ("kernel-" + kernel);
#endif
}

#if defined(__linux__)
namespace {
std::string detect_loaded_linux_runtime_libs(const std::string &be) {
    struct Ctx {
        std::vector<std::string> needles;
        std::vector<std::string> found;
    } ctx;
    if (be == "cuda") ctx.needles = {"libcudart.so", "libcublas.so", "libcuda.so"};
    else if (be == "hip") ctx.needles = {"libamdhip64.so", "librocblas.so", "libhipblaslt.so"};
    else if (be == "sycl") ctx.needles = {"libsycl.so", "libze_loader.so", "libur_loader.so"};
    else return {};

    auto cb = [](struct dl_phdr_info *info, size_t, void *data) -> int {
        auto *c = static_cast<Ctx *>(data);
        if (!info || !info->dlpi_name || !*info->dlpi_name) return 0;
        const std::string name(info->dlpi_name);
        const std::string low = to_lower_ascii(name);
        for (const auto &needle : c->needles) {
            if (low.find(needle) != std::string::npos) {
                std::error_code ec;
                const fs::path p = fs::u8path(name);
                const fs::path canon = fs::canonical(p, ec);
                std::string entry = (!ec && !canon.empty()) ? path_u8(canon) : name;
                struct stat st{};
                if (::stat(entry.c_str(), &st) == 0) {
                    entry += ":" + std::to_string(static_cast<uint64_t>(st.st_size)) + ":" +
                             std::to_string(static_cast<int64_t>(st.st_mtim.tv_sec));
                }
                c->found.push_back(std::move(entry));
                break;
            }
        }
        return 0;
    };
    ::dl_iterate_phdr(cb, &ctx);
    if (ctx.found.empty()) return {};
    std::sort(ctx.found.begin(), ctx.found.end());
    ctx.found.erase(std::unique(ctx.found.begin(), ctx.found.end()), ctx.found.end());
    std::ostringstream os;
    for (const auto &s : ctx.found) os << s.size() << ":" << s << "\n";
    const std::string joined = os.str();
    return be + "-loaded-" + q4::check::sha256_hex(joined.data(), joined.size()).substr(0, 16);
}
}  // namespace
#endif

std::string detect_host_runtime_version(const std::string &backend) {
    const std::string be = to_lower_ascii(backend);
    if (const std::string env_rt = get_env_str("MAYA_HOST_RUNTIME_OVERRIDE"); !env_rt.empty()) {
        return env_rt;
    }
    if (be == "cpu") {
        return std::string("cpu-engine-") + q4::engine_version();
    }
#if defined(_WIN32)
    auto query_loaded_win_rt = [](std::initializer_list<const wchar_t *> names, const char *tag) -> std::string {
        for (const wchar_t *nm : names) {
            HMODULE hm = GetModuleHandleW(nm);
            if (!hm) continue;
            wchar_t path_buf[4096] = {};
            const DWORD n = GetModuleFileNameW(hm, path_buf, 4096u);
            if (n > 0 && n < 4096u) {
                const std::string v = query_win_dll_version(path_buf);
                if (!v.empty()) return std::string(tag) + "-" + v;
                // P1-04: NEVER fall back to a versionless DLL basename (leave empty so calibration marks uncertain!).
                return {};
            }
        }
        return {};
    };
    if (be == "cuda") {
        // P1-04: Query actually loaded CUDA runtime/BLAS DLLs rather than aliasing driver nvcuda.dll!
        return query_loaded_win_rt({L"cudart64_13.dll", L"cudart64_12.dll", L"cudart64_110.dll",
                                    L"cublas64_13.dll", L"cublas64_12.dll", L"cublas64_11.dll"},
                                   "cuda-rt");
    }
    if (be == "hip") {
        return query_loaded_win_rt({L"amdhip64_6.dll", L"amdhip64.dll", L"rocblas.dll"}, "hip-rt");
    }
    if (be == "sycl") {
        return query_loaded_win_rt({L"sycl8.dll", L"sycl7.dll", L"ur_loader.dll"}, "sycl-rt");
    }
    if (be == "cuda+sycl") {
        const std::string r1 = detect_host_runtime_version("cuda");
        const std::string r2 = detect_host_runtime_version("sycl");
        if (!r1.empty() && !r2.empty()) return r1 + "+" + r2;
        return {};
    }
    return {};
#else
    if (be == "cuda+sycl") {
        const std::string r1 = detect_host_runtime_version("cuda");
        const std::string r2 = detect_host_runtime_version("sycl");
        if (!r1.empty() && !r2.empty()) return r1 + "+" + r2;
        return {};
    }
#if defined(__linux__)
    // P1-04: Require actually loaded in-process runtime shared libraries so calibration never
    // aliases an unrelated /usr/local/cuda/version.json or kernel driver onto the loaded runtime!
    if (const std::string loaded = detect_loaded_linux_runtime_libs(be); !loaded.empty()) {
        return loaded;
    }
#endif
    return {};
#endif
}

// A host-independent fallback for unapproved local files whose verified members carry no full
// SHA-256: small files are hashed whole; larger ones hash a fixed set of evenly spaced 64 KiB
// windows plus the file size. Two hosts with the same file get the same fingerprint even though
// device/inode/mtime differ; approved releases keep their full SHA-256.
static std::string verified_member_portable_sample(const q4::h3::verified_shard_member &m) {
    if (!m.handle || !m.handle->valid() || m.size == 0u) return {};
    const uint64_t full_limit = 16ull << 20;
    const uint64_t win        = 64ull << 10;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    if (m.size <= full_limit) {
        ranges.emplace_back(0u, m.size);
    } else {
        const uint64_t samples = 16u;
        for (uint64_t i = 0; i < samples; ++i) {
            const uint64_t off = (m.size - win) * i / (samples - 1u);
            ranges.emplace_back(off, win);
        }
    }
    std::string manifest = "sample-v1|" + std::to_string(m.size);
    for (const auto &r : ranges) {
        std::vector<uint8_t> bytes;
        std::string          err;
        if (!q4::check::read_verified_handle_range(*m.handle, m.size, r.first, r.second, bytes, err)) {
            return {};
        }
        manifest += "|" + std::to_string(r.first) + ":" + std::to_string(r.second) + ":" +
                    q4::check::sha256_hex(bytes.data(), bytes.size());
    }
    return "sample-v1:" + q4::check::sha256_hex(manifest.data(), manifest.size());
}

static std::string verified_member_fingerprint(const q4::h3::verified_shard_member &m,
                                               bool portable_fallback = false) {
    if (!m.sha256.empty()) return m.sha256;
    if (portable_fallback) {
        if (const std::string sampled = verified_member_portable_sample(m); !sampled.empty()) return sampled;
    }
    if (!m.identity.valid) return {};
    return "meta:" + std::to_string(static_cast<unsigned long long>(m.identity.dev_or_vol)) + ":" +
           std::to_string(static_cast<unsigned long long>(m.identity.ino_or_idx)) + ":" +
           std::to_string(static_cast<unsigned long long>(m.identity.size)) + ":" +
           std::to_string(static_cast<long long>(m.identity.mtime_ns));
}

std::string compute_verified_set_model_digest(const q4::h3::verified_shard_set &verified) {
    if (!verified.ok || verified.members.empty()) return {};
    std::vector<std::tuple<std::string, std::string, std::string>> rows;
    bool all_have_sha = true;
    for (const auto &m : verified.members) {
        const std::string fp = verified_member_fingerprint(m);
        if ((m.role == "model" || m.role == "metadata") && !fp.empty()) {
            if (m.sha256.empty()) all_have_sha = false;
            rows.emplace_back(m.role, m.rel_path, fp);
        }
    }
    if (rows.empty()) {
        all_have_sha = true;
        for (const auto &m : verified.members) {
            const std::string fp = verified_member_fingerprint(m);
            if (!fp.empty()) {
                if (m.sha256.empty()) all_have_sha = false;
                rows.emplace_back(m.role, m.rel_path, fp);
            }
        }
    }
    if (rows.empty()) return {};
    if (rows.size() == 1u && all_have_sha && std::get<0>(rows.front()) == "model") {
        return std::get<2>(rows.front());
    }
    std::sort(rows.begin(), rows.end());
    std::ostringstream os;
    for (const auto &row : rows) {
        const auto &role = std::get<0>(row);
        const auto &rel  = std::get<1>(row);
        const auto &sha  = std::get<2>(row);
        os << role.size() << ":" << role << "|" << rel.size() << ":" << rel << "|" << sha.size() << ":" << sha << "\n";
    }
    const std::string payload = os.str();
    return q4::check::sha256_hex(payload.data(), payload.size());
}

bool compute_file_sha256_strict(const std::string &path, std::string &sha_out, std::string *err_out) {
    sha_out.clear();
    if (err_out) err_out->clear();
    if (path.empty()) {
        if (err_out) *err_out = "empty file path";
        return false;
    }
    std::error_code ec;
    const fs::path abs_p = fs::absolute(fs::u8path(path), ec);
    if (ec || abs_p.empty()) {
        if (err_out) *err_out = "cannot resolve file path: " + path;
        return false;
    }
    const auto st = fs::symlink_status(abs_p, ec);
    if (ec || !fs::exists(st)) {
        if (err_out) *err_out = "file does not exist: " + path;
        return false;
    }
    // P1-04: Hash ALL split shards / container members via H3 rooted verification (never only member 0!).
    const auto v = fs::is_directory(st)
                       ? q4::check::verify_local_container_files(path_u8(abs_p), "", "", "", "", "", "hash",
                                                                 /*compute_hash=*/true)
                       : q4::check::verify_local_model_files(path_u8(abs_p), {}, "", "", "", "", "hash", "",
                                                             /*auto_pair_companions=*/false, /*compute_hash=*/true);
    if (!v.ok || v.members.empty()) {
        if (err_out) *err_out = v.error.empty() ? ("cannot hash file: " + path) : v.error;
        return false;
    }
    sha_out = compute_verified_set_model_digest(v);
    return !sha_out.empty();
}

std::string compute_file_content_digest(const std::string &path) {
    if (path.empty()) return {};
    std::string sha;
    if (!compute_file_sha256_strict(path, sha, nullptr)) {
        return {}; // Fail closed: caller marks key uncertain (NEVER return basename sentinel!).
    }
    return sha;
}

void build_calibration_host_identity(const std::vector<CalibrationDeviceIdentity> &devices,
                                     const std::string &backend,
                                     const std::string &driver_version,
                                     const std::string &runtime_version,
                                     std::string &out_gpu,
                                     std::string &out_driver,
                                     bool *uncertain_out) {
    bool uncertain = false;
    const std::string be = to_lower_ascii(backend);

    if (be == "cpu") {
        const std::string lane = q4::cpu::lane_name(q4::cpu::default_lane());
        out_gpu = "cpu:host-ram:" + slug_token(lane);
        const std::string drv = driver_version.empty() ? detect_host_driver_version("cpu") : driver_version;
        const std::string rt  = runtime_version.empty() ? detect_host_runtime_version("cpu") : runtime_version;
        if (drv.empty() || to_lower_ascii(drv) == "unknown" || rt.empty() || to_lower_ascii(rt) == "unknown") {
            uncertain = true;
            out_driver = "cpu-driver-" + next_uncertain_nonce();
        } else {
            out_driver = slug_token(drv) + "/" + slug_token(rt);
        }
        if (uncertain_out) *uncertain_out = uncertain;
        return;
    }

    if (devices.empty()) {
        uncertain = true;
        out_gpu = "gpu-" + slug_token(be) + "-" + next_uncertain_nonce();
    } else {
        std::ostringstream os;
        for (size_t i = 0; i < devices.size(); ++i) {
            const auto &d = devices[i];
            if (i > 0) os << "+";
            const std::string mem_cls = classify_device_memory_class(d);
            // P1-04: Empty persistent physical_id (PCI/UUID) on a GPU MUST mark uncertain
            // (never fall back to a temporary ordinal index that can alias across devices).
            const bool dev_unknown = d.physical_id.empty() ||
                                     to_lower_ascii(d.physical_id) == "unknown" ||
                                     d.arch.empty() ||
                                     mem_cls == "unknown-memclass";
            if (dev_unknown) {
                uncertain = true;
                os << "ord" << i << ":" << next_uncertain_nonce();
            } else {
                const uint64_t gib = d.mem_total / (1024ull * 1024ull * 1024ull);
                os << "ord" << i
                   << ":" << slug_token(d.backend.empty() ? be : d.backend)
                   << ":" << slug_token(d.physical_id)
                   << ":" << slug_token(d.arch)
                   << ":" << mem_cls
                   << ":" << gib << "g"
                   << ":" << slug_token(d.name.empty() ? "noname" : d.name);
            }
        }
        out_gpu = os.str();
    }

    const std::string drv = driver_version.empty() ? detect_host_driver_version(be) : driver_version;
    const std::string rt  = runtime_version.empty() ? detect_host_runtime_version(be) : runtime_version;
    // P1-04: Reject versionless loaded DLL/SO basenames (e.g. "cuda-rt-cudart64_12.dll" or "libamdhip64.so")!
    const std::string rt_low = to_lower_ascii(rt);
    const bool versionless_rt = ends_with(rt_low, ".dll") || ends_with(rt_low, ".so") || ends_with(rt_low, ".dylib");
    if (drv.empty() || to_lower_ascii(drv) == "unknown" || rt.empty() || to_lower_ascii(rt) == "unknown" ||
        versionless_rt) {
        uncertain = true;
        out_driver = "driver-" + slug_token(be) + "-" + next_uncertain_nonce();
    } else {
        out_driver = slug_token(drv) + "/" + slug_token(rt);
    }
    if (uncertain_out) *uncertain_out = uncertain;
}

std::string build_versioned_calibration_key(const CalibrationKeyInputs &in, bool *uncertain_out) {
    // P1-04: OR-combine host_uncertain with in.force_uncertain (NEVER overwrite force_uncertain!).
    bool host_uncertain = false;
    std::string host_gpu, host_driver;
    build_calibration_host_identity(in.devices, in.backend, in.driver_version, in.runtime_version,
                                    host_gpu, host_driver, &host_uncertain);
    bool uncertain = in.force_uncertain || host_uncertain;

    if (in.engine_version.empty() || in.build_id.empty()) {
        uncertain = true;
    }
    const std::string be_low = to_lower_ascii(in.backend);
    if (be_low.empty()) {
        uncertain = true;
    }
    if (be_low != "cpu" && in.pack_build_id.empty()) {
        uncertain = true;
    }
    // P1-04: Require non-empty tokenizer, workload, and resolved plan fields (or mark uncertain!).
    if (in.tokenizer_digest.empty() || in.workload_digest.empty() ||
        in.split_spec.empty() || in.transport.empty() || in.kv_format.empty() ||
        in.policy.empty() || in.context_length <= 0 || in.threads <= 0 || in.parallel <= 0) {
        uncertain = true;
    }

    std::string model_dig = in.model_digest;
    if (model_dig.empty()) {
        if (!in.model_path.empty()) {
            model_dig = compute_file_content_digest(in.model_path);
        }
    }
    if (model_dig.empty()) {
        uncertain = true;
        model_dig = next_uncertain_nonce();
    }

    std::vector<std::pair<std::string, std::string>> role_sidecars = in.role_sidecar_digests;
    for (const auto &sd : in.sidecar_digests) {
        if (!sd.empty()) role_sidecars.emplace_back("sidecar", sd);
    }
    for (const auto &sp : in.sidecar_paths) {
        if (sp.empty()) continue;
        const std::string d = compute_file_content_digest(sp);
        if (d.empty()) {
            uncertain = true;
            role_sidecars.emplace_back(classify_role(sp), next_uncertain_nonce());
        } else {
            role_sidecars.emplace_back(classify_role(sp), d);
        }
    }
    std::sort(role_sidecars.begin(), role_sidecars.end());

    // Unambiguous length-delimited canonical encoding: <klen>:<key>=<vlen>:<val>\n
    std::ostringstream canonical;
    auto put_field = [&](const std::string &k, const std::string &v) {
        canonical << k.size() << ":" << k << "=" << v.size() << ":" << v << "\n";
    };
    put_field("schema", "v" + std::to_string(in.schema_version ? in.schema_version : 2u));
    put_field("engine", in.engine_version);
    put_field("build", in.build_id);
    put_field("pack_build", in.pack_build_id);
    put_field("model_rev", in.model_revision);
    put_field("model", model_dig);
    put_field("sidecar_count", std::to_string(role_sidecars.size()));
    for (size_t i = 0; i < role_sidecars.size(); ++i) {
        put_field("sc_role_" + std::to_string(i), role_sidecars[i].first);
        put_field("sc_dig_" + std::to_string(i), role_sidecars[i].second);
    }
    put_field("tokenizer", in.tokenizer_digest);
    put_field("workload", in.workload_digest);
    put_field("backend", be_low);
    put_field("host_gpu", host_gpu);
    put_field("host_driver", host_driver);
    put_field("split", in.split_spec);
    put_field("transport", in.transport);
    put_field("kv_format", in.kv_format);
    put_field("kv_resident", std::to_string(in.kv_resident));
    put_field("kv_prefetch", in.kv_prefetch ? "1" : "0");
    put_field("kv_host_dma", in.kv_host_dma ? "1" : "0");
    put_field("kv_host_register", in.kv_host_register ? "1" : "0");
    put_field("context_length", std::to_string(static_cast<long long>(in.context_length)));
    put_field("threads", std::to_string(in.threads));
    put_field("parallel", std::to_string(in.parallel));
    put_field("policy", in.policy);

    const std::string payload = canonical.str();
    const std::string digest = q4::check::sha256_hex(payload.data(), payload.size());
    if (uncertain_out) *uncertain_out = uncertain;
    std::string key = "v" + std::to_string(in.schema_version ? in.schema_version : 2u) + ":" + digest.substr(0, 32);
    if (uncertain) {
        key += ":uncertain:" + next_uncertain_nonce();
    }
    return key;
}

namespace {
std::string normalize_kv_token(std::string s) {
    s = to_lower_ascii(trim_ascii(s));
    if (s == "fp16") return "f16";
    if (s == "fp32") return "f32";
    if (s == "int8" || s == "q8_0") return "q8";
    if (s == "q4") return "q4_0";
    if (s == "fp8_e4m3") return "fp8";
    if (s == "mla_fp4" || s == "mlafp4") return "nvfp4";
    return s;
}

void parse_observed_kv_type(const std::string &raw,
                            std::string &k_out,
                            std::string &v_out,
                            int32_t &tail_out) {
    k_out.clear();
    v_out.clear();
    tail_out = 0;
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s.empty()) return;
    std::string head = s;
    const size_t colon = s.find(':');
    if (colon != std::string::npos) {
        head = s.substr(0, colon);
        size_t pos = colon + 1u;
        while (pos < s.size()) {
            const size_t nxt = s.find(':', pos);
            const std::string part = s.substr(pos, nxt == std::string::npos ? std::string::npos : nxt - pos);
            if (starts_with(part, "tail") && part.size() > 4u) {
                char *end = nullptr;
                const long val = std::strtol(part.c_str() + 4, &end, 10);
                if (end && *end == '\0' && val >= 0) {
                    tail_out = static_cast<int32_t>(val);
                }
            }
            if (nxt == std::string::npos) break;
            pos = nxt + 1u;
        }
    }
    const size_t slash = head.find('/');
    if (slash != std::string::npos) {
        k_out = normalize_kv_token(head.substr(0, slash));
        v_out = normalize_kv_token(head.substr(slash + 1u));
    } else if (head == "k8v4") {
        k_out = "q8";
        v_out = "q4_0";
    } else {
        k_out = normalize_kv_token(head);
        v_out = k_out;
    }
}
}  // namespace

namespace {
int32_t parse_ubatch_from_description(const std::string &desc) {
    auto parse_pos_after = [&](const std::string &tag) -> int32_t {
        const size_t pos = desc.find(tag);
        if (pos == std::string::npos) return 0;
        size_t i = pos + tag.size();
        int64_t val = 0;
        size_t digits = 0;
        while (i < desc.size() && std::isdigit(static_cast<unsigned char>(desc[i]))) {
            val = val * 10 + (desc[i] - '0');
            if (val > 1000000) return 0;
            ++i;
            ++digits;
        }
        if (digits == 0 || val <= 0) return 0;
        if (i < desc.size() && std::isalnum(static_cast<unsigned char>(desc[i]))) return 0;
        return static_cast<int32_t>(val);
    };
    if (const int32_t v = parse_pos_after("micro-batches of "); v > 0) return v;
    if (const int32_t v = parse_pos_after("ubatch="); v > 0) return v;
    // R8-P1-02: Also extract effective chunk reported by q4_dev_backend ("prompt chunk N (...)").
    if (const int32_t v = parse_pos_after("prompt chunk "); v > 0) return v;
    return 0;
}

int32_t parse_kv_resident_from_description(const std::string &desc) {
    const std::string tag = "kv_resident=";
    const size_t pos = desc.find(tag);
    if (pos == std::string::npos) return -1;
    size_t i = pos + tag.size();
    int64_t val = 0;
    size_t digits = 0;
    while (i < desc.size() && std::isdigit(static_cast<unsigned char>(desc[i]))) {
        val = val * 10 + (desc[i] - '0');
        if (val > INT32_MAX) return -1;
        ++i;
        ++digits;
    }
    return (digits > 0) ? static_cast<int32_t>(val) : -1;
}

// P1-04: Parse per-device backend kinds from real multi-GPU backend descriptions (e.g. q4_dev_backend
// "[0] NVIDIA ... (sm_70, 80 SMs...) ..., [1] Intel ... (bmg_g21, 20 Xe...) ...") WITHOUT assuming
// positional cuda/sycl ordering when per-entry evidence is absent!
std::vector<std::string> parse_mixed_entry_backends_from_description(const std::string &desc, size_t count) {
    std::vector<std::string> kinds(count);
    if (desc.empty() || count == 0u) return kinds;
    const std::string low = to_lower_ascii(desc);
    for (size_t idx = 0; idx < count; ++idx) {
        const std::string tok = "[" + std::to_string(idx) + "]";
        const size_t p0 = low.find(tok);
        if (p0 == std::string::npos) continue;
        size_t p1 = low.size();
        const std::string nxt = "[" + std::to_string(idx + 1u) + "]";
        const size_t pn = low.find(nxt, p0 + tok.size());
        if (pn != std::string::npos) p1 = pn;
        const std::string seg = low.substr(p0, p1 - p0);
        const bool is_cuda = (seg.find("sm_") != std::string::npos ||
                              seg.find(" sms") != std::string::npos ||
                              seg.find("cuda:") != std::string::npos ||
                              seg.find("(cuda") != std::string::npos);
        const bool is_sycl = (seg.find(" xe") != std::string::npos ||
                              seg.find(" eus") != std::string::npos ||
                              seg.find(" xves") != std::string::npos ||
                              seg.find("bmg_") != std::string::npos ||
                              seg.find("sycl:") != std::string::npos ||
                              seg.find("(sycl") != std::string::npos);
        const bool is_hip = (seg.find("gfx") != std::string::npos ||
                             seg.find(" cus") != std::string::npos ||
                             seg.find("hip:") != std::string::npos ||
                             seg.find("(hip") != std::string::npos);
        const int matched = (is_cuda ? 1 : 0) + (is_sycl ? 1 : 0) + (is_hip ? 1 : 0);
        if (matched == 1) {
            if (is_cuda) kinds[idx] = "cuda";
            else if (is_sycl) kinds[idx] = "sycl";
            else kinds[idx] = "hip";
        }
    }
    return kinds;
}

void parse_module_split_summary_fields(const std::string &summary,
                                       std::vector<int> &ordinals_out,
                                       std::vector<int> &layer_counts_out,
                                       std::string &parse_err_out) {
    ordinals_out.clear();
    layer_counts_out.clear();
    parse_err_out.clear();
    if (summary.empty()) return;

    auto parse_u16_strict = [](const std::string &tok, int &out) -> bool {
        const std::string s = trim_ascii(tok);
        if (s.empty()) return false;
        int64_t val = 0;
        for (char ch : s) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
            val = val * 10 + (ch - '0');
            if (val > 65535) return false;
        }
        out = static_cast<int>(val);
        return true;
    };

    // 1. P1-04: Parse production bracketed `devs=[0,1,...]` (from multi_gpu_plan::format_tp_split_summary)
    //    as well as unbracketed `devs=0,1,...`, requiring complete integer entries and closing ']'.
    bool has_devs = false;
    std::vector<int> devs_ords;
    const size_t dp = summary.find("devs=");
    if (dp != std::string::npos) {
        has_devs = true;
        const size_t i = dp + 5u;
        std::string devs_body;
        if (i < summary.size() && summary[i] == '[') {
            const size_t rb = summary.find(']', i + 1u);
            if (rb == std::string::npos) {
                parse_err_out = "unterminated bracketed devs=[...] list in module summary";
                return;
            }
            devs_body = summary.substr(i + 1u, rb - (i + 1u));
        } else {
            size_t end = i;
            while (end < summary.size() &&
                   !std::isspace(static_cast<unsigned char>(summary[end])) &&
                   summary[end] != ']') {
                ++end;
            }
            devs_body = summary.substr(i, end - i);
        }
        if (trim_ascii(devs_body).empty()) {
            parse_err_out = "empty devs= list in module summary";
            return;
        }
        size_t pos = 0;
        while (true) {
            const size_t comma = devs_body.find(',', pos);
            const std::string item = (comma == std::string::npos)
                                         ? devs_body.substr(pos)
                                         : devs_body.substr(pos, comma - pos);
            int ord = 0;
            if (!parse_u16_strict(item, ord)) {
                parse_err_out = "malformed or incomplete entry in devs= list: '" + item + "'";
                return;
            }
            devs_ords.push_back(ord);
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
    }

    // 2. Parse `split=[...]` (requiring balanced outer `[...]` and complete `gpu<d>:<N>L` entries,
    //    respecting parenthesized budget text like `(1.0GiB/16.0GiB,900GB/s)`, structured
    //    `hy4-expert-helper(lead=gpu<d>[<N>L ...],helper=gpu<d>[...])`, and nested-bracket
    //    `lead-helper[head=...](lead=gpu<d>:<N>L[...], helper=gpu<d>:<N>L[...])`), or standalone `gpu<d>:<N>L`.
    std::vector<int> split_ords;
    std::vector<int> split_cnts;
    bool hy4_expert_helper_split = false;
    std::vector<int> hy4_eh_ords;
    bool lead_helper_split = false;
    bool lead_helper_has_tp = false;
    std::vector<int> lh_ords;
    const size_t sp = summary.find("split=[");
    if (sp != std::string::npos) {
        int outer_bdepth = 0;
        size_t rb = std::string::npos;
        for (size_t k = sp + 6u; k < summary.size(); ++k) {
            if (summary[k] == '[') {
                ++outer_bdepth;
            } else if (summary[k] == ']') {
                --outer_bdepth;
                if (outer_bdepth == 0) {
                    rb = k;
                    break;
                }
            }
        }
        if (rb == std::string::npos) {
            parse_err_out = "unterminated split=[...] list in module summary";
            return;
        }
        const std::string split_body = summary.substr(sp + 7u, rb - (sp + 7u));
        if (trim_ascii(split_body).empty()) {
            parse_err_out = "empty split=[...] list in module summary";
            return;
        }
        std::vector<std::string> items;
        int pdepth = 0;
        int bdepth = 0;
        size_t seg_start = 0;
        for (size_t k = 0; k < split_body.size(); ++k) {
            if (split_body[k] == '(') {
                ++pdepth;
            } else if (split_body[k] == ')') {
                --pdepth;
                if (pdepth < 0) {
                    parse_err_out = "unbalanced parentheses in split=[...] list";
                    return;
                }
            } else if (split_body[k] == '[') {
                ++bdepth;
            } else if (split_body[k] == ']') {
                --bdepth;
                if (bdepth < 0) {
                    parse_err_out = "unbalanced brackets in split=[...] list";
                    return;
                }
            } else if (split_body[k] == ',' && pdepth == 0 && bdepth == 0) {
                items.push_back(split_body.substr(seg_start, k - seg_start));
                seg_start = k + 1u;
            }
        }
        if (pdepth != 0) {
            parse_err_out = "unbalanced parentheses in split=[...] list";
            return;
        }
        if (bdepth != 0) {
            parse_err_out = "unbalanced brackets in split=[...] list";
            return;
        }
        items.push_back(split_body.substr(seg_start));
        auto try_parse_hy4_expert_helper = [&](const std::string &item) -> bool {
            const std::string prefix = "hy4-expert-helper(";
            if (!starts_with(item, prefix) || item.back() != ')') return false;
            const std::string inner = item.substr(prefix.size(), item.size() - prefix.size() - 1u);
            // Split top-level comma fields inside hy4-expert-helper(...) respecting nested brackets.
            std::vector<std::string> parts;
            int nb = 0;
            size_t ps = 0;
            for (size_t k = 0; k < inner.size(); ++k) {
                if (inner[k] == '[') ++nb;
                else if (inner[k] == ']') {
                    --nb;
                    if (nb < 0) return false;
                } else if (inner[k] == ',' && nb == 0) {
                    parts.push_back(trim_ascii(inner.substr(ps, k - ps)));
                    ps = k + 1u;
                }
            }
            if (nb != 0) return false;
            parts.push_back(trim_ascii(inner.substr(ps)));
            if (parts.size() != 2u || !starts_with(parts[0], "lead=gpu") || !starts_with(parts[1], "helper=gpu")) {
                return false;
            }
            auto parse_role_gpu = [](const std::string &s, size_t off, int &ord_out, bool require_layers) -> bool {
                size_t i = off;
                int64_t ord = 0;
                size_t odig = 0;
                while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                    ord = ord * 10 + (s[i] - '0');
                    if (ord > 65535) break;
                    ++i;
                    ++odig;
                }
                if (odig == 0 || ord > 65535 || i >= s.size() || s[i] != '[' || s.back() != ']') return false;
                if (require_layers) {
                    ++i;
                    int64_t lc = 0;
                    size_t ldig = 0;
                    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                        lc = lc * 10 + (s[i] - '0');
                        if (lc > 65535) break;
                        ++i;
                        ++ldig;
                    }
                    if (ldig == 0 || lc <= 0 || lc > 65535 || i >= s.size() || (s[i] != 'L' && s[i] != 'l')) {
                        return false;
                    }
                }
                ord_out = static_cast<int>(ord);
                return true;
            };
            int lead_ord = -1, helper_ord = -1;
            if (!parse_role_gpu(parts[0], 8u, lead_ord, true) ||
                !parse_role_gpu(parts[1], 10u, helper_ord, false) ||
                lead_ord == helper_ord) {
                return false;
            }
            hy4_eh_ords = {lead_ord, helper_ord};
            return true;
        };
        std::string lh_parse_err;
        auto try_parse_lead_helper = [&](const std::string &item) -> bool {
            const std::string prefix = "lead-helper[";
            if (!starts_with(item, prefix) || item.back() != ')') return false;
            auto fail_lh = [&](const std::string &msg) -> bool {
                lh_parse_err = msg;
                return false;
            };
            // Find balanced closing ']' for the metadata header `[head=...]`.
            int mh_b = 0;
            size_t mh_end = std::string::npos;
            for (size_t k = prefix.size() - 1u; k < item.size(); ++k) {
                if (item[k] == '[') ++mh_b;
                else if (item[k] == ']') {
                    --mh_b;
                    if (mh_b == 0) {
                        mh_end = k;
                        break;
                    }
                }
            }
            if (mh_end == std::string::npos || mh_end <= prefix.size() ||
                mh_end + 1u >= item.size() || item[mh_end + 1u] != '(') {
                return fail_lh("malformed lead-helper[...] placement header in split=[...]");
            }

            auto parse_u16_at = [](const std::string &s, size_t &i, int &out) -> bool {
                int64_t val = 0;
                size_t dig = 0;
                while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                    val = val * 10 + (s[i] - '0');
                    if (val > 65535) return false;
                    ++i;
                    ++dig;
                }
                if (dig == 0 || val > 65535) return false;
                out = static_cast<int>(val);
                return true;
            };
            auto has_balanced_outer_parens = [](const std::string &s, size_t open_pos) -> bool {
                if (open_pos >= s.size() || s[open_pos] != '(' || s.back() != ')') return false;
                if (s.size() <= open_pos + 2u) return false;  // empty `()`
                int d = 0;
                for (size_t k = open_pos; k < s.size(); ++k) {
                    const char ch = s[k];
                    if (ch == '[' || ch == ']') return false;
                    if (ch == '(') ++d;
                    else if (ch == ')') {
                        --d;
                        if (d < 0) return false;
                        if (d == 0 && k + 1u != s.size()) return false;
                    }
                }
                return d == 0;
            };

            // Validate placement header grammar emitted by multi_gpu_plan.cpp:
            //   `head=lead` | `head=tail`
            //   optional `,ds4_rhelper_tp=<deg>(<reason>)` (deg >= 2)
            //   or `,ds4_rhelper_tp=fallback(<reason>)` / `,ds4_rhelper_tp=off`
            const std::string hdr = trim_ascii(item.substr(prefix.size(), mh_end - prefix.size()));
            if (hdr.empty()) {
                return fail_lh("empty lead-helper[...] placement header");
            }
            std::vector<std::string> hdr_toks;
            {
                int hp = 0;
                size_t hs = 0u;
                for (size_t k = 0; k < hdr.size(); ++k) {
                    const char ch = hdr[k];
                    if (ch == '[' || ch == ']') {
                        return fail_lh("unexpected nested bracket in lead-helper placement header: '" + hdr + "'");
                    }
                    if (ch == '(') ++hp;
                    else if (ch == ')') {
                        --hp;
                        if (hp < 0) {
                            return fail_lh("unbalanced parenthesis in lead-helper placement header: '" + hdr + "'");
                        }
                    } else if (ch == ',' && hp == 0) {
                        hdr_toks.push_back(trim_ascii(hdr.substr(hs, k - hs)));
                        hs = k + 1u;
                    }
                }
                if (hp != 0) {
                    return fail_lh("unclosed parenthesis in lead-helper placement header: '" + hdr + "'");
                }
                hdr_toks.push_back(trim_ascii(hdr.substr(hs)));
            }
            if (hdr_toks.empty() || hdr_toks.size() > 2u) {
                return fail_lh("invalid lead-helper placement header token count: '" + hdr + "'");
            }
            if (hdr_toks[0] != "head=lead" && hdr_toks[0] != "head=tail") {
                return fail_lh("invalid lead-helper head placement metadata: '" + hdr_toks[0] + "'");
            }
            int declared_helper_tp_deg = 0;
            bool declared_helper_tp_fallback = false;
            if (hdr_toks.size() == 2u) {
                const std::string &rh = hdr_toks[1];
                const std::string rh_prefix = "ds4_rhelper_tp=";
                if (!starts_with(rh, rh_prefix) || rh.size() <= rh_prefix.size()) {
                    return fail_lh("invalid lead-helper metadata token: '" + rh + "'");
                }
                const std::string rval = rh.substr(rh_prefix.size());
                if (std::isdigit(static_cast<unsigned char>(rval[0]))) {
                    size_t roff = 0u;
                    int deg = 0;
                    if (!parse_u16_at(rval, roff, deg) || deg < 2 || !has_balanced_outer_parens(rval, roff)) {
                        return fail_lh("invalid numeric ds4_rhelper_tp metadata: '" + rh + "'");
                    }
                    declared_helper_tp_deg = deg;
                } else if (rval == "off" || (starts_with(rval, "fallback(") && has_balanced_outer_parens(rval, 8u))) {
                    declared_helper_tp_fallback = true;
                } else {
                    return fail_lh("invalid ds4_rhelper_tp fallback metadata: '" + rh + "'");
                }
            }

            const std::string inner = item.substr(mh_end + 2u, item.size() - (mh_end + 2u) - 1u);
            if (trim_ascii(inner).empty()) return fail_lh("empty lead-helper(...) device list");

            // Split top-level comma entries inside `(...)` respecting nested `(...)` and `[...]`.
            std::vector<std::string> parts;
            int np = 0, nb = 0;
            size_t ps = 0;
            for (size_t k = 0; k < inner.size(); ++k) {
                if (inner[k] == '(') ++np;
                else if (inner[k] == ')') {
                    --np;
                    if (np < 0) return fail_lh("unbalanced ')' in lead-helper(...) body");
                } else if (inner[k] == '[') ++nb;
                else if (inner[k] == ']') {
                    --nb;
                    if (nb < 0) return fail_lh("unbalanced ']' in lead-helper(...) body");
                } else if (inner[k] == ',' && np == 0 && nb == 0) {
                    parts.push_back(trim_ascii(inner.substr(ps, k - ps)));
                    ps = k + 1u;
                }
            }
            if (np != 0 || nb != 0) return fail_lh("unclosed bracket or parenthesis in lead-helper(...) body");
            parts.push_back(trim_ascii(inner.substr(ps)));
            if (parts.empty() || !starts_with(parts[0], "lead=gpu")) {
                return fail_lh("lead-helper(...) must start with lead=gpu<N>");
            }

            auto parse_layers_and_meta = [&](const std::string &s, size_t i, int &lc_out) -> bool {
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                int lc = 0;
                if (!parse_u16_at(s, i, lc) || lc <= 0) return false;
                if (i >= s.size() || (s[i] != 'L' && s[i] != 'l')) return false;
                ++i;
                if (i < s.size()) {
                    if (s[i] != '[' || s.back() != ']') return false;
                    int d = 0;
                    for (size_t k = i; k < s.size(); ++k) {
                        if (s[k] == '[') ++d;
                        else if (s[k] == ']') {
                            --d;
                            if (d < 0) return false;
                            if (d == 0 && k + 1u != s.size()) return false;
                        }
                    }
                    if (d != 0) return false;
                }
                lc_out = lc;
                return true;
            };

            std::vector<int> parsed_ords;
            std::vector<int> parsed_cnts;
            bool saw_helper_tp = false;
            int body_helper_tp_deg = 0;
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                const std::string &pt = parts[pi];
                if ((pi == 0u && starts_with(pt, "lead=gpu")) ||
                    (pi > 0u && starts_with(pt, "helper=gpu"))) {
                    size_t off = (pi == 0u) ? 8u : 10u;
                    int ord = 0, lc = 0;
                    if (!parse_u16_at(pt, off, ord) || !parse_layers_and_meta(pt, off, lc)) {
                        return fail_lh("malformed lead/helper entry: '" + pt + "'");
                    }
                    parsed_ords.push_back(ord);
                    parsed_cnts.push_back(lc);
                } else if (pi > 0u && starts_with(pt, "helper_tp=")) {
                    size_t off = 10u;
                    int tp_deg = 0;
                    if (!parse_u16_at(pt, off, tp_deg) || tp_deg < 2) {
                        return fail_lh("invalid helper_tp degree in '" + pt + "'");
                    }
                    if (off >= pt.size() || pt[off] != '(') {
                        return fail_lh("missing helper_tp(...) device list in '" + pt + "'");
                    }
                    const size_t rp = pt.find(')', off + 1u);
                    if (rp == std::string::npos || rp <= off + 1u) {
                        return fail_lh("unclosed helper_tp(...) device list in '" + pt + "'");
                    }
                    const std::string glist = pt.substr(off + 1u, rp - (off + 1u));
                    int group_cnt = 0;
                    size_t gp = 0;
                    while (true) {
                        const size_t plus = glist.find('+', gp);
                        const std::string gtok = trim_ascii((plus == std::string::npos)
                                                                ? glist.substr(gp)
                                                                : glist.substr(gp, plus - gp));
                        if (!starts_with(gtok, "gpu")) {
                            return fail_lh("malformed helper_tp device token: '" + gtok + "'");
                        }
                        size_t go = 3u;
                        int gord = 0;
                        if (!parse_u16_at(gtok, go, gord) || go != gtok.size()) {
                            return fail_lh("malformed helper_tp device ordinal: '" + gtok + "'");
                        }
                        parsed_ords.push_back(gord);
                        ++group_cnt;
                        if (plus == std::string::npos) break;
                        gp = plus + 1u;
                    }
                    if (group_cnt != tp_deg) {
                        return fail_lh("helper_tp declared degree disagrees with device group size in '" + pt + "'");
                    }
                    int lc = 0;
                    if (!parse_layers_and_meta(pt, rp + 1u, lc)) {
                        return fail_lh("malformed helper_tp layer metadata in '" + pt + "'");
                    }
                    if (saw_helper_tp && body_helper_tp_deg != tp_deg) {
                        return fail_lh("conflicting helper_tp degrees in lead-helper(...) body");
                    }
                    parsed_cnts.push_back(lc);
                    saw_helper_tp = true;
                    body_helper_tp_deg = tp_deg;
                } else {
                    return fail_lh("unrecognized lead-helper(...) entry: '" + pt + "'");
                }
            }
            // Cross-check declared placement header metadata against parsed helper_tp group.
            if (declared_helper_tp_deg > 0) {
                if (!saw_helper_tp || body_helper_tp_deg != declared_helper_tp_deg) {
                    return fail_lh("lead-helper header ds4_rhelper_tp=" + std::to_string(declared_helper_tp_deg) +
                                   " disagrees with helper_tp group size");
                }
            } else if (declared_helper_tp_fallback && saw_helper_tp) {
                return fail_lh("lead-helper header declares ds4_rhelper_tp fallback while body contains helper_tp");
            }
            // Reject duplicate device ordinals across lead and helpers.
            std::vector<int> uniq = parsed_ords;
            std::sort(uniq.begin(), uniq.end());
            if (std::adjacent_find(uniq.begin(), uniq.end()) != uniq.end()) {
                return fail_lh("duplicate device ordinal in lead-helper(...) split");
            }

            lh_ords            = std::move(parsed_ords);
            split_cnts         = std::move(parsed_cnts);
            lead_helper_has_tp = saw_helper_tp;
            return true;
        };
        if (items.size() == 1u && try_parse_hy4_expert_helper(trim_ascii(items[0]))) {
            hy4_expert_helper_split = true;
        } else if (items.size() == 1u && try_parse_lead_helper(trim_ascii(items[0]))) {
            lead_helper_split = true;
        } else if (!lh_parse_err.empty()) {
            parse_err_out = lh_parse_err;
            return;
        } else {
        for (const std::string &raw_item : items) {
            const std::string item = trim_ascii(raw_item);
            if (item.size() < 6u || item.compare(0, 3, "gpu") != 0) {
                parse_err_out = "malformed split=[...] entry: '" + item + "'";
                return;
            }
            size_t i = 3u;
            int64_t ord = 0;
            size_t odig = 0;
            while (i < item.size() && std::isdigit(static_cast<unsigned char>(item[i]))) {
                ord = ord * 10 + (item[i] - '0');
                if (ord > 65535) break;
                ++i;
                ++odig;
            }
            if (odig == 0 || ord > 65535 || i >= item.size() || item[i] != ':') {
                parse_err_out = "malformed device ordinal in split=[...] entry: '" + item + "'";
                return;
            }
            ++i;
            int64_t lc = 0;
            size_t ldig = 0;
            while (i < item.size() && std::isdigit(static_cast<unsigned char>(item[i]))) {
                lc = lc * 10 + (item[i] - '0');
                if (lc > 65535) break;
                ++i;
                ++ldig;
            }
            if (ldig == 0 || lc <= 0 || lc > 65535 || i >= item.size() ||
                (item[i] != 'L' && item[i] != 'l')) {
                parse_err_out = "malformed layer count in split=[...] entry: '" + item + "'";
                return;
            }
            ++i;
            if (i < item.size() && item[i] != '(') {
                parse_err_out = "unexpected trailing text in split=[...] entry: '" + item + "'";
                return;
            }
            split_ords.push_back(static_cast<int>(ord));
            split_cnts.push_back(static_cast<int>(lc));
        }
        }
    } else {
        size_t pos = 0;
        while ((pos = summary.find("gpu", pos)) != std::string::npos) {
            if (pos > 0 && (std::isalnum(static_cast<unsigned char>(summary[pos - 1u])) ||
                            summary[pos - 1u] == '=' || summary[pos - 1u] == '_')) {
                pos += 3u;
                continue;
            }
            size_t i = pos + 3u;
            int64_t ord = 0;
            size_t odig = 0;
            while (i < summary.size() && std::isdigit(static_cast<unsigned char>(summary[i]))) {
                ord = ord * 10 + (summary[i] - '0');
                if (ord > 65535) break;
                ++i;
                ++odig;
            }
            if (odig > 0 && ord <= 65535 && i < summary.size() && summary[i] == ':') {
                ++i;
                int64_t lc = 0;
                size_t ldig = 0;
                while (i < summary.size() && std::isdigit(static_cast<unsigned char>(summary[i]))) {
                    lc = lc * 10 + (summary[i] - '0');
                    if (lc > 65535) break;
                    ++i;
                    ++ldig;
                }
                if (ldig > 0 && lc > 0 && lc <= 65535 && i < summary.size() &&
                    (summary[i] == 'L' || summary[i] == 'l')) {
                    split_ords.push_back(static_cast<int>(ord));
                    split_cnts.push_back(static_cast<int>(lc));
                }
            }
            pos += 3u;
        }
    }

    // 3. P1-04: Require exact ordered agreement between `devs=[...]` and `split=[gpu<d>:<N>L,...]`,
    //    and device-set agreement for `hy4-expert-helper(lead=gpu<d>[...],helper=gpu<d>[...])`.
    //    In hy4-expert-helper mode, `devs=[lead]` may list only the lead trunk GPU while
    //    `split=[hy4-expert-helper(lead=gpu<L>[...],helper=gpu<H>[...])]` declares both lead and helper.
    //    For non-contiguous physical device lists (e.g. `--gpus 0,3` -> `devs=[0,3]`), module split
    //    strings may report 0-based logical ordinals `[0..N-1]` relative to `devs=[...]`; reconcile
    //    those through `devs_ords` while still rejecting count mismatches, order mismatches, and
    //    genuine physical-ordinal mismatches (#2498).
    auto is_logical_perm_of = [](const std::vector<int> &ords, size_t n) -> bool {
        if (ords.size() != n || n == 0u) return false;
        std::vector<int> s = ords;
        std::sort(s.begin(), s.end());
        for (size_t i = 0; i < n; ++i) {
            if (s[i] != static_cast<int>(i)) return false;
        }
        return true;
    };
    auto is_logical_seq_of = [](const std::vector<int> &ords, size_t n) -> bool {
        if (ords.size() != n || n == 0u) return false;
        for (size_t i = 0; i < n; ++i) {
            if (ords[i] != static_cast<int>(i)) return false;
        }
        return true;
    };
    const bool devs_is_contiguous_0based = is_logical_perm_of(devs_ords, devs_ords.size());
    bool hy4_eh_lead_only_devs = false;
    if (hy4_expert_helper_split) {
        if (has_devs) {
            std::vector<int> s_devs = devs_ords;
            std::vector<int> s_eh   = hy4_eh_ords;
            std::sort(s_devs.begin(), s_devs.end());
            std::sort(s_eh.begin(), s_eh.end());
            if (s_devs != s_eh) {
                if (!devs_is_contiguous_0based && is_logical_perm_of(hy4_eh_ords, devs_ords.size())) {
                    // 0-based logical [0..N-1] ordinals reconcile through non-contiguous devs_ords.
                } else if (devs_ords.size() == 1u && !hy4_eh_ords.empty() && devs_ords[0] == hy4_eh_ords[0]) {
                    hy4_eh_lead_only_devs = true;
                } else {
                    parse_err_out = "module summary devs=[...] disagrees with hy4-expert-helper device list";
                    return;
                }
            }
        }
    }
    if (lead_helper_split) {
        if (has_devs) {
            std::vector<int> s_devs = devs_ords;
            std::vector<int> s_lh   = lh_ords;
            std::sort(s_devs.begin(), s_devs.end());
            std::sort(s_lh.begin(), s_lh.end());
            if (s_devs != s_lh) {
                if (!devs_is_contiguous_0based && is_logical_perm_of(lh_ords, devs_ords.size())) {
                    // 0-based logical [0..N-1] ordinals reconcile through non-contiguous devs_ords.
                } else {
                    parse_err_out = "module summary devs=[...] disagrees with lead-helper device list";
                    return;
                }
            }
        }
    }
    if (has_devs && !split_ords.empty()) {
        const bool direct_match = (devs_ords.size() == split_ords.size() && devs_ords == split_ords);
        const bool logical_match =
            (!devs_is_contiguous_0based && is_logical_seq_of(split_ords, devs_ords.size()));
        if (!direct_match && !logical_match) {
            parse_err_out = "module summary devs=[...] order disagrees with split=[gpu<d>:<N>L,...] device list";
            return;
        }
    }
    if (!split_cnts.empty()) {
        layer_counts_out = std::move(split_cnts);
    }
    if (hy4_expert_helper_split && (!has_devs || hy4_eh_lead_only_devs)) {
        std::sort(hy4_eh_ords.begin(), hy4_eh_ords.end());
        ordinals_out = std::move(hy4_eh_ords);
    } else if (lead_helper_split && !has_devs) {
        ordinals_out = std::move(lh_ords);
    } else if (has_devs) {
        ordinals_out = std::move(devs_ords);
    } else if (!split_ords.empty()) {
        ordinals_out = std::move(split_ords);
    }
    (void) lead_helper_has_tp;
}

void parse_module_backend_description(const std::string &desc,
                                      const std::string &backend_lower,
                                      int32_t gpus,
                                      std::vector<int> &ordinals_out,
                                      std::string &dev_name_out,
                                      std::string &split_out,
                                      std::vector<int> &layer_counts_out,
                                      std::string &parse_err_out) {
    ordinals_out.clear();
    dev_name_out.clear();
    split_out.clear();
    layer_counts_out.clear();
    parse_err_out.clear();
    // Single-GPU module_backend.cpp format:
    //   "module <id> (<arch>, <L> layers) on <backend>:<dev_idx> (<dev_name>)"
    const std::string single_tok = " on " + backend_lower + ":";
    const size_t sp = desc.find(single_tok);
    if (sp != std::string::npos) {
        size_t i = sp + single_tok.size();
        int64_t idx = 0;
        size_t digits = 0;
        while (i < desc.size() && std::isdigit(static_cast<unsigned char>(desc[i]))) {
            idx = idx * 10 + (desc[i] - '0');
            if (idx > 65535) break;
            ++i;
            ++digits;
        }
        if (digits > 0 && idx <= 65535) {
            ordinals_out.push_back(static_cast<int>(idx));
        }
        // P1-04: Track balanced parentheses so device names containing nested parentheses
        // (e.g. "Gorgon Halo (192 GB unified)") are NEVER truncated at the first ')'.
        const size_t lp = desc.find(" (", i);
        if (lp != std::string::npos) {
            int depth = 0;
            size_t rp = std::string::npos;
            for (size_t k = lp + 1u; k < desc.size(); ++k) {
                if (desc[k] == '(') {
                    ++depth;
                } else if (desc[k] == ')') {
                    --depth;
                    if (depth == 0) {
                        rp = k;
                        break;
                    }
                }
            }
            if (rp != std::string::npos && rp > lp + 2u) {
                dev_name_out = trim_ascii(desc.substr(lp + 2u, rp - (lp + 2u)));
            }
        }
        return;
    }
    // Multi-GPU module_backend.cpp format:
    //   "module <id> (<arch>, <L> layers) on <N> <backend> GPUs [<split_summary> exec=<mode>]"
    // Track balanced brackets because <split_summary> itself contains `devs=[...]` and `split=[...]`.
    if (gpus > 1) {
        const size_t lb = desc.find('[');
        if (lb != std::string::npos) {
            int depth = 0;
            size_t rb = std::string::npos;
            for (size_t k = lb; k < desc.size(); ++k) {
                if (desc[k] == '[') {
                    ++depth;
                } else if (desc[k] == ']') {
                    --depth;
                    if (depth == 0) {
                        rb = k;
                        break;
                    }
                }
            }
            if (rb != std::string::npos && rb > lb + 1u) {
                split_out = trim_ascii(desc.substr(lb + 1u, rb - lb - 1u));
                parse_module_split_summary_fields(split_out, ordinals_out, layer_counts_out, parse_err_out);
            } else {
                parse_err_out = "unbalanced brackets in module backend description";
            }
        }
    }
}
}  // namespace

std::string compute_verified_saved_state_identity(const q4::h3::verified_shard_set &verified,
                                                  bool include_mtp,
                                                  uint64_t *total_bytes_out,
                                                  bool portable_fallback) {
    if (total_bytes_out) *total_bytes_out = 0u;
    if (!verified.ok || verified.members.empty()) return "0";
    std::vector<const q4::h3::verified_shard_member *> picked;
    picked.reserve(verified.members.size());
    // P1-01: Include verified runtime configuration & state-affecting metadata (e.g. config.json
    // consumed by EXL3/FITQ) with role and stable member identity in the versioned saved-state key!
    for (const auto &m : verified.members) {
        if (m.role == "model" || m.role == "ple" || m.role == "engram" ||
            m.role == "metadata" || (include_mtp && m.role == "mtp")) {
            picked.push_back(&m);
        }
    }
    std::sort(picked.begin(), picked.end(),
              [](const q4::h3::verified_shard_member *a, const q4::h3::verified_shard_member *b) {
                  auto rank = [](const std::string &r) -> int {
                      if (r == "model") return 0;
                      if (r == "ple" || r == "engram") return 1;
                      if (r == "mtp") return 2;
                      if (r == "metadata") return 3;
                      return 4;
                  };
                  const int ra = rank(a->role), rb = rank(b->role);
                  if (ra != rb) return ra < rb;
                  if (a->shard_ordinal != b->shard_ordinal) return a->shard_ordinal < b->shard_ordinal;
                  return a->rel_path < b->rel_path;
              });
    if (picked.empty()) return "0";
    std::string blob = "saved-state-v3\n";
    uint64_t sum_bytes = 0u;
    for (const auto *m : picked) {
        sum_bytes += m->size;
        blob += std::to_string(m->role.size()) + ":" + m->role + "|" +
                std::to_string(m->rel_path.size()) + ":" + m->rel_path + "|" +
                std::to_string(m->shard_ordinal) + "/" + std::to_string(m->shard_count) + "|" +
                std::to_string(m->size) + "|" + verified_member_fingerprint(*m, portable_fallback) + "\n";
    }
    if (total_bytes_out) *total_bytes_out = sum_bytes;
    return q4::check::sha256_hex(blob.data(), blob.size());
}

std::string compute_verified_projector_identity(const q4::h3::verified_shard_set &verified,
                                                bool portable_fallback) {
    if (!verified.ok || verified.members.empty()) return "none";
    std::vector<const q4::h3::verified_shard_member *> projs;
    for (const auto &m : verified.members) {
        if (m.role == "mmproj") projs.push_back(&m);
    }
    if (projs.empty()) return "none";
    std::sort(projs.begin(), projs.end(),
              [](const q4::h3::verified_shard_member *a, const q4::h3::verified_shard_member *b) {
                  return a->rel_path < b->rel_path;
              });
    std::string blob = "projector-v2\n";
    uint64_t sum_bytes = 0u;
    for (const auto *m : projs) {
        sum_bytes += m->size;
        blob += std::to_string(m->size) + "|" + verified_member_fingerprint(*m, portable_fallback) + "\n";
    }
    return "mmproj|" + std::to_string(static_cast<unsigned long long>(sum_bytes)) + "|" +
           q4::check::sha256_hex(blob.data(), blob.size());
}

EffectiveExecutionPlan extract_observed_execution_plan(const q4::backend_info &bi,
                                                       const std::string &live_runtime,
                                                       int32_t observed_kv_resident,
                                                       int32_t observed_prefill_ubatch,
                                                       bool allow_unpopulated_module_vram,
                                                       const std::string &observed_module_split_summary) {
    EffectiveExecutionPlan obs;
    obs.backend        = to_lower_ascii(trim_ascii(bi.name));
    obs.gpu_count      = bi.gpus;
    obs.n_ctx          = bi.n_ctx;
    obs.batch_seq_max  = bi.n_seq_max;
    obs.loaded_runtime = trim_ascii(live_runtime);

    // P1-04: Prefer backend-observed values from description/telemetry; preserve explicit unknown
    // (-1 for kv_resident, 0 for prefill_ubatch) when unavailable rather than fabricating echoed options!
    const int32_t desc_ubatch = parse_ubatch_from_description(bi.description);
    obs.prefill_ubatch        = desc_ubatch > 0 ? desc_ubatch : (observed_prefill_ubatch > 0 ? observed_prefill_ubatch : 0);
    const int32_t desc_kv_res = parse_kv_resident_from_description(bi.description);
    obs.kv_resident           = desc_kv_res >= 0 ? desc_kv_res : observed_kv_resident;
    parse_observed_kv_type(bi.kv_type, obs.kv_k_type, obs.kv_v_type, obs.kv_tail_tokens);

    const std::vector<std::string> mixed_kinds =
        (obs.backend == "cuda+sycl") ? parse_mixed_entry_backends_from_description(bi.description, bi.vram.size())
                                     : std::vector<std::string>{};

    bool any_kv_vram = false;
    bool any_kv_ram  = false;
    for (size_t vi = 0; vi < bi.vram.size(); ++vi) {
        const auto &v = bi.vram[vi];
        CalibrationDeviceIdentity d;
        d.index = v.dev;
        // P1-04: For mixed cuda+sycl, NEVER assume positional cuda/sycl ordering when per-entry
        // kinds are absent from backend evidence (leave d.backend empty so reconciliation fails closed!).
        if (obs.backend == "cuda+sycl") {
            d.backend = (vi < mixed_kinds.size()) ? mixed_kinds[vi] : std::string();
        } else {
            d.backend = obs.backend;
        }
        d.physical_id = (v.pci == "-") ? std::string() : trim_ascii(v.pci);
        d.mem_total   = v.total;
        d.integrated  = v.integrated;
        obs.devices.push_back(std::move(d));
        if (v.layer_b > v.layer_a) {
            obs.layer_counts.push_back(v.layer_b - v.layer_a);
        }
        if (v.kv > 0u) any_kv_vram = true;
        if (v.kv_ram > 0u) {
            any_kv_ram = true;
            obs.kv_ram_spill_observed = true;
        }
    }
    // Infer full VRAM residency (0) ONLY when GPU VRAM telemetry positively reports VRAM KV with zero spill.
    if (obs.kv_resident < 0 && obs.backend != "cpu" && !bi.vram.empty() && any_kv_vram && !any_kv_ram) {
        obs.kv_resident = 0;
    }

    if (allow_unpopulated_module_vram && obs.devices.empty() && obs.gpu_count > 0 && obs.backend != "cpu" &&
        bi.description.rfind("module ", 0) == 0) {
        obs.unpopulated_vram_module_backend = true;
        std::vector<int> parsed_split_layers;
        parse_module_backend_description(bi.description, obs.backend, obs.gpu_count,
                                         obs.module_observed_ordinals, obs.module_observed_device_name,
                                         obs.module_split_summary, parsed_split_layers,
                                         obs.module_split_parse_error);
        if (!observed_module_split_summary.empty()) {
            obs.module_split_summary = trim_ascii(observed_module_split_summary);
            std::vector<int> ov_ords, ov_layers;
            std::string ov_err;
            parse_module_split_summary_fields(obs.module_split_summary, ov_ords, ov_layers, ov_err);
            obs.module_split_parse_error = ov_err;
            if (!ov_err.empty()) {
                obs.module_observed_ordinals.clear();
                parsed_split_layers.clear();
            } else {
                if (!ov_ords.empty()) obs.module_observed_ordinals = std::move(ov_ords);
                if (!ov_layers.empty()) parsed_split_layers = std::move(ov_layers);
            }
        }
        if (!parsed_split_layers.empty()) {
            obs.layer_counts = std::move(parsed_split_layers);
        }
    }
    return obs;
}

PlanReconcileOutcome reconcile_execution_plans_ex(const EffectiveExecutionPlan &planned,
                                                const EffectiveExecutionPlan &observed,
                                                std::string &why_out) {
    why_out.clear();
    bool has_missing_evidence = false;
    std::string missing_why;
    auto note_missing = [&](const std::string &w) {
        if (!has_missing_evidence) {
            has_missing_evidence = true;
            missing_why = w;
        }
    };

    const std::string p_be = to_lower_ascii(trim_ascii(planned.backend));
    const std::string o_be = to_lower_ascii(trim_ascii(observed.backend));

    if (p_be.empty() || o_be.empty()) {
        why_out = "missing planned or observed backend name";
        return PlanReconcileOutcome::mismatch;
    }
    if (p_be != "cpu" && o_be == "cpu") {
        why_out = "requested GPU backend '" + p_be + "' fell back to CPU";
        return PlanReconcileOutcome::mismatch;
    }
    if (p_be == "cpu" && o_be != "cpu") {
        why_out = "requested CPU backend but observed '" + o_be + "'";
        return PlanReconcileOutcome::mismatch;
    }
    // P1-04: Validate exact backend kind for ALL non-CPU backends including mixed `cuda+sycl`!
    if (p_be != "cpu" && o_be != p_be) {
        why_out = "planned backend '" + p_be + "' disagrees with observed '" + o_be + "'";
        return PlanReconcileOutcome::mismatch;
    }
    if (planned.n_ctx > 0) {
        if (observed.n_ctx <= 0 || observed.n_ctx != planned.n_ctx) {
            why_out = "observed context (" + std::to_string(observed.n_ctx) +
                      ") != planned context (" + std::to_string(planned.n_ctx) + ")";
            return PlanReconcileOutcome::mismatch;
        }
    }
    if (planned.batch_seq_max > 0) {
        if (observed.batch_seq_max <= 0 || observed.batch_seq_max != planned.batch_seq_max) {
            why_out = "observed batch/seq slots (" + std::to_string(observed.batch_seq_max) +
                      ") != planned (" + std::to_string(planned.batch_seq_max) + ")";
            return PlanReconcileOutcome::mismatch;
        }
    }
    // P1-04 / R8-P1-02: Reconcile observed prefill microbatch (n_ubatch) when reported, and track
    // missing telemetry separately from an observed contradiction so exact cache reuse still fails
    // closed while explicit uncached serve choices are not discarded when a GPU omits ubatch text!
    if (planned.prefill_ubatch > 0) {
        if (observed.prefill_ubatch > 0 && observed.prefill_ubatch != planned.prefill_ubatch) {
            why_out = "observed prefill microbatch (" + std::to_string(observed.prefill_ubatch) +
                      ") != planned (" + std::to_string(planned.prefill_ubatch) + ")";
            return PlanReconcileOutcome::mismatch;
        }
        if (observed.prefill_ubatch <= 0) {
            note_missing("observed prefill microbatch (0) unavailable for planned (" +
                         std::to_string(planned.prefill_ubatch) + ")");
        }
    }

    if (p_be != "cpu") {
        // R6-P0-02: Require positive planned.gpu_count == planned.devices.size() BEFORE indexing planned.devices!
        if (planned.gpu_count <= 0) {
            why_out = "planned GPU count must be positive for GPU backend '" + p_be + "'";
            return PlanReconcileOutcome::mismatch;
        }
        const size_t expected_devs = static_cast<size_t>(planned.gpu_count);
        if (planned.devices.size() != expected_devs) {
            why_out = "planned GPU count (" + std::to_string(planned.gpu_count) +
                      ") disagrees with planned device identity list size (" +
                      std::to_string(planned.devices.size()) + ")";
            return PlanReconcileOutcome::mismatch;
        }
        if (p_be == "cuda+sycl") {
            if (expected_devs != 2u ||
                to_lower_ascii(planned.devices[0].backend) != "cuda" ||
                to_lower_ascii(planned.devices[1].backend) != "sycl") {
                why_out = "mixed cuda+sycl plan must list exactly two ordered devices (cuda then sycl)";
                return PlanReconcileOutcome::mismatch;
            }
        }
        // P1-04: Missing reported GPU count (<= 0) MUST fail closed (never skip comparison!).
        if (observed.gpu_count <= 0) {
            why_out = "observed GPU count is missing or zero for GPU backend '" + o_be + "'";
            return PlanReconcileOutcome::mismatch;
        }
        if (static_cast<size_t>(observed.gpu_count) != expected_devs) {
            why_out = "observed GPU count (" + std::to_string(observed.gpu_count) +
                      ") != planned GPU count (" + std::to_string(expected_devs) + ")";
            return PlanReconcileOutcome::mismatch;
        }
        const bool module_unpop_vram =
            observed.devices.empty() && observed.unpopulated_vram_module_backend && (p_be != "cuda+sycl");
        if (module_unpop_vram) {
            // P1-04: Real module_backend.cpp sets info_.gpus > 0 while leaving info_.vram empty.
            // - For single-GPU: require BOTH observed device ordinal AND non-empty matching device name.
            // - For multi-GPU: compare actual parsed per-device ordinals & layer split (requiring
            //   devs=[...] and split=[...] agreement), AND decline exact reuse whenever per-device
            //   persistent physical IDs are required!
            if (expected_devs == 1u) {
                if (observed.module_observed_ordinals.size() != 1u) {
                    why_out = "module backend description did not report observed device ordinal";
                    return PlanReconcileOutcome::mismatch;
                }
                const auto &pd0 = planned.devices[0];
                if (pd0.index >= 0 && observed.module_observed_ordinals[0] != pd0.index) {
                    why_out = "observed module device ordinal (" +
                              std::to_string(observed.module_observed_ordinals[0]) +
                              ") != planned (" + std::to_string(pd0.index) + ")";
                    return PlanReconcileOutcome::mismatch;
                }
                if (!pd0.name.empty()) {
                    if (observed.module_observed_device_name.empty()) {
                        why_out = "module backend description did not report observed device name";
                        return PlanReconcileOutcome::mismatch;
                    }
                    if (to_lower_ascii(pd0.name) != to_lower_ascii(observed.module_observed_device_name)) {
                        why_out = "observed module device name ('" + observed.module_observed_device_name +
                                  "') != planned ('" + pd0.name + "')";
                        return PlanReconcileOutcome::mismatch;
                    }
                }
            } else {
                if (!observed.module_split_parse_error.empty()) {
                    why_out = observed.module_split_parse_error;
                    return PlanReconcileOutcome::mismatch;
                }
                if (observed.module_split_summary.empty()) {
                    why_out = "multi-GPU module backend did not report split/execution summary";
                    return PlanReconcileOutcome::mismatch;
                }
                if (observed.module_observed_ordinals.size() != expected_devs) {
                    why_out = "multi-GPU module backend did not report exact ordered per-device ordinals";
                    return PlanReconcileOutcome::mismatch;
                }
                for (size_t i = 0; i < expected_devs; ++i) {
                    if (planned.devices[i].index >= 0 &&
                        observed.module_observed_ordinals[i] != planned.devices[i].index) {
                        why_out = "observed multi-GPU module device ordinal at slot " + std::to_string(i) +
                                  " (" + std::to_string(observed.module_observed_ordinals[i]) +
                                  ") != planned (" + std::to_string(planned.devices[i].index) + ")";
                        return PlanReconcileOutcome::mismatch;
                    }
                }
                if (!planned.layer_counts.empty()) {
                    if (observed.layer_counts.empty() || observed.layer_counts != planned.layer_counts) {
                        why_out = "observed multi-GPU module per-device layer split disagrees with planned split";
                        return PlanReconcileOutcome::mismatch;
                    }
                }
                for (size_t i = 0; i < expected_devs; ++i) {
                    if (!planned.devices[i].physical_id.empty()) {
                        note_missing("multi-GPU module backend with empty VRAM lacks per-device persistent "
                                     "physical IDs; declining exact reuse");
                        break;
                    }
                }
            }
        } else {
            // R6-P0-02 + P1-04: Require exact observed device identity list size BEFORE indexing!
            if (observed.devices.size() != expected_devs) {
                why_out = "observed device identity list size (" + std::to_string(observed.devices.size()) +
                          ") != planned (" + std::to_string(expected_devs) + ")";
                return PlanReconcileOutcome::mismatch;
            }
            for (size_t i = 0; i < expected_devs; ++i) {
                const auto &pd = planned.devices[i];
                const auto &od = observed.devices[i];
                if (pd.physical_id.empty() || od.physical_id.empty()) {
                    if (pd.physical_id.empty() && od.physical_id.empty()) {
                        note_missing("missing persistent physical device ID at slot " + std::to_string(i));
                    } else {
                        why_out = "missing persistent physical device ID at slot " + std::to_string(i);
                        return PlanReconcileOutcome::mismatch;
                    }
                } else if (to_lower_ascii(pd.physical_id) != to_lower_ascii(od.physical_id)) {
                    why_out = "observed device at slot " + std::to_string(i) + " ('" + od.physical_id +
                              "') != planned ('" + pd.physical_id + "')";
                    return PlanReconcileOutcome::mismatch;
                }
                if (pd.index >= 0 && od.index >= 0 && pd.index != od.index) {
                    why_out = "observed device ordinal at slot " + std::to_string(i) + " (" +
                              std::to_string(od.index) + ") != planned (" + std::to_string(pd.index) + ")";
                    return PlanReconcileOutcome::mismatch;
                }
                // P1-04: Validate each slot's backend kind (crucial for mixed cuda+sycl plans!).
                const std::string pdb = to_lower_ascii(trim_ascii(pd.backend));
                const std::string odb = to_lower_ascii(trim_ascii(od.backend));
                if (!pdb.empty()) {
                    if (odb.empty() || odb != pdb) {
                        why_out = "observed device backend at slot " + std::to_string(i) + " ('" + odb +
                                  "') != planned ('" + pdb + "')";
                        return PlanReconcileOutcome::mismatch;
                    }
                }
            }
        }
        // P1-04: Reconcile layer split when multi-GPU or explicitly planned.
        if (!planned.layer_counts.empty()) {
            if (!module_unpop_vram) {
                if (observed.layer_counts != planned.layer_counts) {
                    why_out = "observed per-device layer split disagrees with planned layer split";
                    return PlanReconcileOutcome::mismatch;
                }
            }
        } else if (observed.layer_counts.size() > 1u &&
                   (expected_devs <= 1u || observed.layer_counts.size() != expected_devs)) {
            why_out = "observed unplanned multi-GPU layer split across " +
                      std::to_string(observed.layer_counts.size()) + " devices";
            return PlanReconcileOutcome::mismatch;
        }
        // P1-04 / R8-P1-02: Reconcile KV residency / streaming (keeping missing (-1) strictly
        // distinct from measured 0, and classifying observed spill/contradiction as mismatch while
        // classifying unobserved residency as missing_evidence!).
        if (planned.kv_resident > 0) {
            if (observed.kv_resident < 0) {
                note_missing("planned KV streaming residency (" + std::to_string(planned.kv_resident) +
                             " cells) was not observed (missing kv_resident)");
            } else if (observed.kv_resident != planned.kv_resident) {
                why_out = "observed KV resident cells (" + std::to_string(observed.kv_resident) +
                          ") != planned (" + std::to_string(planned.kv_resident) + ")";
                return PlanReconcileOutcome::mismatch;
            }
        } else if (planned.kv_resident == 0) {
            if (observed.kv_resident > 0 || observed.kv_ram_spill_observed) {
                why_out = "observed unexpected KV streaming/RAM spill while full residency was planned";
                return PlanReconcileOutcome::mismatch;
            }
            if (observed.kv_resident < 0) {
                note_missing("observed KV residency is missing (cannot confirm planned full residency 0)");
            }
        }
        // P1-04: Reconcile loaded GPU runtime version.
        if (observed.loaded_runtime.empty()) {
            note_missing("loaded GPU runtime version is unavailable after backend open");
        } else if (!planned.loaded_runtime.empty() && observed.loaded_runtime != planned.loaded_runtime) {
            why_out = "loaded GPU runtime diverged ('" + planned.loaded_runtime + "' vs '" +
                      observed.loaded_runtime + "')";
            return PlanReconcileOutcome::mismatch;
        }
    }

    // P1-04: Check actual K AND V types AND tail (including zero planned tail!) for BOTH equal and unequal KV formats!
    const std::string pk = normalize_kv_token(planned.kv_k_type);
    const std::string pv = normalize_kv_token(planned.kv_v_type);
    const std::string ok = normalize_kv_token(observed.kv_k_type);
    const std::string ov = normalize_kv_token(observed.kv_v_type);
    const bool check_kv = (p_be != "cpu") || planned.kv_explicit || (!pk.empty() && !pv.empty());
    if (check_kv) {
        if (ok.empty() || ov.empty()) {
            why_out = "observed backend KV format is missing";
            return PlanReconcileOutcome::mismatch;
        }
        if (!pk.empty() && ok != pk) {
            why_out = "observed K format '" + ok + "' != planned '" + pk + "'";
            return PlanReconcileOutcome::mismatch;
        }
        if (!pv.empty() && ov != pv) {
            why_out = "observed V format '" + ov + "' != planned '" + pv + "'";
            return PlanReconcileOutcome::mismatch;
        }
        if (planned.kv_tail_tokens >= 0 && observed.kv_tail_tokens != planned.kv_tail_tokens) {
            why_out = "observed KV FP16 tail (" + std::to_string(observed.kv_tail_tokens) +
                      ") != planned (" + std::to_string(planned.kv_tail_tokens) + ")";
            return PlanReconcileOutcome::mismatch;
        }
    }

    if (has_missing_evidence) {
        why_out = missing_why;
        return PlanReconcileOutcome::missing_evidence;
    }
    return PlanReconcileOutcome::exact_match;
}

bool reconcile_execution_plans(const EffectiveExecutionPlan &planned,
                               const EffectiveExecutionPlan &observed,
                               std::string &why_out) {
    return reconcile_execution_plans_ex(planned, observed, why_out) == PlanReconcileOutcome::exact_match;
}

PlanReconcileOutcome reconcile_opened_backend_against_plan_ex(
    const q4::backend &be,
    const EffectiveExecutionPlan &planned,
    std::string &why_out,
    bool is_module_backend,
    const std::string &observed_module_split_summary,
    const std::string &live_runtime_override) {
    const q4::backend_info bi = be.info();
    const std::string live_rt =
        !live_runtime_override.empty()
            ? live_runtime_override
            : detect_host_runtime_version(planned.backend == "cpu" ? "cpu" : planned.backend);
    // P1-04 / R8-P1-02: Pass explicit unknowns (-1, 0) so observed residency and prefill microbatch
    // come strictly from the opened backend's actual info/description/vram telemetry!
    const auto observed = extract_observed_execution_plan(
        bi, live_rt, /*observed_kv_resident=*/-1, /*observed_prefill_ubatch=*/0,
        /*allow_unpopulated_module_vram=*/is_module_backend, observed_module_split_summary);
    return reconcile_execution_plans_ex(planned, observed, why_out);
}

bool reconcile_opened_backend_against_plan(const q4::backend &be,
                                           const EffectiveExecutionPlan &planned,
                                           std::string &why_out,
                                           bool is_module_backend,
                                           const std::string &observed_module_split_summary,
                                           const std::string &live_runtime_override) {
    return reconcile_opened_backend_against_plan_ex(
               be, planned, why_out, is_module_backend, observed_module_split_summary,
               live_runtime_override) == PlanReconcileOutcome::exact_match;
}

bool reconcile_opened_backend_for_serve(const q4::backend &be,
                                        const EffectiveExecutionPlan &planned,
                                        bool require_exact_reuse,
                                        std::string &why_out,
                                        PlanReconcileOutcome *outcome_out,
                                        bool is_module_backend,
                                        const std::string &observed_module_split_summary,
                                        const std::string &live_runtime_override) {
    const PlanReconcileOutcome out = reconcile_opened_backend_against_plan_ex(
        be, planned, why_out, is_module_backend, observed_module_split_summary, live_runtime_override);
    if (outcome_out) *outcome_out = out;
    if (out == PlanReconcileOutcome::exact_match) return true;
    if (out == PlanReconcileOutcome::missing_evidence && !require_exact_reuse) return true;
    return false;
}

std::unique_ptr<q4::backend> open_revalidated_module_backend(
    const q4::h3::verified_shard_set &verified,
    const module_backend_options &opt,
    loaded_module_info *info_out,
    const std::function<void()> &after_open_hook) {
    std::string verr;
    // Phase 6 Hotfix 1: Validate rooted (dev, ino, size, mtime_ns) identity, no-follow handles,
    // and approved-set directory inventory without repeating 2 full-file SHA-256 passes on launch.
    if (!q4::check::revalidate_verified_shard_set(verified, verr, /*rehash_content=*/false)) {
        throw q4::error("verified model/companion changed on disk before backend open: " + verr);
    }
    auto created = make_module_backend(opt, info_out);
    if (after_open_hook) {
        after_open_hook();
    }
    if (!q4::check::revalidate_verified_shard_set(verified, verr, /*rehash_content=*/false)) {
        throw q4::error("verified model/companion changed on disk during backend open: " + verr);
    }
    return created;
}

}  // namespace maya::exec
