// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "modules.h"

#include <algorithm>
#include <stdexcept>

namespace maya::loader {
namespace {
using Json = q4::fitq_json;

const Json &required(const Json &obj, const char *key) {
    const auto *value = obj.get(key);
    if (!value) throw std::runtime_error(std::string("missing manifest field ") + key);
    return *value;
}

uint32_t number(const Json &obj, const char *key) {
    const auto &v = required(obj, key);
    if (!v.is_int() || v.i < 0 || v.i > UINT32_MAX)
        throw std::runtime_error(std::string("expected unsigned integer for ") + key);
    return static_cast<uint32_t>(v.i);
}

std::string field(const Json &value, const std::string &key) {
    if (!value.is_str() || value.s.empty() || value.s.find('\0') != std::string::npos)
        throw std::runtime_error("expected nonempty string for " + key);
    return value.s;
}

std::string safe_version_token(const Json &value, const std::string &key) {
    const std::string s = field(value, key);
    for (unsigned char c : s) {
        if (c <= 0x20u || c >= 0x7Fu || c == '/' || c == '\\') {
            throw std::runtime_error("invalid characters in manifest field " + key);
        }
    }
    return s;
}

std::vector<std::string> strings(const Json &obj, const char *key) {
    std::vector<std::string> result;
    if (const auto *v = obj.get(key)) {
        if (!v->is_arr()) throw std::runtime_error(std::string("expected array for ") + key);
        for (const auto &item : v->arr) result.push_back(field(item, key));
    }
    return result;
}

bool contains(const std::vector<std::string> &values, const std::string &key) {
    return std::find(values.begin(), values.end(), key) != values.end();
}
} // namespace

Manifest Manifest::parse(const std::string &text) {
    Manifest m{};
    m.fields = q4::fitq_parse_json(text.data(), text.size(), "manifest.json");
    const auto &obj = m.fields;
    if (!obj.is_obj() || number(obj, "schema") != 1) throw std::runtime_error("unsupported manifest schema");
    m.id = field(required(obj, "id"), "id");
    if (m.id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos ||
        m.id.front() == '-' || m.id.front() == '_') throw std::runtime_error("invalid module id");
    m.display_name = field(required(obj, "display_name"), "display_name");
    if (const auto *mv = obj.get("module_version")) {
        m.module_version = safe_version_token(*mv, "module_version");
    }
    if (const auto *bid = obj.get("build_id")) {
        m.build_id = safe_version_token(*bid, "build_id");
    }
    const auto &abi = required(obj, "module_abi");
    m.major = number(abi, "major");
    m.minor = number(abi, "minor");
    m.formats = strings(obj, "formats");
    m.architectures = strings(obj, "gguf_architecture");
    m.model_types = strings(obj, "hf_model_types");
    if (m.formats.empty() || (m.architectures.empty() && m.model_types.empty()))
        throw std::runtime_error("missing module formats or architectures");
    if (const auto *keys = obj.get("discriminators")) {
        if (!keys->is_obj()) throw std::runtime_error("expected object for discriminators");
        for (const auto &item : keys->obj) {
            if (item.first.empty() || item.first.find('\0') != std::string::npos)
                throw std::runtime_error("invalid discriminator key");
            m.discriminators.emplace(item.first, field(item.second, item.first));
        }
    }
    return m;
}

bool Manifest::matches(const maya_file_view &view) const {
    if (!contains(formats, view.format)) return false;
    const auto &names = std::string(view.format) == "gguf" ? architectures : model_types;
    if (!contains(names, view.architecture)) return false;
    for (const auto &[key, value] : discriminators) {
        const char *actual = view.metadata ? view.metadata(view.context, key.c_str()) : nullptr;
        if (!actual || value != actual) return false;
    }
    return true;
}

} // namespace maya::loader
