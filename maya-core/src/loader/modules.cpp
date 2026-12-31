// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "modules.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

#include "library.h"

namespace maya::loader {
namespace fs = std::filesystem;
namespace {
using Error = std::runtime_error;

struct Loaded {
    Library library;
    maya_module_v1 api{};
};

std::string path_u8(const fs::path &p) {
    return path_utf8(p);
}

void compatible(const std::string &id, uint32_t major, uint32_t minor) {
    if (major != MAYA_MODULE_ABI_MAJOR || minor > MAYA_MODULE_ABI_MINOR)
        throw Error(id + " needs ABI " + std::to_string(major) + "." + std::to_string(minor) +
                    ". Install " + id + " for ABI " + std::to_string(MAYA_MODULE_ABI_MAJOR) +
                    "." + std::to_string(MAYA_MODULE_ABI_MINOR));
}

bool is_ordinary_entry(const fs::path &p, fs::file_type kind) {
    std::error_code ec;
    const auto st = fs::symlink_status(p, ec);
    if (ec || st.type() != kind) return false;
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
#endif
    return true;
}

bool contains_str(const std::vector<std::string> &haystack, const std::string &needle) {
    return std::find(haystack.begin(), haystack.end(), needle) != haystack.end();
}

std::string read_manifest(const fs::path &file) {
    if (!is_ordinary_entry(file, fs::file_type::regular)) throw Error("unsafe or non-regular manifest file");
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (!in || bytes <= 0 || bytes > 1024 * 1024) throw Error("unreadable or oversized manifest");
    std::string text(static_cast<size_t>(bytes), '\0');
    in.seekg(0);
    if (!in.read(text.data(), static_cast<std::streamsize>(text.size()))) throw Error("short manifest read");
    return text;
}

bool sorted_sets_equal(std::vector<std::string> a, std::vector<std::string> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

std::vector<fs::path> directories(const fs::path &root, std::vector<std::string> &warnings, bool strict_children,
                                  bool *saw_catalogue_out = nullptr) {
    if (saw_catalogue_out) *saw_catalogue_out = false;
    std::vector<fs::path> dirs;
    std::error_code ec;
    fs::directory_iterator it(root, ec);
    if (ec) {
        if (ec != std::errc::no_such_file_or_directory || strict_children) {
            warnings.push_back(path_u8(root) + ": " + ec.message());
            if (strict_children) throw Error("cannot enumerate module root " + path_u8(root) + ": " + ec.message());
        }
        return dirs;
    }
    for (fs::directory_iterator end; it != end; ) {
        const fs::path child = it->path();
        if (is_ordinary_entry(child, fs::file_type::directory)) {
            dirs.push_back(child);
        } else if (strict_children) {
            const std::string fname = path_u8(child.filename());
            if (fname == "production-catalogue.json" && is_ordinary_entry(child, fs::file_type::regular)) {
                validate_staged_catalogue_file(child);
                if (saw_catalogue_out) *saw_catalogue_out = true;
            } else {
                throw Error("unsafe or unexpected non-directory entry in module root: " + path_u8(child));
            }
        }
        it.increment(ec);
        if (ec) {
            warnings.push_back(path_u8(child) + ": " + ec.message());
            if (strict_children) throw Error("directory enumeration failed under " + path_u8(root) + ": " + ec.message());
            break;
        }
    }
    std::sort(dirs.begin(), dirs.end());
    return dirs;
}
} // namespace

void validate_production_module_dir_children(const fs::path &mdir, const std::string &id) {
    if (!is_ordinary_entry(mdir, fs::file_type::directory)) {
        throw Error("module directory is missing, symlinked, or not a regular directory: " + path_u8(mdir));
    }
    const std::string expected_lib = "maya-model-" + id + suffix;
    std::error_code ec;
    fs::directory_iterator it(mdir, ec);
    if (ec) {
        throw Error("cannot enumerate module directory " + path_u8(mdir) + ": " + ec.message());
    }
    for (fs::directory_iterator end; it != end; it.increment(ec)) {
        if (ec) {
            throw Error("directory enumeration failed under " + path_u8(mdir) + ": " + ec.message());
        }
        const fs::path child = it->path();
        if (!is_ordinary_entry(child, fs::file_type::regular)) {
            throw Error("refusing non-regular, symlinked, or subdirectory entry inside module directory '" +
                        id + "': " + path_u8(child));
        }
        const std::string fname = path_u8(child.filename());
        if (fname != "manifest.json" && fname != expected_lib && fname != "catalog.json") {
            throw Error("unapproved extra file inside module directory '" + id + "': " + path_u8(child));
        }
    }
    if (ec) {
        throw Error("directory enumeration failed under " + path_u8(mdir) + ": " + ec.message());
    }
}

void validate_staged_catalogue_file(const fs::path &file) {
    const std::string text = read_manifest(file);
    const auto root = q4::fitq_parse_json(text.data(), text.size(), "production-catalogue.json");
    if (!root.is_obj()) throw Error("production-catalogue.json must be a JSON object");
    const auto *schema = root.get("schema");
    if (!schema || !schema->is_int() || schema->i != 1)
        throw Error("production-catalogue.json has invalid schema");
    const auto *cver = root.get("catalogue_version");
    if (!cver || !cver->is_str() || cver->s.empty() || cver->s != production_catalogue_version()) {
        throw Error("production-catalogue.json catalogue_version disagrees with compiled production catalogue (" +
                    production_catalogue_version() + ")");
    }
    const auto *abi = root.get("module_abi");
    if (!abi || !abi->is_obj()) throw Error("production-catalogue.json missing module_abi");
    const auto *amaj = abi->get("major");
    const auto *amin = abi->get("minor");
    if (!amaj || !amaj->is_int() || !amin || !amin->is_int() ||
        amaj->i != MAYA_MODULE_ABI_MAJOR || amin->i != MAYA_MODULE_ABI_MINOR) {
        throw Error("production-catalogue.json module_abi disagrees with compiled engine ABI");
    }
    const auto *models = root.get("models");
    const auto &compiled = production_catalogue();
    if (!models || !models->is_arr() || models->arr.size() != compiled.size()) {
        throw Error("production-catalogue.json models array does not match 6-model production catalogue");
    }
    auto str_vec = [](const q4::fitq_json &obj, const char *key) -> std::vector<std::string> {
        const auto *v = obj.get(key);
        if (!v || !v->is_arr()) throw Error(std::string("production-catalogue.json missing array ") + key);
        std::vector<std::string> out;
        for (const auto &it : v->arr) {
            if (!it.is_str() || it.s.empty()) throw Error(std::string("production-catalogue.json bad item in ") + key);
            out.push_back(it.s);
        }
        return out;
    };
    std::map<std::string, bool> seen;
    for (const auto &entry : models->arr) {
        if (!entry.is_obj()) throw Error("production-catalogue.json contains non-object model entry");
        const auto *id = entry.get("id");
        const auto *mv = entry.get("module_version");
        if (!id || !id->is_str() || !mv || !mv->is_str())
            throw Error("production-catalogue.json entry missing id or module_version");
        const auto *spec = find_production_catalogue_entry(id->s);
        if (!spec) throw Error("production-catalogue.json lists out-of-catalogue model '" + id->s + "'");
        if (!seen.emplace(id->s, true).second)
            throw Error("production-catalogue.json contains duplicate model '" + id->s + "'");
        if (mv->s != spec->module_version)
            throw Error("production-catalogue.json module_version mismatch for '" + id->s + "'");
        if (!sorted_sets_equal(str_vec(entry, "formats"), spec->formats) ||
            !sorted_sets_equal(str_vec(entry, "gguf_architecture"), spec->gguf_architectures) ||
            !sorted_sets_equal(str_vec(entry, "hf_model_types"), spec->hf_model_types) ||
            !sorted_sets_equal(str_vec(entry, "variants"), spec->variants)) {
            throw Error("production-catalogue.json capabilities or variants mismatch for '" + id->s + "'");
        }
    }
}

const ProductionCatalogueSpec *find_production_catalogue_entry(const std::string &id) {
    for (const auto &entry : production_catalogue()) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

bool is_production_catalogue_model(const std::string &id) {
    return find_production_catalogue_entry(id) != nullptr;
}

void validate_production_manifest_standalone(const Manifest &m, const std::string &version_dir) {
    const auto *cat = find_production_catalogue_entry(m.id);
    if (!cat) {
        throw Error("module id '" + m.id + "' is outside the 6-model production catalogue");
    }
    if (m.major != cat->abi_major || m.minor != cat->abi_minor) {
        throw Error(m.id + ": manifest ABI " + std::to_string(m.major) + "." + std::to_string(m.minor) +
                    " disagrees with production catalogue ABI " + std::to_string(cat->abi_major) + "." +
                    std::to_string(cat->abi_minor));
    }
    if (m.module_version.empty() || m.module_version != cat->module_version) {
        throw Error(m.id + ": manifest module_version '" + m.module_version +
                    "' disagrees with production catalogue version '" + cat->module_version + "'");
    }
    if (!version_dir.empty() && version_dir != m.module_version) {
        throw Error(m.id + ": version directory '" + version_dir + "' disagrees with manifest module_version '" +
                    m.module_version + "'");
    }
    if (!sorted_sets_equal(m.formats, cat->formats)) {
        throw Error(m.id + ": formats in production manifest do not match production catalogue exactly");
    }
    if (!sorted_sets_equal(m.architectures, cat->gguf_architectures)) {
        throw Error(m.id + ": gguf_architecture in production manifest do not match production catalogue exactly");
    }
    if (!sorted_sets_equal(m.model_types, cat->hf_model_types)) {
        throw Error(m.id + ": hf_model_types in production manifest do not match production catalogue exactly");
    }
}

StagePreflightResult preflight_production_stage(const fs::path &stage_root,
                                                const std::string &expected_id,
                                                const std::string &expected_build_id,
                                                bool single_module_dir) {
    StagePreflightResult out;
    if (stage_root.empty() || !stage_root.is_absolute()) {
        out.stage_error = "production module stage root must be absolute";
        return out;
    }
    if (!is_ordinary_entry(stage_root, fs::file_type::directory)) {
        out.stage_error = "production module stage root is missing, symlinked, or not a regular directory: " +
                          path_u8(stage_root);
        return out;
    }

    if (single_module_dir && expected_id.empty()) {
        out.stage_error = "single-module directory check requires an explicit --expected-module <id> pin: " +
                          path_u8(stage_root);
        return out;
    }

    const bool full_stage_mode = !single_module_dir && expected_id.empty();
    std::vector<fs::path> mod_dirs;
    if (single_module_dir) {
        mod_dirs.push_back(stage_root);
    } else {
        std::error_code it_ec;
        fs::directory_iterator it(stage_root, it_ec);
        if (it_ec) {
            out.stage_error = "cannot enumerate staged module root '" + path_u8(stage_root) + "': " + it_ec.message();
            return out;
        }
        for (const fs::directory_iterator end; it != end; it.increment(it_ec)) {
            if (it_ec) {
                out.stage_error = "error enumerating staged module root '" + path_u8(stage_root) + "': " + it_ec.message();
                return out;
            }
            const fs::path child = it->path();
            const std::string cname = path_u8(child.filename());
            if (cname == "." || cname == "..") continue;
            if (cname == "modules") {
                out.stage_error = "refusing nested modules/ directory inside staged module root: " + path_u8(child);
                return out;
            }
            if (cname == "production-catalogue.json" && is_ordinary_entry(child, fs::file_type::regular)) {
                try {
                    validate_staged_catalogue_file(child);
                } catch (const std::exception &ex) {
                    out.stage_error = std::string("staged production-catalogue.json validation failed: ") + ex.what();
                    return out;
                }
                out.saw_catalogue = true;
                continue;
            }
            if (!is_ordinary_entry(child, fs::file_type::directory)) {
                out.stage_error = "refusing non-ordinary, symlinked, reparse-point, or unexpected entry inside staged module root: " +
                                  path_u8(child);
                return out;
            }
            if (!expected_id.empty() && cname != expected_id) {
                continue;
            }
            mod_dirs.push_back(child);
        }
        if (it_ec) {
            out.stage_error = "error enumerating staged module root '" + path_u8(stage_root) + "': " + it_ec.message();
            return out;
        }
        if (full_stage_mode && !out.saw_catalogue) {
            out.stage_error = "staged module root is missing required production-catalogue.json: " + path_u8(stage_root);
            return out;
        }
        std::sort(mod_dirs.begin(), mod_dirs.end());
    }

    if (mod_dirs.empty()) {
        out.stage_error = !expected_id.empty()
                              ? ("expected module '" + expected_id + "' not found in " + path_u8(stage_root))
                              : ("no staged module directories found in " + path_u8(stage_root));
        return out;
    }

    std::set<std::string> seen_ids;
    for (const fs::path &mdir : mod_dirs) {
        const std::string dir_id = path_u8(mdir.filename());
        const std::string mod_id = (single_module_dir && !expected_id.empty()) ? expected_id : dir_id;
        const fs::path mfile = mdir / "manifest.json";
        const fs::path lib_file = mdir / ("maya-model-" + mod_id + suffix);

        if (!is_production_catalogue_model(mod_id)) {
            out.module_errors.emplace_back(mod_id, "module directory '" + mod_id +
                                                   "' is outside the 6-model production catalogue");
            continue;
        }
        if (!expected_id.empty() && mod_id != expected_id) {
            out.module_errors.emplace_back(mod_id, "unexpected module directory '" + mod_id +
                                                   "' (expected '" + expected_id + "')");
            continue;
        }
        if (!seen_ids.insert(mod_id).second) {
            out.module_errors.emplace_back(mod_id, "duplicate module id '" + mod_id + "'");
            continue;
        }
        try {
            validate_production_module_dir_children(mdir, mod_id);
            if (!fs::exists(fs::symlink_status(mfile))) {
                throw Error("missing manifest.json in production module directory '" + mod_id + "'");
            }
            if (!is_ordinary_entry(mfile, fs::file_type::regular)) {
                throw Error("manifest is missing, symlinked, or not a regular file: " + path_u8(mfile));
            }
            auto m = Manifest::parse(read_manifest(mfile));
            if (m.id != mod_id) {
                throw Error("manifest id '" + m.id + "' disagrees with expected module id '" + mod_id + "'");
            }
            // P0-01: Require non-empty build_id on EVERY staged manifest BEFORE any dlopen()!
            if (m.build_id.empty()) {
                throw Error(mod_id + ": staged manifest.json is missing required build_id");
            }
            validate_production_manifest_standalone(m, {});
            if (!expected_build_id.empty() && m.build_id != expected_build_id) {
                throw Error(mod_id + ": pre-load manifest build_id '" + m.build_id +
                            "' does not equal expected '" + expected_build_id + "'");
            }
            if (!is_ordinary_entry(lib_file, fs::file_type::regular)) {
                throw Error("missing, symlinked, or non-regular module library: " + path_u8(lib_file));
            }
            out.candidates.push_back(PreflightModuleCandidate{
                mod_id, mdir, mfile, lib_file, std::move(m), {}});
        } catch (const std::exception &ex) {
            out.module_errors.emplace_back(mod_id, ex.what());
        }
    }

    // P0-01: Count required 6 catalogue IDs strictly from THIS staged root alone!
    if (full_stage_mode) {
        for (const auto &spec : production_catalogue()) {
            if (!seen_ids.count(spec.id)) {
                if (out.stage_error.empty()) {
                    out.stage_error = "incomplete staged module inventory: missing required production module '" +
                                      spec.id + "'";
                }
            }
        }
    } else if (!expected_id.empty() && !seen_ids.count(expected_id)) {
        if (out.stage_error.empty()) {
            out.stage_error = "expected module '" + expected_id + "' not found in " + path_u8(stage_root);
        }
    }

    out.ok = out.stage_error.empty() && out.module_errors.empty() && !out.candidates.empty();
    return out;
}

void Registry::validate_production_manifest(const Manifest &m, const std::string &version_dir) const {
    if (!production_mode_) return;
    validate_production_manifest_standalone(m, version_dir);
}

void Registry::add(Record record) {
    const auto id = record.manifest.id;
    validate_production_manifest(record.manifest, record.version_dir);
    // A second copy must never silently replace the first, in either scan order.
    if (records_.erase(id) || rejected_.count(id)) {
        rejected_[id] = "duplicate module id: " + id;
        warnings_.push_back(rejected_[id]);
        return;
    }
    records_.emplace(id, std::move(record));
}

void Registry::builtin(const std::string &manifest_text, maya_module_entry_fn entry) {
    if (!entry) throw Error("missing built-in module entry");
    add({Manifest::parse(manifest_text), {}, entry, {}});
}

void Registry::scan(const Paths &paths) {
    for (const auto *root : {&paths.data, &paths.models, &paths.staged_models})
        if (!root->empty() && !root->is_absolute()) throw Error("module roots must be absolute");

    if (production_mode_ && !paths.staged_models.empty() && !paths.models.empty() &&
        paths.staged_models != paths.models) {
        throw Error("production module discovery refuses pairing a separate staged_models tree with a different models manifest root");
    }

    auto package = [&](const fs::path &folder, const fs::path &binary, const std::string &id,
                       const std::string &version_dir) {
        const auto file = folder / "manifest.json";
        try {
            if (production_mode_) {
                validate_production_module_dir_children(folder, id);
                if (!fs::exists(fs::symlink_status(file))) {
                    throw Error("missing manifest.json in production module directory '" + id + "'");
                }
            } else {
                if (!fs::exists(fs::symlink_status(file))) return;
            }
            if (!is_ordinary_entry(file, fs::file_type::regular)) {
                throw Error("unsafe non-regular manifest file");
            }
            auto m = Manifest::parse(read_manifest(file));
            if (m.id != id) throw Error("module id does not match directory");
            const fs::path lib_file = binary / ("maya-model-" + id + suffix);
            if (production_mode_) {
                validate_production_manifest(m, version_dir);
                if (m.build_id.empty()) {
                    throw Error(id + ": staged manifest.json is missing required build_id");
                }
                if (!is_ordinary_entry(lib_file, fs::file_type::regular)) {
                    throw Error("missing, symlinked, or non-regular module library: " + path_u8(lib_file));
                }
            }
            add({std::move(m), lib_file, nullptr, version_dir});
        } catch (const std::runtime_error &e) {
            if (production_mode_) {
                rejected_[id] = e.what();
            }
            warnings_.push_back(path_u8(file) + ": " + e.what());
        }
    };
    if (!paths.data.empty()) {
        for (const auto &dir : directories(paths.data / "modules", warnings_, production_mode_)) {
            const std::string id = path_u8(dir.filename());
            if (production_mode_ && !is_production_catalogue_model(id)) {
                rejected_[id] = "module id '" + id + "' is outside the 6-model production catalogue";
                warnings_.push_back(path_u8(dir) + ": " + rejected_[id]);
                continue;
            }
            for (const auto &version : directories(dir, warnings_, production_mode_)) {
                package(version, version, id, path_u8(version.filename()));
            }
        }
    }
    if (production_mode_) {
        const fs::path prod_root = !paths.models.empty() ? paths.models : paths.staged_models;
        if (!prod_root.empty()) {
            // P0-01: Share ONE external-stage preflight between Registry::scan() and --module-check:
            // requires production-catalogue.json, non-empty build_id on EVERY staged manifest, and all
            // 6 required catalogue IDs strictly from prod_root alone (never filled by paths.data!).
            StagePreflightResult pre = preflight_production_stage(prod_root, {}, {}, /*single_module_dir=*/false);
            for (const auto &me : pre.module_errors) {
                rejected_[me.first] = me.second;
                warnings_.push_back(me.first + ": " + me.second);
            }
            if (!pre.stage_error.empty()) {
                warnings_.push_back(pre.stage_error);
                throw Error(pre.stage_error);
            }
            if (!pre.ok) {
                const std::string why = !pre.module_errors.empty()
                                            ? (pre.module_errors.front().first + ": " + pre.module_errors.front().second)
                                            : "production module stage preflight failed";
                throw Error("production module stage rejected (" + why + ")");
            }
            for (auto &cand : pre.candidates) {
                add({std::move(cand.manifest), std::move(cand.library_file), nullptr, std::move(cand.version_dir)});
            }
        }
        if (!rejected_.empty()) {
            throw Error("production module stage rejected (" + rejected_.begin()->first + ": " +
                        rejected_.begin()->second + ")");
        }
    } else if (!paths.models.empty()) {
        for (const auto &dir : directories(paths.models, warnings_, false)) {
            const std::string id = path_u8(dir.filename());
            const auto binary = paths.staged_models.empty() ? dir : paths.staged_models / dir.filename();
            package(dir, binary, id, {});
        }
    } else if (!paths.staged_models.empty()) {
        for (const auto &dir : directories(paths.staged_models, warnings_, false)) {
            const std::string id = path_u8(dir.filename());
            package(dir, dir, id, {});
        }
    }
}

const Manifest &Registry::manifest(const std::string &id) const {
    if (production_mode_ && !is_production_catalogue_model(id)) {
        throw Error("module not in production catalogue: " + id);
    }
    if (auto it = rejected_.find(id); it != rejected_.end()) throw Error(it->second);
    const auto it = records_.find(id);
    if (it == records_.end()) throw Error("module not installed: " + id);
    return it->second.manifest;
}

Module Registry::open(const std::string &id) const {
    return open(id, nullptr);
}

Module Registry::open(const std::string &id, std::string *observed_loaded_path) const {
    const auto &m = manifest(id);
    compatible(id, m.major, m.minor);
    const auto &r = records_.at(id);
    if (production_mode_) {
        validate_production_manifest(m, r.version_dir);
    }
    auto owner = std::make_shared<Loaded>();
    auto entry = r.entry;
    if (!entry) {
        // P0-01: Check non-empty staged manifest build_id BEFORE dlopen()!
        if (production_mode_ && m.build_id.empty()) {
            throw Error(id + ": staged production manifest missing required build_id");
        }
        std::error_code ec;
        const auto st = fs::symlink_status(r.library, ec);
        if (ec || !fs::exists(st))
            throw Error("missing module file: " + path_u8(r.library));
        if (!is_ordinary_entry(r.library, fs::file_type::regular))
            throw Error("unsafe non-regular module file: " + path_u8(r.library));
        entry = owner->library.load<maya_module_entry_fn>(r.library, "maya_module_entry");
        if (!entry) throw Error("missing maya_module_entry in " + path_u8(r.library));
        if (observed_loaded_path) *observed_loaded_path = owner->library.observed_path();
    } else if (observed_loaded_path) {
        *observed_loaded_path = "builtin:" + id;
    }
    const auto *api = entry(MAYA_MODULE_ABI_MAJOR);
    if (!api) throw Error(id + " declined the engine ABI. Install a build for ABI " +
                          std::to_string(MAYA_MODULE_ABI_MAJOR) + "." + std::to_string(MAYA_MODULE_ABI_MINOR));
    compatible(id, api->abi_major, api->abi_minor);
    if (production_mode_ && entry(MAYA_MODULE_ABI_MAJOR + 99u) != nullptr) {
        throw Error(id + ": module accepted incompatible future ABI major");
    }
    if (api->abi_major != m.major || api->abi_minor != m.minor) throw Error(id + ": manifest ABI mismatch");
    if (api->struct_size < MAYA_MODULE_REQUIRED_SIZE) throw Error(id + ": short module table");
    if (!api->id || !*api->id || id != api->id) throw Error(id + ": module identity mismatch");
    if (!api->module_version || !*api->module_version || !api->build_info || !*api->build_info ||
        !api->probe || !api->create || !api->destroy || !api->geometry || !api->bind || !api->state || !api->forward)
        throw Error(id + ": incomplete module table");
    if (!m.module_version.empty() && m.module_version != api->module_version) {
        throw Error(id + ": runtime module_version '" + std::string(api->module_version) +
                    "' disagrees with manifest module_version '" + m.module_version + "'");
    }
    // P0-01: Enforce manifest build_id agreement with runtime api->build_info in ordinary selection too!
    if (production_mode_ && !r.entry && m.build_id.empty()) {
        throw Error(id + ": staged production manifest missing required build_id");
    }
    if (!m.build_id.empty() && m.build_id != api->build_info) {
        throw Error(id + ": runtime build_info '" + std::string(api->build_info) +
                    "' disagrees with manifest build_id '" + m.build_id + "'");
    }

    // Normalise old providers to a zero-filled host table. Never copy half a pointer.
    auto &copy = owner->api;
    const size_t bytes = std::min<size_t>(api->struct_size, sizeof copy);
    if ((bytes - MAYA_MODULE_REQUIRED_SIZE) % sizeof(void *) != 0) throw Error(id + ": partial module field");
    std::memcpy(&copy, api, bytes);
    copy.struct_size = sizeof copy;
    return Module(owner, &copy);
}

Module Registry::select(const maya_file_view &view) const {
    return select(view, nullptr);
}

Module Registry::select(const maya_file_view &view, std::string *observed_loaded_path) const {
    if (view.struct_size < sizeof view || !view.format || !view.architecture)
        throw Error("invalid module probe input");
    Module best;
    std::string best_path;
    int32_t score = 0;
    bool tied = false;
    std::string reason;
    for (const auto &[id, record] : records_) {
        if (production_mode_) {
            const auto *cat = find_production_catalogue_entry(id);
            if (!cat) continue;
            if (!contains_str(cat->formats, view.format)) continue;
            const auto &cat_archs = (std::string(view.format) == "gguf") ? cat->gguf_architectures : cat->hf_model_types;
            if (!contains_str(cat_archs, view.architecture)) continue;
        }
        if (!record.manifest.matches(view)) continue;
        try {
            std::string cand_path;
            auto candidate = open(id, &cand_path);
            maya_probe_result result{sizeof result, 0, nullptr};
            if (candidate->probe(&view, &result)) throw Error(id + ": probe failed");
            if (result.score > score) {
                best = std::move(candidate);
                best_path = std::move(cand_path);
                score = result.score;
                tied = false;
            } else if (score > 0 && result.score == score) {
                tied = true;
            } else if (result.reason) {
                reason = result.reason;
            }
        } catch (const std::runtime_error &e) {
            reason = e.what();
        }
    }
    if (!best) throw Error(std::string("no module for ") + view.architecture +
                           (reason.empty() ? "" : ": " + reason));
    if (tied) throw Error(std::string("ambiguous modules for ") + view.architecture);
    if (observed_loaded_path) *observed_loaded_path = std::move(best_path);
    return best;
}

std::vector<std::string> Registry::installed_ids() const {
    std::vector<std::string> out;
    out.reserve(records_.size());
    for (const auto &kv : records_) out.push_back(kv.first);
    return out;
}

Registry open_production_registry(const Paths &paths) {
    Registry reg;
    reg.set_production_mode(true);
    reg.scan(paths);
    return reg;
}

std::shared_ptr<maya_arch> create(const Module &module, const maya_core_v1 *core,
                                  const maya_model_files *files) {
    maya_err error{};
    maya_arch *arch = nullptr;
    if (!module || module->create(core, files, &arch, &error) || !arch) {
        error.message[sizeof error.message - 1] = '\0';
        throw Error(error.message[0] ? error.message : "module creation failed");
    }
    return {arch, [module](maya_arch *p) { module->destroy(p); }};
}

} // namespace maya::loader
