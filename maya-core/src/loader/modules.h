// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "module_abi.h"
#include "q4_fitq.h"

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace maya::loader {

struct ProductionCatalogueSpec {
    std::string id;
    std::string display_name;
    std::string module_version;
    uint32_t abi_major = MAYA_MODULE_ABI_MAJOR;
    uint32_t abi_minor = MAYA_MODULE_ABI_MINOR;
    std::vector<std::string> formats;
    std::vector<std::string> gguf_architectures;
    std::vector<std::string> hf_model_types;
    std::vector<std::string> variants;
};

// Single reviewed 6-model production catalogue generated from models/production-catalogue.json.
const std::string &production_catalogue_version();
const std::vector<ProductionCatalogueSpec> &production_catalogue();
const ProductionCatalogueSpec *find_production_catalogue_entry(const std::string &id);
bool is_production_catalogue_model(const std::string &id);
void validate_staged_catalogue_file(const std::filesystem::path &file);
void validate_production_module_dir_children(const std::filesystem::path &mdir, const std::string &id);

struct Manifest {
    std::string id, display_name, module_version, build_id;
    uint32_t major, minor;
    std::vector<std::string> formats, architectures, model_types;
    std::map<std::string, std::string> discriminators;
    q4::fitq_json fields;

    static Manifest parse(const std::string &text);
    bool matches(const maya_file_view &view) const;
};

void validate_production_manifest_standalone(const Manifest &m, const std::string &version_dir = {});

struct PreflightModuleCandidate {
    std::string id;
    std::filesystem::path mdir;
    std::filesystem::path manifest_file;
    std::filesystem::path library_file;
    Manifest manifest;
    std::string version_dir;
};

struct StagePreflightResult {
    bool ok = false;
    bool saw_catalogue = false;
    std::vector<PreflightModuleCandidate> candidates;
    std::vector<std::pair<std::string, std::string>> module_errors;
    std::string stage_error;
};

// Shared pre-dlopen() production external-stage preflight used by BOTH Registry::scan()
// and run_installed_module_check(). Validates directory hygiene, production-catalogue.json,
// per-module child inventories, manifest catalogue agreement, non-empty manifest build_id
// on EVERY staged module, library presence, and (in full-stage mode) strict 6-module
// completeness counted from stage_root alone.
StagePreflightResult preflight_production_stage(const std::filesystem::path &stage_root,
                                                const std::string &expected_id = {},
                                                const std::string &expected_build_id = {},
                                                bool single_module_dir = false);

using Module = std::shared_ptr<const maya_module_v1>;
std::shared_ptr<maya_arch> create(const Module &module, const maya_core_v1 *core,
                                  const maya_model_files *files);

struct Paths {
    // Trusted absolute roots only. Empty paths disable the corresponding search.
    std::filesystem::path data, models, staged_models;
};

class Registry {
public:
    void set_production_mode(bool enabled) noexcept { production_mode_ = enabled; }
    bool production_mode() const noexcept { return production_mode_; }

    void scan(const Paths &paths);
    void builtin(const std::string &manifest, maya_module_entry_fn entry);
    const Manifest &manifest(const std::string &id) const;
    Module open(const std::string &id) const;
    Module open(const std::string &id, std::string *observed_loaded_path) const;
    Module select(const maya_file_view &view) const;
    Module select(const maya_file_view &view, std::string *observed_loaded_path) const;
    std::vector<std::string> installed_ids() const;
    const std::vector<std::string> &warnings() const { return warnings_; }

private:
    struct Record {
        Manifest manifest;
        std::filesystem::path library;
        maya_module_entry_fn entry;
        std::string version_dir;
    };
    bool production_mode_ = false;
    std::map<std::string, Record> records_;
    std::map<std::string, std::string> rejected_;
    std::vector<std::string> warnings_;
    void add(Record record);
    void validate_production_manifest(const Manifest &m, const std::string &version_dir) const;
};

// Generated for each host. Both builds use the same registry from here on.
Registry discover(const Paths &paths);

// Opens a strict production registry: when paths name an explicit staged module tree,
// loads verified shared modules strictly from that tree (zero built-in fallback).
Registry open_production_registry(const Paths &paths);

} // namespace maya::loader
