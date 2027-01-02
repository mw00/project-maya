// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#include "packs.h"
#include "client.h"
#include "pack_loader_h11.h"
#include "../loader/library.h"
#include "q4_os.h"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <stdexcept>

namespace maya::loader {
namespace fs = std::filesystem;

namespace {
std::atomic<uint64_t> g_discover_packs_calls{0};
std::atomic<DiscoverPacksObserver> g_discover_packs_observer{nullptr};
#ifdef MAYA_MONOLITH
std::string vendor_of(const std::string &id) {
    return maya::backend::vendor_for_installed_pack_id(id);
}
#else
// symlink_status alone can classify a Windows junction as a directory.
bool ordinary(const fs::path &path, fs::file_type kind) {
    std::error_code ec;
    const auto st = fs::symlink_status(path, ec);
    if (ec || st.type() != kind) return false;
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesW(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return false;
#endif
    return true;
}

Pack load(const fs::path &root, const std::string &id, const std::string &kind, bool allow_pack_v1) {
    const auto file = root / id / ("maya-backend-" + id + suffix);
    if (!ordinary(file, fs::file_type::regular))
        throw std::runtime_error("missing or unsafe library " + path_utf8(file));
    maya::backend::PackLoadPolicy policy{};
    policy.expected_abi_major = MAYA_PACK_ABI_MAJOR;
    policy.min_abi_minor = MAYA_PACK_ABI_MINOR;
    policy.expected_pack_id = id;
    policy.expected_vendor_id = kind;
    policy.expected_build_id = Q4_PACK_BUILD;
    policy.require_regular_file = true;
    policy.validate_ops_table = true;
    policy.allow_v1_fallback = allow_pack_v1;
    policy.require_installed_pack_id = true;

    auto loaded = maya::backend::load_backend_pack(file, policy);
    if (!loaded.ok()) {
        throw std::runtime_error(std::string(maya::backend::pack_load_error_name(loaded.error)) +
                                 ": " + loaded.detail);
    }
    q4::validate_backend(loaded.pack.ops);
    return {
        loaded.pack.meta.pack_id,
        std::move(loaded.pack.library),
        loaded.pack.ops,
        loaded.pack.meta.build_id,
        path_utf8(loaded.pack.meta.library_path),
    };
}
#endif
} // namespace

void set_discover_packs_observer(DiscoverPacksObserver fn) noexcept {
    g_discover_packs_observer.store(fn, std::memory_order_release);
}

uint64_t discover_packs_call_count() noexcept {
    return g_discover_packs_calls.load(std::memory_order_relaxed);
}

void reset_discover_packs_call_count() noexcept {
    g_discover_packs_calls.store(0u, std::memory_order_relaxed);
}

Packs discover_packs(const std::string &vendor, bool allow_pack_v1) {
    g_discover_packs_calls.fetch_add(1u, std::memory_order_relaxed);
    if (auto obs = g_discover_packs_observer.load(std::memory_order_acquire)) {
        obs(vendor);
    }
    Packs result;
    if (vendor == "cpu") return result;
#ifdef MAYA_MONOLITH
    const auto is_gpu_vendor = [](const std::string &v) {
        return v == "cuda" || v == "hip" || v == "sycl";
    };
    const auto wanted = [&](const std::string &kind) {
        if (vendor.empty() || vendor == kind) return true;
        const size_t plus = vendor.find('+');
        if (plus == std::string::npos || vendor.find('+', plus + 1u) != std::string::npos) return false;
        const std::string a = vendor.substr(0u, plus);
        const std::string b = vendor.substr(plus + 1u);
        return a != b && is_gpu_vendor(a) && is_gpu_vendor(b) && (kind == a || kind == b);
    };
    (void)allow_pack_v1;
    for (const auto &item : std::vector<Pack>{
#ifdef Q4_BUILTIN_q4_gpu
             {Q4_BUILTIN_q4_gpu, {}, maya_gpu_ops_v1(), Q4_PACK_BUILD, "builtin"},
#endif
#ifdef Q4_BUILTIN_q4_sycl
             {Q4_BUILTIN_q4_sycl, {}, maya_sycl_ops_v1(), Q4_PACK_BUILD, "builtin"},
#endif
         }) {
        const auto kind = vendor_of(item.id);
        if (wanted(kind)) {
            q4::validate_backend(item.ops);
            result.by_vendor.emplace(kind, item);
        }
    }
#else
    try {
        const auto disc = maya::backend::inspect_installed_packs_root({}, vendor);
        if (!disc.root_error.empty() || !disc.root_ok) {
            result.warnings.push_back(disc.root_error.empty()
                                          ? ("unsafe packs folder: " + path_utf8(disc.packs_root))
                                          : disc.root_error);
            return result;
        }
        if (!disc.root_exists) return result;
        for (const auto &[kind, err] : disc.vendor_errors) {
            (void) kind;
            result.warnings.push_back(err);
        }
        for (const auto &[kind, cand] : disc.by_vendor) {
            try {
                result.by_vendor.emplace(kind, load(disc.packs_root, cand.pack_id, kind, allow_pack_v1));
            } catch (const std::exception &e) {
                result.warnings.push_back(cand.pack_id + ": " + e.what() + ". Install the matching pack.");
            }
        }
    } catch (const std::exception &e) {
        result.warnings.push_back(e.what());
    }
#endif
    return result;
}

const maya_backend_ops_v1 *Packs::find(const std::string &vendor) const {
    const auto it = by_vendor.find(vendor);
    return it == by_vendor.end() ? nullptr : it->second.ops;
}

int Packs::list(bool devices) const {
    for (const auto &warning : warnings) std::cerr << "maya-core: " << warning << '\n';
    std::cout << "cpu";
    bool failed = !warnings.empty();
    for (const auto &[vendor, pack] : by_vendor) {
        if (!devices) {
            std::cout << ' ' << vendor;
            continue;
        }
        std::cout << "\n" << pack.id;
        try {
            const auto found = q4::probe_backend(pack.ops);
            if (found.empty()) std::cout << " (no devices)";
            for (const auto &d : found)
                std::cout << "\n  " << vendor << ':' << d.index << " " << d.name << " " << d.arch;
        } catch (const std::exception &e) {
            std::cerr << "maya-core: " << pack.id << " probe failed: " << e.what() << '\n';
            failed = true;
        }
    }
    std::cout << '\n';
    return devices && failed ? 1 : 0;
}

} // namespace maya::loader
