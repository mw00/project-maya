// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/blobs.md
#pragma once

#include "pack_abi.h"
#include "q4_dev.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace maya::backend {

// =============================================================================
// 1. Dynamic Backend Pack Loader (Semver ABI + build_id + Safe Dynamic Loading)
// =============================================================================

enum class PackLoadError : uint32_t {
    ok = 0,
    invalid_path,
    unsafe_file,
    dlopen_failed,
    missing_entry_symbol,
    null_descriptor,
    abi_major_mismatch,
    abi_minor_too_old,
    struct_size_mismatch,
    build_id_mismatch,
    pack_id_mismatch,
    vendor_id_mismatch,
    ops_table_invalid,
    duplicate_vendor,
    unknown_vendor,
    invalid_device_index,
    internal_error,
};

const char *pack_load_error_name(PackLoadError err) noexcept;

// Cross-platform RAII dynamic library handle.
// - Linux/Unix: dlopen(..., RTLD_NOW | RTLD_LOCAL) (prevents cross-pack symbol bleed)
//               plus pre-load no-follow file identity capture and dladdr symbol-owner proof.
// - Windows:    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) +
//               AddDllDirectory(verified_pack_dir) +
//               LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)
//               plus pre-load FILE_SHARE_READ identity capture and GetModuleHandleExW owner proof.
class DynamicLibrary {
public:
    struct FileIdentity {
        bool valid = false;
        uint64_t dev_or_vol = 0;
        uint64_t ino_or_idx = 0;
        uint64_t size = 0;
    };

    struct OpenResult {
        PackLoadError error = PackLoadError::ok;
        std::string detail;
        std::shared_ptr<DynamicLibrary> library;
        bool ok() const noexcept { return error == PackLoadError::ok && library != nullptr; }
    };

    DynamicLibrary() = default;
    ~DynamicLibrary();

    DynamicLibrary(const DynamicLibrary &) = delete;
    DynamicLibrary &operator=(const DynamicLibrary &) = delete;

    DynamicLibrary(DynamicLibrary &&other) noexcept;
    DynamicLibrary &operator=(DynamicLibrary &&other) noexcept;

    static OpenResult open(const std::filesystem::path &path,
                           bool require_regular_file = true) noexcept;

    bool is_open() const noexcept { return handle_ != nullptr; }
    const std::filesystem::path &path() const noexcept { return path_; }
    const std::filesystem::path &observed_path() const noexcept { return observed_path_; }
    const FileIdentity &verified_identity() const noexcept { return identity_; }

    // Resolves a symbol without throwing; returns nullptr on failure.
    void *resolve_symbol(const char *symbol_name, std::string *detail = nullptr) const noexcept;

    // Independently verifies that the resolved symbol belongs to the exact mapped
    // library image captured before load, and updates observed_path_out with the
    // OS-reported path (dladdr dli_fname / GetModuleFileNameW).
    bool verify_symbol_owner(void *sym,
                             std::filesystem::path *observed_path_out = nullptr,
                             std::string *detail = nullptr) const noexcept;

    template <class FnPtr>
    bool resolve_fn(const char *symbol_name, FnPtr &out_fn, std::string *detail = nullptr) const noexcept {
        static_assert(sizeof(FnPtr) == sizeof(void *), "function pointer size must match void *");
        void *sym = resolve_symbol(symbol_name, detail);
        if (!sym) {
            out_fn = nullptr;
            return false;
        }
        out_fn = reinterpret_cast<FnPtr>(sym);
        return true;
    }

    void close() noexcept;

private:
    explicit DynamicLibrary(void *handle,
                            std::filesystem::path path,
                            std::filesystem::path observed_path,
                            FileIdentity identity,
                            void *dll_dir_cookie = nullptr) noexcept;
    void *handle_ = nullptr;
    void *dll_dir_cookie_ = nullptr;
    std::filesystem::path path_;
    std::filesystem::path observed_path_;
    FileIdentity identity_{};
};

struct PackLoadPolicy {
    uint32_t expected_abi_major = MAYA_PACK_ABI_MAJOR;
    uint32_t min_abi_minor = MAYA_PACK_ABI_MINOR;
    std::string expected_build_id;
    std::string expected_pack_id;
    std::string expected_vendor_id;
    bool require_regular_file = true;
    bool validate_ops_table = true;
    bool allow_v1_fallback = false;
    bool require_installed_pack_id = true;
};

struct LoadedPackMetadata {
    uint32_t abi_major = 0;
    uint32_t abi_minor = 0;
    uint32_t flags = 0;
    std::string pack_id;
    std::string vendor_id;
    std::string build_id;
    std::filesystem::path library_path;
    bool is_builtin = false;
};

struct LoadedPack {
    LoadedPackMetadata meta;
    std::shared_ptr<DynamicLibrary> library;
    const maya_backend_ops_v1 *ops = nullptr;
};

struct PackLoadResult {
    PackLoadError error = PackLoadError::ok;
    std::string detail;
    LoadedPack pack;
    bool ok() const noexcept { return error == PackLoadError::ok; }
};

// Semver ABI handshake: exact major match and minor >= min_minor.
PackLoadError check_semver_handshake(uint32_t got_major, uint32_t got_minor,
                                     uint32_t expected_major, uint32_t min_minor,
                                     std::string *detail = nullptr) noexcept;

// Validates ops table header and required function pointers without throwing.
PackLoadError validate_backend_ops_table(const maya_backend_ops_v1 *ops,
                                         std::string *detail = nullptr) noexcept;

// Infers canonical vendor name ("cuda", "hip", "sycl", "cpu", "metal") from pack_id.
std::string infer_vendor_from_pack_id(const std::string &pack_id);

// Strict installed pack directory ID -> vendor mapping (shared by packs.cpp & probe).
std::string vendor_for_installed_pack_id(const std::string &pack_id);

struct InstalledPackCandidate {
    std::string pack_id;
    std::string vendor_id;
    std::filesystem::path library_path;
};

struct InstalledPacksDiscovery {
    std::filesystem::path packs_root;
    bool root_exists = false;
    bool root_ok = false;
    std::string root_error;
    std::map<std::string, InstalledPackCandidate> by_vendor;
    std::map<std::string, std::string> vendor_errors;
};

// Shared installed pack root resolution and vendor selection (used BEFORE mapping by both
// packs.cpp::discover_packs() and inspect.cpp::run_functional_backend_probe()).
// When `override_packs_root` is empty, resolves `<executable_dir>/packs`.
InstalledPacksDiscovery inspect_installed_packs_root(
    const std::filesystem::path &override_packs_root = {},
    const std::string &vendor_filter = {});

// Pre-load layout + local duplicate-vendor validation of a staged pack file:
// verifies .../packs/<id>/maya-backend-<id><suffix>, ordinary non-symlink ancestors,
// recognized installed pack ID, and single vendor selection inside that packs root
// BEFORE mapping the library.
bool validate_staged_pack_file_pre_load(const std::filesystem::path &pack_file,
                                        std::string &pack_id_out,
                                        std::string &vendor_id_out,
                                        std::filesystem::path &packs_root_out,
                                        std::string &err_out);

// Validates that a staged backend pack satisfies the exact installed layout & duplicate-vendor
// rules of discover_packs(): .../packs/<pack_id>/maya-backend-<pack_id><suffix>, ordinary
// non-symlink ancestors, and strictly one installed pack directory for `vendor_id` under `packs/`.
bool validate_installed_pack_layout(const std::filesystem::path &pack_file,
                                    const std::string &pack_id,
                                    const std::string &vendor_id,
                                    std::string &err_out);

// Loads and verifies a dynamic backend pack library (never throws / never UB).
PackLoadResult load_backend_pack(const std::filesystem::path &library_path,
                                 const PackLoadPolicy &policy) noexcept;

// =============================================================================
// 2. MAYA_BLOB_ENTRY Dynamic-LDS Device Blob Descriptor, Validator & Verifier
// =============================================================================

inline constexpr uint32_t kBlobHeaderMagic = 0x4D424C42u;       // "MBLB"
inline constexpr uint16_t kBlobHeaderVersion = 1u;
inline constexpr uint32_t kBlobMaxArgBytes = 4096u;
inline constexpr uint32_t kBlobMaxBlockThreads = 1024u;
inline constexpr uint32_t kBlobDefaultMaxLdsBytes = 48u * 1024u; // 48 KiB (49152 bytes)

enum BlobFlags : uint16_t {
    kBlobFlagNone = 0u,
    kBlobFlagGraphCaptureSafe = 1u << 0,
    kBlobFlagDynamicLds = 1u << 1,
    kBlobFlagRepeatable = 1u << 2,
    kBlobFlagRowInvariant = 1u << 3,
    kBlobFlagPartitionRows = 1u << 4,
};

enum class BlobImageFormat : uint32_t {
    unknown = 0,
    cuda_fatbin = 1,
    cuda_ptx = 2,
    hip_hsaco = 3,
    sycl_spirv = 4,
    cpu_emulated = 5,
};

struct BlobEntryHeader {
    uint32_t magic = kBlobHeaderMagic;
    uint16_t header_version = kBlobHeaderVersion;
    uint16_t flags = kBlobFlagNone;
    uint32_t arg_bytes = 0;
    uint32_t arg_align = 8;
    uint32_t min_lds_bytes = 0;
    uint32_t max_lds_bytes = kBlobDefaultMaxLdsBytes;
    uint32_t lds_align = 8;
    uint32_t max_block_threads = kBlobMaxBlockThreads;
    uint32_t warp_multiple = 0;
    BlobImageFormat image_format = BlobImageFormat::unknown;
    uint64_t image_size = 0;
    uint32_t image_crc32 = 0;
    char entry_name[64] = {};

    void set_entry_name(const char *name) noexcept;
    bool graph_capture_safe() const noexcept { return (flags & kBlobFlagGraphCaptureSafe) != 0; }
    bool uses_dynamic_lds() const noexcept { return (flags & kBlobFlagDynamicLds) != 0; }
    bool repeatable() const noexcept { return (flags & kBlobFlagRepeatable) != 0; }
    bool row_invariant() const noexcept { return (flags & kBlobFlagRowInvariant) != 0; }
    bool partition_rows() const noexcept { return (flags & kBlobFlagPartitionRows) != 0; }
};

struct BlobLaunchPlan {
    uint32_t grid_x = 0;
    uint32_t block_x = 0;
    uint32_t dynamic_lds_bytes = 0;
    uint32_t arg_bytes = 0;
    uint32_t device_lds_limit = kBlobDefaultMaxLdsBytes;
    bool in_graph_capture = false;
    bool allow_extended_lds = false;
};

enum class BlobValidationError : uint32_t {
    ok = 0,
    bad_magic,
    bad_version,
    empty_entry_name,
    invalid_entry_name,
    invalid_arg_bytes,
    invalid_arg_alignment,
    invalid_grid_or_block,
    invalid_lds_alignment,
    lds_below_minimum,
    lds_exceeds_limit,
    not_graph_capture_safe,
    invalid_image,
    checksum_mismatch,
    cpu_reference_mismatch,
    repeatability_mismatch,
    row_invariance_mismatch,
    partition_mismatch,
    guard_corrupted,
};

const char *blob_validation_error_name(BlobValidationError err) noexcept;

struct BlobValidationResult {
    BlobValidationError error = BlobValidationError::ok;
    std::string detail;
    bool ok() const noexcept { return error == BlobValidationError::ok; }
};

uint32_t blob_crc32(const void *data, size_t bytes) noexcept;
bool align_lds_bytes(uint32_t raw_bytes, uint32_t alignment, uint32_t &out_aligned) noexcept;

BlobValidationResult validate_blob_header(const BlobEntryHeader &header) noexcept;
BlobValidationResult validate_blob_image(const BlobEntryHeader &header,
                                         const void *image, size_t image_bytes) noexcept;
BlobValidationResult validate_blob_launch_plan(const BlobEntryHeader &header,
                                               const BlobLaunchPlan &plan) noexcept;

struct BlobVerifyShape {
    uint32_t rows = 1;
    uint32_t row_elems = 1;
    uint32_t block_x = 32;
    uint32_t dynamic_lds_bytes = 0;
    bool in_graph_capture = false;
};

// Verifies a u32 row-oriented blob runner against a canonical CPU reference
// (validating header, launch plans, guard sentinels, exact parity, repeatability,
// row-invariance, and row-partitioning when declared in header flags).
using BlobU32Runner = std::function<std::vector<uint32_t>(const std::vector<uint32_t> &input,
                                                          uint32_t row_elems,
                                                          const BlobLaunchPlan &plan)>;
using BlobU32CpuRef = std::function<std::vector<uint32_t>(const std::vector<uint32_t> &input,
                                                          uint32_t row_elems)>;

BlobValidationResult verify_blob_u32_against_cpu_ref(const BlobEntryHeader &header,
                                                     const std::vector<BlobVerifyShape> &shapes,
                                                     const BlobU32Runner &runner,
                                                     const BlobU32CpuRef &cpu_ref);

// Verifies an f32 row-oriented blob runner against a canonical CPU reference.
using BlobF32Runner = std::function<std::vector<float>(const std::vector<float> &input,
                                                       uint32_t row_elems,
                                                       const BlobLaunchPlan &plan)>;
using BlobF32CpuRef = std::function<std::vector<float>(const std::vector<float> &input,
                                                       uint32_t row_elems)>;

BlobValidationResult verify_blob_f32_against_cpu_ref(const BlobEntryHeader &header,
                                                     const std::vector<BlobVerifyShape> &shapes,
                                                     const BlobF32Runner &runner,
                                                     const BlobF32CpuRef &cpu_ref,
                                                     float abs_tol = 0.0f);

// =============================================================================
// 3. Mixed-Vendor Backend Pack Registry & (vendor_id, dev_index) Op Router
// =============================================================================

struct DeviceRoute {
    std::string vendor_id;
    int32_t dev_index = 0;

    bool operator==(const DeviceRoute &o) const noexcept {
        return dev_index == o.dev_index && vendor_id == o.vendor_id;
    }
    bool operator!=(const DeviceRoute &o) const noexcept { return !(*this == o); }
    bool operator<(const DeviceRoute &o) const noexcept {
        if (vendor_id != o.vendor_id) return vendor_id < o.vendor_id;
        return dev_index < o.dev_index;
    }
};

struct RoutedBlobModule {
    DeviceRoute route;
    uint32_t native_module = 0;
};

struct RoutedBlobKernel {
    DeviceRoute route;
    uint32_t native_fn = 0;
    BlobEntryHeader header{};
};

class MixedVendorPackRegistry {
public:
    MixedVendorPackRegistry() = default;
    ~MixedVendorPackRegistry();

    MixedVendorPackRegistry(const MixedVendorPackRegistry &) = delete;
    MixedVendorPackRegistry &operator=(const MixedVendorPackRegistry &) = delete;

    // Loads a dynamic backend pack and registers it under its vendor namespace.
    PackLoadResult load_pack(const std::filesystem::path &library_path,
                             const PackLoadPolicy &policy);

    // Registers an in-process / built-in backend ops table under a vendor namespace.
    PackLoadResult register_builtin(const std::string &vendor_id,
                                    const std::string &pack_id,
                                    const std::string &build_id,
                                    uint32_t abi_major,
                                    uint32_t abi_minor,
                                    const maya_backend_ops_v1 *ops,
                                    const PackLoadPolicy &policy);

    bool has_vendor(const std::string &vendor_id) const;
    std::vector<std::string> vendors() const;
    std::vector<DeviceRoute> list_routes() const;
    const LoadedPack *find_pack(const std::string &vendor_id) const;
    std::vector<q4_dev_info> vendor_devices(const std::string &vendor_id) const;
    bool validate_route(const DeviceRoute &route, PackLoadError *err_out = nullptr,
                        std::string *detail = nullptr) const noexcept;

    // Opens or returns the isolated single-device context for (vendor_id, dev_index).
    q4_dev_ops &open_route(const DeviceRoute &route, bool repeatable = true);

    // Routed device operations keyed by (vendor_id, dev_index).
    q4_dev_info device_info(const DeviceRoute &route);
    void *alloc(const DeviceRoute &route, size_t bytes, q4_mem kind = q4_mem::device);
    void release(const DeviceRoute &route, void *ptr, q4_mem kind = q4_mem::device);
    void copy(const DeviceRoute &route, int queue, void *dst, const void *src, size_t bytes);
    void fill(const DeviceRoute &route, int queue, void *dst, int byte_val, size_t bytes);
    void sync(const DeviceRoute &route, int queue = q4_queue_compute);

    // Bounded host-staged transfer across different vendors or devices.
    void copy_cross_vendor(const DeviceRoute &dst_route, void *dst,
                           const DeviceRoute &src_route, const void *src,
                           size_t bytes, size_t chunk_bytes = 8u << 20);

    // Routed graph capture helpers.
    void graph_begin(const DeviceRoute &route, int queue = q4_queue_compute);
    int graph_end(const DeviceRoute &route, int queue = q4_queue_compute);
    void graph_launch(const DeviceRoute &route, int graph_id, int queue = q4_queue_compute);
    void graph_free(const DeviceRoute &route, int graph_id);

    // Routed MAYA_BLOB_ENTRY dynamic-LDS blob loading & validated launching.
    RoutedBlobModule load_kernel_blob(const DeviceRoute &route,
                                      const BlobEntryHeader &header,
                                      const void *image, size_t image_bytes);
    RoutedBlobKernel get_kernel_fn(const RoutedBlobModule &mod,
                                   const BlobEntryHeader &header);
    void launch_custom_blob(const RoutedBlobKernel &kernel,
                            const BlobLaunchPlan &plan,
                            const void *args,
                            int queue = q4_queue_compute);

    // Explicitly closes all opened device contexts before packs are unloaded.
    void close_all() noexcept;

private:
    struct VendorSlot {
        LoadedPack pack;
        std::vector<q4_dev_info> devices;
    };

    std::map<std::string, VendorSlot> vendors_;
    std::map<DeviceRoute, std::unique_ptr<q4_dev_ops>> contexts_;
    std::vector<unsigned char> cross_vendor_staging_;
};

} // namespace maya::backend
