// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md, docs/maya-core/spec/blobs.md
//
// Task H11 verification suite:
//   1. Real dlopen(RTLD_NOW|RTLD_LOCAL) / LoadLibraryExW dynamic pack loading
//      with semver ABI handshake, build_id check, negative rejection (ABI mismatch,
//      build-id mismatch, missing entry, corrupt file, symlink, invalid path,
//      incomplete ops table), and RTLD_LOCAL symbol-bleed isolation proof.
//   2. MixedVendorPackRegistry: simultaneous multi-vendor packs (cuda + sycl +
//      hip v1 + builtin cpu), isolated per-vendor device namespaces, op routing
//      by (vendor_id, dev_index), bounded cross-vendor transfers, and routed
//      blob + graph execution.
//   3. MAYA_BLOB_ENTRY dynamic-LDS device blob descriptor, BlobLaunchPlan
//      alignment & 48 KiB limit checks, graph-capture safety metadata, C++20
//      coroutine emulation, and CPU-reference execution verifier.

#include "maya/maya_gpu.h"
#include "q4_gpu_caps.h"
#include "src/backend/pack_loader_h11.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_h11_pack_blob_loader_test FAIL: " + msg);
}

// =============================================================================
// Real MAYA_BLOB_ENTRY dynamic-LDS kernels compiled in C++20 via maya_gpu.h
// =============================================================================

struct H11ReverseArgs {
    maya_u64 input;
    maya_u64 output;
    maya_u32 count;
    maya_u32 bias;
};
static_assert(sizeof(H11ReverseArgs) == 24 && offsetof(H11ReverseArgs, count) == 16);

MAYA_BLOB_ENTRY(h11_reverse_bias_u32, H11ReverseArgs) {
    const maya_u32 lane = MAYA_LANE;
    const maya_u64 base = static_cast<maya_u64>(MAYA_GROUP) * args.count;
    if (lane < args.count) {
        MAYA_LOCAL(maya_u32)[lane] = MAYA_GLOBAL(const maya_u32, args.input)[base + lane];
    }
    MAYA_BARRIER();
    if (lane < args.count) {
        MAYA_GLOBAL(maya_u32, args.output)[base + lane] =
            MAYA_LOCAL(maya_u32)[args.count - 1u - lane] + args.bias;
    }
    MAYA_RETURN();
}

struct H11ScaleShiftArgs {
    maya_u64 input;
    maya_u64 output;
    maya_u32 count;
    float scale;
    float shift;
    maya_u32 pad;
};
static_assert(sizeof(H11ScaleShiftArgs) == 32);

MAYA_BLOB_ENTRY(h11_scale_shift_lds_f32, H11ScaleShiftArgs) {
    const maya_u32 lane = MAYA_LANE;
    const maya_u64 base = static_cast<maya_u64>(MAYA_GROUP) * args.count;
    if (lane < args.count) {
        MAYA_LOCAL(float)[lane] = MAYA_GLOBAL(const float, args.input)[base + lane] * args.scale;
    }
    MAYA_BARRIER();
    if (lane < args.count) {
        MAYA_GLOBAL(float, args.output)[base + lane] =
            MAYA_LOCAL(float)[args.count - 1u - lane] + args.shift;
    }
    MAYA_RETURN();
}

MAYA_BLOB_ENTRY(h11_overflow_lds_bad, H11ReverseArgs) {
    const maya_u32 lane = MAYA_LANE;
    if (lane == 0u) {
        // Deliberately write past the requested dynamic LDS byte count.
        MAYA_LOCAL(maya_u32)[args.count + 1u] = 0x12345678u;
    }
    MAYA_BARRIER();
    MAYA_RETURN();
}

// =============================================================================
// Built-in CPU stub backend table for mixed-vendor (cuda + sycl + hip + cpu)
// =============================================================================

struct BuiltinCpuCtx {
    std::map<void *, std::vector<uint8_t>> allocs;
};

template <class... Args>
const char *cpu_stub_unused(Args...) {
    return "cpu stub op unused";
}

const maya_backend_ops_v1 *builtin_cpu_ops() {
    static const maya_backend_ops_v1 ops = [] {
        maya_backend_ops_v1 t{};
        t.abi_major = MAYA_BACKEND_ABI_MAJOR;
        t.struct_size = sizeof(t);
        t.probe = [](void *user, maya_device_sink_v1 sink) -> const char * {
            static const q4_gpu_caps caps{};
            maya_device_info_v1 d{};
            d.backend = "cpu";
            d.name = "builtin-cpu-ref";
            d.arch = "x86_64";
            d.index = 0;
            d.warp = 1;
            d.n_cu = 8;
            d.lds_max = 48u * 1024u;
            d.caps = &caps;
            return sink(user, &d) ? "sink rejected" : nullptr;
        };
        t.create = [](const int32_t *ids, size_t n, uint8_t, void **out) -> const char * {
            if (!ids || n != 1 || ids[0] != 0 || !out) return "bad cpu dev";
            *out = new BuiltinCpuCtx{};
            return nullptr;
        };
        t.destroy = [](void *raw) { delete static_cast<BuiltinCpuCtx *>(raw); };
        t.n_devices = [](void *, int32_t *n) -> const char * { *n = 1; return nullptr; };
        t.info = [](void *, int32_t dev, void *user, maya_device_sink_v1 sink) -> const char * {
            if (dev != 0) return "bad dev";
            static const q4_gpu_caps caps{};
            maya_device_info_v1 d{};
            d.backend = "cpu";
            d.name = "builtin-cpu-ref";
            d.arch = "x86_64";
            d.index = 0;
            d.warp = 1;
            d.n_cu = 8;
            d.lds_max = 48u * 1024u;
            d.caps = &caps;
            return sink(user, &d) ? "sink rejected" : nullptr;
        };
        t.alloc = [](void *raw, int32_t dev, size_t n, uint8_t, void **out) -> const char * {
            if (!raw || dev != 0 || !out) return "bad alloc";
            auto *ctx = static_cast<BuiltinCpuCtx *>(raw);
            std::vector<uint8_t> buf(std::max<size_t>(1u, n), 0u);
            void *p = buf.data();
            ctx->allocs.emplace(p, std::move(buf));
            *out = p;
            return nullptr;
        };
        t.release = [](void *raw, int32_t dev, void *p, uint8_t) -> const char * {
            if (!raw || dev != 0) return "bad release";
            auto *ctx = static_cast<BuiltinCpuCtx *>(raw);
            if (p && ctx->allocs.erase(p) == 0) return "foreign cpu ptr";
            return nullptr;
        };
        t.copy = [](void *, const q4_launch *l, void *dst, const void *src, size_t n) -> const char * {
            if (!l || l->dev != 0) return "bad copy";
            if (n > 0) std::memcpy(dst, src, n);
            return nullptr;
        };
        t.copy_peer = [](void *, int32_t d, void *dst, int32_t s, const void *src, size_t n) -> const char * {
            if (d != 0 || s != 0) return "bad copy_peer";
            if (n > 0) std::memcpy(dst, src, n);
            return nullptr;
        };
        t.fill = [](void *, const q4_launch *l, void *dst, int32_t b, size_t n) -> const char * {
            if (!l || l->dev != 0) return "bad fill";
            if (n > 0) std::memset(dst, b, n);
            return nullptr;
        };
        t.event_record = cpu_stub_unused;
        t.event_wait = cpu_stub_unused;
        t.event_done = cpu_stub_unused;
        t.event_free = cpu_stub_unused;
        t.sync = [](void *, const q4_launch *l) -> const char * { return (l && l->dev == 0) ? nullptr : "bad sync"; };
        t.graph_begin = cpu_stub_unused;
        t.graph_end = cpu_stub_unused;
        t.graph_launch = cpu_stub_unused;
        t.graph_free = cpu_stub_unused;
        t.load_kernel_blob = cpu_stub_unused;
        t.get_kernel_fn = cpu_stub_unused;
        t.launch_custom = cpu_stub_unused;
#define CPU_STUB_FAM(name, type) t.name = cpu_stub_unused;
        Q4_DEV_FAMILIES(CPU_STUB_FAM)
#undef CPU_STUB_FAM
        t.fb = cpu_stub_unused;
        return t;
    }();
    return &ops;
}

void test_dynamic_pack_loader_and_negative_rejection() {
    using namespace maya::backend;
    namespace fs = std::filesystem;

    const fs::path p_valid_cuda = fs::path(Q4_H11_MOCK_VALID_CUDA);
    const fs::path p_valid_sycl = fs::path(Q4_H11_MOCK_VALID_SYCL);
    const fs::path p_abi_bad = fs::path(Q4_H11_MOCK_ABI_MISMATCH);
    const fs::path p_build_bad = fs::path(Q4_H11_MOCK_BUILD_MISMATCH);
    const fs::path p_missing = fs::path(Q4_H11_MOCK_MISSING_ENTRY);
    const fs::path p_v1_hip = fs::path(Q4_H11_MOCK_V1_VALID_HIP);

    PackLoadPolicy base_policy{};
    base_policy.expected_abi_major = MAYA_PACK_ABI_MAJOR;
    base_policy.min_abi_minor = 1u;
    base_policy.expected_build_id = "h11-build-2026";

    // 1. Valid CUDA v2 pack (major=1, minor=2 >= min_minor=1).
    {
        auto r = load_backend_pack(p_valid_cuda, base_policy);
        require(r.ok(), "valid_cuda should load: " + r.detail);
        require(r.pack.meta.abi_major == 1u && r.pack.meta.abi_minor == 2u, "valid_cuda semver");
        require(r.pack.meta.vendor_id == "cuda" && r.pack.meta.pack_id == "cuda12", "valid_cuda identity");
        require(r.pack.meta.build_id == "h11-build-2026", "valid_cuda build_id");
        require(r.pack.library && r.pack.library->is_open(), "valid_cuda library handle open");
    }

    // 2. Semver minor handshake: valid_sycl (minor=1) passes min_minor=1, fails min_minor=2.
    {
        auto r_ok = load_backend_pack(p_valid_sycl, base_policy);
        require(r_ok.ok(), "valid_sycl should pass min_minor=1: " + r_ok.detail);

        PackLoadPolicy stricter = base_policy;
        stricter.min_abi_minor = 2u;
        auto r_old = load_backend_pack(p_valid_sycl, stricter);
        require(!r_old.ok() && r_old.error == PackLoadError::abi_minor_too_old,
                "valid_sycl must fail abi_minor_too_old when min_minor=2");
    }

    // 3. ABI major mismatch pack.
    {
        auto r = load_backend_pack(p_abi_bad, base_policy);
        require(!r.ok() && r.error == PackLoadError::abi_major_mismatch,
                "abi_mismatch must fail with abi_major_mismatch, got " +
                    std::string(pack_load_error_name(r.error)));
    }

    // 4. build_id mismatch pack.
    {
        auto r = load_backend_pack(p_build_bad, base_policy);
        require(!r.ok() && r.error == PackLoadError::build_id_mismatch,
                "build_mismatch must fail with build_id_mismatch, got " +
                    std::string(pack_load_error_name(r.error)));
    }

    // 5. Missing entry symbol pack.
    {
        auto r = load_backend_pack(p_missing, base_policy);
        require(!r.ok() && r.error == PackLoadError::missing_entry_symbol,
                "missing_entry must fail with missing_entry_symbol, got " +
                    std::string(pack_load_error_name(r.error)));
    }

    // 6. Legacy v1 fallback & semver minor enforcement (default policy rejects v1).
    {
        PackLoadPolicy default_pol{};
        require(!default_pol.allow_v1_fallback && default_pol.min_abi_minor == MAYA_PACK_ABI_MINOR,
                "default PackLoadPolicy must require v2 ABI 1.1 and disallow v1 fallback");

        auto r_default_reject = load_backend_pack(p_v1_hip, base_policy);
        require(!r_default_reject.ok() && r_default_reject.error == PackLoadError::missing_entry_symbol,
                "v1_hip must be rejected under default policy (allow_v1_fallback=false)");

        PackLoadPolicy v1_policy = base_policy;
        v1_policy.allow_v1_fallback = true;
#ifdef _WIN32
        v1_policy.require_installed_pack_id = false;
#endif
        auto r_ok = load_backend_pack(p_v1_hip, v1_policy);
        require(r_ok.ok() && r_ok.pack.meta.vendor_id == "hip" && r_ok.pack.meta.abi_minor == 0u,
                "v1_hip should load via v1 fallback when explicitly opted in (without lowering v2 min_minor): " + r_ok.detail);

        PackLoadPolicy v2_min_too_high = base_policy;
        v2_min_too_high.allow_v1_fallback = true;
        v2_min_too_high.min_abi_minor = 99u;
        auto r_too_old = load_backend_pack(p_valid_cuda, v2_min_too_high);
        require(!r_too_old.ok() && r_too_old.error == PackLoadError::abi_minor_too_old,
                "v2 pack must still enforce min_abi_minor even when allow_v1_fallback=true");
    }

    // 7. Relative path, non-existent path, corrupt library file, and symlink rejection.
    {
        auto r_rel = load_backend_pack(fs::path("relative/path/pack.so"), base_policy);
        require(!r_rel.ok() && r_rel.error == PackLoadError::invalid_path,
                "relative path must return invalid_path");

        const fs::path tmp_dir = fs::temp_directory_path() / "maya_h11_pack_loader_test";
        fs::create_directories(tmp_dir);

        const fs::path missing_file = tmp_dir / "does_not_exist.so";
        std::error_code ec;
        fs::remove(missing_file, ec);
        auto r_missing = load_backend_pack(missing_file, base_policy);
        require(!r_missing.ok() && r_missing.error == PackLoadError::invalid_path,
                "missing file must return invalid_path");

        const fs::path corrupt_file = tmp_dir / "corrupt_pack.so";
        {
            std::ofstream ofs(corrupt_file, std::ios::binary | std::ios::trunc);
            const char junk[] = "NOT_AN_ELF_OR_PE_BINARY_CORRUPT_HEADER_0123456789";
            ofs.write(junk, sizeof(junk));
        }
        auto r_corrupt = load_backend_pack(corrupt_file, base_policy);
        require(!r_corrupt.ok() && r_corrupt.error == PackLoadError::dlopen_failed,
                "corrupt library must return dlopen_failed cleanly without crash");
        fs::remove(corrupt_file, ec);

#if !defined(_WIN32)
        const fs::path link_file = tmp_dir / "symlink_pack.so";
        fs::remove(link_file, ec);
        fs::create_symlink(p_valid_cuda, link_file, ec);
        if (!ec) {
            auto r_link = load_backend_pack(link_file, base_policy);
            require(!r_link.ok() && r_link.error == PackLoadError::unsafe_file,
                    "symlink pack must be rejected with unsafe_file");
            fs::remove(link_file, ec);
        }
#endif
        fs::remove(tmp_dir, ec);
    }

    // 8. Incomplete / malformed ops table validation (never throws or UB).
    {
        maya_backend_ops_v1 bad_ops = *builtin_cpu_ops();
        bad_ops.sync = nullptr;
        std::string err;
        require(validate_backend_ops_table(&bad_ops, &err) == PackLoadError::ops_table_invalid,
                "null required op pointer must fail ops_table_invalid");
        require(validate_backend_ops_table(nullptr, &err) == PackLoadError::ops_table_invalid,
                "null ops table must fail ops_table_invalid");
    }

    std::cout << "  PASS dynamic pack loader (semver ABI, build_id, missing-entry, corrupt, symlink, ops table)\n";
}

void test_mixed_vendor_registry_and_rtld_local_isolation() {
    using namespace maya::backend;
    namespace fs = std::filesystem;

    MixedVendorPackRegistry reg;
    PackLoadPolicy pol{};
    pol.expected_abi_major = MAYA_PACK_ABI_MAJOR;
    pol.min_abi_minor = 1u;
    pol.expected_build_id = "h11-build-2026";

    // Simultaneously load cuda (.so v2) + sycl (.so v2) + hip (.so v1) + builtin cpu.
    auto r_cuda = reg.load_pack(fs::path(Q4_H11_MOCK_VALID_CUDA), pol);
    require(r_cuda.ok(), "registry load cuda: " + r_cuda.detail);

    auto r_sycl = reg.load_pack(fs::path(Q4_H11_MOCK_VALID_SYCL), pol);
    require(r_sycl.ok(), "registry load sycl: " + r_sycl.detail);

    PackLoadPolicy pol_v1 = pol;
    pol_v1.min_abi_minor = 0u;
    pol_v1.allow_v1_fallback = true;
    auto r_hip = reg.load_pack(fs::path(Q4_H11_MOCK_V1_VALID_HIP), pol_v1);
    require(r_hip.ok(), "registry load hip v1: " + r_hip.detail);

    auto r_cpu = reg.register_builtin("cpu", "cpu", "h11-build-2026",
                                      MAYA_PACK_ABI_MAJOR, 1u, builtin_cpu_ops(), pol);
    require(r_cpu.ok(), "registry register builtin cpu: " + r_cpu.detail);

    // Duplicate vendor registration must be rejected.
    auto r_dup = reg.load_pack(fs::path(Q4_H11_MOCK_VALID_CUDA), pol);
    require(!r_dup.ok() && r_dup.error == PackLoadError::duplicate_vendor,
            "duplicate vendor must be rejected");

    // Verify RTLD_LOCAL isolation: cuda tag=101, sycl tag=202, hip tag=303 (zero symbol bleed!).
    const auto cuda0 = reg.device_info({"cuda", 0});
    const auto cuda1 = reg.device_info({"cuda", 1});
    const auto sycl0 = reg.device_info({"sycl", 0});
    const auto sycl1 = reg.device_info({"sycl", 1});
    const auto hip0 = reg.device_info({"hip", 0});
    const auto cpu0 = reg.device_info({"cpu", 0});

    require(cuda0.clock_khz == 101000u && cuda1.clock_khz == 101001u,
            "cuda RTLD_LOCAL tag mismatch (possible symbol bleed)");
    require(sycl0.clock_khz == 202000u && sycl1.clock_khz == 202001u,
            "sycl RTLD_LOCAL tag mismatch (possible symbol bleed)");
    require(hip0.clock_khz == 303000u,
            "hip RTLD_LOCAL tag mismatch (possible symbol bleed)");
    require(cpu0.backend == "cpu" && cpu0.index == 0, "cpu route info mismatch");
#if !defined(_WIN32)
    require(dlsym(RTLD_DEFAULT, "h11_symbol_bleed_probe") == nullptr,
            "RTLD_LOCAL violated: h11_symbol_bleed_probe leaked into global symbol namespace");
#endif

    // Verify isolated namespace listing and invalid route rejection.
    const auto routes = reg.list_routes();
    require(routes.size() == 6u, "expected 6 total device routes across 4 vendors");
    PackLoadError route_err = PackLoadError::ok;
    require(!reg.validate_route({"unknown_vendor", 0}, &route_err) &&
                route_err == PackLoadError::unknown_vendor,
            "unknown vendor route must fail");
    require(!reg.validate_route({"cuda", 7}, &route_err) &&
                route_err == PackLoadError::invalid_device_index,
            "out-of-range dev_index must fail");

    // Verify routed allocations and >8 MiB multi-chunk cross-vendor copy (cuda:1 -> sycl:0 -> cpu:0).
    const size_t xfer_bytes = (8u << 20) + 4099u; // > 8 MiB forces multi-chunk staging
    std::vector<uint8_t> h_src(xfer_bytes);
    for (size_t i = 0; i < xfer_bytes; ++i) {
        h_src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    void *d_cuda1 = reg.alloc({"cuda", 1}, xfer_bytes);
    void *d_sycl0 = reg.alloc({"sycl", 0}, xfer_bytes);
    void *d_cpu0 = reg.alloc({"cpu", 0}, xfer_bytes);
    reg.copy({"cuda", 1}, q4_queue_compute, d_cuda1, h_src.data(), xfer_bytes);
    reg.fill({"sycl", 0}, q4_queue_compute, d_sycl0, 0x5A, xfer_bytes);
    reg.copy_cross_vendor({"sycl", 0}, d_sycl0, {"cuda", 1}, d_cuda1, xfer_bytes, 2u << 20);
    reg.copy_cross_vendor({"cpu", 0}, d_cpu0, {"sycl", 0}, d_sycl0, xfer_bytes, 2u << 20);
    std::vector<uint8_t> h_got(xfer_bytes, 0u);
    reg.copy({"cpu", 0}, q4_queue_compute, h_got.data(), d_cpu0, xfer_bytes);
    reg.sync({"cpu", 0});
    require(h_got == h_src, "multi-chunk cross-vendor transfer mismatch");
    reg.release({"cuda", 1}, d_cuda1);
    reg.release({"sycl", 0}, d_sycl0);
    reg.release({"cpu", 0}, d_cpu0);

    // Verify routed blob loading, LaunchPlan validation, and captured graph replay on cuda:0 & sycl:1.
    const std::vector<uint8_t> fake_img(64u, 0xABu);
    BlobEntryHeader hdr{};
    hdr.set_entry_name("reverse_row");
    hdr.flags = kBlobFlagGraphCaptureSafe | kBlobFlagDynamicLds | kBlobFlagRepeatable |
                kBlobFlagRowInvariant | kBlobFlagPartitionRows;
    hdr.arg_bytes = sizeof(H11ReverseArgs);
    hdr.arg_align = 8u;
    hdr.min_lds_bytes = 4u;
    hdr.max_lds_bytes = kBlobDefaultMaxLdsBytes;
    hdr.lds_align = 4u;
    hdr.max_block_threads = 256u;
    hdr.image_format = BlobImageFormat::cuda_fatbin;
    hdr.image_size = fake_img.size();
    hdr.image_crc32 = blob_crc32(fake_img.data(), fake_img.size());

    for (const DeviceRoute &rt : std::vector<DeviceRoute>{{"cuda", 0}, {"sycl", 1}}) {
        auto mod = reg.load_kernel_blob(rt, hdr, fake_img.data(), fake_img.size());
        auto fn = reg.get_kernel_fn(mod, hdr);
        const uint32_t rows = 5u, count = 13u, bias = 0x80000003u;
        const size_t nbytes = static_cast<size_t>(rows) * count * sizeof(uint32_t);
        void *d_in = reg.alloc(rt, nbytes);
        void *d_out = reg.alloc(rt, nbytes);

        std::vector<uint32_t> h_in(rows * count), h_out(rows * count, 0u);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = static_cast<uint32_t>(i * 19u + 3u);
        reg.copy(rt, q4_queue_compute, d_in, h_in.data(), nbytes);

        H11ReverseArgs args{static_cast<maya_u64>(reinterpret_cast<uintptr_t>(d_in)),
                            static_cast<maya_u64>(reinterpret_cast<uintptr_t>(d_out)),
                            count, bias};
        BlobLaunchPlan plan{};
        plan.grid_x = rows;
        plan.block_x = 32u;
        plan.dynamic_lds_bytes = count * 4u;
        plan.arg_bytes = sizeof(args);
        plan.in_graph_capture = true;

        reg.graph_begin(rt);
        reg.launch_custom_blob(fn, plan, &args);
        const int g = reg.graph_end(rt);
        reg.graph_launch(rt, g);
        reg.copy(rt, q4_queue_compute, h_out.data(), d_out, nbytes);
        reg.sync(rt);

        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < count; ++c) {
                const uint32_t want = h_in[r * count + (count - 1u - c)] + bias;
                require(h_out[r * count + c] == want, "routed graph blob output mismatch");
            }
        }
        reg.graph_free(rt, g);
        reg.release(rt, d_in);
        reg.release(rt, d_out);
    }

    reg.close_all();
    std::cout << "  PASS MixedVendorPackRegistry (4 vendors, RTLD_LOCAL isolation, cross-vendor copy, routed graph blob)\n";
}

void test_blob_descriptor_validator_and_cpu_reference_verifier() {
    using namespace maya::backend;

    // 1. align_lds_bytes helper checks.
    {
        uint32_t out = 0;
        require(align_lds_bytes(13u, 8u, out) && out == 16u, "align_lds_bytes(13, 8) == 16");
        require(align_lds_bytes(48u * 1024u, 16u, out) && out == 48u * 1024u, "align 48KiB");
        require(!align_lds_bytes(16u, 3u, out), "non-power-of-two align rejected");
        require(!align_lds_bytes(16u, 512u, out), "excessive align rejected");
    }

    // 2. BlobEntryHeader & BlobLaunchPlan validation (LDS alignment, 48 KiB limit, graph capture safety).
    BlobEntryHeader hdr{};
    hdr.set_entry_name("h11_reverse_bias_u32");
    hdr.flags = kBlobFlagGraphCaptureSafe | kBlobFlagDynamicLds | kBlobFlagRepeatable |
                kBlobFlagRowInvariant | kBlobFlagPartitionRows;
    hdr.arg_bytes = sizeof(H11ReverseArgs);
    hdr.arg_align = 8u;
    hdr.min_lds_bytes = 8u;
    hdr.max_lds_bytes = kBlobDefaultMaxLdsBytes;
    hdr.lds_align = 8u;
    hdr.max_block_threads = 256u;
    hdr.warp_multiple = 16u;
    hdr.image_format = BlobImageFormat::cpu_emulated;

    require(validate_blob_header(hdr).ok(), "valid header should pass");

    {
        BlobEntryHeader bad = hdr;
        bad.magic = 0x12345678u;
        require(validate_blob_header(bad).error == BlobValidationError::bad_magic, "bad_magic");

        bad = hdr;
        bad.header_version = 99u;
        require(validate_blob_header(bad).error == BlobValidationError::bad_version, "bad_version");

        bad = hdr;
        bad.set_entry_name("");
        require(validate_blob_header(bad).error == BlobValidationError::empty_entry_name, "empty_entry_name");

        bad = hdr;
        bad.set_entry_name("123-not-ident");
        require(validate_blob_header(bad).error == BlobValidationError::invalid_entry_name, "invalid_entry_name");

        bad = hdr;
        bad.arg_bytes = 4097u;
        require(validate_blob_header(bad).error == BlobValidationError::invalid_arg_bytes, "oversized arg_bytes");

        bad = hdr;
        bad.lds_align = 2u;
        require(validate_blob_header(bad).error == BlobValidationError::invalid_lds_alignment,
                "dynamic LDS < 4 byte align rejected");
    }

    {
        BlobLaunchPlan plan{};
        plan.grid_x = 4u;
        plan.block_x = 32u;
        plan.dynamic_lds_bytes = kBlobDefaultMaxLdsBytes; // exact 48 KiB boundary
        plan.arg_bytes = sizeof(H11ReverseArgs);
        plan.in_graph_capture = true;
        require(validate_blob_launch_plan(hdr, plan).ok(), "exact 48 KiB LDS boundary must pass");

        // Exceed 48 KiB limit (49152 + 8).
        BlobLaunchPlan over_lds = plan;
        over_lds.dynamic_lds_bytes = kBlobDefaultMaxLdsBytes + 8u;
        require(validate_blob_launch_plan(hdr, over_lds).error == BlobValidationError::lds_exceeds_limit,
                "dynamic LDS > 48 KiB must fail lds_exceeds_limit");

        // Unaligned dynamic LDS (not multiple of 8).
        BlobLaunchPlan unaligned_lds = plan;
        unaligned_lds.dynamic_lds_bytes = 20u;
        require(validate_blob_launch_plan(hdr, unaligned_lds).error == BlobValidationError::invalid_lds_alignment,
                "unaligned dynamic LDS must fail invalid_lds_alignment");

        // Below minimum LDS.
        BlobLaunchPlan below_min = plan;
        below_min.dynamic_lds_bytes = 0u;
        require(validate_blob_launch_plan(hdr, below_min).error == BlobValidationError::lds_below_minimum,
                "dynamic LDS < min_lds_bytes must fail");

        // Non-graph-capture-safe metadata rejection.
        BlobEntryHeader unsafe_hdr = hdr;
        unsafe_hdr.flags &= static_cast<uint16_t>(~kBlobFlagGraphCaptureSafe);
        require(validate_blob_launch_plan(unsafe_hdr, plan).error == BlobValidationError::not_graph_capture_safe,
                "graph capture on non-capture-safe blob must fail not_graph_capture_safe");

        // Warp multiple violation.
        BlobLaunchPlan bad_warp = plan;
        bad_warp.block_x = 24u;
        require(validate_blob_launch_plan(hdr, bad_warp).error == BlobValidationError::invalid_grid_or_block,
                "block_x not multiple of warp_multiple must fail");

        // Arg byte mismatch.
        BlobLaunchPlan bad_arg = plan;
        bad_arg.arg_bytes = 16u;
        require(validate_blob_launch_plan(hdr, bad_arg).error == BlobValidationError::invalid_arg_bytes,
                "plan.arg_bytes mismatch must fail");
    }

    // 3. Image checksum validation.
    {
        const std::vector<uint8_t> img = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        BlobEntryHeader img_hdr = hdr;
        img_hdr.image_format = BlobImageFormat::sycl_spirv;
        img_hdr.image_size = img.size();
        img_hdr.image_crc32 = blob_crc32(img.data(), img.size());
        require(validate_blob_image(img_hdr, img.data(), img.size()).ok(), "valid SPIR-V image passes");

        std::vector<uint8_t> flipped = img;
        flipped[3] ^= 0xFFu;
        require(validate_blob_image(img_hdr, flipped.data(), flipped.size()).error ==
                    BlobValidationError::checksum_mismatch,
                "corrupted blob image must fail checksum_mismatch");
    }

    // 4. Execute REAL MAYA_BLOB_ENTRY dynamic-LDS u32 kernel via maya::gpu::emulate & verify vs CPU ref.
    {
        constexpr uint32_t kBias = 0x80000003u;
        constexpr uint32_t kGuard = 0xdeadc0deu;
        BlobEntryHeader u32_hdr = hdr;
        u32_hdr.lds_align = 4u;
        u32_hdr.min_lds_bytes = 4u;
        u32_hdr.warp_multiple = 16u;

        auto cpu_ref = [](const std::vector<uint32_t> &in, uint32_t count) {
            std::vector<uint32_t> out(in);
            for (size_t s = 0; s < out.size(); s += count) {
                std::reverse(out.begin() + static_cast<ptrdiff_t>(s),
                             out.begin() + static_cast<ptrdiff_t>(s + count));
            }
            for (uint32_t &v : out) v += kBias;
            return out;
        };

        auto emu_runner = [&](const std::vector<uint32_t> &in, uint32_t count, const BlobLaunchPlan &plan) {
            std::vector<uint32_t> guarded(in.size() + 2u, kGuard);
            H11ReverseArgs args{
                static_cast<maya_u64>(reinterpret_cast<uintptr_t>(in.data())),
                static_cast<maya_u64>(reinterpret_cast<uintptr_t>(guarded.data() + 1u)),
                count,
                kBias,
            };
            maya::gpu::emulate(h11_reverse_bias_u32, plan.grid_x, plan.block_x, args, plan.dynamic_lds_bytes);
            require(guarded.front() == kGuard && guarded.back() == kGuard, "output guard overwritten");
            return std::vector<uint32_t>(guarded.begin() + 1u, guarded.end() - 1u);
        };

        const std::vector<BlobVerifyShape> shapes = {
            {1u, 1u, 16u, 4u, true},
            {7u, 13u, 16u, 13u * 4u, true},
            {9u, 29u, 32u, 29u * 4u, true},
            {16u, 64u, 64u, 64u * 4u, true},
        };
        const auto vres = verify_blob_u32_against_cpu_ref(u32_hdr, shapes, emu_runner, cpu_ref);
        require(vres.ok(), "u32 MAYA_BLOB_ENTRY CPU-ref verification failed: " + vres.detail);

        // Negative verifier checks: bad reference, non-repeatable, row-leak, partition error.
        auto bad_ref = [&](const std::vector<uint32_t> &in, uint32_t count) {
            auto r = cpu_ref(in, count);
            r.front() ^= 1u;
            return r;
        };
        require(verify_blob_u32_against_cpu_ref(u32_hdr, shapes, emu_runner, bad_ref).error ==
                    BlobValidationError::cpu_reference_mismatch,
                "verifier must detect CPU reference mismatch");

        int call_n = 0;
        auto flaky_runner = [&](const std::vector<uint32_t> &in, uint32_t count, const BlobLaunchPlan &plan) {
            auto out = emu_runner(in, count, plan);
            if (++call_n == 3) out.front() ^= 1u;
            return out;
        };
        require(verify_blob_u32_against_cpu_ref(u32_hdr, shapes, flaky_runner, cpu_ref).error ==
                    BlobValidationError::repeatability_mismatch,
                "verifier must detect non-repeatable execution");

        auto leaky_runner = [&](const std::vector<uint32_t> &in, uint32_t count, const BlobLaunchPlan &plan) {
            auto out = emu_runner(in, count, plan);
            if (plan.grid_x > 1u) out.back() ^= 1u;
            return out;
        };
        require(verify_blob_u32_against_cpu_ref(u32_hdr, shapes, leaky_runner, cpu_ref).error ==
                    BlobValidationError::row_invariance_mismatch,
                "verifier must detect row-invariance violation");
    }

    // 5. Execute REAL MAYA_BLOB_ENTRY dynamic-LDS f32 kernel (16-byte aligned LDS) & verify vs CPU ref.
    {
        BlobEntryHeader f32_hdr{};
        f32_hdr.set_entry_name("h11_scale_shift_lds_f32");
        f32_hdr.flags = kBlobFlagGraphCaptureSafe | kBlobFlagDynamicLds | kBlobFlagRepeatable;
        f32_hdr.arg_bytes = sizeof(H11ScaleShiftArgs);
        f32_hdr.arg_align = 8u;
        f32_hdr.min_lds_bytes = 16u;
        f32_hdr.max_lds_bytes = kBlobDefaultMaxLdsBytes;
        f32_hdr.lds_align = 16u;
        f32_hdr.max_block_threads = 128u;
        f32_hdr.image_format = BlobImageFormat::cpu_emulated;

        constexpr float kScale = 1.5f;
        constexpr float kShift = -0.25f;

        auto cpu_ref = [](const std::vector<float> &in, uint32_t count) {
            std::vector<float> out(in.size());
            const size_t rows = in.size() / count;
            for (size_t r = 0; r < rows; ++r) {
                for (uint32_t i = 0; i < count; ++i) {
                    out[r * count + i] = in[r * count + (count - 1u - i)] * kScale + kShift;
                }
            }
            return out;
        };

        auto emu_runner = [](const std::vector<float> &in, uint32_t count, const BlobLaunchPlan &plan) {
            std::vector<float> out(in.size(), 0.0f);
            H11ScaleShiftArgs args{
                static_cast<maya_u64>(reinterpret_cast<uintptr_t>(in.data())),
                static_cast<maya_u64>(reinterpret_cast<uintptr_t>(out.data())),
                count,
                kScale,
                kShift,
                0u,
            };
            maya::gpu::emulate(h11_scale_shift_lds_f32, plan.grid_x, plan.block_x, args, plan.dynamic_lds_bytes);
            return out;
        };

        uint32_t lds_13 = 0, lds_32 = 0;
        require(align_lds_bytes(13u * 4u, 16u, lds_13) && lds_13 == 64u, "align 13*4 to 16B");
        require(align_lds_bytes(32u * 4u, 16u, lds_32) && lds_32 == 128u, "align 32*4 to 16B");

        const std::vector<BlobVerifyShape> shapes = {
            {4u, 13u, 32u, lds_13, true},
            {8u, 32u, 64u, lds_32, true},
        };
        const auto fres = verify_blob_f32_against_cpu_ref(f32_hdr, shapes, emu_runner, cpu_ref, 0.0f);
        require(fres.ok(), "f32 MAYA_BLOB_ENTRY CPU-ref verification failed: " + fres.detail);
    }

    // 6. Dynamic-LDS overflow trap in maya::gpu::emulate.
    {
        bool caught = false;
        try {
            H11ReverseArgs args{0u, 0u, 8u, 0u};
            maya::gpu::emulate(h11_overflow_lds_bad, 1u, 16u, args, 8u * 4u);
        } catch (const std::runtime_error &e) {
            caught = std::string(e.what()).find("overflow") != std::string::npos;
        }
        require(caught, "maya::gpu::emulate must trap dynamic-LDS overflow");
    }

    std::cout << "  PASS MAYA_BLOB_ENTRY validator & CPU-ref verifier (48 KiB limit, alignment, graph safety, u32/f32 emulate)\n";
}

} // namespace

int main() {
    try {
        std::cout << "q4_h11_pack_blob_loader_test:\n";
        test_dynamic_pack_loader_and_negative_rejection();
        test_mixed_vendor_registry_and_rtld_local_isolation();
        test_blob_descriptor_validator_and_cpu_reference_verifier();
        std::cout << "q4_h11_pack_blob_loader_test: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
