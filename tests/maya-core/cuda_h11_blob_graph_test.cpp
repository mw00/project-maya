// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md, docs/maya-core/spec/packs.md
//
// Live CUDA/HIP GPU verification for Task H11:
//   - Registers live GPU backend in MixedVendorPackRegistry
//   - Validates BlobEntryHeader, binary blob image, and BlobLaunchPlan
//     (dynamic-LDS alignment, 48 KiB portable cap, graph-capture safety metadata)
//   - Loads compiled MAYA_BLOB_ENTRY(reverse_row, reverse_args) dynamic-LDS device
//     blob and executes it inside a captured CUDA/HIP Graph across multiple shapes
//     and changing input payloads, verifying bit-exact parity vs CPU reference.

#define MAYA_BLOB_HOST
#include "blobs/reverse.h"
#include "q4_dev.h"
#include "q4_os.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/backend/pack_loader_h11.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h11_blob_graph FAIL: " + msg);
}

constexpr uint32_t kGuardWord = 0xdeadc0deu;
constexpr uint32_t kBiasWord = 0x80000003u;

std::vector<uint32_t> cpu_reverse_reference(const std::vector<uint32_t> &input, uint32_t count) {
    std::vector<uint32_t> result(input);
    for (size_t start = 0; start < result.size(); start += count) {
        std::reverse(result.begin() + static_cast<ptrdiff_t>(start),
                     result.begin() + static_cast<ptrdiff_t>(start + count));
    }
    for (uint32_t &v : result) v += kBiasWord;
    return result;
}

std::vector<char> load_blob_bytes(const q4_dev_info &info) {
#if defined(Q4_H11_BLOB_PATH)
    namespace fs = std::filesystem;
    std::string path = Q4_H11_BLOB_PATH;
    if (info.backend == "hip") {
        path += "." + info.arch.substr(0, info.arch.find(':')) + ".hsaco";
    }
    const auto exe = fs::path(q4::os::executable_path());
    auto image_path = fs::path(path);
    if (exe.is_absolute()) {
        const auto sibling = exe.parent_path() / image_path.filename();
        if (fs::exists(sibling)) image_path = sibling;
    }
    std::ifstream ifs(image_path, std::ios::binary);
    if (!ifs) {
        return {};
    }
    return std::vector<char>(std::istreambuf_iterator<char>{ifs}, {});
#else
    (void)info;
    return {};
#endif
}

int run_on_device(const maya_backend_ops_v1 *gpu_ops, const std::string &vendor_id, int dev_idx) {
    using namespace maya::backend;

    MixedVendorPackRegistry reg;
    PackLoadPolicy pol{};
    pol.expected_abi_major = MAYA_PACK_ABI_MAJOR;
    pol.min_abi_minor = 1u;
    pol.expected_build_id = "h11-live-gpu";
    const auto reg_res = reg.register_builtin(vendor_id, vendor_id, "h11-live-gpu",
                                              MAYA_PACK_ABI_MAJOR, 1u, gpu_ops, pol);
    require(reg_res.ok(), "register_builtin failed: " + reg_res.detail);

    const DeviceRoute route{vendor_id, dev_idx};
    const q4_dev_info info = reg.device_info(route);
    std::cout << "  Device [" << vendor_id << ":" << dev_idx << "] " << info.name
              << " (" << info.arch << ", lds_max=" << info.lds_max << "):\n";

    if (!info.graphs) {
        std::cout << "    SKIP (device reports graphs=false)\n";
        return 77;
    }

    const std::vector<char> image = load_blob_bytes(info);
    if (image.empty()) {
        std::cout << "    SKIP (compiled MAYA_BLOB_ENTRY device image not staged beside binary)\n";
        return 77;
    }

    BlobEntryHeader hdr{};
    hdr.set_entry_name("reverse_row");
    hdr.flags = kBlobFlagGraphCaptureSafe | kBlobFlagDynamicLds | kBlobFlagRepeatable |
                kBlobFlagRowInvariant | kBlobFlagPartitionRows;
    hdr.arg_bytes = sizeof(reverse_args);
    hdr.arg_align = 8u;
    hdr.min_lds_bytes = 4u;
    hdr.max_lds_bytes = std::min<uint32_t>(kBlobDefaultMaxLdsBytes,
                                           static_cast<uint32_t>(std::min<uint64_t>(info.lds_max, 0xFFFFFFFFu)));
    hdr.lds_align = 4u;
    hdr.max_block_threads = 1024u;
    hdr.image_format = (info.backend == "hip") ? BlobImageFormat::hip_hsaco : BlobImageFormat::cuda_fatbin;
    hdr.image_size = image.size();
    hdr.image_crc32 = blob_crc32(image.data(), image.size());

    // Negative launch-plan checks before submitting any GPU work.
    {
        BlobLaunchPlan over_48k{};
        over_48k.grid_x = 1u;
        over_48k.block_x = 32u;
        over_48k.dynamic_lds_bytes = kBlobDefaultMaxLdsBytes + 4u;
        over_48k.arg_bytes = sizeof(reverse_args);
        over_48k.in_graph_capture = true;
        require(validate_blob_launch_plan(hdr, over_48k).error == BlobValidationError::lds_exceeds_limit,
                "GPU test must reject dynamic LDS > 48 KiB");

        BlobLaunchPlan bad_align = over_48k;
        bad_align.dynamic_lds_bytes = 6u;
        require(validate_blob_launch_plan(hdr, bad_align).error == BlobValidationError::invalid_lds_alignment,
                "GPU test must reject unaligned dynamic LDS");

        BlobEntryHeader no_capture = hdr;
        no_capture.flags &= static_cast<uint16_t>(~kBlobFlagGraphCaptureSafe);
        BlobLaunchPlan cap_plan{};
        cap_plan.grid_x = 1u;
        cap_plan.block_x = 32u;
        cap_plan.dynamic_lds_bytes = 64u;
        cap_plan.arg_bytes = sizeof(reverse_args);
        cap_plan.in_graph_capture = true;
        require(validate_blob_launch_plan(no_capture, cap_plan).error == BlobValidationError::not_graph_capture_safe,
                "GPU test must reject graph capture when GRAPH_CAPTURE_SAFE flag is absent");
    }

    const auto mod = reg.load_kernel_blob(route, hdr, image.data(), image.size());
    const auto fn = reg.get_kernel_fn(mod, hdr);

    const size_t max_words = 257u * 64u + 2u;
    const size_t cap_bytes = max_words * sizeof(uint32_t);
    void *d_in = reg.alloc(route, cap_bytes);
    void *d_out = reg.alloc(route, cap_bytes);

    int cached_graph = -1;
    uint32_t cached_rows = 0, cached_count = 0, cached_block = 0;

    auto cleanup = [&]() noexcept {
        try {
            reg.sync(route);
            if (cached_graph >= 0) reg.graph_free(route, cached_graph);
            if (d_out) reg.release(route, d_out);
            if (d_in) reg.release(route, d_in);
            reg.close_all();
        } catch (...) {
        }
    };

    try {
        auto gpu_graph_runner = [&](const std::vector<uint32_t> &in, uint32_t count,
                                    const BlobLaunchPlan &plan) -> std::vector<uint32_t> {
            std::vector<uint32_t> guarded(in.size() + 2u, kGuardWord);
            const size_t in_bytes = in.size() * sizeof(uint32_t);
            const size_t out_bytes = guarded.size() * sizeof(uint32_t);
            require(out_bytes <= cap_bytes, "device buffer too small");

            reg.copy(route, q4_queue_compute, d_in, in.data(), in_bytes);
            reg.copy(route, q4_queue_compute, d_out, guarded.data(), out_bytes);

            if (cached_graph < 0 || cached_rows != plan.grid_x ||
                cached_count != count || cached_block != plan.block_x) {
                if (cached_graph >= 0) {
                    reg.graph_free(route, cached_graph);
                    cached_graph = -1;
                }
                cached_rows = plan.grid_x;
                cached_count = count;
                cached_block = plan.block_x;

                reverse_args args{
                    static_cast<maya_u64>(reinterpret_cast<uintptr_t>(d_in)),
                    static_cast<maya_u64>(reinterpret_cast<uintptr_t>(d_out) + sizeof(uint32_t)),
                    count,
                    kBiasWord,
                };

                // Eager launch sanity check before capture.
                BlobLaunchPlan eager_plan = plan;
                eager_plan.in_graph_capture = false;
                reg.launch_custom_blob(fn, eager_plan, &args);
                reg.copy(route, q4_queue_compute, guarded.data(), d_out, out_bytes);
                reg.sync(route);
                require(guarded.front() == kGuardWord && guarded.back() == kGuardWord,
                        "eager output guard overwritten");
                std::vector<uint32_t> eager_out(guarded.begin() + 1u, guarded.end() - 1u);
                require(eager_out == cpu_reverse_reference(in, count), "eager GPU output != CPU reference");

                // Capture dynamic-LDS MAYA_BLOB_ENTRY launch into CUDA/HIP Graph.
                reg.graph_begin(route);
                try {
                    reg.launch_custom_blob(fn, plan, &args);
                } catch (...) {
                    try {
                        reg.graph_free(route, reg.graph_end(route));
                    } catch (...) {
                    }
                    throw;
                }
                cached_graph = reg.graph_end(route);
                require(cached_graph >= 0, "graph_end returned invalid handle");

                std::fill(guarded.begin(), guarded.end(), kGuardWord);
                reg.copy(route, q4_queue_compute, d_out, guarded.data(), out_bytes);
            }

            reg.graph_launch(route, cached_graph);
            reg.copy(route, q4_queue_compute, guarded.data(), d_out, out_bytes);
            reg.sync(route);
            require(guarded.front() == kGuardWord && guarded.back() == kGuardWord,
                    "graph replay output guard overwritten");
            return std::vector<uint32_t>(guarded.begin() + 1u, guarded.end() - 1u);
        };

        const std::vector<BlobVerifyShape> shapes = {
            {1u, 1u, 32u, 4u, true},
            {7u, 13u, 32u, 13u * 4u, true},
            {16u, 32u, 32u, 32u * 4u, true},
            {64u, 61u, 64u, 61u * 4u, true},
            {257u, 64u, 64u, 64u * 4u, true},
        };
        const auto vres = verify_blob_u32_against_cpu_ref(hdr, shapes, gpu_graph_runner, cpu_reverse_reference);
        require(vres.ok(), "captured graph MAYA_BLOB_ENTRY verification failed: " + vres.detail);

        // Replay the same captured graph across changing payloads (proves live execution, not stale memory).
        for (uint32_t seed : {11u, 73u, 409u, 9973u}) {
            std::vector<uint32_t> payload(16u * 32u);
            for (size_t i = 0; i < payload.size(); ++i) {
                payload[i] = seed * 1009u + static_cast<uint32_t>(i * 37u);
            }
            BlobLaunchPlan p{};
            p.grid_x = 16u;
            p.block_x = 32u;
            p.dynamic_lds_bytes = 32u * 4u;
            p.arg_bytes = sizeof(reverse_args);
            p.in_graph_capture = true;
            const auto got = gpu_graph_runner(payload, 32u, p);
            require(got == cpu_reverse_reference(payload, 32u), "graph replay diverged on updated payload");
        }

        std::cout << "    PASS MAYA_BLOB_ENTRY dynamic-LDS captured graph parity vs CPU reference\n";
    } catch (...) {
        cleanup();
        throw;
    }

    cleanup();
    return 0;
}

} // namespace

int main() {
    try {
        std::cout << "q4_test_h11_blob_graph:\n";
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "  SKIP (no GPU backend)\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "  SKIP (0 GPUs visible)\n";
            return 77;
        }
        int only_dev = -1;
        if (const char *env = std::getenv("MAYA_TEST_DEV")) {
            if (*env) only_dev = std::atoi(env);
        }
        bool ran_any = false;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (only_dev >= 0 && static_cast<int>(d) != only_dev) continue;
            const int rc = run_on_device(gpu_ops, devs[d].backend, static_cast<int>(d));
            if (rc == 0) ran_any = true;
        }
        if (!ran_any) return 77;
        std::cout << "q4_test_h11_blob_graph: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
