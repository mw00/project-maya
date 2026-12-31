// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#define MAYA_BLOB_HOST
#include "contract.h"
#include "../contracts/suite.h"
#include "q4_os.h"
#include "src/backend/client.h"
#include "src/backend/packs.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>

namespace {
using namespace blob_test;

struct device_run {
    q4_dev_ops &device;
    uint32_t fn;
    q4_launch stream{};
    static constexpr size_t capacity = (513 * 64 + 2) * sizeof(uint32_t);
    void *input = nullptr, *output = nullptr;
    int graph = -1;
    uint32_t rows = 0, count = 0, width = 0;

    ~device_run() {
        try {
            device.sync(stream);
            if (graph >= 0) device.graph_free(graph);
            if (output) device.release(0, output, q4_mem::device);
            if (input) device.release(0, input, q4_mem::device);
        } catch (...) {}
    }

    words operator()(const words &in, uint32_t n, uint32_t block) {
        words out(in.size() + 2, pad);
        size_t bytes = out.size() * sizeof(uint32_t);
        if (bytes > capacity) throw std::runtime_error("test allocation too small");
        device.copy(stream, input, in.data(), in.size() * sizeof(uint32_t));
        device.copy(stream, output, out.data(), bytes);
        if (rows != in.size() / n || count != n || width != block) {
            if (graph >= 0) device.graph_free(graph);
            graph = -1;
            rows = uint32_t(in.size() / n);
            count = n;
            width = block;
            reverse_args args{uintptr_t(input), uintptr_t(output) + sizeof(uint32_t), count, bias};
            auto submit = [&] {
                device.launch_custom(stream, fn, rows, width, &args, sizeof args, count * 4);
            };
            submit();
            device.copy(stream, out.data(), output, bytes);
            device.sync(stream);
            if (unguard(out) != reference(in, n)) throw std::runtime_error("eager result mismatch");
            device.graph_begin(stream);
            try {
                submit();
            } catch (...) {
                try { device.graph_free(device.graph_end(stream)); } catch (...) {}
                throw;
            }
            graph = device.graph_end(stream);
            if (graph < 0) throw std::runtime_error("empty graph handle");
            std::fill(out.begin(), out.end(), pad);
            device.copy(stream, output, out.data(), bytes);
        }
        device.graph_launch(stream, graph);
        device.copy(stream, out.data(), output, bytes);
        device.sync(stream);
        return unguard(out);
    }
};

int run(bool contracts) {
#if defined(Q4_BLOB_PACK)
    // Keep the library alive until the device and all its graph handles die.
    const auto packs = maya::loader::discover_packs(Q4_BLOB_VENDOR);
    if (!packs.warnings.empty()) throw std::runtime_error(packs.warnings.front());
    const auto *table = packs.find(Q4_BLOB_VENDOR);
    if (!table) throw std::runtime_error("missing device pack " Q4_BLOB_VENDOR);
    std::printf("Loaded %s pack and validated its device table\n", Q4_BLOB_VENDOR);
    const auto available = q4::probe_backend(table);
#else
    const auto available = q4::probe_gpu_devices();
#endif
    if (available.empty()) {
        std::puts("SKIP blob device test: no compatible GPU visible");
        return 77;
    }
    q4::gpu_backend_options options{};
    options.devices = {available.front().index};
    options.repeatable = contracts;
#if defined(Q4_BLOB_PACK)
    auto device = q4::open_backend(table, options);
#else
    auto device = q4::make_gpu_dev_ops(options);
#endif
    const auto info = device->info(0);
    if (contracts) contract::run(*device);
    if (!info.graphs) throw std::runtime_error("device lacks graph capture");
    std::string path = Q4_BLOB_PATH;
    if (info.backend == "hip") path += "." + info.arch.substr(0, info.arch.find(':')) + ".hsaco";
    // A runner copied to a device host carries its test images beside it.
    // In a build tree the images can also be in a separate CMake directory.
    namespace fs = std::filesystem;
    const auto exe = fs::u8path(q4::os::executable_path());
    auto image_path = fs::u8path(path);
    if (exe.is_absolute()) {
        const auto sibling = exe.parent_path() / image_path.filename();
        if (fs::exists(sibling)) image_path = sibling;
    }
    std::ifstream file(image_path, std::ios::binary);
    if (!file) throw std::runtime_error("missing blob " + path);
    const std::vector<char> image(std::istreambuf_iterator<char>{file}, {});
    const auto module = device->load_kernel_blob(0, image.data(), image.size());
    const auto fn = device->get_kernel_fn(module, reverse.name, sizeof(reverse_args));
    device_run test{*device, fn};
    test.input = device->alloc(0, test.capacity, q4_mem::device);
    test.output = device->alloc(0, test.capacity, q4_mem::device);
    if (check(reverse, std::ref(test)) != verdict::pass) throw std::runtime_error("graph contract failed");
    if (contracts) check_claims(std::ref(test));
    // The recorded argument storage is out of scope. Change only the input
    // words and require a fresh result on two replays of the very same graph.
    for (uint32_t value : {13u, 57u, 209u}) {
        words input(3 * 7, value);
        if (test(input, 7, 16) != reference(input, 7)) throw std::runtime_error("stale replay");
    }
    std::printf("PASS blob eager submission and graph replay on %s\n", info.name.c_str());
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 1) return run(false);
        if (argc == 2 && std::string(argv[1]) == "--contracts") return run(true);
        return 2;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "blob test failed: %s\n", e.what());
        return 1;
    }
}
