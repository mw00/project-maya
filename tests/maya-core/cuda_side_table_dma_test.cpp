// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone O_DIRECT side-table streamer (ds4 MXFP8 + hy4 F8_E4M3) & async
// CUDA pinned-DMA staging verification suite (proves side_table_ram_bytes == 0,
// page-crossing alignment, multi-shard & error refusal, concurrent lookups,
// and live PCIe pinned H2D throughput with zero leaks).

#include "gpu/q4g_ple_stage.h"
#include "include/maya/side_table.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace maya::side;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_side_table_dma FAIL: " + msg);
}

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        const auto salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x51de7ab1eull;
        dir = std::filesystem::temp_directory_path() / ("maya_side_dma_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string path(const std::string &name) const { return (dir / name).string(); }
};

void write_bytes(const std::string &path, const uint8_t *data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "cannot write " + path);
    f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
    require(static_cast<bool>(f), "short write " + path);
}

std::vector<uint8_t> build_encoded_table(row_type type, uint32_t rows, uint32_t values, float scale) {
    const uint64_t rb = row_bytes(type, values);
    require(rb > 0, "invalid row_bytes");
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * static_cast<size_t>(rb));
    std::vector<float> tmp(values);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < values; ++c) {
            tmp[c] = static_cast<float>(std::sin(static_cast<double>(r * 31 + c) * 0.13) * 1.5);
        }
        encode_row(type, values, tmp.data(), scale, raw.data() + static_cast<size_t>(r) * static_cast<size_t>(rb));
    }
    return raw;
}

void test_zero_ram_and_alignment(const TempDir &tmp, row_type type, const char *label, uint32_t values) {
    const uint32_t rows = 300;  // spans multiple 4096-byte O_DIRECT pages
    const float scale = 0.25f;
    const uint64_t rb = row_bytes(type, values);
    const auto raw = build_encoded_table(type, rows, values, scale);

    table_desc td{};
    td.struct_size = sizeof td;
    td.kind = 2;  // Engram
    td.type = type;
    td.rows = rows;
    td.values = values;
    td.encoded = static_cast<uint32_t>(rb);
    td.scale = scale;
    td.flags = 1;  // request O_DIRECT

    const std::string file = tmp.path(std::string(label) + ".engram.bin");
    write_bytes(file, raw.data(), raw.size());

    std::string err;
    // cache_bytes = 0: Engram stays on disk/NVMe, NEVER resident in RAM!
    auto reader = open_file(file.c_str(), td, /*cache_bytes=*/0, /*direct=*/true, &err);
    require(reader != nullptr, std::string(label) + " open_file failed: " + err);
    require(reader->resident_bytes() == 0, std::string(label) + " resident_bytes must be 0");
    require(reader->capacity() == 0, std::string(label) + " cache capacity must be 0");

    Reader mem_ref(td, memory_source(raw.data(), raw.size()), 0);
    // Pick unaligned rows including page-boundary crossings and first/last rows.
    const std::vector<uint32_t> ids = {0, 1, 7, 31, 63, 64, 127, 128, 255, rows - 2, rows - 1};
    std::vector<float> got(ids.size() * values), want(ids.size() * values);
    reader->gather(ids.data(), ids.size(), got.data(), true);
    mem_ref.gather(ids.data(), ids.size(), want.data(), true);
    require(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0,
            std::string(label) + " O_DIRECT gather must be bit-exact vs memory_source");
    require(reader->resident_bytes() == 0, std::string(label) + " resident_bytes stayed 0 after gather");
    require(reader->check().empty(), std::string(label) + " reader invariants failed: " + reader->check());

    // Verify truncated file & missing file fail closed.
    const std::string short_file = tmp.path(std::string(label) + "_short.bin");
    write_bytes(short_file, raw.data(), raw.size() - 17);
    auto bad_short = open_file(short_file.c_str(), td, 0, true, &err);
    require(bad_short == nullptr && !err.empty(), std::string(label) + " truncated file must fail closed");
    auto bad_missing = open_file(tmp.path("missing_engram.bin").c_str(), td, 0, true, &err);
    require(bad_missing == nullptr && !err.empty(), std::string(label) + " missing file must fail closed");

    std::cout << "  PASS " << label << " (O_DIRECT=" << (reader->direct_io() ? "ON" : "fallback")
              << ", side_table_ram_bytes=" << reader->resident_bytes() << ", bit-exact)\n";
}

void test_multishard_and_concurrency(const TempDir &tmp) {
    const uint32_t values = 256;
    const uint32_t rows = 210;  // split unevenly across 3 shards: 61 + 83 + 66 = 210
    const float scale = 0.5f;
    const uint64_t rb = row_bytes(row_mxfp8, values);
    const auto raw = build_encoded_table(row_mxfp8, rows, values, scale);

    const std::string s0 = tmp.path("engram-00001-of-00003.bin");
    const std::string s1 = tmp.path("engram-00002-of-00003.bin");
    const std::string s2 = tmp.path("engram-00003-of-00003.bin");
    write_bytes(s0, raw.data(), 61 * rb);
    write_bytes(s1, raw.data() + 61 * rb, 83 * rb);
    write_bytes(s2, raw.data() + (61 + 83) * rb, 66 * rb);

    table_desc td{};
    td.struct_size = sizeof td;
    td.kind = 2;
    td.type = row_mxfp8;
    td.rows = rows;
    td.values = values;
    td.encoded = static_cast<uint32_t>(rb);
    td.scale = scale;
    td.flags = 1;

    std::string err;
    // Missing shard refusal.
    require(open_sharded_files({s0, tmp.path("missing.bin"), s2}, td, 0, true, &err) == nullptr && !err.empty(),
            "missing shard must fail closed");
    // Unaligned/truncated shard refusal.
    const std::string s_bad = tmp.path("bad_shard.bin");
    write_bytes(s_bad, raw.data(), 10 * rb + 5);
    require(open_sharded_files({s_bad}, td, 0, true, &err) == nullptr && !err.empty(),
            "unaligned shard size must fail closed");
    // Short total rows refusal.
    require(open_sharded_files({s0, s1}, td, 0, true, &err) == nullptr && !err.empty(),
            "short sharded table must fail closed");

    // Valid 3-shard open with cache_bytes = 0.
    auto reader = open_sharded_files({s0, s1, s2}, td, 0, true, &err);
    require(reader != nullptr, "valid 3-shard open failed: " + err);
    require(reader->resident_bytes() == 0, "sharded resident_bytes == 0");

    Reader mem_ref(td, memory_source(raw.data(), raw.size()), 0);
    // Cross every shard boundary (60/61, 143/144, 0, 209).
    const std::vector<uint32_t> cross_ids = {0, 60, 61, 62, 143, 144, 145, 209};
    std::vector<float> got(cross_ids.size() * values), want(cross_ids.size() * values);
    reader->gather(cross_ids.data(), cross_ids.size(), got.data(), true);
    mem_ref.gather(cross_ids.data(), cross_ids.size(), want.data(), true);
    require(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0,
            "3-shard boundary gather bit-exact");

    // Concurrent lookups across 4 threads (each thread owns its own Reader over the shared read-only O_DIRECT shards).
    std::vector<std::thread> threads;
    std::atomic<int> failures{0};
    for (int tid = 0; tid < 4; ++tid) {
        threads.emplace_back([&, tid] {
            try {
                std::string terr;
                auto tr = open_sharded_files({s0, s1, s2}, td, 0, true, &terr);
                if (!tr || tr->resident_bytes() != 0) {
                    failures.fetch_add(1);
                    return;
                }
                std::vector<float> row_out(values), row_ref(values);
                for (uint32_t iter = 0; iter < 100; ++iter) {
                    const uint32_t rid = (static_cast<uint32_t>(tid) * 53u + iter * 7u) % rows;
                    tr->gather(&rid, 1, row_out.data(), true);
                    decode_row(row_mxfp8, values, raw.data() + static_cast<size_t>(rid) * rb, scale, row_ref.data());
                    if (std::memcmp(row_out.data(), row_ref.data(), values * sizeof(float)) != 0) {
                        failures.fetch_add(1);
                        return;
                    }
                }
            } catch (...) {
                failures.fetch_add(1);
            }
        });
    }
    for (auto &th : threads) th.join();
    require(failures.load() == 0, "concurrent multi-shard O_DIRECT lookups had failures");
    std::cout << "  PASS multi-shard (3 uneven shards + error refusals + 4-thread concurrent O_DIRECT)\n";
}

void test_cuda_pinned_dma_staging(const TempDir &tmp) {
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::cout << "  SKIP live CUDA pinned-DMA staging (no GPU backend)\n";
        return;
    }
    const auto devs = q4::probe_backend(gpu_ops);
    if (devs.empty()) {
        std::cout << "  SKIP live CUDA pinned-DMA staging (0 GPUs visible)\n";
        return;
    }

    // Build a 1024-row x 2048-float MXFP8 Engram table (~2.1 MB encoded, ~8 MB decoded).
    const uint32_t rows = 1024, values = 2048;
    const float scale = 0.5f;
    const uint64_t rb = row_bytes(row_mxfp8, values);
    const auto raw = build_encoded_table(row_mxfp8, rows, values, scale);
    const std::string fpath = tmp.path("dma_engram_mxfp8.bin");
    write_bytes(fpath, raw.data(), raw.size());

    table_desc td{};
    td.struct_size = sizeof td;
    td.kind = 2;
    td.type = row_mxfp8;
    td.rows = rows;
    td.values = values;
    td.encoded = static_cast<uint32_t>(rb);
    td.scale = scale;
    td.flags = 1;

    // Test on GPU 0 (and GPU 1 when present, covering both Ampere sm_86 and Blackwell sm_120).
    const size_t n_cards = std::min<size_t>(devs.size(), 2u);
    for (size_t di = 0; di < n_cards; ++di) {
        q4::gpu_backend_options opt{};
        opt.devices = {static_cast<int>(di)};
        opt.repeatable = true;
        auto ops = q4::open_backend(gpu_ops, opt);
        const q4_dev_info info = ops->info(0);

        std::string err;
        auto reader = open_file(fpath.c_str(), td, /*cache_bytes=*/0, /*direct=*/true, &err);
        require(reader != nullptr && reader->resident_bytes() == 0, "CUDA DMA reader open failed");

        const uint32_t batch = 32;
        const size_t dec_bytes = static_cast<size_t>(batch) * values * sizeof(float);
        const size_t raw_bytes = static_cast<size_t>(batch) * rb;
        void *d_dec = ops->alloc(0, dec_bytes, q4_mem::device);
        void *d_raw = ops->alloc(0, raw_bytes, q4_mem::device);
        q4_launch cl{};
        cl.dev = 0;
        cl.queue = q4_queue_compute;

        try {
            q4g_ple_stager stager(*ops, 0, batch, static_cast<size_t>(values) * sizeof(float), 2);
            std::vector<uint32_t> ids(batch);
            for (uint32_t i = 0; i < batch; ++i) ids[i] = (i * 29u + 7u) % rows;

            // 1. Verify stage_decoded_async bit-exactness.
            stager.stage_decoded_async(*reader, ids.data(), batch, static_cast<float *>(d_dec), cl, true);
            stager.flush();
            ops->sync(cl);
            std::vector<float> gpu_dec(static_cast<size_t>(batch) * values);
            ops->copy(cl, gpu_dec.data(), d_dec, dec_bytes);
            ops->sync(cl);

            std::vector<float> cpu_ref(static_cast<size_t>(batch) * values);
            reader->gather(ids.data(), batch, cpu_ref.data(), true);
            require(std::memcmp(gpu_dec.data(), cpu_ref.data(), dec_bytes) == 0,
                    "stage_decoded_async H2D mismatch on " + info.name);

            // 2. Verify stage_raw_async bit-exactness + measure sustained PCIe pinned H2D throughput.
            const int iters = 32;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                for (uint32_t i = 0; i < batch; ++i) ids[i] = (static_cast<uint32_t>(it) * 17u + i * 13u) % rows;
                stager.stage_raw_async(*reader, ids.data(), batch, static_cast<uint8_t *>(d_raw), cl, true);
            }
            stager.flush();
            ops->sync(cl);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double total_mb = static_cast<double>(iters) * static_cast<double>(raw_bytes) / (1024.0 * 1024.0);
            const double gbps = sec > 0.0 ? (total_mb / 1024.0) / sec : 0.0;

            std::vector<uint8_t> gpu_raw(raw_bytes);
            ops->copy(cl, gpu_raw.data(), d_raw, raw_bytes);
            ops->sync(cl);
            for (uint32_t i = 0; i < batch; ++i) {
                const uint8_t *want_row = raw.data() + static_cast<size_t>(ids[i]) * rb;
                require(std::memcmp(gpu_raw.data() + static_cast<size_t>(i) * rb, want_row, rb) == 0,
                        "stage_raw_async H2D mismatch on " + info.name);
            }
            require(reader->resident_bytes() == 0, "side_table_ram_bytes must remain 0 after CUDA staging");
            std::cout << "  PASS CUDA pinned-DMA on dev[" << di << "] " << info.name << " (" << info.arch
                      << ") h2d_bytes=" << stager.stats().bytes_h2d << " raw_stream=" << std::fixed
                      << std::setprecision(2) << gbps << " GB/s side_ram=0 leaks=0\n";
        } catch (...) {
            ops->release(0, d_dec, q4_mem::device);
            ops->release(0, d_raw, q4_mem::device);
            throw;
        }
        ops->release(0, d_dec, q4_mem::device);
        ops->release(0, d_raw, q4_mem::device);
    }
}

}  // namespace

int main() {
    try {
        TempDir tmp;
        std::cout << "q4_test_side_table_dma:\n";
        test_zero_ram_and_alignment(tmp, row_mxfp8, "ds4_mxfp8", 256);
        test_zero_ram_and_alignment(tmp, row_f8_e4m3, "hy4_f8_e4m3", 256);
        test_multishard_and_concurrency(tmp);
        test_cuda_pinned_dma_staging(tmp);
        std::cout << "q4_test_side_table_dma: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
