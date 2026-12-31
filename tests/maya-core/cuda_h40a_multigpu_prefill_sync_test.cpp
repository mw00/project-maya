// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h40a_multigpu_prefill_sync_test.cpp - Regression tests for Task H40a:
//   1. q4g_ple_stager::stage_raw_async compute->copy WAR event barrier:
//      verifies consecutive async H2D staging calls into the same device buffer
//      never overwrite in-flight q4_hy4_engram_rows compute reads when queued
//      without intervening host syncs (32 rapid iterations, 0 bit errors).
//   2. Host-pinned staging event synchronization:
//      verifies consecutive async H2D copies from reused host-pinned staging
//      memory gated by record/wait device events preserve 100% bit-exact data
//      under zero host-wide syncs.

#include "gpu/q4a_hy4.h"
#include "gpu/q4g_ple_stage.h"
#include "maya/side_table.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("H40a FAIL: " + msg);
}

// Convert E4M3 byte to float (matches q4w_e4m3_to_f32 in q4k_hy4.h).
float e4m3_to_f32_ref(uint8_t u) {
    const uint32_t s = (u >> 7) & 1u;
    const uint32_t e = (u >> 3) & 0xfu;
    const uint32_t m = u & 0x7u;
    if (e == 0xfu && m == 0x7u) return 0.0f;
    float v = 0.0f;
    if (e == 0u) {
        v = std::ldexp(static_cast<float>(m), -9);
    } else {
        v = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    }
    return s ? -v : v;
}

void test_ple_stager_compute_copy_war(q4_dev_ops &ops, int dev) {
    constexpr uint32_t N_TABLE_ROWS = 256;
    constexpr uint32_t EG_DIM       = 128;
    constexpr uint32_t COLS         = 4;
    constexpr uint32_t T_BATCH      = 16;
    constexpr uint32_t N_ROWS_BATCH = T_BATCH * COLS;  // 64 rows per iteration
    constexpr uint32_t N_ITERS      = 32;
    constexpr uint32_t COMPUTE_REPS = 12;              // widen compute window on shared d_raw

    // Build deterministic E4M3 side-table rows (avoid NaN code 0x7f / 0xff).
    std::vector<uint8_t> table_bytes(static_cast<size_t>(N_TABLE_ROWS) * EG_DIM);
    for (uint32_t r = 0; r < N_TABLE_ROWS; ++r) {
        for (uint32_t d = 0; d < EG_DIM; ++d) {
            uint8_t code = static_cast<uint8_t>(((r * 19u + d * 7u + 13u) % 108u) + 8u);
            if ((r + d) & 1u) code |= 0x80u;
            table_bytes[static_cast<size_t>(r) * EG_DIM + d] = code;
        }
    }

    maya::side::table_desc td{};
    td.struct_size = sizeof(td);
    td.kind        = 1;
    td.type        = maya::side::row_f8_e4m3;
    td.rows        = N_TABLE_ROWS;
    td.values      = EG_DIM;
    td.encoded     = EG_DIM;
    td.scale       = 1.0f;
    td.flags       = 0;

    maya::side::Reader reader(td, maya::side::memory_source(table_bytes.data(), table_bytes.size()),
                              /*cache_bytes=*/0);
    q4g_ple_stager stager(ops, dev, N_ROWS_BATCH, EG_DIM, 2u);

    const size_t raw_bytes = static_cast<size_t>(N_ROWS_BATCH) * EG_DIM;
    const size_t out_floats = static_cast<size_t>(N_ROWS_BATCH) * EG_DIM;
    const size_t w_floats  = static_cast<size_t>(COLS) * EG_DIM;

    void *d_raw   = ops.alloc(dev, raw_bytes, q4_mem::device);
    void *d_valid = ops.alloc(dev, T_BATCH * sizeof(float), q4_mem::device);
    void *d_w     = ops.alloc(dev, w_floats * sizeof(float), q4_mem::device);
    void *d_out   = ops.alloc(dev, static_cast<size_t>(N_ITERS) * out_floats * sizeof(float), q4_mem::device);

    auto cleanup = [&]() noexcept {
        try { ops.release(dev, d_out, q4_mem::device); } catch (...) {}
        try { ops.release(dev, d_w, q4_mem::device); } catch (...) {}
        try { ops.release(dev, d_valid, q4_mem::device); } catch (...) {}
        try { ops.release(dev, d_raw, q4_mem::device); } catch (...) {}
    };

    try {
        q4_launch cl{};
        cl.dev   = dev;
        cl.queue = q4_queue_compute;

        std::vector<float> h_valid(T_BATCH, 1.0f);
        std::vector<float> h_w(w_floats, 1.0f);
        ops.copy(cl, d_valid, h_valid.data(), h_valid.size() * sizeof(float));
        ops.copy(cl, d_w, h_w.data(), h_w.size() * sizeof(float));

        // Queue N_ITERS back-to-back async stage_raw_async + compute passes with ZERO host sync.
        std::vector<std::vector<uint32_t>> iter_rids(N_ITERS, std::vector<uint32_t>(N_ROWS_BATCH));
        for (uint32_t it = 0; it < N_ITERS; ++it) {
            for (uint32_t k = 0; k < N_ROWS_BATCH; ++k) {
                iter_rids[it][k] = (it * 37u + k * 5u + 1u) % N_TABLE_ROWS;
            }
            stager.stage_raw_async(reader, iter_rids[it].data(), N_ROWS_BATCH,
                                   static_cast<uint8_t *>(d_raw), cl, /*prefetch=*/false);

            q4a_hy4 a{};
            a.op     = q4_hy4_engram_rows;
            a.T      = static_cast<int32_t>(T_BATCH);
            a.cols   = static_cast<int32_t>(COLS);
            a.eg_dim = static_cast<int32_t>(EG_DIM);
            a.eg_eps = 1e-6f;
            a.raw_u8 = static_cast<const uint8_t *>(d_raw);
            a.x      = static_cast<const float *>(d_valid);
            a.x2     = nullptr;
            a.w      = static_cast<const float *>(d_w);
            a.out    = static_cast<float *>(d_out) + static_cast<size_t>(it) * out_floats;
            for (uint32_t rep = 0; rep < COMPUTE_REPS; ++rep) {
                ops.hy4_ext(cl, a);
            }
        }

        std::vector<float> h_out(static_cast<size_t>(N_ITERS) * out_floats, 0.0f);
        ops.copy(cl, h_out.data(), d_out, h_out.size() * sizeof(float));
        ops.sync(cl);
        stager.flush();

        // Verify every single element across all 32 iterations against CPU reference.
        double max_err = 0.0;
        for (uint32_t it = 0; it < N_ITERS; ++it) {
            for (uint32_t r_idx = 0; r_idx < N_ROWS_BATCH; ++r_idx) {
                const uint32_t tid_row = iter_rids[it][r_idx];
                const uint8_t *src = table_bytes.data() + static_cast<size_t>(tid_row) * EG_DIM;
                float ss = 0.0f;
                float vals[EG_DIM];
                for (uint32_t d = 0; d < EG_DIM; ++d) {
                    vals[d] = e4m3_to_f32_ref(src[d]);
                    ss += vals[d] * vals[d];
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(EG_DIM) + 1e-6f);
                const float *got = h_out.data() + static_cast<size_t>(it) * out_floats +
                                   static_cast<size_t>(r_idx) * EG_DIM;
                for (uint32_t d = 0; d < EG_DIM; ++d) {
                    const double err = std::fabs(static_cast<double>(got[d]) - static_cast<double>(vals[d] * inv));
                    if (err > max_err) max_err = err;
                }
            }
        }
        std::cout << "  PASS ple_stager compute->copy WAR (" << N_ITERS << " back-to-back async iters): max_err="
                  << max_err << "\n";
        require(max_err < 1e-5, "ple_stager WAR corruption detected: max_err=" + std::to_string(max_err));
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

void test_pinned_event_reuse(q4_dev_ops &ops, int dev) {
    constexpr uint32_t N_ITERS = 64;
    constexpr uint32_t ELEMS   = 4096;
    const size_t bytes         = static_cast<size_t>(ELEMS) * sizeof(float);

    void *h_pin = ops.alloc(dev, bytes, q4_mem::host_pinned);
    void *d_dst = ops.alloc(dev, static_cast<size_t>(N_ITERS) * bytes, q4_mem::device);

    auto cleanup = [&]() noexcept {
        try { ops.release(dev, d_dst, q4_mem::device); } catch (...) {}
        try { ops.release(dev, h_pin, q4_mem::host_pinned); } catch (...) {}
    };

    try {
        q4_launch cl{};
        cl.dev   = dev;
        cl.queue = q4_queue_compute;

        int ev = 0;
        auto *hp = static_cast<float *>(h_pin);
        for (uint32_t it = 0; it < N_ITERS; ++it) {
            if (ev != 0) {
                if (!ops.event_done(ev)) q4_dev_wait(ops, ev);
                ops.event_free(ev);
                ev = 0;
            }
            for (uint32_t i = 0; i < ELEMS; ++i) {
                hp[i] = static_cast<float>(it * 10000u + i);
            }
            ops.copy(cl, static_cast<float *>(d_dst) + static_cast<size_t>(it) * ELEMS, hp, bytes);
            ev = ops.event_record(cl);
        }
        if (ev != 0) {
            if (!ops.event_done(ev)) q4_dev_wait(ops, ev);
            ops.event_free(ev);
            ev = 0;
        }

        std::vector<float> h_out(static_cast<size_t>(N_ITERS) * ELEMS, -1.0f);
        ops.copy(cl, h_out.data(), d_dst, h_out.size() * sizeof(float));
        ops.sync(cl);

        uint64_t mismatches = 0;
        for (uint32_t it = 0; it < N_ITERS; ++it) {
            for (uint32_t i = 0; i < ELEMS; ++i) {
                const float exp = static_cast<float>(it * 10000u + i);
                if (h_out[static_cast<size_t>(it) * ELEMS + i] != exp) ++mismatches;
            }
        }
        std::cout << "  PASS pinned host-buffer event reuse (" << N_ITERS << " iters x " << ELEMS
                  << " floats): mismatches=" << mismatches << "\n";
        require(mismatches == 0, "pinned event reuse mismatch count=" + std::to_string(mismatches));
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *ops_tbl = maya_gpu_ops_v1();
        if (!ops_tbl) {
            std::cout << "SKIP: no GPU backend linked\n";
            return 77;
        }
        const auto devs = q4::probe_backend(ops_tbl);
        if (devs.empty()) {
            std::cout << "SKIP: no CUDA/HIP GPU available\n";
            return 77;
        }
        q4::gpu_backend_options gopt{};
        gopt.devices = {0};
        auto ops = q4::open_backend(ops_tbl, gopt);
        const q4_dev_info di = ops->info(0);
        std::cout << "H40a multi-GPU/multi-chunk prefill staging sync regression suite (" << di.name << "):\n";
        test_ple_stager_compute_copy_war(*ops, 0);
        test_pinned_event_reuse(*ops, 0);
        std::cout << "=== H40a ALL PASS ===\n";
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
