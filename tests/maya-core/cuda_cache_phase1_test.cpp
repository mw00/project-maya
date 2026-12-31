// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Live GPU verification for Unified Cache Phase 1 across all available GPUs
// (e.g., Sun dev=0 RX 7900 XTX / Gorgon Halo & dev=1):
//   1. GpuStore + 4 KiB sector-aligned O_DIRECT L4 ColdKvStore + Warm Pinned-RAM LRU
//      round-trip (F32, F16, FP8), gap-coalesced sparse top-K fetch, and HDD refusal
//   2. DS4 symmetric int8 + FP16-scale indexer encode (q4_ds4_finish_vec kv_fmt=3)
//      and multi-head ReLU scoring (q4_ds4_index_score kv_fmt=3) vs FP32 & CPU parity
//   3. GLM-5.3 symmetric int8 + FP16-scale indexer pipeline (dsa_cache_append +
//      dsa_pool + dsa_score T=1 fast & T>1 prefill + idx_dequant) vs FP32 parity
//   4. QuantIndexStore canonical FP32 Q4RS checkpoint save/load round-trip on GPU
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/state_codec.h"
#include "src/mem/kv_cold_store.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_cache_phase1_gpu FAIL: " + msg);
}

struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double topk_recall(const std::vector<float> &ref, const std::vector<float> &cand, uint32_t k) {
    require(ref.size() == cand.size() && k > 0u && k <= ref.size(), "topk_recall invalid args");
    auto pick = [&](const std::vector<float> &sc) {
        std::vector<uint32_t> ord(sc.size());
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return sc[a] > sc[b]; });
        return std::unordered_set<uint32_t>(ord.begin(), ord.begin() + k);
    };
    const auto a = pick(ref);
    const auto b = pick(cand);
    uint32_t hits = 0;
    for (uint32_t id : b) {
        if (a.count(id)) ++hits;
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}

std::string pick_nvme_dir() {
    if (const char *env = std::getenv("MAYA_TEST_ODIRECT_DIR")) {
        if (*env && std::filesystem::is_directory(env)) return env;
    }
    if (std::filesystem::is_directory("/var/tmp")) return "/var/tmp";
    return std::filesystem::temp_directory_path().string();
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = true;
    auto ops       = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    std::cout << "  Device [" << dev_idx << "] " << info.name << " (" << info.arch << "):\n";

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    std::atomic<int64_t> live_allocs{0};
    auto on_alloc = [&](uint64_t) { live_allocs.fetch_add(1); };
    auto on_free  = [&]() { live_allocs.fetch_sub(1); };

    // -------------------------------------------------------------------------
    // 1. Live GPU GpuStore + 4 KiB O_DIRECT L4 ColdKvStore + Warm Pinned-RAM LRU
    // -------------------------------------------------------------------------
    {
        using namespace maya::kv;
        const std::string dir = pick_nvme_dir();
        const maya_kv_format fmts[3] = {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_FP8};
        const uint32_t row_elems = 512u;
        const uint32_t blk_rows  = 4u;
        const uint32_t n_blks    = 32u;
        const uint32_t n_rows    = n_blks * blk_rows;
        bool saw_direct = false;

        for (size_t fi = 0; fi < 3u; ++fi) {
            const maya_kv_format fmt = fmts[fi];
            const std::string path = dir + "/maya_gpu_p1_d" + std::to_string(dev_idx) + "_f" +
                                     std::to_string(fi) + ".kv";
            std::remove(path.c_str());

            GpuStore gs;
            gs.configure(fmt, row_elems, 128u);
            gs.ensure_capacity(*ops, 0, launch, n_rows, 0u, on_alloc, on_free);

            const size_t pb = static_cast<size_t>(blk_rows) * gs.row_bytes();
            GpuStore::ColdSpillConfig ccfg{};
            ccfg.path                    = path;
            ccfg.block_rows              = blk_rows;
            ccfg.warm_cache_bytes        = 6u * pb;  // 6-block pinned Warm LRU
            ccfg.direct_io               = true;
            ccfg.max_coalesce_gap_blocks = 2u;
            ccfg.remove_on_close         = true;
            gs.configure_cold_spill(ccfg, ops.get(), 0);

            Rng rng(5000u + static_cast<uint64_t>(dev_idx) * 100u + fi);
            std::vector<uint8_t> host_ref(n_rows * gs.row_bytes());
            std::vector<float> tmp(row_elems);
            for (uint32_t r = 0; r < n_rows; ++r) {
                for (uint32_t c = 0; c < row_elems; ++c) tmp[c] = rng.normal() * 0.5f;
                require(GpuStore::encode_row_host(fmt, row_elems, tmp.data(),
                                                  host_ref.data() + r * gs.row_bytes()) == 0,
                        "encode_row_host");
            }
            ops->copy(launch, gs.raw_ptr(), host_ref.data(), host_ref.size());
            ops->sync(launch);

            gs.spill_blocks_to_cold(*ops, launch, 0u, 0u, n_blks);
            if (gs.cold_store()->is_direct_io()) saw_direct = true;

            // Zero VRAM and fetch sparse top-K subset {1, 3, 4, 10, 12, 25} (3 coalesced runs).
            gs.clear(*ops, launch);
            // Note: clear() truncates cold archive; re-populate cold for fetch test without clear():
            ops->copy(launch, gs.raw_ptr(), host_ref.data(), host_ref.size());
            ops->sync(launch);
            gs.spill_blocks_to_cold(*ops, launch, 0u, 0u, n_blks);
            ops->fill(launch, gs.raw_ptr(), 0, gs.allocated_bytes());
            ops->sync(launch);

            const uint32_t sparse[6] = {12u, 1u, 25u, 4u, 10u, 3u};
            gs.fetch_blocks_from_cold(*ops, launch, sparse, 6u, 0u);
            auto st = gs.cold_stats();
            require(st.disk_read_ops == 3u, "sparse fetch should coalesce to 3 disk_read_ops");

            std::vector<uint8_t> got(6u * pb, 0xaa);
            ops->copy(launch, got.data(), gs.raw_ptr(), got.size());
            ops->sync(launch);
            for (uint32_t i = 0; i < 6u; ++i) {
                require(std::memcmp(got.data() + i * pb, host_ref.data() + sparse[i] * pb, pb) == 0,
                        "GPU L4 cold fetch bit-exact mismatch");
            }

            // Re-fetch all 6 blocks -> 100% Warm Pinned-RAM LRU hit, 0 new disk reads!
            const uint64_t reads_before = st.disk_read_ops;
            ops->fill(launch, gs.raw_ptr(), 0, 6u * pb);
            ops->sync(launch);
            gs.fetch_blocks_from_cold(*ops, launch, sparse, 6u, 0u);
            st = gs.cold_stats();
            require(st.warm_hits == 6u && st.disk_read_ops == reads_before,
                    "GPU Warm Pinned-RAM LRU must hit with 0 disk reads");

            // Rotational HDD refusal check.
            auto hdd_probe = [](const std::string &) {
                return StorageProbeResult{StorageKind::rotational, "sdb", "rotational == 1"};
            };
            bool refused = false;
            try {
                gs.spill_rows_to_file(*ops, launch, dir + "/maya_gpu_hdd_refuse.kv", 0u, 4u, hdd_probe);
            } catch (const std::runtime_error &) {
                refused = true;
            }
            require(refused, "GPU spill_rows_to_file must refuse rotational HDD");

            gs.release(*ops, 0, on_free);
            require(!std::filesystem::exists(path), "cold file must be removed on release");
        }
        std::cout << "    PASS L4 O_DIRECT + Warm Pinned-RAM LRU (F32/F16/FP8, direct_io="
                  << (saw_direct ? "true" : "fallback") << ")\n";
    }

    // -------------------------------------------------------------------------
    // 2. DS4 GPU symmetric int8 + FP16-scale indexer encode & ReLU score vs FP32
    // -------------------------------------------------------------------------
    {
        using namespace maya::kv;
        const uint32_t T      = 4u;
        const uint32_t IH     = 32u;
        const uint32_t ID     = 128u;
        const uint32_t n_keys = 256u;
        const uint32_t top_k  = 32u;
        const size_t   stride = idx_i8_row_bytes(ID);
        require(stride == 132u, "DS4 int8 row stride == 132");

        Rng rng(202601u + static_cast<uint64_t>(dev_idx));
        std::vector<float> h_ik(static_cast<size_t>(n_keys) * ID);
        std::vector<float> h_iq(static_cast<size_t>(T) * IH * ID);
        std::vector<float> h_iw(static_cast<size_t>(T) * IH);
        for (float &v : h_ik) v = rng.normal() * 0.6f;
        for (float &v : h_iq) v = rng.normal() * 0.5f;
        for (float &v : h_iw) v = 0.25f + rng.uniform();

        void *d_ik_in = ops->alloc(0, h_ik.size() * sizeof(float), q4_mem::device);
        void *d_iq    = ops->alloc(0, h_iq.size() * sizeof(float), q4_mem::device);
        void *d_iw    = ops->alloc(0, h_iw.size() * sizeof(float), q4_mem::device);
        void *d_sc_f  = ops->alloc(0, static_cast<size_t>(T) * n_keys * sizeof(float), q4_mem::device);
        void *d_sc_q  = ops->alloc(0, static_cast<size_t>(T) * n_keys * sizeof(float), q4_mem::device);
        ops->copy(launch, d_ik_in, h_ik.data(), h_ik.size() * sizeof(float));
        ops->copy(launch, d_iq, h_iq.data(), h_iq.size() * sizeof(float));
        ops->copy(launch, d_iw, h_iw.data(), h_iw.size() * sizeof(float));

        QuantIndexStore ik_f32, ik_i8;
        ik_f32.configure(ID, false, 64u);
        ik_i8.configure(ID, true, 64u);
        ik_f32.ensure_capacity(*ops, 0, launch, n_keys, 0u, on_alloc, on_free);
        ik_i8.ensure_capacity(*ops, 0, launch, n_keys, 0u, on_alloc, on_free);
        require(ik_i8.allocated_bytes() * 3u < ik_f32.allocated_bytes(), "int8 QuantIndexStore >3x smaller than FP32");

        // Encode on GPU via q4_ds4_finish_vec (kv_fmt=0 FP32 vs kv_fmt=3 int8+FP16).
        for (int pass = 0; pass < 2; ++pass) {
            q4a_ds4 fi{};
            fi.op       = q4_ds4_finish_vec;
            fi.n_vec    = static_cast<int32_t>(n_keys);
            fi.D        = static_cast<int32_t>(ID);
            fi.rd       = 0;
            fi.vpp      = 1;
            fi.mode     = 0;
            fi.kv_fmt   = (pass == 0) ? ik_f32.ds4_kv_fmt_code() : ik_i8.ds4_kv_fmt_code();
            fi.x        = static_cast<const float *>(d_ik_in);
            fi.out      = (pass == 0) ? ik_f32.f32_ptr() : ik_i8.f32_ptr();
            ops->ds4_ext(launch, fi);
        }
        ops->sync(launch);

        // Verify GPU int8 encoded bytes match CPU reference host encoder bit-for-bit!
        std::vector<uint8_t> gpu_i8_bytes(static_cast<size_t>(n_keys) * stride);
        ops->copy(launch, gpu_i8_bytes.data(), ik_i8.raw_ptr(), gpu_i8_bytes.size());
        ops->sync(launch);
        std::vector<uint8_t> cpu_i8_bytes(static_cast<size_t>(n_keys) * stride);
        for (uint32_t r = 0; r < n_keys; ++r) {
            require(idx_i8_encode_row_host(ID, h_ik.data() + static_cast<size_t>(r) * ID,
                                           cpu_i8_bytes.data() + static_cast<size_t>(r) * stride) == 0,
                    "cpu encode");
        }
        require(gpu_i8_bytes == cpu_i8_bytes, "DS4 GPU int8 encode must match CPU reference bit-for-bit");

        // Score on GPU via q4_ds4_index_score (FP32 vs int8+FP16).
        for (int pass = 0; pass < 2; ++pass) {
            q4a_ds4 isc{};
            isc.op           = q4_ds4_index_score;
            isc.T            = static_cast<int32_t>(T);
            isc.IH           = static_cast<int32_t>(IH);
            isc.ID           = static_cast<int32_t>(ID);
            isc.n_keys       = static_cast<int32_t>(n_keys);
            isc.pos0         = static_cast<int32_t>(n_keys);
            isc.ratio        = 1;
            isc.score_stride = static_cast<int32_t>(n_keys);
            isc.kv_cap       = static_cast<int32_t>(n_keys);
            isc.kv_fmt       = (pass == 0) ? ik_f32.ds4_kv_fmt_code() : ik_i8.ds4_kv_fmt_code();
            isc.x            = static_cast<const float *>(d_iq);
            isc.x2           = static_cast<const float *>(d_iw);
            isc.x3           = (pass == 0) ? ik_f32.f32_ptr() : ik_i8.f32_ptr();
            isc.scores       = static_cast<float *>((pass == 0) ? d_sc_f : d_sc_q);
            ops->ds4_ext(launch, isc);
        }
        ops->sync(launch);

        std::vector<float> h_scf(static_cast<size_t>(T) * n_keys);
        std::vector<float> h_scq(static_cast<size_t>(T) * n_keys);
        ops->copy(launch, h_scf.data(), d_sc_f, h_scf.size() * sizeof(float));
        ops->copy(launch, h_scq.data(), d_sc_q, h_scq.size() * sizeof(float));
        ops->sync(launch);

        double min_cos = 1.0, min_rec = 1.0;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> rf(h_scf.begin() + static_cast<ptrdiff_t>(t * n_keys),
                                  h_scf.begin() + static_cast<ptrdiff_t>((t + 1u) * n_keys));
            std::vector<float> rq(h_scq.begin() + static_cast<ptrdiff_t>(t * n_keys),
                                  h_scq.begin() + static_cast<ptrdiff_t>((t + 1u) * n_keys));
            // Check GPU int8 score vs CPU reference scorer.
            std::vector<float> cpu_sc(n_keys, 0.0f);
            idx_i8_score_relu_host(n_keys, IH, ID,
                                   h_iq.data() + static_cast<size_t>(t) * IH * ID,
                                   h_iw.data() + static_cast<size_t>(t) * IH, 1.0f,
                                   cpu_i8_bytes.data(), cpu_sc.data());
            float max_diff = 0.0f;
            for (uint32_t k = 0; k < n_keys; ++k) max_diff = std::max(max_diff, std::fabs(rq[k] - cpu_sc[k]));
            require(max_diff < 1e-4f, "DS4 GPU int8 score diverged from CPU reference: " + std::to_string(max_diff));

            min_cos = std::min(min_cos, cosine_sim(rf, rq));
            min_rec = std::min(min_rec, topk_recall(rf, rq, top_k));
        }
        require(min_cos >= 0.999, "DS4 GPU int8 score cosine < 0.999");
        require(min_rec >= 0.95, "DS4 GPU int8 top-32 recall < 0.95");

        // Q4RS canonical FP32 save/load round-trip on live GPU QuantIndexStore.
        std::vector<float> f32_wire;
        ik_i8.download_rows_as_f32(*ops, launch, n_keys, f32_wire);
        std::vector<uint8_t> blob;
        {
            maya::exec::StateWriter w(blob);
            w.bytes(f32_wire.data(), f32_wire.size() * sizeof(float));
        }
        ik_i8.clear(*ops, launch);
        {
            maya::exec::StateReader r(blob.data(), blob.size());
            size_t len = 0;
            const uint8_t *p = r.slice(len);
            std::vector<float> restored(static_cast<size_t>(n_keys) * ID);
            std::memcpy(restored.data(), p, len);
            ik_i8.upload_rows_from_f32(*ops, launch, restored.data(), n_keys);
            r.require_eof();
        }
        std::vector<uint8_t> gpu_i8_after(static_cast<size_t>(n_keys) * stride);
        ops->copy(launch, gpu_i8_after.data(), ik_i8.raw_ptr(), gpu_i8_after.size());
        ops->sync(launch);
        require(gpu_i8_after == gpu_i8_bytes, "GPU QuantIndexStore Q4RS round-trip must be bit-exact");

        ik_f32.release(*ops, 0, on_free);
        ik_i8.release(*ops, 0, on_free);
        ops->release(0, d_ik_in, q4_mem::device);
        ops->release(0, d_iq, q4_mem::device);
        ops->release(0, d_iw, q4_mem::device);
        ops->release(0, d_sc_f, q4_mem::device);
        ops->release(0, d_sc_q, q4_mem::device);
        std::cout << "    PASS DS4 GPU int8 indexer (bit-exact vs CPU, cos=" << min_cos
                  << ", top32_recall=" << min_rec << ", Q4RS=bit-exact)\n";
    }

    // -------------------------------------------------------------------------
    // 3. GLM-5.3 GPU int8 indexer pipeline (append + pool + score T=1 & T=4 + dequant)
    // -------------------------------------------------------------------------
    {
        using namespace maya::kv;
        const uint32_t KP      = 4u;
        const uint32_t n_pools = 64u;
        const uint32_t n_tok   = n_pools * KP;  // 256 tokens
        const uint32_t IH      = 32u;
        const uint32_t ID      = 128u;
        const uint32_t top_k   = 16u;
        const size_t   stride  = idx_i8_row_bytes(ID);

        Rng rng(303601u + static_cast<uint64_t>(dev_idx));
        std::vector<float> h_ik(static_cast<size_t>(n_tok) * ID);
        std::vector<float> h_ig(static_cast<size_t>(n_tok) * ID);
        std::vector<float> h_ape(static_cast<size_t>(KP) * ID);
        std::vector<float> h_iq(4u * IH * ID);
        std::vector<float> h_iw(4u * IH);
        for (float &v : h_ik) v = rng.normal() * 0.6f;
        for (float &v : h_ig) v = rng.normal() * 0.5f;
        for (float &v : h_ape) v = rng.normal() * 0.1f;
        for (float &v : h_iq) v = rng.normal() * 0.5f;
        for (float &v : h_iw) v = 0.2f + rng.uniform();

        void *d_ik_in = ops->alloc(0, h_ik.size() * sizeof(float), q4_mem::device);
        void *d_ig_in = ops->alloc(0, h_ig.size() * sizeof(float), q4_mem::device);
        void *d_ig_c  = ops->alloc(0, h_ig.size() * sizeof(float), q4_mem::device);
        void *d_ape   = ops->alloc(0, h_ape.size() * sizeof(float), q4_mem::device);
        void *d_iq    = ops->alloc(0, h_iq.size() * sizeof(float), q4_mem::device);
        void *d_iw    = ops->alloc(0, h_iw.size() * sizeof(float), q4_mem::device);
        void *d_sc_f4 = ops->alloc(0, 4u * n_pools * sizeof(float), q4_mem::device);
        void *d_sc_q4 = ops->alloc(0, 4u * n_pools * sizeof(float), q4_mem::device);
        void *d_sc_q1 = ops->alloc(0, n_pools * sizeof(float), q4_mem::device);
        void *d_deq   = ops->alloc(0, static_cast<size_t>(n_pools) * ID * sizeof(float), q4_mem::device);

        ops->copy(launch, d_ik_in, h_ik.data(), h_ik.size() * sizeof(float));
        ops->copy(launch, d_ig_in, h_ig.data(), h_ig.size() * sizeof(float));
        ops->copy(launch, d_ape, h_ape.data(), h_ape.size() * sizeof(float));
        ops->copy(launch, d_iq, h_iq.data(), h_iq.size() * sizeof(float));
        ops->copy(launch, d_iw, h_iw.data(), h_iw.size() * sizeof(float));

        QuantIndexStore ik_f32, pk_f32, ik_i8, pk_i8;
        ik_f32.configure(ID, false, 256u);
        pk_f32.configure(ID, false, 64u);
        ik_i8.configure(ID, true, 256u);
        pk_i8.configure(ID, true, 64u);
        ik_f32.ensure_capacity(*ops, 0, launch, n_tok, 0u, on_alloc, on_free);
        pk_f32.ensure_capacity(*ops, 0, launch, n_pools, 0u, on_alloc, on_free);
        ik_i8.ensure_capacity(*ops, 0, launch, n_tok, 0u, on_alloc, on_free);
        pk_i8.ensure_capacity(*ops, 0, launch, n_pools, 0u, on_alloc, on_free);

        // Pass 0 = FP32 exact reference, Pass 1 = symmetric int8 + FP16 scale.
        for (int pass = 0; pass < 2; ++pass) {
            const int32_t fmt = (pass == 0) ? kGlm53IdxFmtF32 : kGlm53IdxFmtI8;
            q4a_glm53 ap{};
            ap.op      = q4_glm53_dsa_cache_append;
            ap.T       = static_cast<int32_t>(n_tok);
            ap.KVR     = 0;
            ap.ID      = static_cast<int32_t>(ID);
            ap.pos0    = 0;
            ap.kv_cap  = static_cast<int32_t>(n_tok);
            ap.idx_fmt = fmt;
            ap.x2      = static_cast<const float *>(d_ik_in);
            ap.x3      = static_cast<const float *>(d_ig_in);
            ap.state2  = (pass == 0) ? ik_f32.f32_ptr() : ik_i8.f32_ptr();
            ap.state3  = static_cast<float *>(d_ig_c);
            ops->glm53_ext(launch, ap);

            q4a_glm53 dp{};
            dp.op      = q4_glm53_dsa_pool;
            dp.g0      = 0;
            dp.n_pools = static_cast<int32_t>(n_pools);
            dp.ID      = static_cast<int32_t>(ID);
            dp.KPOOL   = static_cast<int32_t>(KP);
            dp.idx_fmt = fmt;
            dp.w       = static_cast<const float *>(d_ape);
            dp.state2  = (pass == 0) ? ik_f32.f32_ptr() : ik_i8.f32_ptr();
            dp.state3  = static_cast<float *>(d_ig_c);
            dp.out     = (pass == 0) ? pk_f32.f32_ptr() : pk_i8.f32_ptr();
            ops->glm53_ext(launch, dp);

            q4a_glm53 ds{};
            ds.op      = q4_glm53_dsa_score;
            ds.T       = 4;
            ds.n_pools = static_cast<int32_t>(n_pools);
            ds.IH      = static_cast<int32_t>(IH);
            ds.ID      = static_cast<int32_t>(ID);
            ds.KPOOL   = static_cast<int32_t>(KP);
            ds.idx_fmt = fmt;
            ds.x       = static_cast<const float *>(d_iq);
            ds.x2      = static_cast<const float *>(d_iw);
            ds.x3      = (pass == 0) ? pk_f32.f32_ptr() : pk_i8.f32_ptr();
            ds.scores  = static_cast<float *>((pass == 0) ? d_sc_f4 : d_sc_q4);
            ops->glm53_ext(launch, ds);
        }

        // Also exercise T == 1 fast scorer (q4k_glm53_dsa_score_fast_body) with idx_fmt=1!
        {
            q4a_glm53 ds1{};
            ds1.op      = q4_glm53_dsa_score;
            ds1.T       = 1;
            ds1.n_pools = static_cast<int32_t>(n_pools);
            ds1.IH      = static_cast<int32_t>(IH);
            ds1.ID      = static_cast<int32_t>(ID);
            ds1.KPOOL   = static_cast<int32_t>(KP);
            ds1.idx_fmt = kGlm53IdxFmtI8;
            ds1.x       = static_cast<const float *>(d_iq);
            ds1.x2      = static_cast<const float *>(d_iw);
            ds1.x3      = pk_i8.f32_ptr();
            ds1.scores  = static_cast<float *>(d_sc_q1);
            ops->glm53_ext(launch, ds1);
        }

        // Also exercise GPU idx_dequant kernel and compare bit-exact against CPU decode.
        {
            q4a_glm53 dq{};
            dq.op  = q4_glm53_idx_dequant;
            dq.T   = static_cast<int32_t>(n_pools);
            dq.ID  = static_cast<int32_t>(ID);
            dq.x   = pk_i8.f32_ptr();
            dq.out = static_cast<float *>(d_deq);
            ops->glm53_ext(launch, dq);
        }
        ops->sync(launch);

        std::vector<float> h_scf4(4u * n_pools), h_scq4(4u * n_pools), h_scq1(n_pools);
        std::vector<float> h_deq(static_cast<size_t>(n_pools) * ID);
        std::vector<uint8_t> h_pk_i8(static_cast<size_t>(n_pools) * stride);
        ops->copy(launch, h_scf4.data(), d_sc_f4, h_scf4.size() * sizeof(float));
        ops->copy(launch, h_scq4.data(), d_sc_q4, h_scq4.size() * sizeof(float));
        ops->copy(launch, h_scq1.data(), d_sc_q1, h_scq1.size() * sizeof(float));
        ops->copy(launch, h_deq.data(), d_deq, h_deq.size() * sizeof(float));
        ops->copy(launch, h_pk_i8.data(), pk_i8.raw_ptr(), h_pk_i8.size());
        ops->sync(launch);

        // Verify GPU idx_dequant matches CPU idx_i8_decode_row_host bit-for-bit.
        std::vector<float> cpu_deq(ID);
        for (uint32_t p = 0; p < n_pools; ++p) {
            require(idx_i8_decode_row_host(ID, h_pk_i8.data() + static_cast<size_t>(p) * stride, cpu_deq.data()) == 0,
                    "cpu decode");
            require(std::memcmp(cpu_deq.data(), h_deq.data() + static_cast<size_t>(p) * ID,
                                ID * sizeof(float)) == 0,
                    "GLM53 GPU idx_dequant must match CPU decode bit-for-bit");
        }

        // Verify T == 1 fast scorer matches T == 4 general scorer row 0 bit-for-bit!
        for (uint32_t p = 0; p < n_pools; ++p) {
            require(h_scq1[p] == h_scq4[p],
                    "GLM53 T=1 fast int8 scorer must match T>1 general int8 scorer bit-for-bit");
        }

        double min_cos = 1.0, min_rec = 1.0;
        for (uint32_t t = 0; t < 4u; ++t) {
            std::vector<float> rf(h_scf4.begin() + static_cast<ptrdiff_t>(t * n_pools),
                                  h_scf4.begin() + static_cast<ptrdiff_t>((t + 1u) * n_pools));
            std::vector<float> rq(h_scq4.begin() + static_cast<ptrdiff_t>(t * n_pools),
                                  h_scq4.begin() + static_cast<ptrdiff_t>((t + 1u) * n_pools));
            min_cos = std::min(min_cos, cosine_sim(rf, rq));
            min_rec = std::min(min_rec, topk_recall(rf, rq, top_k));
        }
        require(min_cos >= 0.999, "GLM53 GPU int8 pipeline score cosine < 0.999");
        require(min_rec >= 0.93, "GLM53 GPU int8 pipeline top-16 recall < 0.93");

        ik_f32.release(*ops, 0, on_free);
        pk_f32.release(*ops, 0, on_free);
        ik_i8.release(*ops, 0, on_free);
        pk_i8.release(*ops, 0, on_free);
        ops->release(0, d_ik_in, q4_mem::device);
        ops->release(0, d_ig_in, q4_mem::device);
        ops->release(0, d_ig_c, q4_mem::device);
        ops->release(0, d_ape, q4_mem::device);
        ops->release(0, d_iq, q4_mem::device);
        ops->release(0, d_iw, q4_mem::device);
        ops->release(0, d_sc_f4, q4_mem::device);
        ops->release(0, d_sc_q4, q4_mem::device);
        ops->release(0, d_sc_q1, q4_mem::device);
        ops->release(0, d_deq, q4_mem::device);
        std::cout << "    PASS GLM53 GPU int8 pipeline (T=1==T>1 bit-exact, dequant bit-exact, cos=" << min_cos
                  << ", top16_recall=" << min_rec << ")\n";
    }

    require(live_allocs.load() == 0, "GPU cache phase1 leaked allocations");
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_cache_phase1_gpu (Unified Cache Phase 1 GPU verification):\n";
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "  SKIP (no GPU backend)\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "  SKIP (no GPU devices)\n";
            return 77;
        }
        int only_dev = -1;
        if (const char *env = std::getenv("MAYA_TEST_DEV")) {
            if (*env) only_dev = std::atoi(env);
        }
        for (size_t d = 0; d < devs.size(); ++d) {
            if (only_dev >= 0 && static_cast<int>(d) != only_dev) continue;
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_cache_phase1_gpu: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
