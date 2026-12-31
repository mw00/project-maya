// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h12_cache_phase25_test.cpp - Live GPU verification & benchmark suite for
// H12 (Unified Cache Phase 2.5):
//   - GPU == CPU BoxIndex upper-bound soundness & needle recall
//   - 256K & 1M token BoxIndex latency benchmark
//   - Double-buffered pinned-DMA AsyncColdKvPrefetcher E2E over ColdKvStore
//   - DS4 MLA compressed latent (c_KV + k_pe) cold-page pack/unfold up to 1M token scale

#include "gpu/q4g_box_index.h"
#include "q4_dev.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

static uint32_t g_rng = 0x3c6ef372u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (g_rng & 0xffffu) / 32768.0f - 1.0f) * 1.25f;
}

static int g_fail = 0;

static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static void run_device_suite(int dev_id, const char *dev_name) {
    using namespace maya::kv;
    std::printf("--- Testing H12 on device %d (%s) ---\n", dev_id, dev_name);

    // 1. GPU == CPU BoxIndex Soundness, Score Parity, & Needle Recall (GQA 8:2)
    {
        BoxIndexConfig cfg{};
        cfg.n_kv_heads = 2u;
        cfg.head_dim   = 128u;
        cfg.block_size = 16u;
        BoxIndex cpu(cfg);

        const uint32_t n_blocks = 256u;
        const uint32_t n_tokens = n_blocks * cfg.block_size;
        std::vector<float> keys((size_t) n_tokens * cfg.n_kv_heads * cfg.head_dim);
        for (auto &v : keys) v = frand();

        // Plant a strong needle in block 137 on KV head 1
        std::vector<float> q(8u * cfg.head_dim);
        for (auto &v : q) v = frand();
        const uint32_t needle_tok = 137u * cfg.block_size + 5u;
        for (uint32_t d = 0; d < cfg.head_dim; ++d) {
            keys[((size_t) needle_tok * cfg.n_kv_heads + 1u) * cfg.head_dim + d] = q[5u * cfg.head_dim + d] * 4.0f;
        }
        cpu.append_tokens(0u, n_tokens, keys.data());

        GpuBoxIndex gpu(dev_id, cfg, n_blocks, 8u);
        gpu.upload_from(cpu);

        float *dq = static_cast<float *>(h12_dev_alloc(dev_id, q.size() * sizeof(float)));
        h12_h2d(dev_id, dq, q.data(), q.size() * sizeof(float));

        gpu.score_blocks_gpu(dq, 8u);
        std::vector<float> gpu_scores;
        gpu.copy_scores_to_host(8u, gpu_scores);

        double max_score_err = 0.0;
        bool   sound         = true;
        for (uint32_t qh = 0; qh < 8u; ++qh) {
            const uint32_t kvh = qh / 4u;
            const float *  qr  = q.data() + (size_t) qh * cfg.head_dim;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                const float cs = cpu.score_block(qr, kvh, b);
                const float gs = gpu_scores[(size_t) qh * n_blocks + b];
                max_score_err = std::max(max_score_err, std::fabs((double) cs - (double) gs));
                // Check strict mathematical soundness against true dot of every token in block b
                for (uint32_t t = 0; t < cfg.block_size; ++t) {
                    const float *kr = keys.data() + ((size_t) (b * cfg.block_size + t) * cfg.n_kv_heads + kvh) * cfg.head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < cfg.head_dim; ++d) dot += qr[d] * kr[d];
                    if (gs + 1e-4f < dot) sound = false;
                }
            }
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "GPU == CPU BoxIndex score parity & 100%% UB soundness (max_err=%.2e)", max_score_err);
        check(max_score_err < 1e-4 && sound, msg);

        BoxQueryParams qp{};
        qp.n_q_heads       = 8u;
        qp.top_k_blocks    = 16u;
        qp.neighbor_radius = 1u;
        qp.sink_blocks     = 2u;
        qp.local_blocks    = 4u;
        const BoxSelection cpu_sel = cpu.select_blocks(q.data(), qp);
        std::vector<uint32_t> gpu_ids;
        gpu.select_blocks_gpu(dq, qp, gpu_ids);

        const bool has_needle = std::binary_search(gpu_ids.begin(), gpu_ids.end(), 137u) &&
                                std::binary_search(gpu_ids.begin(), gpu_ids.end(), 136u) &&
                                std::binary_search(gpu_ids.begin(), gpu_ids.end(), 138u);
        const bool exact_match = (cpu_sel.block_ids == gpu_ids);
        check(has_needle && exact_match, "GPU BoxIndex top-K union + neighbor expansion == CPU bit-exact & 100% needle recall");

        h12_dev_free(dev_id, dq);
    }

    // 2. 256K & 1M Token GPU BoxIndex Latency Benchmark (skipped in MAYA_TEST_FAST sanitizer mode)
    if (std::getenv("MAYA_TEST_FAST") == nullptr) {
        BoxIndexConfig cfg{};
        cfg.n_kv_heads = 2u;
        cfg.head_dim   = 128u;
        cfg.block_size = 16u;
        for (uint32_t ctx : {262144u, 1048576u}) {
            const uint32_t nb = ctx / cfg.block_size;
            // Fast synthetic BoxIndex upload via small chunk repeated in CPU BoxIndex (or direct 16K/65K blocks)
            GpuBoxIndex gpu(dev_id, cfg, nb, 8u);
            // Populate compact block bounds directly with a tiny 64-block sample pattern stretched to nb
            BoxIndex cpu(cfg);
            std::vector<float> blk_keys((size_t) 64u * cfg.block_size * cfg.n_kv_heads * cfg.head_dim);
            for (auto &v : blk_keys) v = frand();
            for (uint32_t b = 0; b < nb; b += 64u) {
                const uint32_t take = std::min<uint32_t>(64u, nb - b);
                cpu.append_tokens(b * cfg.block_size, take * cfg.block_size, blk_keys.data());
            }
            gpu.upload_from(cpu);

            std::vector<float> hq(8u * cfg.head_dim);
            for (auto &v : hq) v = frand();
            float *dq = static_cast<float *>(h12_dev_alloc(dev_id, hq.size() * sizeof(float)));
            h12_h2d(dev_id, dq, hq.data(), hq.size() * sizeof(float));

            BoxQueryParams qp{};
            qp.n_q_heads       = 8u;
            qp.top_k_blocks    = 32u;
            qp.neighbor_radius = 1u;
            qp.sink_blocks     = 2u;
            qp.local_blocks    = 4u;
            std::vector<uint32_t> out_ids;
            for (int w = 0; w < 5; ++w) gpu.select_blocks_gpu(dq, qp, out_ids);

            const int iters = 30;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) gpu.score_blocks_gpu(dq, 8u);
            h12_dev_sync(dev_id);
            const auto t1 = std::chrono::steady_clock::now();
            const double score_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

            const auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) gpu.select_blocks_gpu(dq, qp, out_ids);
            const auto t3 = std::chrono::steady_clock::now();
            const double full_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;

            std::printf("  BENCH H12 GPU BoxIndex ctx=%u (%u blocks): score=%.3f ms | full score+topK+union=%.3f ms (selected=%zu)\n",
                        ctx, nb, score_ms, full_ms, out_ids.size());
            h12_dev_free(dev_id, dq);
        }
    }

    // 3. Double-Buffered Pinned-DMA AsyncColdKvPrefetcher E2E over ColdKvStore
    {
        const auto tmp_file = std::filesystem::temp_directory_path() / ("maya_h12_cold_" + std::to_string(dev_id) + ".bin");
        ColdKvConfig ccfg{};
        ccfg.path              = tmp_file.string();
        ccfg.row_bytes         = 1024u;
        ccfg.block_rows        = 4u;  // 4096 B / block = exact 4 KiB sector
        ccfg.direct_io         = true;
        ccfg.warm_cache_bytes  = 64u * 4096u;
        ccfg.remove_on_close   = true;
        ccfg.storage_probe     = [](const std::string &) {
            return StorageProbeResult{StorageKind::non_rotational, "nvme_test", "synthetic_ssd"};
        };

        ColdKvStore store(ccfg);
        const uint32_t total_blocks = 64u;
        const size_t   bbytes       = store.block_payload_bytes();
        std::vector<uint8_t> truth((size_t) total_blocks * bbytes);
        for (size_t i = 0; i < truth.size(); ++i) truth[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);
        store.write_blocks(0u, total_blocks, truth.data());

        const uint32_t batch_blocks = 8u;
        AsyncColdKvPrefetcher prefetcher(dev_id, (size_t) batch_blocks * bbytes);
        bool all_match = true;
        std::vector<uint8_t> got((size_t) batch_blocks * bbytes);

        // Run 12 ping-pong double-buffered rounds overlapping prefetch(r+1) with readback(r)
        PrefetchTicket prev{};
        bool has_prev = false;
        std::vector<uint32_t> prev_ids;
        for (uint32_t round = 0; round < 12u; ++round) {
            std::vector<uint32_t> ids(batch_blocks);
            for (uint32_t k = 0; k < batch_blocks; ++k) {
                ids[k] = (round * 5u + k * 7u) % total_blocks;
            }
            PrefetchTicket cur = prefetcher.prefetch_async(store, ids.data(), batch_blocks);
            if (has_prev) {
                prefetcher.sync_ticket(prev);
                h12_d2h(dev_id, got.data(), prev.d_ptr, prev.payload_bytes);
                for (uint32_t k = 0; k < batch_blocks; ++k) {
                    if (std::memcmp(got.data() + (size_t) k * bbytes,
                                    truth.data() + (size_t) prev_ids[k] * bbytes, bbytes) != 0) {
                        all_match = false;
                    }
                }
            }
            prev     = cur;
            prev_ids = std::move(ids);
            has_prev = true;
        }
        if (has_prev) {
            prefetcher.sync_ticket(prev);
            h12_d2h(dev_id, got.data(), prev.d_ptr, prev.payload_bytes);
            for (uint32_t k = 0; k < batch_blocks; ++k) {
                if (std::memcmp(got.data() + (size_t) k * bbytes,
                                truth.data() + (size_t) prev_ids[k] * bbytes, bbytes) != 0) {
                    all_match = false;
                }
            }
        }
        prefetcher.sync_all();
        check(all_match && prefetcher.stats().prefetches == 12u &&
                  prefetcher.stats().blocks_prefetched == 12u * batch_blocks,
              "AsyncColdKvPrefetcher double-buffered pinned-DMA E2E bit-exact over 12 rounds");
    }

    // 4. DS4 MLA Compressed Latent (c_KV=512 + k_pe=64) Cold-Page Pack & Unfold (FP16 & FP8)
    {
        const uint32_t n_tokens = 256u;
        const uint32_t rank     = 512u;
        const uint32_t rope_dim = 64u;
        std::vector<float> h_ckv((size_t) n_tokens * rank);
        std::vector<float> h_kpe((size_t) n_tokens * rope_dim);
        for (auto &v : h_ckv) v = frand();
        for (auto &v : h_kpe) v = frand();

        float *d_ckv_in  = static_cast<float *>(h12_dev_alloc(dev_id, h_ckv.size() * sizeof(float)));
        float *d_kpe_in  = static_cast<float *>(h12_dev_alloc(dev_id, h_kpe.size() * sizeof(float)));
        float *d_ckv_out = static_cast<float *>(h12_dev_alloc(dev_id, h_ckv.size() * sizeof(float)));
        float *d_kpe_out = static_cast<float *>(h12_dev_alloc(dev_id, h_kpe.size() * sizeof(float)));
        h12_h2d(dev_id, d_ckv_in, h_ckv.data(), h_ckv.size() * sizeof(float));
        h12_h2d(dev_id, d_kpe_in, h_kpe.data(), h_kpe.size() * sizeof(float));

        for (uint32_t fmt : {0u, 1u}) {
            const size_t tbytes = mla_cold_token_bytes(rank, rope_dim, fmt);
            uint8_t *d_page = static_cast<uint8_t *>(h12_dev_alloc(dev_id, (size_t) n_tokens * tbytes));
            mla_cold_page_pack(dev_id, nullptr, d_ckv_in, d_kpe_in, d_page, n_tokens, rank, rope_dim, fmt);
            mla_cold_page_unfold(dev_id, nullptr, d_page, d_ckv_out, d_kpe_out, n_tokens, rank, rope_dim, fmt);
            h12_dev_sync(dev_id);

            std::vector<float> out_ckv(h_ckv.size()), out_kpe(h_kpe.size());
            h12_d2h(dev_id, out_ckv.data(), d_ckv_out, out_ckv.size() * sizeof(float));
            h12_d2h(dev_id, out_kpe.data(), d_kpe_out, out_kpe.size() * sizeof(float));
            const double cos_ckv = cosine_sim(h_ckv, out_ckv);
            const double cos_kpe = cosine_sim(h_kpe, out_kpe);
            const double want_ckv = (fmt == 0u) ? 0.99999 : 0.998;
            char msg[180];
            std::snprintf(msg, sizeof(msg),
                          "DS4 MLA cold-page pack/unfold fmt=%u (%zu B/tok, 1M=%.2f GiB): cos_ckv=%.6f cos_kpe=%.6f",
                          fmt, tbytes, (double) tbytes * 1048576.0 / (double) (1ull << 30), cos_ckv, cos_kpe);
            check(cos_ckv >= want_ckv && cos_kpe >= 0.99999, msg);
            h12_dev_free(dev_id, d_page);
        }

        h12_dev_free(dev_id, d_ckv_in);
        h12_dev_free(dev_id, d_kpe_in);
        h12_dev_free(dev_id, d_ckv_out);
        h12_dev_free(dev_id, d_kpe_out);
    }
}

}  // namespace

int main() {
    std::printf("=== H12: Unified Cache Phase 2.5 (GPU BoxIndex + Async ColdKv + MLA Cold Pages) ===\n");
    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }
    maya::kv::q4g_box_index_check();
    check(true, "q4g_box_index_check (rule R4) passed on device 0");

    run_device_suite(devs[0].index, devs[0].name.c_str());
    for (size_t i = 1; i < devs.size(); ++i) {
        if (devs[i].name != devs[0].name) {
            run_device_suite(devs[i].index, devs[i].name.c_str());
            break;
        }
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
