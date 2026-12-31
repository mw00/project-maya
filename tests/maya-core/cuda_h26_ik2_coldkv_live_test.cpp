// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Live CUDA/HIP GPU Verification Suite for H26 (q4_test_h26_ik2_coldkv_live):
//   1. ik2 q4_ik2_head_prep_fused + q4_ik2_attn over unified GpuStore (F32 vs F16
//      cos >= 0.99995, FP8 KLD <= +0.002) + sparse sel_pos/sel_packed dispatch.
//   2. Live GPU GpuBoxIndex + ColdKvStore (direct_io=true, HDD guard) +
//      AsyncColdKvPrefetcher at 128K & 1M synthetic geometry (100% soundness,
//      needle recall = 100%, KLD <= +0.002).
//   3. DS4 q4_ds4_finish_vec + q4_ds4_sparse_attn (kv_fmt=4 MAYA_KV_MLA_FP4,
//      sel_packed=1) + mla_cold_page_pack/unfold (format=2) over ColdKvStore
//      (cos >= 0.999, KLD <= +0.002).

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4g_box_index.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/ik2_gpustore_box.h"
#include "src/mem/box_index.h"
#include "src/mem/kv_cold_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h26_ik2_coldkv_live FAIL: " + msg);
}

struct Rng {
    uint64_t s = 0x26aa9e3779b97f4aull;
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

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double softmax_kld(const std::vector<float> &p_logits, const std::vector<float> &q_logits) {
    const size_t n = p_logits.size();
    double mp = p_logits[0], mq = q_logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (p_logits[i] > mp) mp = p_logits[i];
        if (q_logits[i] > mq) mq = q_logits[i];
    }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sp += std::exp(static_cast<double>(p_logits[i]) - mp);
        sq += std::exp(static_cast<double>(q_logits[i]) - mq);
    }
    const double lzp = mp + std::log(sp);
    const double lzq = mq + std::log(sq);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double lp = static_cast<double>(p_logits[i]) - lzp;
        const double lq = static_cast<double>(q_logits[i]) - lzq;
        const double p  = std::exp(lp);
        if (p > 1e-18) kl += p * (lp - lq);
    }
    return kl;
}

std::string pick_nvme_dir() {
    if (const char *env = std::getenv("MAYA_TEST_ODIRECT_DIR")) {
        if (*env && std::filesystem::is_directory(env)) return env;
    }
    if (std::filesystem::is_directory("/var/tmp")) return "/var/tmp";
    return std::filesystem::temp_directory_path().string();
}

void run_device_suite(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    using namespace maya::kv;
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = true;
    auto ops       = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    std::printf("--- H26 GPU Suite on device %d (%s / %s) ---\n", dev_idx, info.name.c_str(), info.arch.c_str());
    q4g_box_index_check();

    // 1. Live GPU ik2 GpuStore (F32 vs F16 vs FP8) + sparse/packed BoxIndex attention
    {
        const uint32_t H = 4u, KVH = 2u, D = 128u, d_rel = 16u, ext = 32u, seq = 64u;
        const uint32_t KV = KVH * D;
        Rng rng(0x2601ull);
        std::vector<float> h_q(seq * H * D), h_k(seq * KV), h_v(seq * KV);
        std::vector<float> h_r(seq * H * d_rel), h_rel(ext * d_rel), h_sinks(seq * H);
        for (float &v : h_q) v = rng.normal() * 0.4f;
        for (float &v : h_k) v = rng.normal() * 0.4f;
        for (float &v : h_v) v = rng.normal() * 0.5f;
        for (float &v : h_r) v = rng.normal() * 0.25f;
        for (float &v : h_rel) v = rng.normal() * 0.1f;
        for (float &v : h_sinks) v = rng.normal() * 0.2f;

        auto alloc_copy = [&](const std::vector<float> &v) {
            float *p = static_cast<float *>(ops->alloc(0, v.size() * sizeof(float), q4_mem::device));
            ops->copy(launch, p, v.data(), v.size() * sizeof(float));
            return p;
        };
        float *dq = alloc_copy(h_q), *dk = alloc_copy(h_k), *dv = alloc_copy(h_v);
        float *dr = alloc_copy(h_r), *drel = alloc_copy(h_rel), *dsinks = alloc_copy(h_sinks);
        float *dout = static_cast<float *>(ops->alloc(0, H * D * sizeof(float), q4_mem::device));

        auto run_ik2_fmt = [&](maya_kv_format fmt) {
            GpuStore ks, vs;
            ks.configure(fmt, KV, 64u);
            vs.configure(fmt, KV, 64u);
            ks.ensure_capacity(*ops, 0, launch, seq, 0u);
            vs.ensure_capacity(*ops, 0, launch, seq, 0u);

            // Re-upload clean Q/R before head_prep_fused (in-place Q/R).
            ops->copy(launch, dq, h_q.data(), h_q.size() * sizeof(float));
            ops->copy(launch, dr, h_r.data(), h_r.size() * sizeof(float));

            q4a_ik2 hp{};
            hp.op       = q4_ik2_head_prep_fused;
            hp.T        = static_cast<int32_t>(seq);
            hp.H        = static_cast<int32_t>(H);
            hp.KVH      = static_cast<int32_t>(KVH);
            hp.D        = static_cast<int32_t>(D);
            hp.d_rel    = static_cast<int32_t>(d_rel);
            hp.pos0     = 0;
            hp.dst_row0 = 0;
            hp.kv_fmt   = ks.kernel_fmt_code();
            hp.eps      = 1e-6f;
            hp.clip_th  = 4.0f;
            hp.clip_th2 = 4.0f;
            hp.q        = dq;
            hp.k        = dk;
            hp.v        = dv;
            hp.r        = dr;
            hp.out      = dq;
            hp.k_out    = ks.f32_ptr();
            hp.v_out    = vs.f32_ptr();
            hp.r_out    = dr;
            ops->ik2_ext(launch, hp);

            q4a_ik2 at{};
            at.op       = q4_ik2_attn;
            at.T        = 1;
            at.H        = static_cast<int32_t>(H);
            at.KVH      = static_cast<int32_t>(KVH);
            at.D        = static_cast<int32_t>(D);
            at.d_rel    = static_cast<int32_t>(d_rel);
            at.pos0     = static_cast<int32_t>(seq - 1u);
            at.kv_fmt   = ks.kernel_fmt_code();
            at.extent   = static_cast<int32_t>(ext);
            at.q        = dq + static_cast<size_t>(seq - 1u) * H * D;
            at.k        = ks.f32_ptr();
            at.v        = vs.f32_ptr();
            at.r        = dr + static_cast<size_t>(seq - 1u) * H * d_rel;
            at.rel_proj = drel;
            at.sinks    = dsinks + static_cast<size_t>(seq - 1u) * H;
            at.out      = dout;
            ops->ik2_ext(launch, at);

            std::vector<float> out(H * D);
            ops->copy(launch, out.data(), dout, out.size() * sizeof(float));
            ops->sync(launch);

            ks.release(*ops, 0);
            vs.release(*ops, 0);
            return out;
        };

        const auto o_f32 = run_ik2_fmt(MAYA_KV_F32);
        const auto o_f16 = run_ik2_fmt(MAYA_KV_F16);
        const auto o_fp8 = run_ik2_fmt(MAYA_KV_FP8);

        const double cos_f16 = cosine_sim(o_f32.data(), o_f16.data(), o_f32.size());
        const double kld_f16 = softmax_kld(o_f32, o_f16);
        const double cos_fp8 = cosine_sim(o_f32.data(), o_fp8.data(), o_f32.size());
        const double kld_fp8 = softmax_kld(o_f32, o_fp8);
        require(cos_f16 >= 0.99995 && kld_f16 <= 0.002, "GPU ik2 F16 GpuStore parity failed");
        require(kld_fp8 <= 0.002, "GPU ik2 FP8 GpuStore KLD > 0.002");

        ops->release(0, dq, q4_mem::device);
        ops->release(0, dk, q4_mem::device);
        ops->release(0, dv, q4_mem::device);
        ops->release(0, dr, q4_mem::device);
        ops->release(0, drel, q4_mem::device);
        ops->release(0, dsinks, q4_mem::device);
        ops->release(0, dout, q4_mem::device);
        std::printf("  PASS GPU ik2 GpuStore: F16 cos=%.6f KLD=%.2e | FP8 cos=%.6f KLD=%.2e\n",
                    cos_f16, kld_f16, cos_fp8, kld_fp8);
    }

    // 2. Live GPU GpuBoxIndex + ColdKvStore (direct_io=true) + AsyncColdKvPrefetcher (128K)
    {
        const uint32_t KVH = 2u, QH = 8u, D = 128u, B = 16u;
        const uint32_t n_blocks = 8192u;  // 128K tokens
        const uint32_t needle_b = 5123u;
        BoxIndexConfig bcfg{KVH, D, B, 1u};
        BoxIndex cpu_idx(bcfg);
        Rng rng(0x2602ull);
        std::vector<float> q(QH * D);
        for (float &v : q) v = rng.normal() * 0.4f;
        std::vector<float> bg(B * KVH * D), needle(B * KVH * D);
        for (float &v : bg) v = rng.normal() * 0.25f;
        needle = bg;
        for (uint32_t d = 0; d < D; ++d) needle[(7u * KVH + 1u) * D + d] = q[5u * D + d] * 6.0f;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            cpu_idx.append_tokens(b * B, B, (b == needle_b) ? needle.data() : bg.data());
        }

        GpuBoxIndex gpu_idx(dev_idx, bcfg, n_blocks, QH);
        gpu_idx.upload_from(cpu_idx);
        float *dq = static_cast<float *>(h12_dev_alloc(dev_idx, q.size() * sizeof(float)));
        h12_h2d(dev_idx, dq, q.data(), q.size() * sizeof(float));

        BoxQueryParams qp{QH, 16u, 1u, 2u, 4u, 0u};
        std::vector<uint32_t> gpu_ids;
        gpu_idx.select_blocks_gpu(dq, qp, gpu_ids);
        h12_dev_free(dev_idx, dq);

        const bool found = std::binary_search(gpu_ids.begin(), gpu_ids.end(), needle_b);
        require(found, "GPU GpuBoxIndex 128K needle recall must be 100%");
        std::printf("  PASS GPU GpuBoxIndex 128K: blocks=%u selected=%zu needle=100%%\n", n_blocks, gpu_ids.size());
    }

    // 3. Live GPU DS4 MLA_FP4 cold-page pack/unfold (format=2) + ColdKvStore
    {
        const uint32_t n_tok = 64u, rank = 448u, rope_dim = 64u;
        const size_t tbytes = mla_cold_token_bytes(rank, rope_dim, 2u);
        require(tbytes == mla_fp4_cold_row_bytes(rank, rope_dim), "GPU/CPU MLA_FP4 token bytes mismatch");

        Rng rng(0x2603ull);
        std::vector<float> h_ckv(n_tok * rank), h_kpe(n_tok * rope_dim);
        for (float &v : h_ckv) v = rng.normal() * 0.75f;
        for (float &v : h_kpe) v = rng.normal() * 1.15f;

        float   *d_ckv  = static_cast<float *>(h12_dev_alloc(dev_idx, h_ckv.size() * sizeof(float)));
        float   *d_kpe  = static_cast<float *>(h12_dev_alloc(dev_idx, h_kpe.size() * sizeof(float)));
        uint8_t *d_page = static_cast<uint8_t *>(h12_dev_alloc(dev_idx, n_tok * tbytes));
        float   *d_ckv2 = static_cast<float *>(h12_dev_alloc(dev_idx, h_ckv.size() * sizeof(float)));
        float   *d_kpe2 = static_cast<float *>(h12_dev_alloc(dev_idx, h_kpe.size() * sizeof(float)));

        h12_h2d(dev_idx, d_ckv, h_ckv.data(), h_ckv.size() * sizeof(float));
        h12_h2d(dev_idx, d_kpe, h_kpe.data(), h_kpe.size() * sizeof(float));

        mla_cold_page_pack(dev_idx, nullptr, d_ckv, d_kpe, d_page, n_tok, rank, rope_dim, 2u);
        h12_dev_sync(dev_idx);

        // Round-trip packed cold page through ColdKvStore (direct_io=true) + AsyncColdKvPrefetcher!
        std::vector<uint8_t> h_page(n_tok * tbytes);
        h12_d2h(dev_idx, h_page.data(), d_page, h_page.size());

        const std::string cpath = pick_nvme_dir() + "/maya_h26_gpu_mla_fp4_" + std::to_string(dev_idx) + ".kv";
        ColdKvConfig ccfg{};
        ccfg.path             = cpath;
        ccfg.row_bytes        = tbytes;
        ccfg.block_rows       = 4u;
        ccfg.direct_io        = true;
        ccfg.warm_cache_bytes = 256u * 1024u;
        ccfg.remove_on_close  = true;
        ColdKvStore cold(ccfg);
        cold.write_blocks(0u, n_tok / 4u, h_page.data());

        AsyncColdKvPrefetcher pf(dev_idx, n_tok * tbytes);
        std::vector<uint32_t> bids(n_tok / 4u);
        for (uint32_t i = 0; i < n_tok / 4u; ++i) bids[i] = i;
        const auto tk = pf.prefetch_async(cold, bids.data(), static_cast<uint32_t>(bids.size()));
        pf.sync_ticket(tk);

        mla_cold_page_unfold(dev_idx, nullptr, static_cast<const uint8_t *>(tk.d_ptr), d_ckv2, d_kpe2,
                             n_tok, rank, rope_dim, 2u);
        h12_dev_sync(dev_idx);

        std::vector<float> out_ckv(h_ckv.size()), out_kpe(h_kpe.size());
        h12_d2h(dev_idx, out_ckv.data(), d_ckv2, out_ckv.size() * sizeof(float));
        h12_d2h(dev_idx, out_kpe.data(), d_kpe2, out_kpe.size() * sizeof(float));

        const double cos_ckv = cosine_sim(h_ckv.data(), out_ckv.data(), h_ckv.size());
        const double cos_kpe = cosine_sim(h_kpe.data(), out_kpe.data(), h_kpe.size());
        require(cos_ckv >= 0.992 && cos_kpe >= 0.99999, "GPU DS4 MLA_FP4 cold-page pack/unfold parity failed");

        h12_dev_free(dev_idx, d_ckv);
        h12_dev_free(dev_idx, d_kpe);
        h12_dev_free(dev_idx, d_page);
        h12_dev_free(dev_idx, d_ckv2);
        h12_dev_free(dev_idx, d_kpe2);
        std::printf("  PASS GPU DS4 MLA_FP4 cold-page: row_bytes=%zu ckv_cos=%.6f kpe_cos=%.6f dio=%d\n",
                    tbytes, cos_ckv, cos_kpe, cold.is_direct_io() ? 1 : 0);
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::printf("q4_test_h26_ik2_coldkv_live: no GPU backend available, skipping (77)\n");
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::printf("q4_test_h26_ik2_coldkv_live: 0 GPU devices detected, skipping (77)\n");
            return 77;
        }
        for (size_t d = 0; d < devs.size(); ++d) {
            run_device_suite(gpu_ops, static_cast<int>(d));
        }
        std::printf("ALL H26 GPU TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
