// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// H41j1 GPU test: chunk-parallel Nano GDP prefill parity + GPU-resident multi-step
// draft_pick zero-sync loop verification on real CUDA/HIP GPUs.
#include "gpu/q4a_head.h"
#include "gpu/q4a_nc.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "src/backend/client.h"
#include "src/exec/cold_start_policy.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_kv_store.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

double softplus_f64(double x) {
    if (x > 20.0) return x;
    if (x < -20.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

void ref_gdp_prefill(int32_t T, int32_t H, int32_t D, int32_t VD, int32_t HH,
                     const std::vector<float> &q, const std::vector<float> &k, const std::vector<float> &v,
                     const std::vector<float> &dec_in, const std::vector<float> &beta_in,
                     const std::vector<float> &a_log, const std::vector<float> &dt_bias,
                     std::vector<double> &S, std::vector<float> &y_out) {
    y_out.assign(static_cast<size_t>(T) * H * VD, 0.0f);
    for (int32_t h = 0; h < H; ++h) {
        const double a_exp = std::exp(static_cast<double>(a_log[h]));
        const double dt_b  = static_cast<double>(dt_bias[h]);
        double *S_h = S.data() + static_cast<size_t>(h) * VD * D;
        for (int32_t t = 0; t < T; ++t) {
            const double raw_d = static_cast<double>(dec_in[static_cast<size_t>(t) * H + h]);
            const double g_dec = -a_exp * softplus_f64(raw_d + dt_b);
            const double decay = std::exp(g_dec > -80.0 ? g_dec : -80.0);
            for (int32_t i = 0; i < VD * D; ++i) S_h[i] *= decay;
            for (int32_t hh = 0; hh < HH; ++hh) {
                const size_t th_hh = (static_cast<size_t>(t) * H + h) * HH + hh;
                const float *kh    = k.data() + th_hh * D;
                const float *vh    = v.data() + th_hh * VD;
                const double beta  = sigmoid_f64(static_cast<double>(beta_in[th_hh]));
                for (int32_t r = 0; r < VD; ++r) {
                    double dot = 0.0;
                    for (int32_t c = 0; c < D; ++c) dot += S_h[r * D + c] * static_cast<double>(kh[c]);
                    const double diff = beta * (static_cast<double>(vh[r]) - dot);
                    for (int32_t c = 0; c < D; ++c) S_h[r * D + c] += diff * static_cast<double>(kh[c]);
                }
            }
            const float *qh = q.data() + (static_cast<size_t>(t) * H + h) * D;
            float *yh       = y_out.data() + (static_cast<size_t>(t) * H + h) * VD;
            for (int32_t r = 0; r < VD; ++r) {
                double dot = 0.0;
                for (int32_t c = 0; c < D; ++c) dot += S_h[r * D + c] * static_cast<double>(qh[c]);
                yh[r] = static_cast<float>(dot);
            }
        }
    }
}

}  // namespace

int main() {
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::printf("SKIP: no GPU backend available\n");
        return 77;
    }

    q4::gpu_backend_options opt{};
    opt.devices    = {0};
    opt.repeatable = false;
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::open_backend(gpu_ops, opt);
    } catch (const std::exception & e) {
        std::printf("SKIP: %s\n", e.what());
        return 77;
    }
    const int dev = 0;
    q4_launch launch{};
    launch.dev   = dev;
    launch.queue = q4_queue_compute;

    // 1. Chunk-parallel Nano GDP prefill parity across T = 1, 8, 32, 64
    const int32_t H = 24, D = 128, VD = 64, HH = 3;
    for (int32_t T : {1, 8, 32, 64}) {
        std::vector<float> q(static_cast<size_t>(T) * H * D);
        std::vector<float> k(static_cast<size_t>(T) * H * HH * D);
        std::vector<float> v(static_cast<size_t>(T) * H * HH * VD);
        std::vector<float> dec(static_cast<size_t>(T) * H);
        std::vector<float> bet(static_cast<size_t>(T) * H * HH);
        std::vector<float> alog(H), dtb(H);
        std::vector<float> S0(static_cast<size_t>(H) * VD * D);

        auto fill = [](std::vector<float> &vec, float scale, uint32_t seed) {
            uint32_t x = seed;
            for (float &e : vec) {
                x = x * 1664525u + 1013904223u;
                e = (static_cast<float>((x >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
            }
        };
        fill(q, 0.25f, 11u + T);
        fill(k, 0.15f, 22u + T);
        fill(v, 0.30f, 33u + T);
        fill(dec, 0.50f, 44u + T);
        fill(bet, 0.50f, 55u + T);
        fill(alog, 0.20f, 66u + T);
        fill(dtb, 0.10f, 77u + T);
        fill(S0, 0.10f, 88u + T);

        // Normalize k vectors per head/hh to keep recurrence well-conditioned
        for (size_t i = 0; i < static_cast<size_t>(T) * H * HH; ++i) {
            float sq = 0.0f;
            for (int32_t c = 0; c < D; ++c) sq += k[i * D + c] * k[i * D + c];
            const float inv = 1.0f / std::sqrt(sq + 1e-6f);
            for (int32_t c = 0; c < D; ++c) k[i * D + c] *= inv;
        }

        std::vector<double> S_ref(S0.begin(), S0.end());
        std::vector<float> y_ref;
        ref_gdp_prefill(T, H, D, VD, HH, q, k, v, dec, bet, alog, dtb, S_ref, y_ref);

        auto d_alloc_copy = [&](const std::vector<float> &host) {
            void *p = ops->alloc(dev, host.size() * sizeof(float), q4_mem::device);
            ops->copy(launch, p, host.data(), host.size() * sizeof(float));
            return static_cast<float *>(p);
        };
        float *dq = d_alloc_copy(q), *dk = d_alloc_copy(k), *dv = d_alloc_copy(v);
        float *ddec = d_alloc_copy(dec), *dbet = d_alloc_copy(bet);
        float *dalog = d_alloc_copy(alog), *ddtb = d_alloc_copy(dtb), *dS = d_alloc_copy(S0);
        float *dy = static_cast<float *>(ops->alloc(dev, y_ref.size() * sizeof(float), q4_mem::device));

        q4a_nc a{};
        a.op = q4_nc_gdp_step;
        a.T = T;
        a.H = H;
        a.D = D;
        a.VD = VD;
        a.HH = HH;
        a.x = dq;
        a.x2 = dk;
        a.x3 = dv;
        a.x4 = ddec;
        a.x5 = dbet;
        a.x6 = dalog;
        a.x7 = ddtb;
        a.state = dS;
        a.out = dy;
        ops->nc_ext(launch, a);

        std::vector<float> y_gpu(y_ref.size()), S_gpu(S0.size());
        ops->copy(launch, y_gpu.data(), dy, y_gpu.size() * sizeof(float));
        ops->copy(launch, S_gpu.data(), dS, S_gpu.size() * sizeof(float));
        ops->sync(launch);

        float max_y = 0.0f, max_s = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) max_y = std::max(max_y, std::fabs(y_gpu[i] - y_ref[i]));
        for (size_t i = 0; i < S_ref.size(); ++i) max_s = std::max(max_s, std::fabs(S_gpu[i] - static_cast<float>(S_ref[i])));
        std::printf("GDP T=%d: max_y=%.7f max_S=%.7f\n", T, max_y, max_s);
        check(max_y < 1e-4f, "chunk-parallel GDP output y matches scalar FP64 ref");
        check(max_s < 1e-4f, "chunk-parallel GDP final state S matches scalar FP64 ref");

        ops->release(dev, dq, q4_mem::device);
        ops->release(dev, dk, q4_mem::device);
        ops->release(dev, dv, q4_mem::device);
        ops->release(dev, ddec, q4_mem::device);
        ops->release(dev, dbet, q4_mem::device);
        ops->release(dev, dalog, q4_mem::device);
        ops->release(dev, ddtb, q4_mem::device);
        ops->release(dev, dS, q4_mem::device);
        ops->release(dev, dy, q4_mem::device);
    }

    // 2. GPU-resident multi-step draft_pick chain (4 steps back-to-back, 1 D2H copy + 1 sync)
    {
        const int32_t V = 1024;
        const int32_t n_steps = 4;
        std::vector<float> logits(static_cast<size_t>(n_steps) * V, -5.0f);
        // Step 0: clear winner id=42 (p_top ~ 1.0)
        logits[0 * V + 42] = 10.0f;
        // Step 1: clear winner id=107 (p_top ~ 1.0)
        logits[1 * V + 107] = 9.0f;
        // Step 2: flat logits -> p_top ~ 1/Q4A_DRAFT_K < 0.5 -> triggers GPU stop=3!
        for (int32_t j = 0; j < V; ++j) logits[2 * V + j] = 0.0f;
        // Step 3: clear winner id=777 (MUST be skipped by GPU stop flag!)
        logits[3 * V + 777] = 12.0f;

        float *d_logits = static_cast<float *>(ops->alloc(dev, logits.size() * sizeof(float), q4_mem::device));
        ops->copy(launch, d_logits, logits.data(), logits.size() * sizeof(float));

        const size_t pick_bytes = 128u + 64u * static_cast<size_t>(Q4A_DRAFT_K) * sizeof(q4a_top);
        uint8_t *d_pick = static_cast<uint8_t *>(ops->alloc(dev, pick_bytes, q4_mem::device));
        ops->fill(launch, d_pick, 0, 80u);

        for (int32_t step = 0; step < n_steps; ++step) {
            q4a_head ha{};
            ha.logits  = d_logits + static_cast<size_t>(step) * V;
            ha.n_vocab = V;
            ha.k       = Q4A_DRAFT_K;
            ha.p_min   = 0.5f;
            ha.i       = step;
            ha.n_max   = n_steps;
            ha.stop    = reinterpret_cast<int32_t *>(d_pick);
            ha.tokens  = reinterpret_cast<int32_t *>(d_pick + 16);
            ha.p_top   = reinterpret_cast<float *>(d_pick + 48);
            ha.scratch = reinterpret_cast<q4a_top *>(d_pick + 128);
            ops->draft_pick(launch, ha);
        }

        uint8_t h_pick[80]{};
        ops->copy(launch, h_pick, d_pick, 80u);
        ops->sync(launch);

        int32_t stop_flag = 0;
        int32_t tokens[4]{};
        float   ptops[4]{};
        std::memcpy(&stop_flag, h_pick, sizeof(int32_t));
        std::memcpy(tokens, h_pick + 16, sizeof(tokens));
        std::memcpy(ptops, h_pick + 48, sizeof(ptops));

        std::printf("GPU MTP chain: stop=%d toks=[%d,%d,%d,%d] p=[%.3f,%.3f,%.3f,%.3f]\n",
                    stop_flag, tokens[0], tokens[1], tokens[2], tokens[3],
                    ptops[0], ptops[1], ptops[2], ptops[3]);
        check(stop_flag == 3, "GPU-resident draft_pick chain sets stop=3 at low-confidence step 2");
        check(tokens[0] == 42 && tokens[1] == 107, "steps 0 and 1 pick exact tokens 42 and 107");
        check(tokens[3] == 0, "step 3 skipped cleanly once GPU stop flag was set");

        ops->release(dev, d_logits, q4_mem::device);
        ops->release(dev, d_pick, q4_mem::device);
    }

    // 3. Live H41j1 call-site hooks: ExpertPool source_file mmap lease + try_unmap_over_threshold,
    //    parallel_gpu_cold_upload across GPUs, and SharedTpHostKvSlab 1-copy TP host KV.
    {
        namespace fs = std::filesystem;
        const fs::path tmp = fs::temp_directory_path() / "maya_h41j1_live_hooks_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
        const fs::path gpath = tmp / "experts.gguf";

        // Build a minimal GGUF containing a 3D expert tensor [32, 4, 2] F32 (2 experts x 512 bytes)
        std::vector<uint8_t> buf;
        auto put32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
        };
        auto put64 = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
        };
        auto putstr = [&](const std::string &s) {
            put64(s.size());
            buf.insert(buf.end(), s.begin(), s.end());
        };
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        put32(3u);  // version
        put64(1u);  // n_tensors
        put64(1u);  // n_kv
        putstr("general.architecture");
        put32(8u);
        putstr("hy4");
        putstr("blk.0.ffn_gate_exps.weight");
        put32(3u);
        put64(32u);
        put64(4u);
        put64(2u);
        put32(0u);  // F32
        put64(0u);  // offset
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
        for (int i = 0; i < 32 * 4 * 2; ++i) {
            float val = static_cast<float>(i % 17) * 0.125f;
            uint8_t raw[4];
            std::memcpy(raw, &val, 4);
            buf.insert(buf.end(), raw, raw + 4);
        }
        {
            std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        }

        // 3a. 100% VRAM ExpertPool::finalize releases mmap lease -> try_unmap_over_threshold unmaps cleanly
        auto mf_vram = q4::gguf_model_file::open({gpath.string()});
        {
            maya::exec::ExpertPool ep;
            ep.register_group(0u, 2u, {mf_vram->tensor("blk.0.ffn_gate_exps.weight")});
            ep.finalize(*ops, dev, launch, 0u, {}, 64ull << 20, 0u, {}, {}, mf_vram.get());
            check(ep.all_vram_resident() && !ep.needs_source_mmap(),
                  "100% VRAM ExpertPool does not retain source mmap lease");
            check(mf_vram->try_unmap_over_threshold(16u, /*defer_if_leased=*/true),
                  "try_unmap_over_threshold unmaps after 100% VRAM ExpertPool::finalize");
            check(mf_vram->is_unmapped(), "GGUF is unmapped after 100% VRAM upload");
            ep.release();
        }

        // 3b. RAM/Disk-backed ExpertPool::finalize retains persistent mmap lease -> unmap safely deferred
        auto mf_disk = q4::gguf_model_file::open({gpath.string()});
        {
            maya::exec::ExpertPool ep;
            ep.register_group(0u, 2u, {mf_disk->tensor("blk.0.ffn_gate_exps.weight")});
            // Force vram_budget = 1 byte so experts spill to RAM/Disk and retain source mmap lease
            ep.finalize(*ops, dev, launch, 0u, {}, 1u, 64ull << 20, {}, {}, mf_disk.get());
            check(ep.needs_source_mmap(), "spilled ExpertPool reports needs_source_mmap()");
            check(!mf_disk->try_unmap_over_threshold(16u, /*defer_if_leased=*/true),
                  "try_unmap_over_threshold defers while spilled ExpertPool holds persistent lease");
            check(!mf_disk->is_unmapped(), "GGUF stays mapped while spilled ExpertPool is live");
            ep.release();
        }
        check(mf_disk->is_unmapped(), "deferred GGUF unmap fires cleanly on ExpertPool::release()");

        // 3c. Parallel per-GPU cold upload + SharedTpHostKvSlab across available devices
        const int n_dev = std::max(1, ops->n_devices());
        std::atomic<int> uploaded{0};
        std::vector<void *> dev_ptrs(static_cast<size_t>(n_dev), nullptr);
        maya::exec::parallel_gpu_cold_upload(static_cast<size_t>(n_dev), [&](size_t g) {
            const int d = static_cast<int>(g);
            q4_launch gl{};
            gl.dev   = d;
            gl.queue = q4_queue_compute;
            void *p  = ops->alloc(d, 4096u, q4_mem::device);
            ops->fill(gl, p, 0x2Au, 4096u);
            ops->sync(gl);
            dev_ptrs[g] = p;
            uploaded.fetch_add(1, std::memory_order_relaxed);
        });
        check(uploaded.load() == n_dev, "parallel_gpu_cold_upload completed on all active GPUs");
        for (size_t g = 0; g < dev_ptrs.size(); ++g) {
            if (dev_ptrs[g]) ops->release(static_cast<int>(g), dev_ptrs[g], q4_mem::device);
        }

        const uint32_t tp_deg = static_cast<uint32_t>(std::max(2, n_dev));
        auto tp_slab = std::make_shared<maya::kv::SharedTpHostKvSlab>(tp_deg, 128u, 256u, MAYA_KV_F16);
        std::vector<maya::kv::GpuStore> tp_stores(tp_deg);
        for (uint32_t r = 0; r < tp_deg; ++r) {
            tp_stores[r].attach_shared_tp_host_kv(tp_slab);
            check(tp_stores[r].shared_tp_host_kv_saved_bytes() == (tp_deg - 1u) * 128u * 256u,
                  "live TP GpuStore reports exact 1-copy SharedTpHostKvSlab savings");
        }
        fs::remove_all(tmp, ec);
    }

    if (g_fail == 0) {
        std::printf("PASS: all H41j1 GPU Nano GDP & MTP chain tests passed\n");
        return 0;
    }
    return 1;
}
