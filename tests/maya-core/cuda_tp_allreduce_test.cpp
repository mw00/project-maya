// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_tp_allreduce_test.cpp - Live multi-GPU verification & benchmark suite for
// Track 1: Fast 1-hop P2P A2A BF16 AllReduce, Pinned Host Summer BF16 fallback,
// bit-identical cross-rank outputs, 2x wire-byte reduction, and multi-GPU TP Graph
// capture + replay.

#include "gpu/q4g_ctx.h"
#include "gpu/q4g_tp_allreduce.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/exec/multi_gpu_tp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

static uint32_t g_rng = 0x243f6a88u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (g_rng & 0xffffu) / 32768.0f - 1.0f) * 1.5f;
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

static double cosine_sim(const std::vector<float> &a, const std::vector<double> &ref) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return -1.0;
        const double x = (double) a[i];
        const double y = ref[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static bool bit_identical(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static const char *mode_name(maya::tp::AllReduceMode m) {
    switch (m) {
        case maya::tp::AllReduceMode::Auto:           return "Auto";
        case maya::tp::AllReduceMode::P2pA2aDirect:   return "P2pA2aDirect";
        case maya::tp::AllReduceMode::P2pA2aCopy:     return "P2pA2aCopy";
        case maya::tp::AllReduceMode::HostSummerBf16: return "HostSummerBf16";
    }
    return "Unknown";
}

struct DevBufs {
    std::vector<int>     devs;
    std::vector<float *> in;
    std::vector<float *> out;
    std::vector<float *> res;

    DevBufs(const std::vector<int> &d, size_t n_floats) : devs(d) {
        const size_t bytes = n_floats * sizeof(float);
        in.resize(d.size(), nullptr);
        out.resize(d.size(), nullptr);
        res.resize(d.size(), nullptr);
        for (size_t r = 0; r < d.size(); ++r) {
            in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(d[r], bytes));
            out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(d[r], bytes));
            res[r] = static_cast<float *>(maya::tp::tp_dev_alloc(d[r], bytes));
        }
    }

    ~DevBufs() {
        for (size_t r = 0; r < devs.size(); ++r) {
            maya::tp::tp_dev_free(devs[r], in[r]);
            maya::tp::tp_dev_free(devs[r], out[r]);
            maya::tp::tp_dev_free(devs[r], res[r]);
        }
    }
};

static void verify_mode(const std::vector<int> &devs,
                        maya::tp::AllReduceMode mode,
                        size_t n_floats,
                        bool with_residual,
                        bool test_graph,
                        const char *label) {
    using namespace maya::tp;
    const size_t nr = devs.size();
    TpA2aCommunicator comm(devs, n_floats, mode, /*high_priority_streams=*/true);
    DevBufs bufs(devs, n_floats);

    std::vector<std::vector<float>> h_in(nr, std::vector<float>(n_floats));
    std::vector<float> h_res(n_floats);
    for (size_t r = 0; r < nr; ++r) {
        for (size_t i = 0; i < n_floats; ++i) h_in[r][i] = frand();
        tp_copy_h2d(devs[r], bufs.in[r], h_in[r].data(), n_floats * sizeof(float));
    }
    for (size_t i = 0; i < n_floats; ++i) h_res[i] = frand();
    for (size_t r = 0; r < nr; ++r) {
        tp_copy_h2d(devs[r], bufs.res[r], h_res.data(), n_floats * sizeof(float));
    }

    // P2.1 References:
    //   1) ref_bf16_f32: exact BF16 cast per rank + ordered FP32 sum (+ optional FP32 residual)
    //   2) ref_bf16_rnd: same with host-summer BF16 output rounding before residual
    //   3) ref_q8s512:   independent block-512 symmetric Q8 quantize -> sum -> Q8 requantize (+ residual)
    std::vector<double> ref_f64(n_floats, 0.0);
    std::vector<float>  ref_bf16_f32(n_floats, 0.0f);
    std::vector<float>  ref_bf16_rnd(n_floats, 0.0f);
    for (size_t i = 0; i < n_floats; ++i) {
        double s64 = 0.0;
        float  s32 = 0.0f;
        for (size_t r = 0; r < nr; ++r) {
            s64 += (double) h_in[r][i];
            const uint16_t b = q4::fp32_to_bf16(h_in[r][i]);
            s32 = s32 + q4::bf16_to_fp32(b);
        }
        float s_rnd = q4::bf16_to_fp32(q4::fp32_to_bf16(s32));
        if (with_residual) {
            s64 += (double) h_res[i];
            s32 = s32 + h_res[i];
            s_rnd = s_rnd + h_res[i];
        }
        ref_f64[i]      = s64;
        ref_bf16_f32[i] = s32;
        ref_bf16_rnd[i] = s_rnd;
    }

    std::vector<const float *> in_ptrs(nr);
    std::vector<const float *> res_ptrs;
    for (size_t r = 0; r < nr; ++r) in_ptrs[r] = bufs.in[r];
    if (with_residual) {
        res_ptrs.resize(nr);
        for (size_t r = 0; r < nr; ++r) res_ptrs[r] = bufs.res[r];
    }

    comm.reset_stats();
    comm.all_reduce(in_ptrs, bufs.out, n_floats, res_ptrs);
    comm.sync_all();

    const LastCallInfo lc = comm.last_call();
    std::vector<std::vector<float>> h_out(nr, std::vector<float>(n_floats));
    for (size_t r = 0; r < nr; ++r) {
        tp_copy_d2h(devs[r], h_out[r].data(), bufs.out[r], n_floats * sizeof(float));
    }

    const bool used_q8s512 = (lc.wire_fmt == WireFormat::Q8S512);
    const std::vector<float> &ref_exact = lc.host_bf16_rounded ? ref_bf16_rnd : ref_bf16_f32;

    bool all_bit_eq   = true;
    bool exact_vs_ref = true;
    for (size_t r = 0; r < nr; ++r) {
        if (!bit_identical(h_out[0], h_out[r])) all_bit_eq = false;
        if (!used_q8s512 && !bit_identical(h_out[r], ref_exact)) exact_vs_ref = false;
    }
    const double cos = cosine_sim(h_out[0], ref_f64);

    bool q8_ref_ok = true;
    bool wire_bytes_ok = (lc.wire_bytes == comm.stats().wire_bytes);
    if (used_q8s512) {
        const uint64_t expected_q8_bytes = 2ull * nr * (n_floats / 512u) * 544ull;
        wire_bytes_ok = wire_bytes_ok && (lc.wire_bytes == expected_q8_bytes);
        // Independent block-512 Q8S512 reference check
        std::vector<double> ref_q8(n_floats, 0.0);
        const size_t nblk = n_floats / 512u;
        for (size_t blk = 0; blk < nblk; ++blk) {
            const size_t base = blk * 512u;
            std::vector<float> acc(512u, 0.0f);
            for (size_t r = 0; r < nr; ++r) {
                float amax = 0.0f;
                for (size_t j = 0; j < 512u; ++j) amax = std::max(amax, std::fabs(h_in[r][base + j]));
                const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (size_t j = 0; j < 512u; ++j) {
                    const int q = std::max(-127, std::min(127, (int) std::lrintf(h_in[r][base + j] * inv)));
                    acc[j] += (float) q * sc;
                }
            }
            float amax_s = 0.0f;
            for (size_t j = 0; j < 512u; ++j) amax_s = std::max(amax_s, std::fabs(acc[j]));
            const float sc_s = (amax_s > 0.0f) ? (amax_s / 127.0f) : 0.0f;
            const float inv_s = (sc_s > 0.0f) ? (1.0f / sc_s) : 0.0f;
            for (size_t j = 0; j < 512u; ++j) {
                const int q = std::max(-127, std::min(127, (int) std::lrintf(acc[j] * inv_s)));
                float v = (float) q * sc_s;
                if (with_residual) v += h_res[base + j];
                ref_q8[base + j] = (double) v;
            }
        }
        const double cos_q8 = cosine_sim(h_out[0], ref_q8);
        q8_ref_ok = (cos_q8 >= 0.99995);
    }

    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "%s [%s, eff=%s, n=%zu, res=%d] bit-eq=%d %s ref (cos=%.6f, wire=%llu)",
                  label, mode_name(mode), mode_name(comm.effective_mode()), n_floats,
                  with_residual ? 1 : 0, all_bit_eq ? 1 : 0,
                  used_q8s512 ? "Q8S512" : (lc.host_bf16_rounded ? "exact BF16-host" : "exact BF16"),
                  cos, (unsigned long long) lc.wire_bytes);
    check(used_q8s512 ? (all_bit_eq && q8_ref_ok && wire_bytes_ok && cos >= 0.99995)
                      : (all_bit_eq && exact_vs_ref && wire_bytes_ok && cos >= 0.99999),
          msg);

    // Optional multi-GPU Graph capture & 50-step replay verification
    if (test_graph && comm.effective_mode() != AllReduceMode::HostSummerBf16 &&
        (nr == 1u || comm.full_p2p_mesh())) {
        const int g = comm.capture_all_reduce(in_ptrs, bufs.out, n_floats, res_ptrs);
        check(g >= 0, "TP AllReduce CUDA/HIP Graph capture succeeded");
        if (g >= 0) {
            // Overwrite inputs with fresh data (same device pointers!) and replay 50 times.
            for (size_t r = 0; r < nr; ++r) {
                for (size_t i = 0; i < n_floats; ++i) h_in[r][i] = frand() * 2.0f;
                tp_copy_h2d(devs[r], bufs.in[r], h_in[r].data(), n_floats * sizeof(float));
            }
            std::vector<float> ref2(n_floats, 0.0f);
            for (size_t i = 0; i < n_floats; ++i) {
                float s32 = 0.0f;
                for (size_t r = 0; r < nr; ++r) s32 = s32 + q4::bf16_to_fp32(q4::fp32_to_bf16(h_in[r][i]));
                if (with_residual) s32 = s32 + h_res[i];
                ref2[i] = s32;
            }
            for (int iter = 0; iter < 50; ++iter) {
                comm.replay_captured(g);
            }
            comm.sync_all();
            bool graph_ok = true;
            for (size_t r = 0; r < nr; ++r) {
                tp_copy_d2h(devs[r], h_out[r].data(), bufs.out[r], n_floats * sizeof(float));
                if (!bit_identical(h_out[r], ref2)) graph_ok = false;
            }
            check(graph_ok && comm.stats().graph_replays == 50u,
                  "TP Graph 50-step replay bit-identical to exact BF16 reference on all ranks");
            comm.free_captured(g);
        }
    } else if (test_graph && nr > 1u && !comm.full_p2p_mesh()) {
        // Verify non-P2P multi-GPU graph capture fails cleanly with -1 (no exception / leak).
        const int g = comm.capture_all_reduce(in_ptrs, bufs.out, n_floats, res_ptrs);
        check(g == -1, "Non-P2P multi-GPU capture_all_reduce cleanly returns -1");
    }
}

static void benchmark_all_reduce(const std::vector<int> &devs, size_t n_floats, const char *tag) {
    using namespace maya::tp;
    const size_t nr = devs.size();
    const int warmup = 10;
    const int iters  = 80;

    // 1. Existing FP32 Star Gather + elem_add + Broadcast baseline (MultiGpuAllReduce)
    double star_us = 0.0;
    uint64_t star_bytes = 0;
    {
        q4::gpu_backend_options gopt;
        gopt.devices = devs;
        auto ops = q4::make_gpu_dev_ops(gopt);
        std::vector<int> local_ids(nr);
        std::vector<float *> bufs(nr, nullptr);
        for (size_t r = 0; r < nr; ++r) {
            local_ids[r] = (int) r;
            bufs[r] = static_cast<float *>(ops->alloc((int) r, n_floats * sizeof(float), q4_mem::device));
            ops->fill(q4_launch{(int) r, q4_queue_compute}, bufs[r], 0, n_floats * sizeof(float));
        }
        maya::exec::MultiGpuAllReduce star(*ops, local_ids, 0, /*repeatable=*/false);
        for (int i = 0; i < warmup; ++i) star.all_reduce_sum(bufs, n_floats, /*broadcast=*/true);
        for (size_t r = 0; r < nr; ++r) ops->sync(q4_launch{(int) r, q4_queue_compute});

        const uint64_t b0 = star.stats().peer_bytes;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) star.all_reduce_sum(bufs, n_floats, /*broadcast=*/true);
        for (size_t r = 0; r < nr; ++r) ops->sync(q4_launch{(int) r, q4_queue_compute});
        const auto t1 = std::chrono::steady_clock::now();
        star_us    = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        star_bytes = (star.stats().peer_bytes - b0) / (uint64_t) iters;
        for (size_t r = 0; r < nr; ++r) ops->release((int) r, bufs[r], q4_mem::device);
    }

    // 2. Track 1 BF16 P2P A2A (eager + captured Graph) and HostSummerBf16
    DevBufs bufs(devs, n_floats);
    std::vector<const float *> in_ptrs(nr);
    for (size_t r = 0; r < nr; ++r) in_ptrs[r] = bufs.in[r];

    auto bench_mode = [&](AllReduceMode m, bool graphed, double &out_us, uint64_t &out_bytes, bool &ran) {
        TpA2aCommunicator comm(devs, n_floats, m, true);
        if (graphed && comm.effective_mode() == AllReduceMode::HostSummerBf16) {
            ran = false;
            return;
        }
        ran = true;
        int g = -1;
        if (graphed) {
            g = comm.capture_all_reduce(in_ptrs, bufs.out, n_floats);
            if (g < 0) {
                ran = false;
                return;
            }
        }
        for (int i = 0; i < warmup; ++i) {
            if (graphed) comm.replay_captured(g);
            else comm.all_reduce(in_ptrs, bufs.out, n_floats);
        }
        comm.sync_all();
        comm.reset_stats();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            if (graphed) comm.replay_captured(g);
            else comm.all_reduce(in_ptrs, bufs.out, n_floats);
        }
        comm.sync_all();
        const auto t1 = std::chrono::steady_clock::now();
        out_us    = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        out_bytes = comm.stats().wire_bytes / (uint64_t) iters;
        if (g >= 0) comm.free_captured(g);
    };

    double direct_us = 0.0, direct_g_us = 0.0, copy_us = 0.0, host_us = 0.0;
    uint64_t direct_b = 0, direct_g_b = 0, copy_b = 0, host_b = 0;
    bool ran_d = false, ran_dg = false, ran_c = false, ran_h = false;

    bench_mode(AllReduceMode::P2pA2aDirect,   false, direct_us,   direct_b,   ran_d);
    bench_mode(AllReduceMode::P2pA2aDirect,   true,  direct_g_us, direct_g_b, ran_dg);
    bench_mode(AllReduceMode::P2pA2aCopy,     false, copy_us,     copy_b,     ran_c);
    bench_mode(AllReduceMode::HostSummerBf16, false, host_us,     host_b,     ran_h);

    std::printf("  BENCH %-18s n=%-6zu | FP32-Star: %7.1f us (%6llu B) | BF16-Direct: %7.1f us (%.2fx) | BF16-Graph: %7.1f us (%.2fx) | BF16-Copy: %7.1f us | BF16-Host: %7.1f us (%6llu B)\n",
                tag, n_floats, star_us, (unsigned long long) star_bytes,
                ran_d ? direct_us : -1.0, (ran_d && direct_us > 0.0) ? star_us / direct_us : 0.0,
                ran_dg ? direct_g_us : -1.0, (ran_dg && direct_g_us > 0.0) ? star_us / direct_g_us : 0.0,
                ran_c ? copy_us : -1.0,
                ran_h ? host_us : -1.0, (unsigned long long) host_b);
}

}  // namespace

int main() {
    using namespace maya::tp;

    std::printf("=== Track 1: 1-Hop P2P A2A BF16 AllReduce & TP Graph Helpers ===\n");
    const auto all_devs = q4::probe_gpu_devices();
    std::printf("  Detected %zu CUDA/HIP devices\n", all_devs.size());
    if (all_devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }

    // Kernel attribute check (rule R4)
    q4g_tp_allreduce_check();
    check(true, "q4g_tp_allreduce_check (rule R4) passed on device 0");

    // Single-GPU sanity check (n_ranks == 1)
    verify_mode({all_devs[0].index}, AllReduceMode::Auto, 4096, true, true, "TP=1");

    if (all_devs.size() < 2u) {
        std::printf("  SKIP multi-GPU checks (< 2 devices)\n");
        return g_fail == 0 ? 77 : 1;
    }

    auto dev_name_for = [&](int dev_id) -> const char * {
        for (const auto &d : all_devs) {
            if (d.index == dev_id) return d.name.c_str();
        }
        return "unknown";
    };

    // Group largest homogeneous set by device name (e.g. 8x RTX 5060 Ti on sm_120)
    std::vector<int> homog;
    for (size_t i = 0; i < all_devs.size(); ++i) {
        std::vector<int> grp;
        for (size_t j = 0; j < all_devs.size(); ++j) {
            if (all_devs[j].name == all_devs[i].name) grp.push_back(all_devs[j].index);
        }
        if (grp.size() > homog.size()) homog = grp;
    }

    // Check if there is a full-P2P subgroup inside homog (e.g., GPUs on the same PCIe switch)
    if (homog.size() >= 2u) {
        std::vector<int> p2p_sub;
        TpA2aCommunicator probe_all(std::vector<int>(homog.begin(), homog.begin() + std::min<size_t>(homog.size(), 8u)),
                                    1024u, AllReduceMode::Auto);
        for (int i = 0; i < probe_all.n_ranks(); ++i) {
            std::vector<int> clique = {homog[(size_t) i]};
            for (int j = i + 1; j < probe_all.n_ranks(); ++j) {
                bool ok = true;
                for (int cid : clique) {
                    int ci = (int) (std::find(homog.begin(), homog.end(), cid) - homog.begin());
                    if (!probe_all.p2p_pair(ci, j) || !probe_all.p2p_pair(j, ci)) { ok = false; break; }
                }
                if (ok) clique.push_back(homog[(size_t) j]);
            }
            if (clique.size() > p2p_sub.size()) p2p_sub = clique;
        }
        if (p2p_sub.size() >= 2u) {
            // Reorder homog to put the largest P2P clique first so TP=2..K hits full P2P!
            std::vector<int> reordered = p2p_sub;
            for (int id : homog) {
                if (std::find(reordered.begin(), reordered.end(), id) == reordered.end()) reordered.push_back(id);
            }
            homog = std::move(reordered);
            std::printf("  Found %zu-GPU full-P2P clique in %s\n", p2p_sub.size(), dev_name_for(homog[0]));
        }
    }

    // Verify TP=2, TP=3, TP=4 on homogeneous GPUs
    const std::vector<size_t> shapes = {3072u, 5120u, 98304u};
    for (int tp : {2, 3, 4}) {
        if ((int) homog.size() < tp) continue;
        std::vector<int> sub(homog.begin(), homog.begin() + tp);
        TpA2aCommunicator probe(sub, 4096u, AllReduceMode::Auto);
        std::printf("  TP=%d devices [", tp);
        for (int i = 0; i < tp; ++i) std::printf("%s%d", i ? "," : "", sub[i]);
        std::printf("] full_p2p=%d effective=%s\n", probe.full_p2p_mesh() ? 1 : 0, mode_name(probe.effective_mode()));

        const std::string lbl = "TP=" + std::to_string(tp);
        for (size_t n : shapes) {
            verify_mode(sub, AllReduceMode::P2pA2aDirect,   n, true,  n == 5120u, lbl.c_str());
            verify_mode(sub, AllReduceMode::P2pA2aCopy,     n, false, n == 5120u, lbl.c_str());
            verify_mode(sub, AllReduceMode::HostSummerBf16, n, true,  false,      lbl.c_str());
        }
    }

    // P2.1: Test MAYA_TP_LARGE_Q8 overrides (unset, "0", "1", noncanonical truthy "yes") on alignment edges 65536 & 98304
    if (homog.size() >= 2u) {
        const size_t tp_q8 = std::min<size_t>(homog.size(), 3u);
        std::vector<int> sub_q8(homog.begin(), homog.begin() + tp_q8);
        const char *saved_q8 = std::getenv("MAYA_TP_LARGE_Q8");
        std::string saved_str = saved_q8 ? std::string(saved_q8) : std::string();
        const bool had_q8 = (saved_q8 != nullptr);
        auto set_env_portable = [](const char *k, const char *v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        auto restore_q8 = [&]() {
            set_env_portable("MAYA_TP_LARGE_Q8", had_q8 ? saved_str.c_str() : nullptr);
        };
        for (const char *val : {"0", "1", "yes"}) {
            set_env_portable("MAYA_TP_LARGE_Q8", val);
            for (size_t n_edge : {65536u, 98304u}) {
                const std::string tag = std::string("P2.1-Q8=") + val;
                verify_mode(sub_q8, AllReduceMode::HostSummerBf16, n_edge, false, false, tag.c_str());
                verify_mode(sub_q8, AllReduceMode::HostSummerBf16, n_edge, true,  false, tag.c_str());
                verify_mode(sub_q8, AllReduceMode::P2pA2aDirect,   n_edge, true,  false, tag.c_str());
            }
        }
        restore_q8();
    }

    // P1.4: Peer barrier timeout device fault latch test (aligned fast path 4096 & multi-block general path 16384)
    if (homog.size() >= 2u) {
        std::vector<int> sub2(homog.begin(), homog.begin() + 2u);
        TpA2aCommunicator bc(sub2, 16384u, AllReduceMode::P2pA2aDirect);
        if (bc.supports_graph_barrier()) {
            for (size_t n_bar : {4096u, 16384u}) {
                DevBufs b(sub2, n_bar);
                std::vector<float> sentinel(n_bar, -9876.5f);
                std::vector<float> input0(n_bar, 1.25f);
                tp_copy_h2d(sub2[0], b.in[0], input0.data(), n_bar * sizeof(float));
                tp_copy_h2d(sub2[0], b.out[0], sentinel.data(), n_bar * sizeof(float));
                const std::vector<void *> null_streams(sub2.size(), nullptr);
                bc.set_barrier_timeout_ticks(8000000ULL);
                bc.set_test_emu_single_rank_launch(true);
                bc.graph_barrier_begin_step(null_streams, 1u);
                // Launch ONLY rank 0 without rank 1 -> guaranteed peer barrier timeout!
                bc.graph_barrier_all_reduce_rank(0, nullptr, b.in[0], b.out[0], n_bar, 0u, nullptr);
                bc.set_test_emu_single_rank_launch(false);
                bool sync_threw = false;
                try {
                    bc.sync_all();
                } catch (const std::runtime_error &) {
                    sync_threw = true;
                }
                std::vector<float> out0(n_bar, 0.0f);
                tp_copy_d2h(sub2[0], out0.data(), b.out[0], n_bar * sizeof(float));
                BarrierFaultInfo fi{};
                const bool faulted = bc.check_barrier_fault(&fi);
                const bool sentinel_intact = bit_identical(out0, sentinel);
                char bmsg[192];
                std::snprintf(bmsg, sizeof(bmsg),
                              "P1.4 barrier timeout latch (n=%zu, threw=%d fault=%d seq=%u rank=%u peer=%u blk=%u sentinel=%d)",
                              n_bar, sync_threw ? 1 : 0, faulted ? 1 : 0, fi.seq, fi.rank, fi.peer, fi.block, sentinel_intact ? 1 : 0);
                check(sync_threw && faulted && fi.rank == 0u && fi.peer == 1u && sentinel_intact, bmsg);
                bc.clear_fault_and_reset();
            }
            // Restore normal timeout and verify normal 2-rank barrier clears the latch and succeeds.
            bc.set_barrier_timeout_ticks(0ULL);
            DevBufs b_ok(sub2, 4096u);
            std::vector<float> in0(4096u, 1.5f), in1(4096u, 2.5f);
            tp_copy_h2d(sub2[0], b_ok.in[0], in0.data(), 4096u * sizeof(float));
            tp_copy_h2d(sub2[1], b_ok.in[1], in1.data(), 4096u * sizeof(float));
            const std::vector<void *> null_streams_ok(sub2.size(), nullptr);
            bc.graph_barrier_begin_step(null_streams_ok, 1u);
            std::thread t0([&]() { bc.graph_barrier_all_reduce_rank(0, nullptr, b_ok.in[0], b_ok.out[0], 4096u, 0u, nullptr); });
            std::thread t1([&]() { bc.graph_barrier_all_reduce_rank(1, nullptr, b_ok.in[1], b_ok.out[1], 4096u, 0u, nullptr); });
            t0.join();
            t1.join();
            bc.sync_all();
            std::vector<float> out0(4096u, 0.0f);
            tp_copy_d2h(sub2[0], out0.data(), b_ok.out[0], 4096u * sizeof(float));
            const bool cleared = !bc.check_barrier_fault(nullptr);
            check(cleared && std::fabs(out0[0] - 4.0f) < 1e-4f,
                  "P1.4 normal barrier step clears fault latch and produces exact sum");
        }
    }

    // P1.8: Transactional d_rs_recv allocation failure rollback + clean retry
    if (homog.size() >= 2u) {
        std::vector<int> sub2(homog.begin(), homog.begin() + 2u);
        TpA2aCommunicator rc(sub2, 32768u, AllReduceMode::P2pA2aDirect);
        if (rc.full_p2p_mesh()) {
            DevBufs b(sub2, 32768u);
#ifdef _WIN32
            _putenv_s("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX", "1");
#else
            setenv("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX", "1", 1);
#endif
            bool threw = false;
            try {
                rc.all_reduce({b.in[0], b.in[1]}, b.out, 32768u);
            } catch (const std::exception &) {
                threw = true;
            }
#ifdef _WIN32
            _putenv_s("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX", "");
#else
            unsetenv("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX");
#endif
            bool retry_ok = false;
            try {
                rc.all_reduce({b.in[0], b.in[1]}, b.out, 32768u);
                rc.sync_all();
                retry_ok = true;
            } catch (const std::exception &) {
                retry_ok = false;
            }
            check(threw && retry_ok, "P1.8 transactional d_rs_recv allocation failure rolls back cleanly and retries");
        }
    }

    // P6-HF1 Fix 3: Simulated consumer PCIe Access=1, NativeAtomic=0 must keep full P2P direct,
    // graph barrier, device sync, bit-identical allreduce, and bounded timeout fault latching with 0 remote atomic probes.
    if (homog.size() >= 2u) {
        std::vector<int> sub2(homog.begin(), homog.begin() + 2u);
        bool pair_has_p2p_access = false;
        {
            TpA2aCommunicator base_p2p(sub2, 1024u, AllReduceMode::Auto);
            pair_has_p2p_access = base_p2p.full_p2p_mesh();
        }
        if (pair_has_p2p_access) {
            q4g_peer_invalidate_all();
            q4g_tp_test_set_force_unsupported_atomic_link(true);
            const uint64_t atom0 = q4g_tp_test_atomic_probe_launch_count();
            {
                TpA2aCommunicator na(sub2, 16384u, AllReduceMode::Auto);
                const uint64_t atom1 = q4g_tp_test_atomic_probe_launch_count();
                const bool caps_ok = (atom1 == atom0) && na.full_p2p_mesh() &&
                                     na.effective_mode() == AllReduceMode::P2pA2aDirect &&
                                     na.uses_non_atomic_2pc() &&
                                     na.supports_rank_device_sync(4096u) &&
                                     na.supports_graph_barrier();
                check(caps_ok, "P6-HF1 Fix3 live GPU Access=1 NativeAtomic=0 keeps P2pA2aDirect + bar_ready + device_sync_ready (0 atomic probes)");

                if (na.full_p2p_mesh()) {
                    const size_t n_na = 4096u;
                    DevBufs b(sub2, n_na);
                    std::vector<float> in0(n_na), in1(n_na), out0(n_na), out1(n_na);
                    std::vector<double> ref(n_na, 0.0);
                    for (size_t i = 0; i < n_na; ++i) {
                        in0[i] = frand();
                        in1[i] = frand();
                        ref[i] = (double) in0[i] + (double) in1[i];
                    }
                    tp_copy_h2d(sub2[0], b.in[0], in0.data(), n_na * sizeof(float));
                    tp_copy_h2d(sub2[1], b.in[1], in1.data(), n_na * sizeof(float));
                    na.all_reduce({b.in[0], b.in[1]}, b.out, n_na);
                    na.sync_all();
                    tp_copy_d2h(sub2[0], out0.data(), b.out[0], n_na * sizeof(float));
                    tp_copy_d2h(sub2[1], out1.data(), b.out[1], n_na * sizeof(float));
                    const bool ar_ok = bit_identical(out0, out1) && cosine_sim(out0, ref) > 0.9999;
                    check(ar_ok, "P6-HF1 Fix3 live Access=1 NativeAtomic=0 P2pA2aDirect all_reduce bit-identical & accurate");

                    if (na.supports_graph_barrier()) {
                        const std::vector<void *> null_streams(sub2.size(), nullptr);
                        std::vector<float> sentinel(n_na, -7654.25f);
                        tp_copy_h2d(sub2[0], b.out[0], sentinel.data(), n_na * sizeof(float));
                        na.set_barrier_timeout_ticks(8000000ULL);
                        na.set_test_emu_single_rank_launch(true);
                        na.graph_barrier_begin_step(null_streams, 1u);
                        // Omit rank 1 -> guaranteed non-atomic 2PC timeout abort + fault latch + sentinel untouched!
                        na.graph_barrier_all_reduce_rank(0, nullptr, b.in[0], b.out[0], n_na, 0u, nullptr);
                        na.set_test_emu_single_rank_launch(false);
                        bool na_sync_threw = false;
                        try {
                            na.sync_all();
                        } catch (const std::runtime_error &) {
                            na_sync_threw = true;
                        }
                        tp_copy_d2h(sub2[0], out0.data(), b.out[0], n_na * sizeof(float));
                        BarrierFaultInfo fi{};
                        const bool faulted = na.check_barrier_fault(&fi);
                        const bool sent_ok = bit_identical(out0, sentinel);
                        check(na_sync_threw && faulted && fi.rank == 0u && fi.peer == 1u && sent_ok,
                              "P6-HF1 Fix3 live Access=1 NativeAtomic=0 graph barrier timeout latches fault & preserves dst");

                        // Clear fault + timeout and verify healthy 2-rank non-atomic 2PC barrier succeeds!
                        na.clear_fault_and_reset();
                        na.set_barrier_timeout_ticks(0ULL);
                        na.graph_barrier_begin_step(null_streams, 1u);
                        std::thread t0([&]() { na.graph_barrier_all_reduce_rank(0, nullptr, b.in[0], b.out[0], n_na, 0u, nullptr); });
                        std::thread t1([&]() { na.graph_barrier_all_reduce_rank(1, nullptr, b.in[1], b.out[1], n_na, 0u, nullptr); });
                        t0.join();
                        t1.join();
                        na.sync_all();
                        tp_copy_d2h(sub2[0], out0.data(), b.out[0], n_na * sizeof(float));
                        tp_copy_d2h(sub2[1], out1.data(), b.out[1], n_na * sizeof(float));
                        const bool ok2 = !na.check_barrier_fault(nullptr) && bit_identical(out0, out1) &&
                                         cosine_sim(out0, ref) > 0.9999;
                        check(ok2, "P6-HF1 Fix3 live Access=1 NativeAtomic=0 healthy graph barrier clears fault & matches exact sum");
                    }
                }
            }
            q4g_tp_test_set_force_unsupported_atomic_link(false);
            q4g_peer_invalidate_all();
        }
    }

    // Verify wire-byte accounting: HostSummerBf16 uses exactly 2 * N * n_floats * 2 bytes
    // (half of FP32 gather+broadcast = 2 * N * n_floats * 4 bytes).
    if (homog.size() >= 2u) {
        std::vector<int> sub2(homog.begin(), homog.begin() + 2);
        TpA2aCommunicator hc(sub2, 5120u, AllReduceMode::HostSummerBf16);
        DevBufs b(sub2, 5120u);
        hc.all_reduce({b.in[0], b.in[1]}, b.out, 5120u);
        hc.sync_all();
        const uint64_t expected_bf16 = 2u * 2u * 5120u * 2u;  // 2x fewer bytes than FP32
        check(hc.stats().wire_bytes == expected_bf16,
              "HostSummerBf16 wire_bytes == 2*N*n_floats*2 (exact 2x PCIe bandwidth reduction vs FP32)");
    }

    // Verify asymmetric pair (e.g., RTX 3090 sm_86 + RTX 5060 Ti sm_120) if present
    int asym_a = -1, asym_b = -1;
    for (size_t i = 0; i < all_devs.size() && asym_b < 0; ++i) {
        for (size_t j = i + 1; j < all_devs.size(); ++j) {
            if (all_devs[i].name != all_devs[j].name) {
                asym_a = all_devs[i].index;
                asym_b = all_devs[j].index;
                break;
            }
        }
    }
    if (asym_a >= 0 && asym_b >= 0) {
        std::vector<int> asym = {asym_a, asym_b};
        std::printf("  Asymmetric pair [%d (%s) + %d (%s)]\n",
                    asym_a, dev_name_for(asym_a), asym_b, dev_name_for(asym_b));
        verify_mode(asym, AllReduceMode::Auto,           5120u, true,  true,  "Asym-Auto");
        verify_mode(asym, AllReduceMode::P2pA2aCopy,     5120u, false, false, "Asym-Copy");
        verify_mode(asym, AllReduceMode::HostSummerBf16, 5120u, true,  false, "Asym-Host");

        // Verify wire-byte accounting on heterogeneous 2-GPU setups as well when homog.size() < 2.
        if (homog.size() < 2u) {
            TpA2aCommunicator hc(asym, 5120u, AllReduceMode::HostSummerBf16);
            DevBufs b(asym, 5120u);
            hc.all_reduce({b.in[0], b.in[1]}, b.out, 5120u);
            hc.sync_all();
            const uint64_t expected_bf16 = 2u * 2u * 5120u * 2u;
            check(hc.stats().wire_bytes == expected_bf16,
                  "HostSummerBf16 wire_bytes == 2*N*n_floats*2 (exact 2x PCIe bandwidth reduction vs FP32)");
        }
    }

    // Benchmarks (skip heavy loops under sanitizer when MAYA_TEST_FAST=1)
    if (std::getenv("MAYA_TEST_FAST") == nullptr) {
        if (homog.size() >= 2u) {
            std::vector<int> sub2(homog.begin(), homog.begin() + 2);
            benchmark_all_reduce(sub2, 3072u,   "TP=2 T=1  3072");
            benchmark_all_reduce(sub2, 5120u,   "TP=2 T=1  5120");
            benchmark_all_reduce(sub2, 98304u,  "TP=2 T=32 3072");
            benchmark_all_reduce(sub2, 163840u, "TP=2 T=32 5120");
        }
        if (homog.size() >= 4u) {
            std::vector<int> sub4(homog.begin(), homog.begin() + 4);
            benchmark_all_reduce(sub4, 3072u,   "TP=4 T=1  3072");
            benchmark_all_reduce(sub4, 5120u,   "TP=4 T=1  5120");
            benchmark_all_reduce(sub4, 163840u, "TP=4 T=32 5120");
        }
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
