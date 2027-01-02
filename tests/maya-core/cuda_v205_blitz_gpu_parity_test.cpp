// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// cuda_v205_blitz_gpu_parity_test.cpp - Live GPU (HIP/CUDA) verification for V1-Speed Blitz Lane B:
//   1. PR #2463 dp4a/dot4 fast GPU MoE parity (MXFP4, Q3_K, IQ2_XS) vs canonical + -1 masked slots
//   2. Forced hybrid VRAM + RAM 2-bank run_gpu_dma_split + CpuRamExpertLane split parity (d_sout once)
//   3. Forced VRAM + 1-slot bounded multi-wave Disk run_gpu_disk_staged_masked parity (d_sout once, 0 throws)
//   4. PR #2482 oversized DS4 Engram decode launch (> 65535 rows) on live GPU

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_moe.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

static uint32_t g_rng = 0x205b1172u;
static uint32_t xrand32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
static float frand() {
    return (static_cast<float>(xrand32() & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int      e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

static void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 32u;
    const size_t rb = nb * 34u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            const uint16_t d = f32_to_f16(0.01f + 0.003f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(xrand32() & 63u) - 32);
                b[2 + k]       = static_cast<uint8_t>(q);
            }
        }
    }
}

static void fill_mxfp4(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 32u;
    const size_t rb = nb * 17u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 17u;
            b[0] = static_cast<uint8_t>(122 + ((r + static_cast<int>(bi)) & 3));
            for (int k = 0; k < 16; ++k) {
                b[1 + k] = static_cast<uint8_t>(xrand32() & 0xffu);
            }
        }
    }
}

static void fill_q3_k(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 256u;
    const size_t rb = nb * 110u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 110u;
            for (int k = 0; k < 108; ++k) b[k] = static_cast<uint8_t>(xrand32() & 0xffu);
            const uint16_t d = f32_to_f16(0.015f + 0.002f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b + 108, &d, 2);
        }
    }
}

static void fill_iq2_xs(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 256u;
    const size_t rb = nb * 74u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 74u;
            const uint16_t d = f32_to_f16(0.02f + 0.003f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 2; k < 74; ++k) b[k] = static_cast<uint8_t>(xrand32() & 0xffu);
        }
    }
}

static q4::gguf_tensor make_3d_tensor(const char *name, uint32_t type, uint64_t ne0, uint64_t ne1, uint64_t ne2,
                                      const std::vector<uint8_t> &buf) {
    q4::gguf_tensor t{};
    t.name   = name;
    t.type   = type;
    t.n_dims = 3;
    t.ne[0]  = ne0;
    t.ne[1]  = ne1;
    t.ne[2]  = ne2;
    t.data   = buf.data();
    t.nbytes = buf.size();
    return t;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, double &max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            max_abs_out = 1e9;
            return -1.0;
        }
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        ma   = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

// Thin forwarding proxy presenting a discrete view on integrated UMA GPUs so 2-bank async
// PCIe split + 1-slot disk ring multi-wave paths execute on live Gorgon Halo HIP hardware.
class DiscreteOpsProxy final : public q4_dev_ops {
public:
    explicit DiscreteOpsProxy(q4_dev_ops &inner, bool force_discrete, uint64_t mem_free_cap = 0ull)
        : inner_(inner), force_discrete_(force_discrete), mem_free_cap_(mem_free_cap) {}

    void set_mem_free_cap(uint64_t cap) { mem_free_cap_ = cap; }
    int n_devices() const override { return inner_.n_devices(); }
    q4_dev_info info(int dev) const override {
        q4_dev_info di = inner_.info(dev);
        if (force_discrete_) di.integrated = false;
        if (mem_free_cap_ > 0ull && di.mem_free > mem_free_cap_) {
            di.mem_free = mem_free_cap_;
        }
        return di;
    }
    void *alloc(int dev, size_t bytes, q4_mem kind) override { return inner_.alloc(dev, bytes, kind); }
    void  release(int dev, void *p, q4_mem kind) override { inner_.release(dev, p, kind); }
    void *mapped_host_base(void *mapping) const override { return inner_.mapped_host_base(mapping); }
    void *device_ptr(void *host_mapped) const override { return inner_.device_ptr(host_mapped); }
    void  copy(const q4_launch &l, void *dst, const void *src, size_t n) override { inner_.copy(l, dst, src, n); }
    void  copy_peer(int dst_dev, void *dst, int src_dev, const void *src, size_t n) override {
        inner_.copy_peer(dst_dev, dst, src_dev, src, n);
    }
    void fill(const q4_launch &l, void *dst, int byte, size_t n) override { inner_.fill(l, dst, byte, n); }
    int  event_record(const q4_launch &l) override { return inner_.event_record(l); }
    void event_wait(const q4_launch &l, int ev) override { inner_.event_wait(l, ev); }
    bool event_done(int ev) override { return inner_.event_done(ev); }
    void event_free(int ev) override { inner_.event_free(ev); }
    void sync(const q4_launch &l) override { inner_.sync(l); }
    void graph_begin(const q4_launch &l) override { inner_.graph_begin(l); }
    int  graph_end(const q4_launch &l) override { return inner_.graph_end(l); }
    void graph_launch(const q4_launch &l, int graph) override { inner_.graph_launch(l, graph); }
    void graph_free(int graph) override { inner_.graph_free(graph); }
    void mm(const q4_launch &l, const q4a_mm &a) override { inner_.mm(l, a); }
    void quant_q8(const q4_launch &l, const q4a_mm &a) override { inner_.quant_q8(l, a); }
    void norm(const q4_launch &l, const q4a_norm &a) override { inner_.norm(l, a); }
    void rope(const q4_launch &l, const q4a_rope &a) override { inner_.rope(l, a); }
    void elem(const q4_launch &l, const q4a_elem &a) override { inner_.elem(l, a); }
    void steer(const q4_launch &l, const q4a_steer &a) override { inner_.steer(l, a); }
    void hc_up_mix(const q4_launch &l, const q4a_hc &a) override { inner_.hc_up_mix(l, a); }
    void hc_combine(const q4_launch &l, const q4a_hc &a) override { inner_.hc_combine(l, a); }
    void router(const q4_launch &l, const q4a_router &a) override { inner_.router(l, a); }
    void moe_count(const q4_launch &l, const q4a_moe &a) override { inner_.moe_count(l, a); }
    void moe_scan(const q4_launch &l, const q4a_moe &a) override { inner_.moe_scan(l, a); }
    void moe_fill(const q4_launch &l, const q4a_moe &a) override { inner_.moe_fill(l, a); }
    void moe_up(const q4_launch &l, const q4a_moe &a) override { inner_.moe_up(l, a); }
    void moe_down(const q4_launch &l, const q4a_moe &a) override { inner_.moe_down(l, a); }
    void attn_prep(const q4_launch &l, const q4a_attn_prep &a) override { inner_.attn_prep(l, a); }
    void qsa_pool(const q4_launch &l, const q4a_qsa &a) override { inner_.qsa_pool(l, a); }
    void qsa_score(const q4_launch &l, const q4a_qsa &a) override { inner_.qsa_score(l, a); }
    void qsa_topk(const q4_launch &l, const q4a_qsa &a) override { inner_.qsa_topk(l, a); }
    void attn(const q4_launch &l, const q4a_attn &a) override { inner_.attn(l, a); }
    void attn_merge(const q4_launch &l, const q4a_attn &a) override { inner_.attn_merge(l, a); }
    void gdn_conv(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_conv(l, a); }
    void gdn_prep(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_prep(l, a); }
    void gdn_scan(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_scan(l, a); }
    void gdn_wy(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_wy(l, a); }
    void gdn_out(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_out(l, a); }
    void ple_gate(const q4_launch &l, const q4a_ple &a) override { inner_.ple_gate(l, a); }
    void ple_conv(const q4_launch &l, const q4a_ple &a) override { inner_.ple_conv(l, a); }
    void embed(const q4_launch &l, const q4a_head &a) override { inner_.embed(l, a); }
    void mtp_in(const q4_launch &l, const q4a_head &a) override { inner_.mtp_in(l, a); }
    void draft_pick(const q4_launch &l, const q4a_head &a) override { inner_.draft_pick(l, a); }
    void decode_rows(const q4_launch &l, const q4a_mm &a) override { inner_.decode_rows(l, a); }
    void selftest(const q4_launch &l, const q4a_selftest &a) override { inner_.selftest(l, a); }
    void ds4_ext(const q4_launch &l, const q4a_ds4 &a) override { inner_.ds4_ext(l, a); }
    void glm53_ext(const q4_launch &l, const q4a_glm53 &a) override { inner_.glm53_ext(l, a); }
    void hy4_ext(const q4_launch &l, const q4a_hy4 &a) override { inner_.hy4_ext(l, a); }
    void nc_ext(const q4_launch &l, const q4a_nc &a) override { inner_.nc_ext(l, a); }
    void ik2_ext(const q4_launch &l, const q4a_ik2 &a) override { inner_.ik2_ext(l, a); }

private:
    q4_dev_ops &inner_;
    bool        force_discrete_ = false;
    uint64_t    mem_free_cap_   = 0ull;
};

static int g_fail = 0;
static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

struct DevPtr {
    q4_dev_ops *ops = nullptr;
    int         dev = 0;
    void       *ptr = nullptr;
    DevPtr(q4_dev_ops &o, int d, size_t n) : ops(&o), dev(d), ptr(o.alloc(d, n, q4_mem::device)) {}
    ~DevPtr() {
        if (ptr) ops->release(dev, ptr, q4_mem::device);
    }
};

}  // namespace

int main() {
    using namespace maya::exec;

    q4::gpu_backend_options opt{};
    opt.devices = {0};
    std::unique_ptr<q4_dev_ops> raw_ops;
    try {
        raw_ops = q4::make_gpu_dev_ops(opt);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "No GPU backend available: %s\n", e.what());
        return 77;
    }
    const q4_dev_info info = raw_ops->info(0);
    std::printf("=== V205 Blitz Lane B Live GPU Parity on %s (%s, backend=%s, integrated=%d) ===\n",
                info.name.c_str(), info.arch.c_str(), info.backend.c_str(), info.integrated ? 1 : 0);

    q4_launch launch{};
    launch.dev            = 0;
    launch.queue          = q4_queue_compute;
    launch.mode.fast      = 1;
    launch.mode.prompt_fast = 1;

    // -------------------------------------------------------------------------
    // 1. PR #2463: dp4a/dot4 fast GPU MoE paths for MXFP4, Q3_K, IQ2_XS + -1 masked slots
    // -------------------------------------------------------------------------
    {
        constexpr int E = 256, NFF = 256, NE = 8, K = 4, T = 12;
        std::vector<float> hx(static_cast<size_t>(T) * E), hsout(static_cast<size_t>(T) * E);
        for (float &v : hx) v = frand();
        for (float &v : hsout) v = frand() * 0.5f + 0.25f;
        std::vector<int32_t> hsel(static_cast<size_t>(T) * K);
        std::vector<float>   hwts(static_cast<size_t>(T) * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const size_t idx = static_cast<size_t>(t) * K + static_cast<size_t>(k);
                // Include intentional -1 masked slots on odd tokens to prove native skip safety.
                hsel[idx] = ((t & 1) != 0 && k == K - 1) ? -1 : ((t * 3 + k * 2) % NE);
                hwts[idx] = (hsel[idx] < 0) ? 0.0f : (0.15f + 0.05f * static_cast<float>(k));
            }
        }
        DevPtr dx(*raw_ops, 0, hx.size() * sizeof(float));
        DevPtr dsout(*raw_ops, 0, hsout.size() * sizeof(float));
        DevPtr dsel(*raw_ops, 0, hsel.size() * sizeof(int32_t));
        DevPtr dwts(*raw_ops, 0, hwts.size() * sizeof(float));
        DevPtr dhe(*raw_ops, 0, static_cast<size_t>(T) * K * NFF * sizeof(float));
        DevPtr dout0(*raw_ops, 0, hx.size() * sizeof(float));
        DevPtr dout1(*raw_ops, 0, hx.size() * sizeof(float));
        raw_ops->copy(launch, dx.ptr, hx.data(), hx.size() * sizeof(float));
        raw_ops->copy(launch, dsout.ptr, hsout.data(), hsout.size() * sizeof(float));
        raw_ops->copy(launch, dsel.ptr, hsel.data(), hsel.size() * sizeof(int32_t));
        raw_ops->copy(launch, dwts.ptr, hwts.data(), hwts.size() * sizeof(float));

        const struct {
            uint32_t    type;
            const char *name;
        } qcases[] = {
            {q4::T_MXFP4, "MXFP4"},
            {q4::T_Q3_K, "Q3_K"},
            {q4::T_IQ2_XS, "IQ2_XS"},
        };
        for (const auto &qc : qcases) {
            std::vector<uint8_t> hg, hu, hd;
            if (qc.type == q4::T_MXFP4) {
                fill_mxfp4(hg, NE * NFF, E);
                fill_mxfp4(hu, NE * NFF, E);
                fill_mxfp4(hd, NE * E, NFF);
            } else if (qc.type == q4::T_Q3_K) {
                fill_q3_k(hg, NE * NFF, E);
                fill_q3_k(hu, NE * NFF, E);
                fill_q3_k(hd, NE * E, NFF);
            } else {
                fill_iq2_xs(hg, NE * NFF, E);
                fill_iq2_xs(hu, NE * NFF, E);
                fill_iq2_xs(hd, NE * E, NFF);
            }
            const auto tg = make_3d_tensor("g", qc.type, E, NFF, NE, hg);
            const auto tu = make_3d_tensor("u", qc.type, E, NFF, NE, hu);
            const auto td = make_3d_tensor("d", qc.type, NFF, E, NE, hd);

            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE, {&tg, &tu, &td});
            pool.finalize(*raw_ops, 0, launch, 0, {}, 1ull << 30);

            auto run_ds4_mode = [&](int mode, void *out_ptr) {
                q4a_ds4 gu{};
                gu.op         = q4_ds4_moe_gu_clamp;
                gu.T          = T;
                gu.n_expert   = NE;
                gu.top_k      = K;
                gu.mode       = mode;
                gu.swiglu_lim = 7.0f;
                gu.x          = static_cast<const float *>(dx.ptr);
                gu.sel_in     = static_cast<const int32_t *>(dsel.ptr);
                gu.out        = static_cast<float *>(dhe.ptr);
                gu.w_g        = pool.wdesc(gid, 0);
                gu.w_u        = pool.wdesc(gid, 1);
                raw_ops->ds4_ext(launch, gu);

                q4a_ds4 dn{};
                dn.op       = q4_ds4_moe_down;
                dn.T        = T;
                dn.n_expert = NE;
                dn.top_k    = K;
                dn.mode     = mode;
                dn.x        = static_cast<const float *>(dhe.ptr);
                dn.x2       = static_cast<const float *>(dsout.ptr);
                dn.sel_in   = static_cast<const int32_t *>(dsel.ptr);
                dn.scores   = static_cast<float *>(dwts.ptr);
                dn.out      = static_cast<float *>(out_ptr);
                dn.w_g      = pool.wdesc(gid, 2);
                raw_ops->ds4_ext(launch, dn);
            };

            run_ds4_mode(0, dout0.ptr);
            run_ds4_mode(1, dout1.ptr);
            std::vector<float> y0(hx.size()), y1(hx.size());
            raw_ops->copy(launch, y0.data(), dout0.ptr, y0.size() * sizeof(float));
            raw_ops->copy(launch, y1.data(), dout1.ptr, y1.size() * sizeof(float));
            raw_ops->sync(launch);

            double max_abs = 0.0;
            const double cos = cosine_sim(y0, y1, max_abs);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "PR #2463 %s fast vs canonical (T=%d, masked -1): cos=%.6f max_abs=%.5g",
                          qc.name, T, cos, max_abs);
            check(cos >= 0.9999, msg);
        }
    }

    // -------------------------------------------------------------------------
    // 2 & 3. Hybrid VRAM + RAM 2-bank run_gpu_dma_split + CPU split AND
    //        1-slot bounded multi-wave Disk run_gpu_disk_staged_masked parity (d_sout added once)
    // -------------------------------------------------------------------------
    {
        DiscreteOpsProxy dops(*raw_ops, /*force_discrete=*/true);
        constexpr int E = 256, NFF = 256, NE = 16, K = 8;
        std::vector<uint8_t> hg, hu, hd;
        fill_q8_0(hg, NE * NFF, E);
        fill_q8_0(hu, NE * NFF, E);
        fill_q8_0(hd, NE * E, NFF);
        const auto tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hg);
        const auto tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hu);
        const auto td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hd);

        // Estimate 1 expert size across 3 tensors (aligned) to force exact tier splits.
        const uint64_t one_exp_bytes = (hg.size() + hu.size() + hd.size()) / NE;

        // Reference pool: 100% VRAM.
        ExpertPool pool_ref;
        const uint32_t gid_ref = pool_ref.register_group(0, NE, {&tg, &tu, &td});
        pool_ref.finalize(dops, 0, launch, 0, {}, 1ull << 30);

        // Hybrid VRAM (4 experts) + RAM (12 experts).
        ExpertPool pool_ram;
        const uint32_t gid_ram = pool_ram.register_group(0, NE, {&tg, &tu, &td});
        pool_ram.finalize(dops, 0, launch, 0, {}, one_exp_bytes * 4ull + 16384ull, 1ull << 30);
        check(pool_ram.has_ram_experts(gid_ram) && !pool_ram.all_vram(gid_ram),
              "Hybrid VRAM+RAM pool finalized with partial VRAM + RAM experts");

        // Hybrid VRAM (4 experts) + Disk (12 experts, 0 RAM, tiny disk ring).
        ExpertPool pool_disk;
        const uint32_t gid_disk = pool_disk.register_group(0, NE, {&tg, &tu, &td});
        // Add dummy groups so ring_pool_cap splits down to small ring, or force <= 2 slots.
        pool_disk.finalize(dops, 0, launch, 0, {}, one_exp_bytes * 4ull + 16384ull, 0ull,
                           {}, {}, nullptr, false, /*disable_ram_tier=*/true);
        const uint32_t ring_slots = pool_disk.disk_ring_slots(gid_disk);
        check(!pool_disk.all_gpu_accessible(gid_disk) && ring_slots >= 1u,
              "VRAM+Disk pool finalized with Disk experts and bounded ring");

        // Force a strict 1-slot Disk ring (ring_slots == 1) so selecting 12 unique Disk experts
        // MUST execute bounded multi-wave staging (waves >= 6) with zero reserve-floor throws.
        // Keep tight_ops alive longer than pool_disk_1slot because ~ExpertPool() frees via saved ops*.
        DiscreteOpsProxy tight_ops(*raw_ops, /*force_discrete=*/true,
                                   /*mem_free_cap=*/one_exp_bytes * 8ull);
        std::unique_ptr<ExpertPool> pool_disk_1slot = std::make_unique<ExpertPool>();
        const uint32_t gid_disk1 = pool_disk_1slot->register_group(0u, NE, {&tg, &tu, &td});
        {
            const uint64_t tight_res = one_exp_bytes * 7ull;
            pool_disk_1slot->finalize(tight_ops, 0, launch, tight_res, {}, one_exp_bytes * 4ull + 16384ull, 0ull,
                                      {}, {}, nullptr, false, /*disable_ram_tier=*/true);
        }
        const uint32_t ring1 = pool_disk_1slot->disk_ring_slots(gid_disk1);
        std::printf("  INFO  1-slot VRAM+Disk pool ring_slots=%u (unique Disk experts=12)\n", ring1);
        check(ring1 == 1u, "Forced 1-slot Disk ring has disk_ring_slots == 1");

        auto run_case = [&](int T, const char *tag) {
            std::vector<float> hx(static_cast<size_t>(T) * E), hsout(static_cast<size_t>(T) * E);
            for (float &v : hx) v = frand();
            for (float &v : hsout) v = 0.75f + frand();  // strong non-zero bias to catch double-added d_sout!
            std::vector<int32_t> hsel(static_cast<size_t>(T) * K);
            std::vector<float>   hwts(static_cast<size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    const size_t idx = static_cast<size_t>(t) * K + static_cast<size_t>(k);
                    // Mix VRAM (0..3) and RAM/Disk (4..15) so every step hits all tiers & >= 12 unique Disk experts.
                    hsel[idx] = (k < 2) ? ((t + k) % 4) : (4 + ((t * 5 + k) % (NE - 4)));
                    hwts[idx] = 0.12f + 0.02f * static_cast<float>(k);
                }
            }

            DevPtr dx(dops, 0, hx.size() * sizeof(float));
            DevPtr dsout(dops, 0, hsout.size() * sizeof(float));
            DevPtr dsel(dops, 0, hsel.size() * sizeof(int32_t));
            DevPtr dwts(dops, 0, hwts.size() * sizeof(float));
            DevPtr dhe(dops, 0, static_cast<size_t>(T) * K * NFF * sizeof(float));
            DevPtr dde(dops, 0, static_cast<size_t>(T) * K * E * sizeof(float));
            DevPtr dout_ref(dops, 0, hx.size() * sizeof(float));
            DevPtr dout_dma(dops, 0, hx.size() * sizeof(float));
            DevPtr dout_disk(dops, 0, hx.size() * sizeof(float));
            dops.copy(launch, dx.ptr, hx.data(), hx.size() * sizeof(float));
            dops.copy(launch, dsout.ptr, hsout.data(), hsout.size() * sizeof(float));
            dops.copy(launch, dsel.ptr, hsel.data(), hsel.size() * sizeof(int32_t));
            dops.copy(launch, dwts.ptr, hwts.data(), hwts.size() * sizeof(float));

            auto emit_ds4_batch = [&](void *out_ptr, const int32_t *d_sel_use, const std::vector<q4_wdesc> &ws,
                                      bool accumulate, bool fast_mode) {
                const float *sh_ptr = accumulate ? static_cast<const float *>(out_ptr)
                                                 : static_cast<const float *>(dsout.ptr);
                q4a_ds4 gu{};
                gu.op         = q4_ds4_moe_gu_clamp;
                gu.T          = T;
                gu.n_expert   = NE;
                gu.top_k      = K;
                gu.mode       = fast_mode ? 1 : 0;
                gu.swiglu_lim = 7.0f;
                gu.x          = static_cast<const float *>(dx.ptr);
                gu.sel_in     = d_sel_use;
                gu.out        = static_cast<float *>(dhe.ptr);
                gu.w_g        = ws[0];
                gu.w_u        = ws[1];
                dops.ds4_ext(launch, gu);

                if (fast_mode) {
                    dops.fill(launch, dde.ptr, 0, static_cast<size_t>(T) * K * E * sizeof(float));
                    q4a_moe ma{};
                    ma.gate     = ws[0];
                    ma.up       = ws[1];
                    ma.down     = ws[2];
                    ma.cur      = static_cast<const float *>(dx.ptr);
                    ma.ldx      = E;
                    ma.T        = T;
                    ma.sel      = d_sel_use;
                    ma.lsel     = K;
                    ma.k0       = K;
                    ma.k_il     = K;
                    ma.wts      = static_cast<const float *>(dwts.ptr);
                    ma.lwt      = K;
                    ma.act      = static_cast<float *>(dhe.ptr);
                    ma.lda      = NFF;
                    ma.lane     = static_cast<float *>(dde.ptr);
                    ma.ldlane   = E;
                    ma.sh       = sh_ptr;
                    ma.ldh      = E;
                    ma.out      = static_cast<float *>(out_ptr);
                    ma.ldo      = E;
                    ma.n_ff     = NFF;
                    ma.n_embd   = E;
                    ma.n_expert = NE;
                    q4_launch l_moe = launch;
                    l_moe.mode.fast_cls = q4fast_experts;
                    dops.moe_down(l_moe, ma);
                } else {
                    q4a_ds4 dn{};
                    dn.op       = q4_ds4_moe_down;
                    dn.T        = T;
                    dn.n_expert = NE;
                    dn.top_k    = K;
                    dn.mode     = 0;
                    dn.x        = static_cast<const float *>(dhe.ptr);
                    dn.x2       = sh_ptr;
                    dn.sel_in   = d_sel_use;
                    dn.scores   = static_cast<float *>(dwts.ptr);
                    dn.out      = static_cast<float *>(out_ptr);
                    dn.w_g      = ws[2];
                    dops.ds4_ext(launch, dn);
                }
            };

            // (a) All-VRAM reference
            std::vector<q4_wdesc> ws_ref = {pool_ref.wdesc(gid_ref, 0), pool_ref.wdesc(gid_ref, 1),
                                            pool_ref.wdesc(gid_ref, 2)};
            emit_ds4_batch(dout_ref.ptr, static_cast<const int32_t *>(dsel.ptr), ws_ref, false, true);
            std::vector<float> y_ref(hx.size());
            dops.copy(launch, y_ref.data(), dout_ref.ptr, y_ref.size() * sizeof(float));
            dops.sync(launch);

            // (b) Hybrid VRAM + RAM 2-bank run_gpu_dma_split + CpuRamExpertLane split
            CpuRamExpertLane cpu_lane(4);
            std::vector<uint8_t> split_mask(hsel.size(), 0u);
            for (size_t i = 0; i < hsel.size(); ++i) {
                const uint32_t eu = static_cast<uint32_t>(hsel[i]);
                if (pool_ram.is_ram_resident(gid_ram, eu) && (eu & 1u) != 0u) {
                    split_mask[i] = 1u;  // odd RAM experts -> CPU SIMD, even RAM experts -> GPU 2-bank DMA!
                }
            }
            HybridMoEArgs ha{};
            ha.group              = gid_ram;
            ha.gate_idx           = 0;
            ha.up_idx             = 1;
            ha.down_idx           = 2;
            ha.act                = MoEActKind::SwiGLU;
            ha.swiglu_clamp       = 7.0f;
            ha.T                  = T;
            ha.E                  = E;
            ha.NFF                = NFF;
            ha.k_used             = K;
            ha.d_x                = static_cast<const float *>(dx.ptr);
            ha.d_sel              = static_cast<const int32_t *>(dsel.ptr);
            ha.h_sel              = hsel.data();
            ha.h_wts              = hwts.data();
            ha.d_shared_add       = static_cast<const float *>(dsout.ptr);
            ha.d_out              = static_cast<float *>(dout_dma.ptr);
            ha.allow_rebalance    = false;
            ha.cpu_only_mask      = split_mask.data();
            ha.use_gpu_dma_split  = true;
            int dma_waves         = 0;
            ha.gpu_staged_batch_fn = [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &ws, bool acc) {
                ++dma_waves;
                emit_ds4_batch(dout_dma.ptr, d_sel_use, ws, acc, true);
            };
            cpu_lane.execute(dops, launch, pool_ram, ha);
            std::vector<float> y_dma(hx.size());
            dops.copy(launch, y_dma.data(), dout_dma.ptr, y_dma.size() * sizeof(float));
            dops.sync(launch);

            double ma_dma = 0.0;
            const double cos_dma = cosine_sim(y_ref, y_dma, ma_dma);
            char msg_dma[180];
            std::snprintf(msg_dma, sizeof(msg_dma),
                          "2-bank run_gpu_dma_split + CPU split [%s] (waves=%d): cos=%.6f max_abs=%.5g",
                          tag, dma_waves, cos_dma, ma_dma);
            check(dma_waves >= 1 && cos_dma >= 0.9999, msg_dma);

            // (c) Bounded multi-wave Disk run_gpu_disk_staged_masked (zero reserve-floor throws, d_sout added ONCE)
            int disk_waves = 0;
            bool disk_ok   = false;
            try {
                disk_ok = pool_disk_1slot->run_gpu_disk_staged_masked(
                    dops, launch, gid_disk1, static_cast<const int32_t *>(dsel.ptr), hsel.size(),
                    static_cast<uint32_t>(T), /*cpu_only_mask=*/nullptr,
                    [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &ws, bool acc) {
                        ++disk_waves;
                        emit_ds4_batch(dout_disk.ptr, d_sel_use, ws, acc, true);
                    });
            } catch (const std::exception &ex) {
                std::fprintf(stderr, "  EXCEPTION in run_gpu_disk_staged_masked: %s\n", ex.what());
                disk_ok = false;
            }
            std::vector<float> y_disk(hx.size());
            dops.copy(launch, y_disk.data(), dout_disk.ptr, y_disk.size() * sizeof(float));
            dops.sync(launch);

            double ma_disk = 0.0;
            const double cos_disk = cosine_sim(y_ref, y_disk, ma_disk);
            char msg_disk[180];
            std::snprintf(msg_disk, sizeof(msg_disk),
                          "Bounded multi-wave run_gpu_disk_staged_masked [%s] (ring=%u, waves=%d): cos=%.6f max_abs=%.5g",
                          tag, ring1, disk_waves, cos_disk, ma_disk);
            check(disk_ok && disk_waves >= 6 && cos_disk >= 0.9999, msg_disk);
        };

        run_case(4, "decode_T4");
        run_case(24, "prefill_T24");
    }

    // -------------------------------------------------------------------------
    // 4. PR #2482: Oversized DS4 Engram decode (> 65535 rows) on live GPU
    // -------------------------------------------------------------------------
    {
        constexpr int32_t rows  = 65536 + 128;
        constexpr int32_t width = 64;
        const size_t      stride = static_cast<size_t>(width / 32) * 33u;
        std::vector<uint8_t> h_raw(static_cast<size_t>(rows) * stride);
        std::vector<float>   h_valid(static_cast<size_t>(rows));
        for (int32_t r = 0; r < rows; ++r) {
            h_valid[static_cast<size_t>(r)] = (r % 5 == 0) ? 0.0f : 1.0f;
            uint8_t *blk = h_raw.data() + static_cast<size_t>(r) * stride;
            for (int b = 0; b < width / 32; ++b, blk += 33) {
                blk[0] = static_cast<uint8_t>(127 + ((r + b) & 1));  // scale = 1.0 or 2.0
                for (int i = 0; i < 32; ++i) {
                    blk[1 + i] = ((r + i) % 3 == 0) ? 0xb8 : 0x38;   // -1.0 or +1.0 in E4M3
                }
            }
        }
        DevPtr d_raw(*raw_ops, 0, h_raw.size());
        DevPtr d_val(*raw_ops, 0, h_valid.size() * sizeof(float));
        DevPtr d_out(*raw_ops, 0, static_cast<size_t>(rows) * width * sizeof(float));
        raw_ops->copy(launch, d_raw.ptr, h_raw.data(), h_raw.size());
        raw_ops->copy(launch, d_val.ptr, h_valid.data(), h_valid.size() * sizeof(float));

        q4a_ds4 eg{};
        eg.op     = q4_ds4_engram_decode;
        eg.T      = rows;
        eg.E      = width;
        eg.mode   = 1;
        eg.x      = static_cast<const float *>(d_val.ptr);
        eg.raw_u8 = static_cast<const uint8_t *>(d_raw.ptr);
        eg.out    = static_cast<float *>(d_out.ptr);
        raw_ops->ds4_ext(launch, eg);

        std::vector<float> h_out(static_cast<size_t>(rows) * width);
        raw_ops->copy(launch, h_out.data(), d_out.ptr, h_out.size() * sizeof(float));
        raw_ops->sync(launch);

        bool engram_ok = true;
        for (int32_t r : {0, 1, 65534, 65535, 65536, rows - 1}) {
            const bool valid = (r % 5 != 0);
            for (int32_t d = 0; d < width; ++d) {
                const float scale = 1.0f + static_cast<float>((r + d / 32) % 2);
                const float exp_v = !valid ? 0.0f : (((r + d % 32) % 3 == 0) ? -scale : scale);
                const float got_v = h_out[static_cast<size_t>(r) * width + static_cast<size_t>(d)];
                if (got_v != exp_v) {
                    std::fprintf(stderr, "  Engram mismatch r=%d d=%d got=%f exp=%f\n", r, d, got_v, exp_v);
                    engram_ok = false;
                    break;
                }
            }
            if (!engram_ok) break;
        }
        check(engram_ok, "PR #2482 live GPU oversized DS4 Engram decode (65664 rows > 65535)");
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED %d checks\n", g_fail);
        return 1;
    }
    std::puts("ALL V205 BLITZ LANE B LIVE GPU PARITY CHECKS PASSED");
    return 0;
}
