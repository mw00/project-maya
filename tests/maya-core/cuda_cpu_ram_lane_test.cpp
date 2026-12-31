// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_cpu_ram_lane_test.cpp - Live GPU + CPU SIMD hybrid RAM-tier expert lane test
// for Phase A.4:
//   1. Tight VRAM budget (50% VRAM / 50% RAM experts) on discrete CUDA GPU
//   2. Parity vs 100%-VRAM reference across SwiGLU (split & merged), Relu2Clamped, SiTU
//   3. Zero-overhead GPU-only fast path on 100% VRAM hit
//   4. Overlapped GPU + CPU AVX2/AVX-512 SIMD hybrid execution on VRAM+RAM mix
//   5. Dynamic RAM -> VRAM promotion + saved profile persistence + zero leaks

#include "cpu/cpu_schedule_policy.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// Forwarding proxy over q4_dev_ops used to test P1.6 recovery-drain failure, queue sync counts,
// and strict per-handle buffer ownership across multiple handles.
class FaultInjectOps final : public q4_dev_ops {
public:
    explicit FaultInjectOps(q4_dev_ops &inner) : inner_(inner) {}
    bool fail_sync = false;
    int  sync_calls = 0;
    int  alloc_calls = 0;
    int  release_calls = 0;
    int  foreign_release_errors = 0;
    std::unordered_set<void *> owned_ptrs;
    std::unordered_map<int, int> sync_by_queue;

    int         n_devices() const override { return inner_.n_devices(); }
    q4_dev_info info(int dev) const override { return inner_.info(dev); }
    void       *alloc(int dev, size_t bytes, q4_mem kind) override {
        void *p = inner_.alloc(dev, bytes, kind);
        ++alloc_calls;
        if (p) owned_ptrs.insert(p);
        return p;
    }
    void        release(int dev, void *p, q4_mem kind) override {
        ++release_calls;
        if (p) {
            auto it = owned_ptrs.find(p);
            if (it == owned_ptrs.end()) {
                ++foreign_release_errors;
                throw std::runtime_error("FaultInjectOps: release called with foreign pointer!");
            }
            owned_ptrs.erase(it);
        }
        inner_.release(dev, p, kind);
    }
    void       *mapped_host_base(void *m) const override { return inner_.mapped_host_base(m); }
    void       *device_ptr(void *m) const override { return inner_.device_ptr(m); }
    void        copy(const q4_launch &l, void *dst, const void *src, size_t n) override { inner_.copy(l, dst, src, n); }
    void        copy_peer(int dd, void *dst, int sd, const void *src, size_t n) override { inner_.copy_peer(dd, dst, sd, src, n); }
    void        fill(const q4_launch &l, void *dst, int byte, size_t n) override { inner_.fill(l, dst, byte, n); }
    int         event_record(const q4_launch &l) override { return inner_.event_record(l); }
    void        event_wait(const q4_launch &l, int ev) override { inner_.event_wait(l, ev); }
    bool        event_done(int ev) override { return inner_.event_done(ev); }
    void        event_free(int ev) override { inner_.event_free(ev); }
    void        sync(const q4_launch &l) override {
        ++sync_calls;
        ++sync_by_queue[static_cast<int>(l.queue)];
        if (fail_sync) throw std::runtime_error("injected sync failure");
        inner_.sync(l);
    }
    void graph_begin(const q4_launch &l) override { inner_.graph_begin(l); }
    int  graph_end(const q4_launch &l) override { return inner_.graph_end(l); }
    void graph_launch(const q4_launch &l, int g) override { inner_.graph_launch(l, g); }
    void graph_free(int g) override { inner_.graph_free(g); }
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

private:
    q4_dev_ops &inner_;
};

static uint32_t g_rng = 0x243f6a88u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = (size_t)cols / 32u;
    const size_t rb = nb * 34u;
    buf.resize((size_t)rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + (size_t)r * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            uint16_t d = f32_to_f16(0.01f + 0.004f * (float)((r + (int)bi) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                int8_t q = (int8_t)((int)(g_rng >> 24) / 4 - 32);
                b[2 + k] = (uint8_t)q;
            }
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

struct ParityMetrics {
    double cos         = -1.0;
    double max_abs     = 1e9;
    double max_ref_abs = 0.0;
    double rel_l2      = 1e9;
    double norm_a      = 0.0;
    double norm_b      = 0.0;
    bool   finite      = false;
};

static ParityMetrics compare_vecs(const std::vector<float> &a, const std::vector<float> &b) {
    ParityMetrics m{};
    if (a.size() != b.size() || a.empty()) return m;
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, ma = 0.0, mref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return m;
        }
        const double da = (double)a[i];
        const double db = (double)b[i];
        const double df = da - db;
        dot   += da * db;
        na    += da * da;
        nb    += db * db;
        diff2 += df * df;
        ma     = std::max(ma, std::fabs(df));
        mref   = std::max(mref, std::fabs(db));
    }
    m.finite      = true;
    m.norm_a      = std::sqrt(na);
    m.norm_b      = std::sqrt(nb);
    m.max_abs     = ma;
    m.max_ref_abs = mref;
    if (na <= 0.0 || nb <= 0.0) {
        // Reject zero-norm outputs explicitly (never return cos == 1.0 for all-zeros!).
        m.cos    = -1.0;
        m.rel_l2 = 1e9;
        return m;
    }
    m.cos    = dot / (m.norm_a * m.norm_b);
    m.rel_l2 = std::sqrt(diff2 / nb);
    return m;
}

static bool parity_ok(const ParityMetrics &m, double min_cos, double max_rel_l2, double max_abs_rel) {
    const double abs_lim = std::max(1e-5, max_abs_rel * m.max_ref_abs);
    const double nratio  = (m.norm_b > 0.0) ? (m.norm_a / m.norm_b) : 0.0;
    return m.finite && m.norm_a > 0.0 && m.norm_b > 0.0 && m.cos >= min_cos && m.rel_l2 <= max_rel_l2 &&
           m.max_abs <= abs_lim && std::fabs(nratio - 1.0) <= max_rel_l2;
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

}  // namespace

int main() {
    using namespace maya::exec;

    q4::gpu_backend_options opt{};
    opt.devices = {0};
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::make_gpu_dev_ops(opt);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "No GPU backend available: %s\n", e.what());
        return 77;
    }
    const q4_dev_info info = ops->info(0);
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    CpuRamExpertLane cpu_lane(8);
    std::printf("=== Phase A.4 CPU-Assisted RAM Expert Lane on %s (%s), CPU lane=%s (%d threads) ===\n",
                info.name.c_str(), info.arch.c_str(), cpu_lane.lane_name().c_str(), cpu_lane.n_threads());

    const int E = 512, NFF = 256, NE = 16, NEU = 4;
    std::vector<uint8_t> hgate, hup, hdn;
    fill_q8_0(hgate, NE * NFF, E);
    fill_q8_0(hup, NE * NFF, E);
    fill_q8_0(hdn, NE * E, NFF);
    q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hgate);
    q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hup);
    q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hdn);

    const uint64_t one_exp_bytes =
        ((hgate.size() / NE + 255u) & ~255ull) + ((hup.size() / NE + 255u) & ~255ull) +
        ((hdn.size() / NE + 255u) & ~255ull);

    std::vector<float> hx(E);
    for (auto &v : hx) v = frand();
    void *dx     = ops->alloc(0, (size_t)E * 4, q4_mem::device);
    void *dy_ref = ops->alloc(0, (size_t)E * 4, q4_mem::device);
    void *dy_hyb = ops->alloc(0, (size_t)E * 4, q4_mem::device);
    ops->copy(launch, dx, hx.data(), (size_t)E * 4);

    // 100%-VRAM reference pool (all 16 experts in VRAM)
    ExpertPool ref_pool;
    const uint32_t g_ref = ref_pool.register_group(0, NE, {&tg, &tu, &td});
    ref_pool.finalize(*ops, 0, launch, 0, {}, one_exp_bytes * NE * 2u, 0);

    // Tight-VRAM hybrid pool: exactly 8 experts in VRAM (0..7) and 8 experts in RAM (8..15)
    int64_t live_allocs = 0;
    ExpertPool hyb_pool;
    const uint32_t g_hyb = hyb_pool.register_group(0, NE, {&tg, &tu, &td});
    hyb_pool.finalize(
        *ops, 0, launch, 0, {}, one_exp_bytes * 8u, one_exp_bytes * 16u,
        [&](uint64_t, q4_mem) { ++live_allocs; },
        [&](q4_mem) { --live_allocs; });

    check(hyb_pool.stats().vram_experts == 8 && hyb_pool.stats().ram_experts == 8 && hyb_pool.stats().disk_experts == 0,
          "tight VRAM budget places 8/16 experts in VRAM and 8/16 in RAM");

    // 1. Zero-overhead GPU-only fast path (all 4 selected experts in VRAM [0..7])
    const int32_t sel_vram[NEU] = {0, 2, 5, 7};
    const float   wts[NEU]      = {0.35f, 0.25f, 0.22f, 0.18f};
    {
        HybridMoEArgs ar{};
        ar.group = g_ref; ar.gate_idx = 0; ar.up_idx = 1; ar.down_idx = 2;
        ar.act = MoEActKind::SwiGLU; ar.T = 1; ar.E = E; ar.NFF = NFF; ar.k_used = NEU;
        ar.d_x = (const float *)dx; ar.h_sel = sel_vram; ar.h_wts = wts; ar.d_out = (float *)dy_ref;
        ar.allow_rebalance = false;
        cpu_lane.execute(*ops, launch, ref_pool, ar);

        HybridMoEArgs ah = ar;
        ah.group = g_hyb; ah.d_out = (float *)dy_hyb;
        cpu_lane.execute(*ops, launch, hyb_pool, ah);

        std::vector<float> gr(E), gh(E);
        ops->copy(launch, gr.data(), dy_ref, (size_t)E * 4);
        ops->copy(launch, gh.data(), dy_hyb, (size_t)E * 4);
        ops->sync(launch);
        const ParityMetrics pm = compare_vecs(gh, gr);
        char msg[192];
        std::snprintf(msg, sizeof msg,
                      "100%% VRAM hit GPU-only fast path cos=%.6f rel_l2=%.2e max_abs=%.2e cpu_evals=%llu",
                      pm.cos, pm.rel_l2, pm.max_abs, (unsigned long long)cpu_lane.stats().cpu_expert_evals);
        check(parity_ok(pm, 0.99999, 1e-4, 1e-5) && cpu_lane.stats().cpu_expert_evals == 0, msg);

        // P1.11 self-test: reject zero-norm and rescaled outputs even when cosine == 1.0!
        std::vector<float> zeros(E, 0.0f);
        std::vector<float> scaled2x(E);
        for (int i = 0; i < E; ++i) scaled2x[i] = gr[i] * 2.0f;
        const ParityMetrics pm_zero = compare_vecs(zeros, gr);
        const ParityMetrics pm_2x   = compare_vecs(scaled2x, gr);
        check(!parity_ok(pm_zero, 0.9995, 2e-2, 5e-2) && !parity_ok(pm_2x, 0.9995, 2e-2, 5e-2),
              "P1.11 parity guard rejects zero-norm and 2x-rescaled outputs");
    }

    // 2. Hybrid GPU (VRAM) + CPU SIMD (RAM) parity across SwiGLU, Relu2Clamped, SiTU
    const int32_t sel_mix[NEU] = {1, 3, 10, 14};
    for (MoEActKind act : {MoEActKind::SwiGLU, MoEActKind::Relu2Clamped, MoEActKind::SiTU}) {
        HybridMoEArgs ar{};
        ar.group = g_ref; ar.gate_idx = 0; ar.up_idx = 1; ar.down_idx = 2;
        ar.act = act; ar.gate_cap = 15.0f; ar.up_cap = 15.0f;
        ar.T = 1; ar.E = E; ar.NFF = NFF; ar.k_used = NEU;
        ar.d_x = (const float *)dx; ar.h_sel = sel_mix; ar.h_wts = wts; ar.d_out = (float *)dy_ref;
        ar.allow_rebalance = false;
        cpu_lane.execute(*ops, launch, ref_pool, ar);

        HybridMoEArgs ah = ar;
        ah.group = g_hyb; ah.d_out = (float *)dy_hyb;
        cpu_lane.execute(*ops, launch, hyb_pool, ah);

        std::vector<float> gr(E), gh(E);
        ops->copy(launch, gr.data(), dy_ref, (size_t)E * 4);
        ops->copy(launch, gh.data(), dy_hyb, (size_t)E * 4);
        ops->sync(launch);
        const ParityMetrics pm = compare_vecs(gh, gr);
        const char *aname = (act == MoEActKind::SwiGLU) ? "SwiGLU"
                            : (act == MoEActKind::Relu2Clamped ? "Relu2Clamped" : "SiTU");
        char msg[192];
        std::snprintf(msg, sizeof msg,
                      "Hybrid GPU+CPU SIMD (%s) cos=%.6f rel_l2=%.2e max_abs=%.2e cpu_evals=%llu",
                      aname, pm.cos, pm.rel_l2, pm.max_abs, (unsigned long long)cpu_lane.stats().cpu_expert_evals);
        check(parity_ok(pm, 0.9995, 2e-2, 3e-2) && (!hyb_pool.discrete_device() || cpu_lane.stats().cpu_expert_evals > 0),
              msg);
    }

    // 3. Hot-expert promotion from RAM -> VRAM + saved profile persistence
    const int32_t sel_hot_ram[NEU] = {10, 11, 14, 15};
    for (int step = 0; step < 6; ++step) {
        HybridMoEArgs ah{};
        ah.group = g_hyb; ah.gate_idx = 0; ah.up_idx = 1; ah.down_idx = 2;
        ah.act = MoEActKind::SwiGLU; ah.T = 1; ah.E = E; ah.NFF = NFF; ah.k_used = NEU;
        ah.d_x = (const float *)dx; ah.h_sel = sel_hot_ram; ah.h_wts = wts; ah.d_out = (float *)dy_hyb;
        ah.allow_rebalance = true; ah.max_swaps = 2; ah.min_lead = 2;
        cpu_lane.execute(*ops, launch, hyb_pool, ah);
    }
    const bool promoted_all = hyb_pool.is_vram_resident(g_hyb, 10) && hyb_pool.is_vram_resident(g_hyb, 11) &&
                              hyb_pool.is_vram_resident(g_hyb, 14) && hyb_pool.is_vram_resident(g_hyb, 15);
    char pmsg[160];
    std::snprintf(pmsg, sizeof pmsg, "Dynamic RAM->VRAM promotion promoted=%llu hot_in_vram=%d",
                  (unsigned long long)cpu_lane.stats().promotions, promoted_all ? 1 : 0);
    check(promoted_all && cpu_lane.stats().promotions >= 4, pmsg);

    // Save profile, reload into a fresh tight-VRAM pool, and verify hot experts start in VRAM from step 0!
    const std::string prof_path = "/tmp/maya_a4_expert_profile.txt";
    hyb_pool.save_profile(prof_path);
    {
        ExpertPool reloaded;
        const uint32_t g_rl = reloaded.register_group(0, NE, {&tg, &tu, &td});
        reloaded.finalize(*ops, 0, launch, 0, prof_path, one_exp_bytes * 8u, one_exp_bytes * 16u);
        const bool hot_from_start = reloaded.is_vram_resident(g_rl, 10) && reloaded.is_vram_resident(g_rl, 11) &&
                                    reloaded.is_vram_resident(g_rl, 14) && reloaded.is_vram_resident(g_rl, 15);
        check(hot_from_start, "Saved --expert-profile pre-places hot experts in VRAM from step 0");
        reloaded.release();
    }
    std::remove(prof_path.c_str());

    // 4. Dynamic NUMA/CPU auto-sizing & multi-token (T=4) two-wave AVX-512 overlap parity
    {
        CpuRamExpertLane auto_lane(0);
        const int phys = q4::physical_core_count();
        char smsg[192];
        std::snprintf(smsg, sizeof smsg, "Dynamic NUMA/CPU sizing auto_threads=%d phys=%d numa=%d pinned=%d lane=%s",
                      auto_lane.n_threads(), phys, auto_lane.numa_nodes(), auto_lane.pinned_workers(),
                      auto_lane.lane_name().c_str());
        // On >= 12 physical cores, ExpertWorkerPool reserves 4 cores for GPU dispatch:
        // phys == 12 yields 8 threads; phys >= 13 yields > 8 threads (unless env override caps it).
        const char *env_lane = std::getenv("MAYA_CPU_RAM_LANE_THREADS");
        const char *env_cpu  = std::getenv("MAYA_CPU_THREADS");
        const bool has_env_cap = (env_lane && env_lane[0]) || (env_cpu && env_cpu[0]);
        const bool sizing_ok =
            (auto_lane.n_threads() >= 1) &&
            (has_env_cap || phys < 12 || (phys == 12 ? auto_lane.n_threads() >= 8 : auto_lane.n_threads() > 8));
        check(sizing_ok, smsg);

        // P1.2: MAYA_CPU_RAM_LANE_THREADS must be respected BEFORE auto-pinning
#if defined(__linux__) || defined(__APPLE__)
        {
            const std::string saved_lane = env_lane ? env_lane : "";
            const bool had_lane = (env_lane != nullptr);
            setenv("MAYA_CPU_RAM_LANE_THREADS", "3", 1);
            CpuRamExpertLane env_override_lane(0);
            const int got_t = env_override_lane.n_threads();
            if (had_lane) setenv("MAYA_CPU_RAM_LANE_THREADS", saved_lane.c_str(), 1);
            else unsetenv("MAYA_CPU_RAM_LANE_THREADS");
            check(got_t == 3, "P1.2 MAYA_CPU_RAM_LANE_THREADS=3 respected before auto-pinning");
        }
#endif

        // P1.11: Reset hyb_pool to known cold residency BEFORE T=4 tests (Step 3 promoted 10,11,14,15
        // and evicted 4 VRAM experts, which previously left 8 distinct RAM experts so 8 < 8 never
        // entered the two-wave row-parallel branch!).
        hyb_pool.reset_cold(*ops, launch);
        bool known_residency_ok = true;
        for (uint32_t e = 0; e < 8u; ++e) {
            if (!hyb_pool.is_vram_resident(g_hyb, e)) known_residency_ok = false;
        }
        for (uint32_t e = 8u; e < 16u; ++e) {
            if (!hyb_pool.is_ram_resident(g_hyb, e)) known_residency_ok = false;
        }
        check(known_residency_ok, "P1.11 reset_cold establishes known residency (0..7 VRAM, 8..15 RAM)");

        const int T4 = 4;
        std::vector<float> hx4((size_t)T4 * E);
        for (auto &v : hx4) v = frand();
        void *dx4     = ops->alloc(0, hx4.size() * 4, q4_mem::device);
        void *dy4_ref = ops->alloc(0, hx4.size() * 4, q4_mem::device);
        void *dy4_hyb = ops->alloc(0, hx4.size() * 4, q4_mem::device);
        ops->copy(launch, dx4, hx4.data(), hx4.size() * 4);
        // Mix of VRAM (0..7) and EXACTLY 4 distinct RAM experts ({8, 9, 12, 13}, strictly < 8!)
        // repeated across T=4 verify tokens -> 8 RAM slots, 4 unique RAM groups (< nw=8).
        const int32_t sel4[T4 * NEU] = {
            0, 2, 8, 9,
            1, 3, 8, 12,
            4, 5, 9, 13,
            6, 7, 8, 12,
        };
        const float wts4[T4 * NEU] = {
            0.35f, 0.25f, 0.22f, 0.18f,
            0.30f, 0.28f, 0.22f, 0.20f,
            0.26f, 0.26f, 0.24f, 0.24f,
            0.32f, 0.24f, 0.24f, 0.20f,
        };
        HybridMoEArgs ar4{};
        ar4.group = g_ref; ar4.gate_idx = 0; ar4.up_idx = 1; ar4.down_idx = 2;
        ar4.act = MoEActKind::SwiGLU; ar4.T = T4; ar4.E = E; ar4.NFF = NFF; ar4.k_used = NEU;
        ar4.d_x = (const float *)dx4; ar4.h_sel = sel4; ar4.h_wts = wts4; ar4.d_out = (float *)dy4_ref;
        ar4.allow_rebalance = false;
        auto_lane.execute(*ops, launch, ref_pool, ar4);

        const CpuRamLaneStats st_auto_before = auto_lane.stats();
        HybridMoEArgs ah4 = ar4;
        ah4.group = g_hyb; ah4.d_out = (float *)dy4_hyb;
        auto_lane.execute(*ops, launch, hyb_pool, ah4);
        const CpuRamLaneStats st_auto_after = auto_lane.stats();

        std::vector<float> gr4(hx4.size()), gh4(hx4.size());
        ops->copy(launch, gr4.data(), dy4_ref, hx4.size() * 4);
        ops->copy(launch, gh4.data(), dy4_hyb, hx4.size() * 4);
        ops->sync(launch);
        const ParityMetrics pm4 = compare_vecs(gh4, gr4);
        const uint64_t auto_cpu_delta = st_auto_after.cpu_expert_evals - st_auto_before.cpu_expert_evals;
        const uint64_t auto_rp_delta  = st_auto_after.row_parallel_steps - st_auto_before.row_parallel_steps;
        const bool expected_auto_rp   = hyb_pool.discrete_device() && (auto_lane.n_threads() > 4);
        char m4[256];
        std::snprintf(m4, sizeof m4,
                      "Two-wave NUMA hybrid T=4 parity cos=%.6f rel_l2=%.2e delta_cpu=%llu delta_rp=%llu lane=%s",
                      pm4.cos, pm4.rel_l2, (unsigned long long)auto_cpu_delta, (unsigned long long)auto_rp_delta,
                      auto_lane.lane_name().c_str());
        check(parity_ok(pm4, 0.9995, 2e-2, 3e-2) &&
                  (!hyb_pool.discrete_device() || auto_cpu_delta == 8ull) &&
                  (!expected_auto_rp || auto_rp_delta == 1ull),
              m4);

        // P1.1 & P1.11: Repeatable invariance across worker thread-count threshold WITH verified
        // branch execution (1t -> group_parallel_steps+=1; 8t with 4 RAM groups < 8 -> row_parallel_steps+=1)
        // and per-call CPU work delta == 8 + SIMD lane verification.
        {
            q4::cpu::ScopedCpuRepeatableMode rep_guard(true);
            CpuRamExpertLane lane_1t(1);
            CpuRamExpertLane lane_8t(8);
            void *dy4_1t = ops->alloc(0, hx4.size() * 4, q4_mem::device);
            void *dy4_8t = ops->alloc(0, hx4.size() * 4, q4_mem::device);
            HybridMoEArgs a1 = ah4; a1.d_out = (float *)dy4_1t;
            HybridMoEArgs a8 = ah4; a8.d_out = (float *)dy4_8t;

            const CpuRamLaneStats s1_pre = lane_1t.stats();
            lane_1t.execute(*ops, launch, hyb_pool, a1);
            const CpuRamLaneStats s1_post = lane_1t.stats();

            const CpuRamLaneStats s8_pre = lane_8t.stats();
            lane_8t.execute(*ops, launch, hyb_pool, a8);
            const CpuRamLaneStats s8_post = lane_8t.stats();

            std::vector<float> g1(hx4.size()), g8(hx4.size());
            ops->copy(launch, g1.data(), dy4_1t, hx4.size() * 4);
            ops->copy(launch, g8.data(), dy4_8t, hx4.size() * 4);
            ops->sync(launch);

            const q4::cpu::SprintIsa executed_isa = q4::cpu::resolve_sprint_isa(q4::cpu::SprintIsa::Auto);
            bool expected_isa_ok = (executed_isa != q4::cpu::SprintIsa::Auto);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
            if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq")) {
                expected_isa_ok = (executed_isa == q4::cpu::SprintIsa::Avx512);
            } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                expected_isa_ok = (executed_isa == q4::cpu::SprintIsa::Avx2);
            }
#endif
            if (hyb_pool.discrete_device()) {
                const bool branches_ok =
                    ((s1_post.group_parallel_steps - s1_pre.group_parallel_steps) == 1ull &&
                     (s1_post.row_parallel_steps - s1_pre.row_parallel_steps) == 0ull &&
                     (s1_post.cpu_expert_evals - s1_pre.cpu_expert_evals) == 8ull &&
                     (s8_post.row_parallel_steps - s8_pre.row_parallel_steps) == 1ull &&
                     (s8_post.group_parallel_steps - s8_pre.group_parallel_steps) == 0ull &&
                     (s8_post.cpu_expert_evals - s8_pre.cpu_expert_evals) == 8ull);
                check(branches_ok && expected_isa_ok &&
                          std::memcmp(g1.data(), g8.data(), hx4.size() * sizeof(float)) == 0,
                      "P1.1/P1.11 discrete repeatable 1t (group-par) vs 8t (row-par, 4<8) bit-exact + executed SIMD ISA");
            } else {
                // Integrated device: GPU-only execute path, verify host CPU lane parity directly (no vacuous pass).
                std::vector<float> host_1t(hx4.size(), 0.0f), host_8t(hx4.size(), 0.0f);
                const uint64_t ev1 = lane_1t.eval_cpu_experts_host(hyb_pool, a1, hx4.data(), host_1t.data());
                const uint64_t ev8 = lane_8t.eval_cpu_experts_host(hyb_pool, a8, hx4.data(), host_8t.data());
                const bool integ_ok =
                    ((s1_post.gpu_only_steps - s1_pre.gpu_only_steps) == 1ull) &&
                    ((s8_post.gpu_only_steps - s8_pre.gpu_only_steps) == 1ull) &&
                    (ev1 == ev8) &&
                    (std::memcmp(g1.data(), g8.data(), hx4.size() * sizeof(float)) == 0) &&
                    (std::memcmp(host_1t.data(), host_8t.data(), hx4.size() * sizeof(float)) == 0);
                check(integ_ok && expected_isa_ok,
                      "P1.1/P1.11 integrated gpu-only + direct host CPU 1t vs 8t bit-exact + executed SIMD ISA");
            }
            lane_1t.release_device(*ops, 0);
            lane_8t.release_device(*ops, 0);
            ops->release(0, dy4_1t, q4_mem::device);
            ops->release(0, dy4_8t, q4_mem::device);
        }

        // P1.11: Direct Scalar vs AVX2 vs AVX-512 comparison across ALL 4 sprint formats
        // (Q8_0, MXFP4, Q4_K, Q6_K), covering single-token (T=1), multi-token (T=4),
        // paired rows (N=64), paired+odd tail (N=65), and single odd row (N=1)!
        {
            const int64_t K = 512;  // multiple of 256 (Q4_K/Q6_K) & 32 (Q8_0/MXFP4)
            std::vector<float> hx_s((size_t)4 * (size_t)K);
            for (float &v : hx_s) v = frand();

            auto fill_mxfp4_buf = [&](std::vector<uint8_t> &buf, int64_t rows) {
                const size_t rb = static_cast<size_t>(K / 32) * 17u;
                buf.resize(static_cast<size_t>(rows) * rb);
                for (size_t b = 0; b < buf.size() / 17u; ++b) {
                    buf[b * 17u] = static_cast<uint8_t>(122u + (b & 3u));
                    for (int j = 1; j < 17; ++j) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        buf[b * 17u + j] = static_cast<uint8_t>(g_rng >> 24);
                    }
                }
            };
            auto fill_q4k_buf = [&](std::vector<uint8_t> &buf, int64_t rows) {
                const size_t rb = static_cast<size_t>(K / 256) * 144u;
                buf.resize(static_cast<size_t>(rows) * rb);
                const uint16_t d16 = f32_to_f16(0.015f), dm16 = f32_to_f16(0.005f);
                for (size_t b = 0; b < buf.size() / 144u; ++b) {
                    uint8_t *p = buf.data() + b * 144u;
                    std::memcpy(p, &d16, 2);
                    std::memcpy(p + 2, &dm16, 2);
                    for (int j = 4; j < 16; ++j) p[j] = static_cast<uint8_t>(0x11u + ((b + j) & 0x1fu));
                    for (int j = 16; j < 144; ++j) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        p[j] = static_cast<uint8_t>(g_rng >> 24);
                    }
                }
            };
            auto fill_q6k_buf = [&](std::vector<uint8_t> &buf, int64_t rows) {
                const size_t rb = static_cast<size_t>(K / 256) * 210u;
                buf.resize(static_cast<size_t>(rows) * rb);
                const uint16_t d16 = f32_to_f16(0.01f);
                for (size_t b = 0; b < buf.size() / 210u; ++b) {
                    uint8_t *p = buf.data() + b * 210u;
                    for (int j = 0; j < 208; ++j) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        p[j] = static_cast<uint8_t>(g_rng >> 24);
                    }
                    std::memcpy(p + 208, &d16, 2);
                }
            };

            const int64_t max_rows = 65;
            std::vector<uint8_t> w_q8, w_mx, w_q4k, w_q6k;
            fill_q8_0(w_q8, (int)max_rows, (int)K);
            fill_mxfp4_buf(w_mx, max_rows);
            fill_q4k_buf(w_q4k, max_rows);
            fill_q6k_buf(w_q6k, max_rows);

            struct FmtCase {
                const char     *name;
                uint32_t        type;
                const uint8_t  *data;
                size_t          rb;
            };
            const FmtCase fmts[] = {
                {"Q8_0",  q4::T_Q8_0,  w_q8.data(),  static_cast<size_t>(K / 32) * 34u},
                {"MXFP4", q4::T_MXFP4, w_mx.data(),  static_cast<size_t>(K / 32) * 17u},
                {"Q4_K",  q4::T_Q4_K,  w_q4k.data(), static_cast<size_t>(K / 256) * 144u},
                {"Q6_K",  q4::T_Q6_K,  w_q6k.data(), static_cast<size_t>(K / 256) * 210u},
            };

            q4::cpu::ScopedCpuRepeatableMode rep_guard(true);
            bool isa_parity_ok = true;
            int simd_cases_checked = 0;
            for (const auto &fc : fmts) {
                for (int64_t Tcase : {1, 4}) {
                    for (int64_t Ncase : {1, 64, 65}) {
                        q4::cpu::wmat_view wv{};
                        wv.data  = fc.data;
                        wv.type  = fc.type;
                        wv.n_in  = static_cast<int32_t>(K);
                        wv.n_out = static_cast<int32_t>(Ncase);
                        wv.rb    = fc.rb;
                        std::vector<float> y_scalar(static_cast<size_t>(Tcase * Ncase), 0.0f);
                        q4::cpu::hybrid_gemm(wv, hx_s.data(), K, Tcase, y_scalar.data(), Ncase, nullptr,
                                             q4::cpu::SprintIsa::Scalar);
                        for (q4::cpu::SprintIsa isa : {q4::cpu::SprintIsa::Avx2, q4::cpu::SprintIsa::Avx512,
                                                       q4::cpu::SprintIsa::Auto}) {
                            if (isa != q4::cpu::SprintIsa::Auto && q4::cpu::resolve_sprint_isa(isa) != isa) continue;
                            std::vector<float> y_simd(static_cast<size_t>(Tcase * Ncase), 0.0f);
                            q4::cpu::hybrid_gemm(wv, hx_s.data(), K, Tcase, y_simd.data(), Ncase, nullptr, isa);
                            const ParityMetrics pm_isa = compare_vecs(y_simd, y_scalar);
                            const bool ok = pm_isa.finite && pm_isa.max_abs <= 1e-4 &&
                                            (Ncase == 1 || parity_ok(pm_isa, 0.999995, 1e-4, 1e-4));
                            if (!ok) {
                                std::printf("    [diag P1.11] fmt=%s isa=%s T=%lld N=%lld max_abs=%.3e cos=%.6f\n",
                                            fc.name, q4::cpu::sprint_isa_name(isa), (long long)Tcase,
                                            (long long)Ncase, pm_isa.max_abs, pm_isa.cos);
                                isa_parity_ok = false;
                            }
                            ++simd_cases_checked;
                        }
                    }
                }
            }
            char imsg[224];
            std::snprintf(imsg, sizeof imsg,
                          "P1.11 sprint Q8_0/MXFP4/Q4_K/Q6_K T=1,4 N=1,64,65 vs Scalar (cases=%d, auto=%s)",
                          simd_cases_checked, q4::cpu::sprint_isa_name(q4::cpu::resolve_sprint_isa(q4::cpu::SprintIsa::Auto)));
            check(isa_parity_ok && simd_cases_checked >= 24, imsg);
        }

        // P1.3: Input validation rejects null buffers, negative & upper-bound expert IDs, bad group/tensor
        // indices, non-finite scales (BEFORE queueing GPU work!), and padded-span overflows in hybrid_gemm.
        {
            bool null_x_threw = false, neg_eid_threw = false, oob_eid_threw = false;
            bool bad_grp_threw = false, bad_tidx_threw = false, bad_scale_threw = false;
            bool preflight_blocked_gpu = true;
            HybridMoEArgs bad_x = ah4;
            bad_x.d_x = nullptr;
            try { auto_lane.execute(*ops, launch, hyb_pool, bad_x); } catch (const std::invalid_argument &) {
                null_x_threw = true;
            }
            int32_t bad_sel[T4 * NEU];
            std::memcpy(bad_sel, sel4, sizeof(bad_sel));
            bad_sel[2] = -1;
            HybridMoEArgs bad_id = ah4;
            bad_id.h_sel = bad_sel;
            try { auto_lane.execute(*ops, launch, hyb_pool, bad_id); } catch (const std::invalid_argument &) {
                neg_eid_threw = true;
            }
            std::memcpy(bad_sel, sel4, sizeof(bad_sel));
            bad_sel[3] = NE;  // upper bound == n_expert (must reject on both integrated and discrete!)
            HybridMoEArgs bad_oob = ah4;
            bad_oob.h_sel = bad_sel;
            bad_oob.gpu_vram_batch_fn = [&](int32_t *) { preflight_blocked_gpu = false; };
            try { auto_lane.execute(*ops, launch, hyb_pool, bad_oob); } catch (const std::invalid_argument &) {
                oob_eid_threw = true;
            }
            HybridMoEArgs bad_grp = ah4;
            bad_grp.group = 99u;
            bad_grp.gpu_vram_batch_fn = [&](int32_t *) { preflight_blocked_gpu = false; };
            try { auto_lane.execute(*ops, launch, hyb_pool, bad_grp); } catch (const std::invalid_argument &) {
                bad_grp_threw = true;
            }
            HybridMoEArgs bad_tidx = ah4;
            bad_tidx.down_idx = 99u;
            bad_tidx.gpu_vram_batch_fn = [&](int32_t *) { preflight_blocked_gpu = false; };
            try { auto_lane.execute(*ops, launch, hyb_pool, bad_tidx); } catch (const std::exception &) {
                bad_tidx_threw = true;
            }
            std::vector<float> bad_sc((size_t)NE, 1.0f);
            bad_sc[8] = std::numeric_limits<float>::quiet_NaN();
            HybridMoEArgs bad_scale = ah4;
            bad_scale.h_scale_g = bad_sc.data();
            bad_scale.gpu_vram_batch_fn = [&](int32_t *) { preflight_blocked_gpu = false; };
            try { auto_lane.execute(*ops, launch, hyb_pool, bad_scale); } catch (const std::invalid_argument &) {
                bad_scale_threw = true;
            }
            // Padded-span overflow checks in q4_cpu_hybrid_sprint.cpp
            bool xs_ovf_threw = false, ys_ovf_threw = false;
            float dummy_y[64] = {};
            const size_t rb_q8 = static_cast<size_t>(E / 32) * 34u;
            const int64_t huge_stride = std::numeric_limits<int64_t>::max() / 2;
            try {
                q4::cpu::hybrid_gemm_q8_0(hgate.data(), rb_q8, E, 4, hx4.data(), huge_stride, 4, dummy_y, 4, nullptr);
            } catch (const std::overflow_error &) {
                xs_ovf_threw = true;
            }
            try {
                q4::cpu::hybrid_gemm_q8_0(hgate.data(), rb_q8, E, 4, hx4.data(), E, 4, dummy_y, huge_stride, nullptr);
            } catch (const std::overflow_error &) {
                ys_ovf_threw = true;
            }
            // P1.3: Oversized merged gate_up rows (sp.n_out == 2*NFF + 64 != 2*NFF) MUST be rejected
            // in BOTH execute() (before disk staging/GPU queue) and eval_cpu_experts_host()!
            bool oversized_exec_threw = false, oversized_host_threw = false, pre_ovf_threw = false;
            {
                const int32_t over_rows = 2 * NFF + 64;
                std::vector<uint8_t> hover_gu;
                fill_q8_0(hover_gu, NE * over_rows, E);
                auto t_over_gu = make_3d_tensor("over_gu", q4::T_Q8_0, E, over_rows, NE, hover_gu);
                ExpertPool over_pool;
                const uint32_t og = over_pool.register_group(0, NE, {&t_over_gu, &td});
                over_pool.finalize(*ops, 0, launch, 0, {}, 1u, 1ull << 30);
                HybridMoEArgs a_over = ah4;
                a_over.group = og;
                a_over.gate_idx = 0; a_over.down_idx = 1; a_over.merged_gu = true;
                a_over.gpu_vram_batch_fn = [&](int32_t *) { preflight_blocked_gpu = false; };
                try { auto_lane.execute(*ops, launch, over_pool, a_over); } catch (const std::invalid_argument &) {
                    oversized_exec_threw = true;
                }
                std::vector<float> hout_over(hx4.size(), 0.0f);
                try { (void)auto_lane.eval_cpu_experts_host(over_pool, a_over, hx4.data(), hout_over.data()); }
                catch (const std::invalid_argument &) {
                    oversized_host_threw = true;
                }
                over_pool.release();
            }
            {
                HybridMoEArgs a_ovf = ah4;
                a_ovf.merged_gu = true;
                a_ovf.NFF = std::numeric_limits<int32_t>::max() / 2 + 1;
                a_ovf.gpu_vram_batch_fn = [&](int32_t *) { preflight_blocked_gpu = false; };
                try { auto_lane.execute(*ops, launch, hyb_pool, a_ovf); } catch (const std::invalid_argument &) {
                    pre_ovf_threw = true;
                }
            }
            check(null_x_threw && neg_eid_threw && oob_eid_threw && bad_grp_threw && bad_tidx_threw &&
                      bad_scale_threw && preflight_blocked_gpu && xs_ovf_threw && ys_ovf_threw &&
                      oversized_exec_threw && oversized_host_threw && pre_ovf_threw,
                  "P1.3 preflight validates bounds/groups/tensors/scales/oversized-merged/overflow before staging & queue");
        }

        // P1.6: Two-handle ownership + queue sync count/axis assertions + throwing callbacks + recovery withholding.
        {
            FaultInjectOps opsA(*ops);
            FaultInjectOps opsB(*ops);
            CpuRamExpertLane two_lane(4);
            q4_launch launch_copy = launch;
            launch_copy.queue = q4_queue_copy;

            // Step 1: Handle A runs hybrid on q4_queue_compute -> allocates buffers owned by opsA.
            two_lane.execute(opsA, launch, hyb_pool, ah4);
            const size_t a_owned_after_s1 = opsA.owned_ptrs.size();
            const int a_sync_comp_s1 = opsA.sync_by_queue[static_cast<int>(q4_queue_compute)];

            // Step 2: Handle B runs all-device callback on q4_queue_copy -> MUST NOT overwrite buf_ops_
            // or release A's pointers, and MUST wait on A's pending queue if any.
            HybridMoEArgs b_dev = ar4;
            b_dev.allow_rebalance = false;
            b_dev.gpu_vram_batch_fn = [&](int32_t *) { opsB.fill(launch_copy, dy4_ref, 0, hx4.size() * sizeof(float)); };
            two_lane.execute(opsB, launch_copy, ref_pool, b_dev);
            const bool a_intact_after_b_dev =
                (opsA.owned_ptrs.size() == a_owned_after_s1) && (opsB.foreign_release_errors == 0) &&
                (opsA.foreign_release_errors == 0);

            // Step 3: Switch back to Handle A on q4_queue_compute -> MUST sync opsB's pending q4_queue_copy!
            const int b_sync_copy_pre = opsB.sync_by_queue[static_cast<int>(q4_queue_copy)];
            two_lane.execute(opsA, launch, hyb_pool, ah4);
            const int b_sync_copy_post = opsB.sync_by_queue[static_cast<int>(q4_queue_copy)];

            // Step 4: Handle B runs hybrid -> MUST release A's buffers via opsA (NOT opsB!) and allocate via opsB.
            two_lane.execute(opsB, launch_copy, hyb_pool, ah4);
            const bool a_freed_by_a = opsA.owned_ptrs.empty() && !opsB.owned_ptrs.empty();

            // Step 5: release_device(opsA, 0) must NOT touch opsB's buffers; release_device(opsB, 0) frees opsB.
            const size_t b_owned_before_rel_a = opsB.owned_ptrs.size();
            two_lane.release_device(opsA, 0);
            const bool rel_a_preserved_b = (opsB.owned_ptrs.size() == b_owned_before_rel_a);
            two_lane.release_device(opsB, 0);
            const bool two_handle_ok =
                (a_owned_after_s1 > 0u) && (a_sync_comp_s1 >= 1) && a_intact_after_b_dev &&
                (b_sync_copy_post == b_sync_copy_pre + 1) && a_freed_by_a && rel_a_preserved_b &&
                opsA.owned_ptrs.empty() && opsB.owned_ptrs.empty() &&
                (opsA.foreign_release_errors == 0) && (opsB.foreign_release_errors == 0);
            check(two_handle_ok,
                  "P1.6 two-handle buffer ownership isolation + pending queue sync-count/queue assertions");
        }

        {
            CpuRamExpertLane err_lane(4);
            q4_launch launch_copy = launch;
            launch_copy.queue = q4_queue_copy;

            // (a) Throwing callback on hybrid path (q4_queue_compute) -> retry on q4_queue_copy
            bool hyb_cb_threw = false;
            HybridMoEArgs a_throw = ah4;
            a_throw.gpu_vram_batch_fn = [&](int32_t *) {
                ops->fill(launch, dy4_hyb, 0, hx4.size() * sizeof(float));
                throw std::runtime_error("simulated hybrid callback failure");
            };
            try { err_lane.execute(*ops, launch, hyb_pool, a_throw); } catch (const std::runtime_error &) {
                hyb_cb_threw = true;
            }
            HybridMoEArgs a_retry = ah4;
            err_lane.execute(*ops, launch_copy, hyb_pool, a_retry);
            std::vector<float> gr_cp(hx4.size());
            ops->copy(launch_copy, gr_cp.data(), dy4_hyb, hx4.size() * sizeof(float));
            ops->sync(launch_copy);
            const ParityMetrics pm_retry = compare_vecs(gr_cp, gr4);

            // (b) Throwing callback on all-device (100% VRAM) path (q4_queue_copy) -> retry on q4_queue_compute
            bool dev_cb_threw = false;
            HybridMoEArgs a_dev_throw = ar4;
            a_dev_throw.gpu_vram_batch_fn = [&](int32_t *) {
                ops->fill(launch_copy, dy4_ref, 0, hx4.size() * sizeof(float));
                throw std::runtime_error("simulated all-device callback failure");
            };
            try { err_lane.execute(*ops, launch_copy, ref_pool, a_dev_throw); } catch (const std::runtime_error &) {
                dev_cb_threw = true;
            }
            err_lane.execute(*ops, launch, ref_pool, ar4);
            std::vector<float> gr_dev_retry(hx4.size());
            ops->copy(launch, gr_dev_retry.data(), dy4_ref, hx4.size() * sizeof(float));
            ops->sync(launch);
            const ParityMetrics pm_dev_retry = compare_vecs(gr_dev_retry, gr4);

            // (c) Recovery drain failure withholds scratch reuse until recovery sync succeeds
            FaultInjectOps fops(*ops);
            CpuRamExpertLane dirty_lane(4);
            bool unwind_cb_threw = false, withheld_threw = false;
            HybridMoEArgs a_dirty = ah4;
            a_dirty.gpu_vram_batch_fn = [&](int32_t *) {
                fops.fail_sync = true;  // cause unwind GpuQueueDrainGuard sync() to fail!
                throw std::runtime_error("callback throws before failing recovery drain");
            };
            try { dirty_lane.execute(fops, launch, hyb_pool, a_dirty); } catch (const std::runtime_error &) {
                unwind_cb_threw = true;
            }
            // While recovery sync still fails, dirty_lane must withhold scratch reuse and throw!
            try { dirty_lane.execute(fops, launch_copy, hyb_pool, ah4); } catch (const std::runtime_error &) {
                withheld_threw = true;
            }
            // Once recovery sync can succeed again, dirty_lane drains cleanly and executes on launch_copy!
            fops.fail_sync = false;
            dirty_lane.execute(fops, launch_copy, hyb_pool, ah4);
            std::vector<float> gr_rec(hx4.size());
            ops->copy(launch_copy, gr_rec.data(), dy4_hyb, hx4.size() * sizeof(float));
            ops->sync(launch_copy);
            const ParityMetrics pm_rec = compare_vecs(gr_rec, gr4);

            dirty_lane.release_device(fops, 0);
            err_lane.release_device(*ops, 0);
            check(hyb_cb_threw && parity_ok(pm_retry, 0.9995, 2e-2, 3e-2) &&
                      dev_cb_threw && parity_ok(pm_dev_retry, 0.99999, 1e-4, 1e-5) &&
                      unwind_cb_threw && withheld_threw && parity_ok(pm_rec, 0.9995, 2e-2, 3e-2),
                  "P1.6 queue drain guard (hybrid + all-device), cross-queue retry & failed-drain scratch withholding");
        }

        auto_lane.release_device(*ops, 0);
        ops->release(0, dx4, q4_mem::device);
        ops->release(0, dy4_ref, q4_mem::device);
        ops->release(0, dy4_hyb, q4_mem::device);
    }

    cpu_lane.release_device(*ops, 0);
    hyb_pool.release();
    ref_pool.release();
    ops->release(0, dx, q4_mem::device);
    ops->release(0, dy_ref, q4_mem::device);
    ops->release(0, dy_hyb, q4_mem::device);
    check(live_allocs == 0, "zero leaked allocations (live_allocs == 0)");

    std::printf("=== Summary: %s (fail=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
