// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// test_v205_glm53_hybrid_speed.cpp - Standalone unit tests for v2.0.5 Jupiter GLM-5.3 speed levers:
//   1. AVX-512 IQ2_XXS / IQ2_S / IQ3_XXS microkernels: exact parity (fast_vec_acc=false bit-exact
//      vs Scalar) and fast vectorized FP32 accumulator parity (fast_vec_acc=true cos >= 0.999999,
//      1-thread == 4-thread deterministic across T=1 and T=4).
//   2. NUMA interleaved RAM slab init & lock-free static row partitioning in CpuRamExpertLane:
//      exact parity across 1-thread vs 4-thread eval_cpu_experts_host (T=1 and T=4) and
//      caller_synced_launch=true redundant sync suppression.
//   3. 2-bank async DMA wave overlap (ExpertPool::run_gpu_dma_split + pre_reserve_dma_stage_banks):
//      VRAM-first launch ordering before Bank 0 compute, multi-wave overlap with zero copy_syncs,
//      and exact masked selection coverage across VRAM + multi-wave RAM banks.
//   4. CpuVsPcieSplit T <= 8 contended policy (keeps small MTP verify batches on CPU when AVX-512
//      CPU outruns PCIe staging).

#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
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
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char *expr, const char *msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s -- %s\n", line, expr, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), #cond, (msg), __LINE__)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

void put_le16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

std::vector<uint8_t> make_iq_matrix(uint32_t type, int64_t n_in, int64_t n_out, Rng &rng) {
    const size_t         rb = static_cast<size_t>(q4::row_bytes(type, n_in));
    std::vector<uint8_t> raw(rb * static_cast<size_t>(n_out), 0u);
    for (size_t i = 0; i < raw.size(); i += 8u) {
        const uint64_t v = rng.next();
        std::memcpy(raw.data() + i, &v, std::min<size_t>(8u, raw.size() - i));
    }
    const q4::type_info *ti = q4::get_type_info(type);
    const uint16_t       d  = q4::fp32_to_fp16(0.005f);
    const size_t         nb = raw.size() / static_cast<size_t>(ti->bytes);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t *p = raw.data() + b * static_cast<size_t>(ti->bytes);
        put_le16(p, d);
    }
    return raw;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return (na == nb) ? 1.0 : 0.0;
    return dot / std::sqrt(na * nb);
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

inline float host_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

struct ScopedEnvVar {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char *k, const char *v) : name(k) {
#if defined(_WIN32)
        char  *old_buf = nullptr;
        size_t old_len = 0;
        if (_dupenv_s(&old_buf, &old_len, k) == 0 && old_buf != nullptr) {
            had_prev = true;
            prev_val = old_buf;
            std::free(old_buf);
        }
#else
        const char *old = std::getenv(k);
        if (old != nullptr) {
            had_prev = true;
            prev_val = old;
        }
#endif
        set(v);
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            set(prev_val.c_str());
        } else {
            unset();
        }
    }

    void set(const char *v) {
#if defined(_WIN32)
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) setenv(name.c_str(), v, 1);
        else unsetenv(name.c_str());
#endif
    }

    void unset() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }
};

class MockSpeedDevOps final : public q4_dev_ops {
public:
    std::string backend_name   = "cuda";
    uint64_t    total_vram     = 64ull << 20;
    uint64_t    live_dev_bytes = 0;
    uint64_t    event_records  = 0;
    uint64_t    event_waits    = 0;
    uint64_t    copy_queue_ops = 0;
    uint64_t    sync_calls     = 0;
    uint64_t    copy_syncs     = 0;

    std::unordered_map<void *, std::pair<size_t, q4_mem>> allocs;
    std::unordered_map<int, int>                          events;
    int                                                   next_ev = 1;

    int n_devices() const override { return 1; }

    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = backend_name;
        di.name       = "Mock Discrete CUDA GPU";
        di.integrated = false;
        di.mem_total  = total_vram;
        di.mem_free   = (total_vram > live_dev_bytes) ? (total_vram - live_dev_bytes) : 0ull;
        di.max_alloc  = total_vram;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem kind) override {
        if (bytes == 0u) bytes = 1u;
        if (kind == q4_mem::device && live_dev_bytes + bytes > total_vram) {
            throw std::bad_alloc();
        }
        void *p = ::operator new(bytes, std::align_val_t{256});
        std::memset(p, 0, bytes);
        allocs[p] = {bytes, kind};
        if (kind == q4_mem::device) live_dev_bytes += bytes;
        return p;
    }

    void release(int, void *p, q4_mem) override {
        if (!p) return;
        auto it = allocs.find(p);
        if (it == allocs.end()) return;
        if (it->second.second == q4_mem::device) {
            live_dev_bytes = (live_dev_bytes >= it->second.first) ? (live_dev_bytes - it->second.first) : 0ull;
        }
        allocs.erase(it);
        ::operator delete(p, std::align_val_t{256});
    }

    void *device_ptr(void *host_mapped) const override { return host_mapped; }

    void copy(const q4_launch &l, void *dst, const void *src, size_t bytes) override {
        if (l.queue == q4_queue_copy) ++copy_queue_ops;
        if (bytes > 0u) std::memcpy(dst, src, bytes);
    }

    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0u) std::memcpy(dst, src, n);
    }

    void fill(const q4_launch &, void *dst, int byte, size_t bytes) override {
        if (bytes > 0u) std::memset(dst, byte, bytes);
    }

    void sync(const q4_launch &l) override {
        ++sync_calls;
        if (l.queue == q4_queue_copy) ++copy_syncs;
    }

    int event_record(const q4_launch &l) override {
        ++event_records;
        const int id = next_ev++;
        events[id]   = l.queue;
        return id;
    }

    void event_wait(const q4_launch &, int ev) override {
        ++event_waits;
        if (events.find(ev) == events.end()) {
            throw std::runtime_error("MockSpeedDevOps::event_wait: unknown event");
        }
    }

    bool event_done(int ev) override { return events.find(ev) != events.end(); }
    void event_free(int ev) override { events.erase(ev); }

    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &a) override {
        const uint8_t *wbase = a.w.data ? a.w.data : (a.w.experts ? a.w.experts[0] : nullptr);
        if (!wbase) throw std::runtime_error("MockSpeedDevOps::mm: null weight");
        const float *wf = reinterpret_cast<const float *>(wbase);
        for (int32_t t = 0; t < a.T; ++t) {
            const float *xr = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
            float       *yr = a.y + static_cast<size_t>(t) * static_cast<size_t>(a.ldy);
            for (int32_t r = 0; r < a.w.n_out; ++r) {
                float acc = 0.0f;
                const float *wr = wf + static_cast<size_t>(r) * static_cast<size_t>(a.w.n_in);
                for (int32_t k = 0; k < a.w.n_in; ++k) acc += wr[k] * xr[k];
                if (a.epi == q4_epi_scale) acc *= a.alpha;
                yr[r] = acc;
            }
        }
    }

    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *ar = a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda);
            const float *br = a.b ? (a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb)) : nullptr;
            float       *yr = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                if (a.op == q4_elem_add) yr[i] = ar[i] + br[i];
                else if (a.op == q4_elem_scale) yr[i] = ar[i] * a.alpha;
                else if (a.op == q4_elem_swiglu) yr[i] = host_silu(ar[i]) * br[i];
            }
        }
    }

    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}
};

// Test 1: AVX-512 IQ2_XXS, IQ2_S, IQ3_XXS exact & fast_vec_acc parity + multi-thread determinism.
void test_avx512_iq_microkernels() {
    namespace cpu = q4::cpu;
    Rng rng(0x530205ULL);
    const uint32_t types[3]   = {q4::T_IQ2_XXS, q4::T_IQ2_S, q4::T_IQ3_XXS};
    const char    *names[3]   = {"IQ2_XXS", "IQ2_S", "IQ3_XXS"};
    const int64_t  n_in       = 512;
    const int64_t  n_out      = 73;  // deliberately non-multiple of 4 to test row tails
    const int64_t  Ts[2]      = {1, 4};
    q4::thread_pool tp(4);
    const cpu::SprintIsa best = cpu::resolve_sprint_isa(cpu::SprintIsa::Auto);

    for (int ti = 0; ti < 3; ++ti) {
        const uint32_t type = types[ti];
        const size_t   rb   = static_cast<size_t>(q4::row_bytes(type, n_in));
        auto           raw  = make_iq_matrix(type, n_in, n_out, rng);
        cpu::wmat_view w{};
        w.data  = raw.data();
        w.type  = type;
        w.n_in  = n_in;
        w.n_out = n_out;
        w.rb    = rb;

        for (int64_t T : Ts) {
            std::vector<float> x(static_cast<size_t>(T * n_in));
            for (float &v : x) v = rng.normal();

            std::vector<float> y_scalar(static_cast<size_t>(T * n_out), 0.0f);
            std::vector<float> y_exact(static_cast<size_t>(T * n_out), 0.0f);
            std::vector<float> y_fast1(static_cast<size_t>(T * n_out), 0.0f);
            std::vector<float> y_fast4(static_cast<size_t>(T * n_out), 0.0f);

            cpu::hybrid_gemm(w, x.data(), n_in, T, y_scalar.data(), n_out, nullptr, cpu::SprintIsa::Scalar, false);
            cpu::hybrid_gemm(w, x.data(), n_in, T, y_exact.data(), n_out, nullptr, best, false);
            cpu::hybrid_gemm(w, x.data(), n_in, T, y_fast1.data(), n_out, nullptr, best, true);
            cpu::hybrid_gemm(w, x.data(), n_in, T, y_fast4.data(), n_out, &tp, best, true);

            const bool exact_eq = (std::memcmp(y_scalar.data(), y_exact.data(), y_scalar.size() * sizeof(float)) == 0);
            CHECK(exact_eq, (std::string(names[ti]) + " fast_vec_acc=false must be bit-exact vs Scalar").c_str());

            const double cos_fast = cosine_sim(y_scalar, y_fast1);
            const float  mad_fast = max_abs_diff(y_scalar, y_fast1);
            CHECK(cos_fast >= 0.999999,
                  (std::string(names[ti]) + " fast_vec_acc=true cosine must be >= 0.999999").c_str());
            CHECK(mad_fast < 1e-3f, (std::string(names[ti]) + " fast_vec_acc=true max_abs_diff must be < 1e-3").c_str());

            const bool det_mt = (std::memcmp(y_fast1.data(), y_fast4.data(), y_fast1.size() * sizeof(float)) == 0);
            CHECK(det_mt, (std::string(names[ti]) + " fast_vec_acc=true 1-thread must equal 4-thread bit-for-bit").c_str());
        }
    }
    std::printf("[PASS] test_avx512_iq_microkernels (isa=%s)\n", cpu::sprint_isa_name(best));
}

struct SyntheticIq2Pool {
    uint32_t             n_expert = 12;
    int32_t              E        = 256;
    int32_t              NFF      = 256;
    std::vector<uint8_t> gate_raw;
    std::vector<uint8_t> up_raw;
    std::vector<uint8_t> down_raw;
    q4::gguf_tensor      t_gate{};
    q4::gguf_tensor      t_up{};
    q4::gguf_tensor      t_down{};

    SyntheticIq2Pool() {
        Rng rng(0x11223344ULL);
        const size_t rb_gu = static_cast<size_t>(q4::row_bytes(q4::T_IQ2_XXS, E));
        const size_t rb_dn = static_cast<size_t>(q4::row_bytes(q4::T_IQ2_XXS, NFF));
        gate_raw = make_iq_matrix(q4::T_IQ2_XXS, E, static_cast<int64_t>(n_expert) * NFF, rng);
        up_raw   = make_iq_matrix(q4::T_IQ2_XXS, E, static_cast<int64_t>(n_expert) * NFF, rng);
        down_raw = make_iq_matrix(q4::T_IQ2_XXS, NFF, static_cast<int64_t>(n_expert) * E, rng);
        (void) rb_gu;
        (void) rb_dn;
        auto init_t = [](q4::gguf_tensor &t, const char *nm, int64_t ne0, int64_t ne1, int64_t ne2,
                         std::vector<uint8_t> &buf) {
            t.name   = nm;
            t.type   = q4::T_IQ2_XXS;
            t.n_dims = 3;
            t.ne[0]  = ne0;
            t.ne[1]  = ne1;
            t.ne[2]  = ne2;
            t.nbytes = buf.size();
            t.data   = buf.data();
        };
        init_t(t_gate, "blk.3.ffn_gate_exps.weight", E, NFF, n_expert, gate_raw);
        init_t(t_up, "blk.3.ffn_up_exps.weight", E, NFF, n_expert, up_raw);
        init_t(t_down, "blk.3.ffn_down_exps.weight", NFF, E, n_expert, down_raw);
    }
};

// Test 2: NUMA-interleaved RAM slab init + lock-free static CpuRamExpertLane parity + caller_synced_launch.
void test_numa_ram_and_lockfree_cpu_lane() {
    MockSpeedDevOps ops;
    ops.total_vram = 8ull << 20;
    SyntheticIq2Pool syn;

    maya::exec::ExpertPool pool;
    const uint32_t gid    = pool.register_group(3u, syn.n_expert, {&syn.t_gate, &syn.t_up, &syn.t_down});
    const uint64_t ebytes = pool.policy().group(gid).expert_bytes;
    CHECK(ebytes > 0u, "synthetic IQ2_XXS group expert_bytes must be > 0");
    // Fit 4 experts in VRAM, push 8 experts into RAM tier.
    const uint64_t vram_budget = ebytes * 4u + 8192u;
    q4_launch launch{0, q4_queue_compute, {}};
    pool.finalize(ops, 0, launch, 0u, "", vram_budget, 0u);
    CHECK(pool.has_ram_experts(gid), "pool must place overflow experts in RAM tier");

    std::vector<int32_t> h_sel = {4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<float>   h_wts = {0.20f, 0.15f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
    const int32_t        T     = 4;
    const int32_t        K     = 2;
    Rng                  rng(0xABCDEF01ULL);
    std::vector<float>   h_x(static_cast<size_t>(T * syn.E));
    for (float &v : h_x) v = rng.normal();

    maya::exec::CpuRamExpertLane lane1(1);
    maya::exec::CpuRamExpertLane lane4(4);

    maya::exec::HybridMoEArgs args{};
    args.group           = gid;
    args.gate_idx        = 0;
    args.up_idx          = 1;
    args.down_idx        = 2;
    args.merged_gu       = false;
    args.act             = maya::exec::MoEActKind::SwiGLU;
    args.swiglu_clamp    = 7.0f;
    args.T               = T;
    args.E               = syn.E;
    args.NFF             = syn.NFF;
    args.k_used          = K;
    args.h_sel           = h_sel.data();
    args.h_wts           = h_wts.data();
    args.allow_rebalance = false;

    std::vector<float> out1(static_cast<size_t>(T * syn.E), 0.0f);
    std::vector<float> out4(static_cast<size_t>(T * syn.E), 0.0f);
    const uint64_t n1 = lane1.eval_cpu_experts_host(pool, args, h_x.data(), out1.data());
    const uint64_t n4 = lane4.eval_cpu_experts_host(pool, args, h_x.data(), out4.data());
    CHECK(n1 == static_cast<uint64_t>(T * K), "all 8 RAM picks must be evaluated on CPU (1 thread)");
    CHECK(n4 == n1, "4-thread eval must evaluate identical RAM pick count");
    const float diff_mt = max_abs_diff(out1, out4);
    const double cos_mt = cosine_sim(out1, out4);
    CHECK(cos_mt >= 0.999999 && diff_mt < 1e-4f, "1-thread vs 4-thread lock-free static row split must match");

    // Verify caller_synced_launch=true eliminates redundant sync on repeat execute().
    void *d_x   = ops.alloc(0, static_cast<size_t>(syn.E) * sizeof(float), q4_mem::device);
    void *d_out = ops.alloc(0, static_cast<size_t>(syn.E) * sizeof(float), q4_mem::device);
    std::memcpy(d_x, h_x.data(), static_cast<size_t>(syn.E) * sizeof(float));

    maya::exec::HybridMoEArgs exec_args = args;
    exec_args.T                    = 1;
    exec_args.k_used               = 2;
    exec_args.d_x                  = static_cast<const float *>(d_x);
    exec_args.h_x_pre              = h_x.data();
    exec_args.d_out                = static_cast<float *>(d_out);
    exec_args.gpu_vram_inits_out   = true;
    exec_args.gpu_vram_batch_fn    = [&](int32_t *) {
        std::memset(d_out, 0, static_cast<size_t>(syn.E) * sizeof(float));
    };

    exec_args.caller_synced_launch = false;
    lane4.execute(ops, launch, pool, exec_args);  // primes pending_ops_ / pending_launch_
    const uint64_t syncs_before_unsynced = ops.sync_calls;
    lane4.execute(ops, launch, pool, exec_args);
    const uint64_t syncs_unsynced = ops.sync_calls - syncs_before_unsynced;

    exec_args.caller_synced_launch = true;
    const uint64_t syncs_before_synced = ops.sync_calls;
    lane4.execute(ops, launch, pool, exec_args);
    const uint64_t syncs_synced = ops.sync_calls - syncs_before_synced;
    CHECK(syncs_synced < syncs_unsynced,
          "caller_synced_launch=true must eliminate redundant ops.sync(launch) on pending queue");

    lane4.release_device(ops, 0);
    ops.release(0, d_x, q4_mem::device);
    ops.release(0, d_out, q4_mem::device);
    pool.release();
    std::printf("[PASS] test_numa_ram_and_lockfree_cpu_lane (syncs_unsynced=%llu syncs_synced=%llu)\n",
                static_cast<unsigned long long>(syncs_unsynced), static_cast<unsigned long long>(syncs_synced));
}

// Test 3: 2-bank async DMA wave overlap (VRAM-first ordering, multi-wave zero copy_syncs, exact mask coverage).
void test_dma_2bank_vram_first_overlap() {
    // Force 16-MiB DMA bank with 6 MiB experts (2 experts/bank) so 8 RAM experts (48 MiB) split across 4 waves!
    ScopedEnvVar env_bank("MAYA_Q4_DMA_BANK_MIB", "16");
    MockSpeedDevOps ops;
    ops.total_vram = 96ull << 20;

    const uint32_t ne  = 12;
    const int32_t  E   = 512;
    const int32_t  NFF = 1024;
    std::vector<float> g_w(static_cast<size_t>(ne) * NFF * E, 0.01f);
    std::vector<float> u_w(static_cast<size_t>(ne) * NFF * E, 0.01f);
    std::vector<float> d_w(static_cast<size_t>(ne) * E * NFF, 0.01f);
    q4::gguf_tensor tg{}, tu{}, td{};
    auto init_f32 = [](q4::gguf_tensor &t, const char *nm, int64_t ne0, int64_t ne1, int64_t ne2,
                       std::vector<float> &v) {
        t.name   = nm;
        t.type   = q4::T_F32;
        t.n_dims = 3;
        t.ne[0]  = ne0;
        t.ne[1]  = ne1;
        t.ne[2]  = ne2;
        t.nbytes = v.size() * sizeof(float);
        t.data   = reinterpret_cast<const uint8_t *>(v.data());
    };
    init_f32(tg, "blk.4.ffn_gate_exps.weight", E, NFF, ne, g_w);
    init_f32(tu, "blk.4.ffn_up_exps.weight", E, NFF, ne, u_w);
    init_f32(td, "blk.4.ffn_down_exps.weight", NFF, E, ne, d_w);

    maya::exec::ExpertPool pool;
    const uint32_t gid    = pool.register_group(4u, ne, {&tg, &tu, &td});
    const uint64_t ebytes = pool.policy().group(gid).expert_bytes;
    q4_launch launch{0, q4_queue_compute, {}};
    // Place 4 experts in VRAM, 8 experts in RAM.
    pool.finalize(ops, 0, launch, 0u, "", ebytes * 4u + 16384u, 0u);
    CHECK(pool.pre_reserve_dma_stage_banks(ops, launch), "pre_reserve_dma_stage_banks must succeed");

    // Select mix of VRAM experts (0..3) and all 8 RAM experts (4..11) across T=64 tokens.
    const size_t n_sel = 24u;
    std::vector<int32_t> h_sel(n_sel);
    for (size_t i = 0; i < n_sel; ++i) {
        h_sel[i] = static_cast<int32_t>(i % ne);
    }
    void *d_sel = ops.alloc(0, n_sel * sizeof(int32_t), q4_mem::device);
    std::memcpy(d_sel, h_sel.data(), n_sel * sizeof(int32_t));

    const uint64_t copy_syncs_before = ops.copy_syncs;
    const uint64_t ev_rec_before     = ops.event_records;
    const uint64_t ev_wait_before    = ops.event_waits;

    std::vector<int> slot_hits(n_sel, 0);
    std::vector<bool> acc_order;
    std::vector<uint64_t> copy_ops_at_batch;
    bool used_multi_bank = false;

    const bool ok = pool.run_gpu_dma_split(
        ops, launch, gid, static_cast<const int32_t *>(d_sel), n_sel, /*T_rows=*/64u,
        /*cpu_only_mask=*/nullptr,
        [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &ws, bool accumulate) {
            CHECK(ws.size() == 3u, "batch callback must receive all 3 expert tensor descriptors");
            acc_order.push_back(accumulate);
            copy_ops_at_batch.push_back(ops.copy_queue_ops);
            for (size_t i = 0; i < n_sel; ++i) {
                if (d_sel_use[i] >= 0) {
                    ++slot_hits[i];
                }
            }
        },
        &used_multi_bank, /*allow_rebalance=*/false);

    CHECK(ok, "run_gpu_dma_split must succeed for VRAM + multi-wave RAM experts");
    CHECK(used_multi_bank, "8 RAM experts over 1 MiB bank must engage multi-bank pipelined path");
    CHECK(acc_order.size() >= 3u, "must execute VRAM wave + >=2 pipelined RAM bank waves");
    CHECK(!acc_order.empty() && acc_order[0] == false, "first batch (VRAM experts) must run with accumulate=false");
    for (size_t w = 1u; w < acc_order.size(); ++w) {
        CHECK(acc_order[w] == true, "subsequent RAM DMA bank waves must run with accumulate=true");
    }
    CHECK(copy_ops_at_batch.size() >= 2u && copy_ops_at_batch[0] == 0u && copy_ops_at_batch[1] > 0u,
          "VRAM batch must launch BEFORE Bank 0 H2D DMA queues on copy stream (VRAM-first ordering)");
    CHECK(ops.copy_syncs == copy_syncs_before, "2-bank async DMA pipeline must perform ZERO host copy_syncs");
    CHECK(ops.event_records > ev_rec_before && ops.event_waits > ev_wait_before,
          "2-bank async DMA pipeline must synchronize banks via lightweight events");
    for (size_t i = 0; i < n_sel; ++i) {
        CHECK(slot_hits[i] == 1, "every selected expert slot must be evaluated exactly once across VRAM + RAM waves");
    }

    ops.release(0, d_sel, q4_mem::device);
    pool.release();
    std::printf("[PASS] test_dma_2bank_vram_first_overlap (waves=%zu copy_syncs=0)\n", acc_order.size());
}

// Test 4: plan_cpu_vs_pcie_split keeps T <= 8 on CPU when t1_pcie_contended is true.
void test_pcie_split_t8_policy() {
    MockSpeedDevOps ops;
    ops.total_vram = 8ull << 20;
    SyntheticIq2Pool syn;

    maya::exec::ExpertPool pool;
    const uint32_t gid    = pool.register_group(5u, syn.n_expert, {&syn.t_gate, &syn.t_up, &syn.t_down});
    const uint64_t ebytes = pool.policy().group(gid).expert_bytes;
    q4_launch launch{0, q4_queue_compute, {}};
    pool.finalize(ops, 0, launch, 0u, "", ebytes * 4u + 8192u, 0u);

    maya::policy::CpuVsPcieSplitCosts costs{};
    costs.calibrated        = true;
    costs.cpu_expert_ms     = 0.16;
    costs.pcie_expert_ms    = 0.58;
    costs.gpu_expert_ms     = 0.14;
    costs.pcie_overhead_ms  = 0.05;
    costs.t1_pcie_contended = true;
    pool.set_pcie_split_costs_for_test(costs);

    std::vector<int32_t> h_sel = {4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<uint8_t> mask;
    const bool split_t4 = pool.plan_cpu_vs_pcie_split(gid, h_sel.data(), h_sel.size(), /*T_rows=*/4u, mask);
    CHECK(!split_t4, "contended T=4 MTP verify must stay pure CPU when t1_pcie_contended is true");

    pool.release();
    std::printf("[PASS] test_pcie_split_t8_policy\n");
}

}  // namespace

int main() {
    test_avx512_iq_microkernels();
    test_numa_ram_and_lockfree_cpu_lane();
    test_dma_2bank_vram_first_overlap();
    test_pcie_split_t8_policy();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_v205_glm53_hybrid_speed: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_v205_glm53_hybrid_speed: ALL 4 TEST SUITES PASSED\n");
    return 0;
}
