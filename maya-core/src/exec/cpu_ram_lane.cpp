// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cpu_ram_lane.cpp - CPU-assisted RAM expert lane over q4::cpu::default_lane()
// and #2113 thread-safe ExpertWorkerPool overlapped with GPU VRAM-resident
// expert execution.
#include "cpu_ram_lane.h"
#include "cpu/cpu_schedule_policy.h"
#include "cpu/q4_cpu_exl3.h"
#include "cpu/q4_cpu_hybrid_sprint.h"

#include "gpu/q4a_glm53.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_norm.h"
#include "q4_exact.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MAYA_CPU_LANE_X86 1
#else
#define MAYA_CPU_LANE_X86 0
#endif

namespace maya::exec {

namespace {

int resolve_env_cpu_lane_threads() noexcept {
    auto parse_pos = [](const char *name) -> int {
        const char *v = std::getenv(name);
        if (!v || !v[0]) return 0;
        char *end = nullptr;
        const long val = std::strtol(v, &end, 10);
        if (end == v || val <= 0 || val > 1024) return 0;
        return static_cast<int>(val);
    };
    int env = parse_pos("MAYA_CPU_RAM_LANE_THREADS");
    if (env <= 0) env = parse_pos("MAYA_CPU_THREADS");
    return env;
}

bool resolve_cpu_lane_numa_pin(int requested_threads, int env_threads, bool requested_pin) noexcept {
    if (const char *v = std::getenv("MAYA_CPU_NUMA_PIN"); v && v[0]) {
        return std::atoi(v) != 0;
    }
    if (requested_pin) return true;
    // Respect explicit env overrides and explicit non-default thread counts BEFORE auto-pinning.
    if (env_threads > 0) return false;
    const int phys = q4::physical_core_count();
    if (requested_threads > 0 && requested_threads != phys) return false;
    // When auto-sizing (requested_threads <= 0 or default physical_core_count(), no env override)
    // on multi-core / multi-socket hosts (>= 12 physical cores), automatically enable NUMA physical-core
    // pinning + fast spin-wait so AVX-512 cold-expert overlap sustains full multi-socket memory bandwidth.
    return phys >= 12;
}

int resolve_cpu_lane_threads(int requested, bool numa_pin) {
    (void) numa_pin;
    return q4::cpu::resolve_hybrid_worker_threads(requested, 64);
}

size_t checked_mul_size(size_t a, size_t b, const char *ctx) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) {
        throw std::overflow_error(std::string("CpuRamExpertLane: size overflow in ") + ctx);
    }
    return a * b;
}

q4::cpu::wmat_view make_ram_wmat_view(const ExpertPool &pool, uint32_t group, uint32_t tidx, uint32_t eid,
                                      int32_t n_in, int32_t n_out) {
    if (n_in <= 0 || n_out <= 0) {
        throw std::invalid_argument("CpuRamExpertLane: invalid view dimensions");
    }
    const auto    &sp = pool.tensor_spec(group, tidx);
    const uint8_t *p  = pool.ram_host_ptr(group, tidx, eid);
    if (!p) {
        throw std::runtime_error("CpuRamExpertLane: expected RAM-tier host pointer for expert");
    }
    if (sp.row_bytes == 0u || sp.n_in != n_in || sp.n_out != n_out) {
        throw std::invalid_argument("CpuRamExpertLane: RAM view tensor spec mismatch");
    }
    const size_t need_bytes =
        checked_mul_size(static_cast<size_t>(n_out), static_cast<size_t>(sp.row_bytes), "make_ram_wmat_view");
    if (sp.slice_bytes > 0u && need_bytes > static_cast<size_t>(sp.slice_bytes)) {
        throw std::invalid_argument("CpuRamExpertLane: RAM view exceeds expert slice bounds");
    }
    q4::cpu::wmat_view v{};
    v.data  = p;
    v.type  = sp.type;
    v.n_in  = n_in;
    v.n_out = n_out;
    v.rb    = static_cast<size_t>(sp.row_bytes);
    return v;
}

inline float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float host_silu(float x) {
    return x * host_sigmoid(x);
}

inline float apply_swiglu_act(float gv, float uv, float clamp_lim) {
    if (clamp_lim > 0.0f) {
        if (gv > clamp_lim) gv = clamp_lim;
        if (uv > clamp_lim) uv = clamp_lim;
        if (uv < -clamp_lim) uv = -clamp_lim;
    }
    return host_silu(gv) * uv;
}

#if MAYA_CPU_LANE_X86 && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
__attribute__((target("avx512f")))
void apply_swiglu_avx512(float *mg, const float *mu, size_t n, float clamp_lim) {
    const __m512 c_one    = _mm512_set1_ps(1.0f);
    const __m512 c_log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c_ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 c_ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 c_min_x  = _mm512_set1_ps(-88.0f);
    const __m512 c_max_x  = _mm512_set1_ps(88.0f);
    const __m512 p5       = _mm512_set1_ps(1.9875691500e-4f);
    const __m512 p4       = _mm512_set1_ps(1.3981999507e-3f);
    const __m512 p3       = _mm512_set1_ps(8.3334519073e-3f);
    const __m512 p2       = _mm512_set1_ps(4.1665795894e-2f);
    const __m512 p1       = _mm512_set1_ps(1.6666665459e-1f);
    const __m512 p0       = _mm512_set1_ps(5.0000001201e-1f);
    const __m512 c_lim    = _mm512_set1_ps(clamp_lim);
    const __m512 c_nlim   = _mm512_set1_ps(-clamp_lim);
    const __m512 c_zero   = _mm512_setzero_ps();
    const bool do_clamp   = (clamp_lim > 0.0f);

    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        __m512 g = _mm512_loadu_ps(mg + i);
        __m512 u = _mm512_loadu_ps(mu + i);
        if (do_clamp) {
            g = _mm512_min_ps(g, c_lim);
            u = _mm512_max_ps(_mm512_min_ps(u, c_lim), c_nlim);
        }
        // Fast accurate exp(-g): Cody-Waite range reduction + degree-6 polynomial (max err < 2e-7).
        __m512 x = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(c_zero, g), c_max_x), c_min_x);
        __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, c_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fnmadd_ps(k, c_ln2_hi, x);
        r        = _mm512_fnmadd_ps(k, c_ln2_lo, r);
        __m512 poly = _mm512_fmadd_ps(p5, r, p4);
        poly        = _mm512_fmadd_ps(poly, r, p3);
        poly        = _mm512_fmadd_ps(poly, r, p2);
        poly        = _mm512_fmadd_ps(poly, r, p1);
        poly        = _mm512_fmadd_ps(poly, r, p0);
        poly        = _mm512_fmadd_ps(poly, _mm512_mul_ps(r, r), _mm512_add_ps(r, c_one));
        __m512i ki  = _mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127));
        __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
        __m512 ex   = _mm512_mul_ps(poly, pow2);
        __m512 sig  = _mm512_div_ps(c_one, _mm512_add_ps(c_one, ex));
        _mm512_storeu_ps(mg + i, _mm512_mul_ps(_mm512_mul_ps(g, sig), u));
    }
    for (; i < n; ++i) {
        mg[i] = apply_swiglu_act(mg[i], mu[i], clamp_lim);
    }
}
#endif

void apply_swiglu_vec(float *mg, const float *mu, size_t n, float clamp_lim) {
#if MAYA_CPU_LANE_X86 && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (!q4::cpu::cpu_repeatable_mode_enabled() && has_avx512 && n >= 16u) {
        apply_swiglu_avx512(mg, mu, n, clamp_lim);
        return;
    }
#endif
    for (size_t j = 0; j < n; ++j) {
        mg[j] = apply_swiglu_act(mg[j], mu[j], clamp_lim);
    }
}

#if MAYA_CPU_LANE_X86 && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
__attribute__((target("avx512f")))
void add_f32_avx512(float *dst, const float *src, size_t n) {
    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        const __m512 d = _mm512_loadu_ps(dst + i);
        const __m512 s = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(d, s));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

__attribute__((target("avx512f")))
void add_weighted_f32_avx512(float *dst, const float *src, size_t n, float w) {
    const __m512 vw = _mm512_set1_ps(w);
    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        const __m512 d = _mm512_loadu_ps(dst + i);
        const __m512 s = _mm512_loadu_ps(src + i);
        // Separate mul + add (no FMA contraction) keeps IEEE-754 rounding bit-identical to
        // separate scale + add_f32_vec across the worker thread-count threshold.
        _mm512_storeu_ps(dst + i, _mm512_add_ps(d, _mm512_mul_ps(s, vw)));
    }
    for (; i < n; ++i) dst[i] += src[i] * w;
}
#endif

void add_f32_vec(float *dst, const float *src, size_t n) {
#if MAYA_CPU_LANE_X86 && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (has_avx512 && n >= 16u) {
        add_f32_avx512(dst, src, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

void add_weighted_f32_vec(float *dst, const float *src, size_t n, float w) {
#if MAYA_CPU_LANE_X86 && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (has_avx512 && n >= 16u) {
        add_weighted_f32_avx512(dst, src, n, w);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] += src[i] * w;
}

int query_ptr_numa_node(const void *ptr) noexcept {
#if defined(__linux__) && defined(SYS_move_pages)
    if (!ptr) return 0;
    const uintptr_t aligned = reinterpret_cast<uintptr_t>(ptr) & ~static_cast<uintptr_t>(4095u);
    void *pages[1] = {reinterpret_cast<void *>(aligned)};
    int status[1]  = {-1};
    const long rc = ::syscall(SYS_move_pages, 0, 1UL, pages, nullptr, status, 0);
    if (rc == 0 && status[0] >= 0) return status[0];
#else
    (void) ptr;
#endif
    return 0;
}

}  // namespace

CpuRamExpertLane::CpuRamExpertLane(int n_threads, bool numa_pin)
    : lane_(q4::cpu::default_lane()),
      n_threads_(1),
      simd_lane_(q4::cpu::lane_name(lane_)) {
    const int  env_threads    = resolve_env_cpu_lane_threads();
    const bool eff_numa_pin   = resolve_cpu_lane_numa_pin(n_threads, env_threads, numa_pin);
    const bool is_default_req = (n_threads <= 0 || n_threads == q4::physical_core_count());
    const int  req_threads    = (eff_numa_pin && is_default_req && env_threads <= 0)
                                    ? 0
                                    : resolve_cpu_lane_threads(n_threads, eff_numa_pin);
    worker_pool_              = std::make_unique<ExpertWorkerPool>(req_threads, eff_numa_pin);
    n_threads_                = worker_pool_ ? worker_pool_->size() : 1;
}

CpuRamExpertLane::~CpuRamExpertLane() {
    std::lock_guard<std::mutex> lk(gpu_exec_mtx_);
    if (pending_ops_ && (has_pending_gpu_ || pending_dirty_)) {
        try {
            pending_ops_->sync(pending_launch_);
            has_pending_gpu_    = false;
            h_pinned_in_flight_ = false;
            pending_dirty_      = false;
            pending_ops_        = nullptr;
        } catch (...) {
            pending_dirty_ = true;
        }
    }
    if (pending_dirty_) {
        // Withhold freeing potentially in-flight GPU/pinned buffers when recovery drain failed.
        return;
    }
    if (buf_ops_ && buf_dev_ >= 0) {
        q4_dev_ops *o = buf_ops_;
        int         d = buf_dev_;
        auto rel = [&](void *&p) {
            if (p) {
                try { o->release(d, p, q4_mem::device); } catch (...) {}
                p = nullptr;
            }
        };
        rel(d_g_);
        rel(d_u_);
        rel(d_tmp_);
        rel(d_cpu_part_);
        rel(d_sel_vram_);
        auto rel_p = [&](void *&p) {
            if (p) {
                try { o->release(d, p, q4_mem::host_pinned); } catch (...) {}
                p = nullptr;
            }
        };
        rel_p(h_x_pinned_);
        rel_p(h_acc_pinned_);
        rel_p(h_sel_pinned_);
        cap_t_ = cap_e_ = cap_nff_ = 0;
        cap_sel_b_ = cap_hx_b_ = cap_hsel_b_ = 0;
        buf_ops_ = nullptr;
        buf_dev_ = -1;
    }
}

CpuRamLaneStats CpuRamExpertLane::stats() const {
    CpuRamLaneStats s{};
    s.total_steps          = total_steps_.load(std::memory_order_acquire);
    s.gpu_only_steps       = gpu_only_steps_.load(std::memory_order_acquire);
    s.hybrid_steps         = hybrid_steps_.load(std::memory_order_acquire);
    s.row_parallel_steps   = row_parallel_steps_.load(std::memory_order_acquire);
    s.group_parallel_steps = group_parallel_steps_.load(std::memory_order_acquire);
    s.gpu_expert_evals     = gpu_expert_evals_.load(std::memory_order_acquire);
    s.cpu_expert_evals     = cpu_expert_evals_.load(std::memory_order_acquire);
    s.promotions           = promotions_.load(std::memory_order_acquire);
    s.numa_nodes           = numa_nodes();
    s.pinned_workers       = pinned_workers();
    s.simd_lane            = simd_lane_;
    return s;
}

void CpuRamExpertLane::release_device(q4_dev_ops &ops, int dev) noexcept {
    std::lock_guard<std::mutex> lk(gpu_exec_mtx_);
    const bool owns_pending =
        (pending_ops_ != nullptr) && (has_pending_gpu_ || pending_dirty_) &&
        ((pending_ops_ == &ops && pending_launch_.dev == dev) || (buf_ops_ == &ops && buf_dev_ == dev));
    if (owns_pending) {
        try {
            pending_ops_->sync(pending_launch_);
            has_pending_gpu_    = false;
            h_pinned_in_flight_ = false;
            pending_dirty_      = false;
            pending_ops_        = nullptr;
        } catch (...) {
            pending_dirty_ = true;
            return;
        }
    }
    if (buf_ops_ != &ops || buf_dev_ != dev) {
        return;
    }
    auto rel = [&](void *&p) {
        if (p) {
            try { buf_ops_->release(buf_dev_, p, q4_mem::device); } catch (...) {}
            p = nullptr;
        }
    };
    rel(d_g_);
    rel(d_u_);
    rel(d_tmp_);
    rel(d_cpu_part_);
    rel(d_sel_vram_);
    auto rel_p = [&](void *&p) {
        if (p) {
            try { buf_ops_->release(buf_dev_, p, q4_mem::host_pinned); } catch (...) {}
            p = nullptr;
        }
    };
    rel_p(h_x_pinned_);
    rel_p(h_acc_pinned_);
    rel_p(h_sel_pinned_);
    cap_t_ = cap_e_ = cap_nff_ = 0;
    cap_sel_b_ = cap_hx_b_ = cap_hsel_b_ = 0;
    buf_ops_ = nullptr;
    buf_dev_ = -1;
}

void CpuRamExpertLane::ensure_gpu_scratch_locked(q4_dev_ops &ops, int dev, int32_t T, int32_t E, int32_t NFF) {
    if (buf_ops_ == &ops && buf_dev_ == dev && T <= cap_t_ && E <= cap_e_ && NFF <= cap_nff_) {
        return;
    }
    if (buf_ops_ && buf_dev_ >= 0) {
        auto rel = [&](void *&p) {
            if (p) {
                try { buf_ops_->release(buf_dev_, p, q4_mem::device); } catch (...) {}
                p = nullptr;
            }
        };
        rel(d_g_);
        rel(d_u_);
        rel(d_tmp_);
        rel(d_cpu_part_);
        if (buf_ops_ != &ops || buf_dev_ != dev) {
            rel(d_sel_vram_);
            auto rel_p = [&](void *&p) {
                if (p) {
                    try { buf_ops_->release(buf_dev_, p, q4_mem::host_pinned); } catch (...) {}
                    p = nullptr;
                }
            };
            rel_p(h_x_pinned_);
            rel_p(h_acc_pinned_);
            rel_p(h_sel_pinned_);
            cap_sel_b_ = cap_hx_b_ = cap_hsel_b_ = 0;
        }
        cap_t_ = cap_e_ = cap_nff_ = 0;
    }
    buf_ops_ = &ops;
    buf_dev_ = dev;
    const int32_t new_t   = std::max(T, cap_t_);
    const int32_t new_e   = std::max(E, cap_e_);
    const int32_t new_nff = std::max(NFF, cap_nff_);
    const size_t nff_sz   = checked_mul_size(static_cast<size_t>(std::max<int32_t>(new_nff, 1)), sizeof(float), "nff_sz");
    const size_t nff2_sz  = checked_mul_size(nff_sz, 2u, "nff2_sz");
    const size_t te_n     = checked_mul_size(static_cast<size_t>(std::max<int32_t>(new_t, 1)),
                                             static_cast<size_t>(std::max<int32_t>(new_e, 1)), "te_n");
    const size_t te_sz    = checked_mul_size(te_n, sizeof(float), "te_sz");
    const size_t e_sz     = checked_mul_size(static_cast<size_t>(std::max<int32_t>(new_e, 1)), sizeof(float), "e_sz");
    d_g_        = ops.alloc(dev, nff2_sz, q4_mem::device);  // room for merged [2*NFF]
    d_u_        = ops.alloc(dev, nff_sz, q4_mem::device);
    d_tmp_      = ops.alloc(dev, e_sz, q4_mem::device);
    d_cpu_part_ = ops.alloc(dev, te_sz, q4_mem::device);
    cap_t_      = new_t;
    cap_e_      = new_e;
    cap_nff_    = new_nff;
}

void CpuRamExpertLane::ensure_sel_scratch_locked(q4_dev_ops &ops, int dev, size_t n_sel) {
    const size_t need = checked_mul_size(std::max<size_t>(n_sel, 1u), sizeof(int32_t), "sel_scratch");
    if (d_sel_vram_ != nullptr && buf_ops_ == &ops && buf_dev_ == dev && cap_sel_b_ >= need) {
        return;
    }
    if (d_sel_vram_ != nullptr && buf_ops_ != nullptr && buf_dev_ >= 0) {
        try { buf_ops_->release(buf_dev_, d_sel_vram_, q4_mem::device); } catch (...) {}
        d_sel_vram_ = nullptr;
        cap_sel_b_  = 0;
    }
    buf_ops_    = &ops;
    buf_dev_    = dev;
    d_sel_vram_ = ops.alloc(dev, need, q4_mem::device);
    cap_sel_b_  = need;
}

void CpuRamExpertLane::ensure_pinned_host_locked(q4_dev_ops &ops, int dev, size_t x_bytes, size_t sel_bytes) {
    if (buf_ops_ != nullptr && (buf_ops_ != &ops || buf_dev_ != dev)) {
        if (h_x_pinned_ != nullptr) {
            try { buf_ops_->release(buf_dev_, h_x_pinned_, q4_mem::host_pinned); } catch (...) {}
            h_x_pinned_ = nullptr;
        }
        if (h_acc_pinned_ != nullptr) {
            try { buf_ops_->release(buf_dev_, h_acc_pinned_, q4_mem::host_pinned); } catch (...) {}
            h_acc_pinned_ = nullptr;
        }
        if (h_sel_pinned_ != nullptr) {
            try { buf_ops_->release(buf_dev_, h_sel_pinned_, q4_mem::host_pinned); } catch (...) {}
            h_sel_pinned_ = nullptr;
        }
        cap_hx_b_   = 0;
        cap_hsel_b_ = 0;
    }
    if (x_bytes > cap_hx_b_ && x_bytes > 0u) {
        if (h_x_pinned_ != nullptr) {
            try { ops.release(dev, h_x_pinned_, q4_mem::host_pinned); } catch (...) {}
            h_x_pinned_ = nullptr;
        }
        if (h_acc_pinned_ != nullptr) {
            try { ops.release(dev, h_acc_pinned_, q4_mem::host_pinned); } catch (...) {}
            h_acc_pinned_ = nullptr;
        }
        cap_hx_b_ = 0;
        try {
            h_x_pinned_   = ops.alloc(dev, x_bytes, q4_mem::host_pinned);
            h_acc_pinned_ = ops.alloc(dev, x_bytes, q4_mem::host_pinned);
            buf_ops_      = &ops;
            buf_dev_      = dev;
            cap_hx_b_     = x_bytes;
        } catch (...) {
            if (h_x_pinned_) { try { ops.release(dev, h_x_pinned_, q4_mem::host_pinned); } catch (...) {} h_x_pinned_ = nullptr; }
            if (h_acc_pinned_) { try { ops.release(dev, h_acc_pinned_, q4_mem::host_pinned); } catch (...) {} h_acc_pinned_ = nullptr; }
            cap_hx_b_ = 0;
        }
    }
    if (sel_bytes > cap_hsel_b_ && sel_bytes > 0u) {
        if (h_sel_pinned_ != nullptr) {
            try { ops.release(dev, h_sel_pinned_, q4_mem::host_pinned); } catch (...) {}
            h_sel_pinned_ = nullptr;
            cap_hsel_b_   = 0;
        }
        try {
            h_sel_pinned_ = ops.alloc(dev, sel_bytes, q4_mem::host_pinned);
            buf_ops_      = &ops;
            buf_dev_      = dev;
            cap_hsel_b_   = sel_bytes;
        } catch (...) {
            h_sel_pinned_ = nullptr;
            cap_hsel_b_   = 0;
        }
    }
}

static bool use_hybrid_sprint_matvec(const q4::cpu::wmat_view &w) noexcept {
    switch (w.type) {
        case q4::T_Q4_0:
        case q4::T_Q8_0:
        case q4::T_MXFP4:
        case q4::T_Q4_K:
        case q4::T_Q6_K:
        case q4::T_IQ4_XS:
        case q4::T_IQ2_XXS:
        case q4::T_IQ2_XS:
        case q4::T_IQ2_S:
        case q4::T_IQ3_XXS:
        case q4::T_IQ3_S:
        case q4::T_IQ1_S:
        case q4::T_IQ1_M:
            return true;
        case q4::T_FITQ:
            return w.fq != nullptr;
        default:
            return false;
    }
}

void CpuRamExpertLane::matvec_parallel(const q4::cpu::wmat_view &w, const float *x, float *y,
                                       bool allow_parallel) const {
    const bool use_sprint = use_hybrid_sprint_matvec(w);
    auto run_slice = [&](const q4::cpu::wmat_view &v, float *dst) {
        if (use_sprint) {
            q4::cpu::hybrid_gemm(v, x, v.n_in, 1, dst, v.n_out, nullptr);
        } else {
            q4::cpu::matvec(lane_, nullptr, v, x, dst);
        }
    };
    if (!allow_parallel || !worker_pool_ || worker_pool_->size() <= 1 || w.n_out < 64) {
        run_slice(w, y);
        return;
    }
    const int blk = use_sprint ? q4::cpu::hybrid_act_block_elems(w.type) : 0;
    if (blk > 0 && (w.n_in % blk) == 0) {
        q4::cpu::HybridActPack ap;
        q4::cpu::hybrid_pack_activations(blk, x, w.n_in, 1, w.n_in, ap);
        worker_pool_->parallel_for(
            static_cast<size_t>(w.n_out),
            [&](size_t r0, size_t r1) {
                q4::cpu::wmat_view sub = w;
                sub.data               = static_cast<const uint8_t *>(w.data) + r0 * w.rb;
                sub.n_out              = static_cast<int32_t>(r1 - r0);
                q4::cpu::hybrid_gemm_prepacked(sub, ap, y + r0, sub.n_out, nullptr);
            },
            /*min_chunk=*/32u);
        return;
    }
    worker_pool_->parallel_for(
        static_cast<size_t>(w.n_out),
        [&](size_t r0, size_t r1) {
            q4::cpu::wmat_view sub = w;
            sub.data               = static_cast<const uint8_t *>(w.data) + r0 * w.rb;
            sub.n_out              = static_cast<int32_t>(r1 - r0);
            run_slice(sub, y + r0);
        },
        /*min_chunk=*/32u);
}

void CpuRamExpertLane::eval_cpu_expert_into(const ExpertPool &pool, const HybridMoEArgs &args, uint32_t eid,
                                            const float *x_row, float weight, LocalScratch &scr,
                                            float *out_row, bool parallel_rows) const {
    const int32_t E   = args.E;
    const int32_t NFF = args.NFF;
    scr.g.resize(static_cast<size_t>(args.merged_gu ? (2 * NFF) : NFF));
    scr.u.resize(static_cast<size_t>(NFF));
    scr.dn.resize(static_cast<size_t>(E));

    auto make_view = [&](uint32_t tidx, int32_t n_in, int32_t n_out) -> q4::cpu::wmat_view {
        return make_ram_wmat_view(pool, args.group, tidx, eid, n_in, n_out);
    };

    const float sg = args.h_scale_g ? args.h_scale_g[eid] : 1.0f;
    const float su = args.h_scale_u ? args.h_scale_u[eid] : 1.0f;
    const float sd = args.h_scale_d ? args.h_scale_d[eid] : 1.0f;

    if (args.act == MoEActKind::Relu2Clamped) {
        const q4::cpu::wmat_view wu = make_view(args.up_idx, E, NFF);
        matvec_parallel(wu, x_row, scr.u.data(), parallel_rows);
        const float cap     = args.gate_cap > 0.0f ? args.gate_cap : 16.0f;
        const float inv_cap = 1.0f / cap;
        for (int32_t i = 0; i < NFF; ++i) {
            const float uv = scr.u[i] * su;
            if (uv <= 0.0f) {
                scr.g[i] = 0.0f;
                continue;
            }
            const float rv = cap * std::tanh(uv * inv_cap);
            scr.g[i]       = rv * rv;
        }
    } else if (args.merged_gu) {
        const q4::cpu::wmat_view wgu = make_view(args.gate_idx, E, 2 * NFF);
        matvec_parallel(wgu, x_row, scr.g.data(), parallel_rows);
        if (args.act == MoEActKind::SwiGLU && sg == 1.0f && su == 1.0f) {
            apply_swiglu_vec(scr.g.data(), scr.g.data() + NFF, static_cast<size_t>(NFF), args.swiglu_clamp);
        } else {
            for (int32_t i = 0; i < NFF; ++i) {
                const float gv = scr.g[i] * sg;
                const float uv = scr.g[NFF + i] * su;
                if (args.act == MoEActKind::SiTU) {
                    const float gt = args.gate_cap * std::tanh(gv / args.gate_cap) * host_sigmoid(gv);
                    const float ut = args.up_cap * std::tanh(uv / args.up_cap);
                    scr.g[i]       = gt * ut;
                } else {
                    scr.g[i] = apply_swiglu_act(gv, uv, args.swiglu_clamp);
                }
            }
        }
    } else {
        const q4::cpu::wmat_view wg = make_view(args.gate_idx, E, NFF);
        const q4::cpu::wmat_view wu = make_view(args.up_idx, E, NFF);
        matvec_parallel(wg, x_row, scr.g.data(), parallel_rows);
        matvec_parallel(wu, x_row, scr.u.data(), parallel_rows);
        if (args.act == MoEActKind::SwiGLU && sg == 1.0f && su == 1.0f) {
            apply_swiglu_vec(scr.g.data(), scr.u.data(), static_cast<size_t>(NFF), args.swiglu_clamp);
        } else {
            for (int32_t i = 0; i < NFF; ++i) {
                const float gv = scr.g[i] * sg;
                const float uv = scr.u[i] * su;
                if (args.act == MoEActKind::SiTU) {
                    const float gt = args.gate_cap * std::tanh(gv / args.gate_cap) * host_sigmoid(gv);
                    const float ut = args.up_cap * std::tanh(uv / args.up_cap);
                    scr.g[i]       = gt * ut;
                } else {
                    scr.g[i] = apply_swiglu_act(gv, uv, args.swiglu_clamp);
                }
            }
        }
    }

    const q4::cpu::wmat_view wd = make_view(args.down_idx, NFF, E);
    matvec_parallel(wd, scr.g.data(), scr.dn.data(), parallel_rows);
    const float eff_w = weight * sd;
    for (int32_t e = 0; e < E; ++e) {
        out_row[e] = scr.dn[e] * eff_w;
    }
}

void CpuRamExpertLane::eval_cpu_expert_batch_into(const ExpertPool &pool, const HybridMoEArgs &args, uint32_t eid,
                                                  const float *h_x_span, int32_t t0,
                                                  const std::vector<std::pair<int32_t, float>> &tok_wt,
                                                  LocalScratch &scr, float *out_rows) const {
    const size_t  Msz = tok_wt.size();
    const int32_t E   = args.E;
    const int32_t NFF = args.NFF;
    if (Msz == 0u) return;
    if (Msz > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error("CpuRamExpertLane::eval_cpu_expert_batch_into: group size overflow");
    }
    const int64_t M = static_cast<int64_t>(Msz);
    if (M == 1) {
        const float *xr = h_x_span + static_cast<size_t>(tok_wt[0].first - t0) * static_cast<size_t>(E);
        eval_cpu_expert_into(pool, args, eid, xr, tok_wt[0].second, scr, out_rows, /*parallel_rows=*/false);
        return;
    }

    auto make_view = [&](uint32_t tidx, int32_t n_in, int32_t n_out) -> q4::cpu::wmat_view {
        return make_ram_wmat_view(pool, args.group, tidx, eid, n_in, n_out);
    };

    auto run_gemm = [&](const q4::cpu::wmat_view &w, const float *x_in, float *y_out) {
        if (use_hybrid_sprint_matvec(w)) {
            q4::cpu::hybrid_gemm(w, x_in, w.n_in, M, y_out, w.n_out, nullptr);
        } else {
            q4::cpu::matmul(lane_, nullptr, w, x_in, w.n_in, M, y_out, w.n_out);
        }
    };

    const size_t Esz   = static_cast<size_t>(E);
    const size_t NFFsz = static_cast<size_t>(NFF);
    scr.dn.resize(checked_mul_size(Msz, Esz, "eval_batch_dn"));
    for (size_t m = 0; m < Msz; ++m) {
        const float *xr = h_x_span + static_cast<size_t>(tok_wt[m].first - t0) * Esz;
        std::memcpy(scr.dn.data() + m * Esz, xr, Esz * sizeof(float));
    }

    const float sg = args.h_scale_g ? args.h_scale_g[eid] : 1.0f;
    const float su = args.h_scale_u ? args.h_scale_u[eid] : 1.0f;
    const float sd = args.h_scale_d ? args.h_scale_d[eid] : 1.0f;

    if (args.act == MoEActKind::Relu2Clamped) {
        const size_t mn = checked_mul_size(Msz, NFFsz, "eval_batch_relu2");
        scr.g.resize(mn);
        const q4::cpu::wmat_view wu = make_view(args.up_idx, E, NFF);
        run_gemm(wu, scr.dn.data(), scr.g.data());
        const float cap     = args.gate_cap > 0.0f ? args.gate_cap : 16.0f;
        const float inv_cap = 1.0f / cap;
        for (size_t i = 0; i < mn; ++i) {
            const float uv = scr.g[i] * su;
            if (uv <= 0.0f) {
                scr.g[i] = 0.0f;
                continue;
            }
            const float rv = cap * std::tanh(uv * inv_cap);
            scr.g[i]       = rv * rv;
        }
    } else if (args.merged_gu) {
        scr.u.resize(checked_mul_size(checked_mul_size(Msz, 2u, "merged_gu"), NFFsz, "merged_gu"));
        scr.g.resize(checked_mul_size(Msz, NFFsz, "merged_gu"));
        const q4::cpu::wmat_view wgu = make_view(args.gate_idx, E, 2 * NFF);
        run_gemm(wgu, scr.dn.data(), scr.u.data());
        for (size_t m = 0; m < Msz; ++m) {
            const float *row = scr.u.data() + m * 2u * NFFsz;
            float       *dst = scr.g.data() + m * NFFsz;
            if (args.act == MoEActKind::SwiGLU && sg == 1.0f && su == 1.0f) {
                std::memcpy(dst, row, NFFsz * sizeof(float));
                apply_swiglu_vec(dst, row + NFFsz, NFFsz, args.swiglu_clamp);
            } else {
                for (size_t i = 0; i < NFFsz; ++i) {
                    const float gv = row[i] * sg;
                    const float uv = row[NFFsz + i] * su;
                    if (args.act == MoEActKind::SiTU) {
                        const float gt = args.gate_cap * std::tanh(gv / args.gate_cap) * host_sigmoid(gv);
                        const float ut = args.up_cap * std::tanh(uv / args.up_cap);
                        dst[i]         = gt * ut;
                    } else {
                        dst[i] = apply_swiglu_act(gv, uv, args.swiglu_clamp);
                    }
                }
            }
        }
    } else {
        scr.g.resize(checked_mul_size(Msz, NFFsz, "split_gu"));
        scr.u.resize(checked_mul_size(Msz, NFFsz, "split_gu"));
        const q4::cpu::wmat_view wg = make_view(args.gate_idx, E, NFF);
        const q4::cpu::wmat_view wu = make_view(args.up_idx, E, NFF);
        const int g_blk = q4::cpu::hybrid_act_block_elems(wg.type);
        const int u_blk = q4::cpu::hybrid_act_block_elems(wu.type);
        if (g_blk > 0 && g_blk == u_blk && (E % g_blk) == 0) {
            q4::cpu::HybridActPack ap;
            q4::cpu::hybrid_pack_activations(g_blk, scr.dn.data(), E, M, E, ap);
            q4::cpu::hybrid_gemm_prepacked(wg, ap, scr.g.data(), NFF, nullptr);
            q4::cpu::hybrid_gemm_prepacked(wu, ap, scr.u.data(), NFF, nullptr);
        } else {
            run_gemm(wg, scr.dn.data(), scr.g.data());
            run_gemm(wu, scr.dn.data(), scr.u.data());
        }
        const size_t mn = checked_mul_size(Msz, NFFsz, "split_gu_act");
        if (args.act == MoEActKind::SwiGLU && sg == 1.0f && su == 1.0f) {
            apply_swiglu_vec(scr.g.data(), scr.u.data(), mn, args.swiglu_clamp);
        } else {
            for (size_t i = 0; i < mn; ++i) {
                const float gv = scr.g[i] * sg;
                const float uv = scr.u[i] * su;
                if (args.act == MoEActKind::SiTU) {
                    const float gt = args.gate_cap * std::tanh(gv / args.gate_cap) * host_sigmoid(gv);
                    const float ut = args.up_cap * std::tanh(uv / args.up_cap);
                    scr.g[i]       = gt * ut;
                } else {
                    scr.g[i] = apply_swiglu_act(gv, uv, args.swiglu_clamp);
                }
            }
        }
    }

    const q4::cpu::wmat_view wd = make_view(args.down_idx, NFF, E);
    run_gemm(wd, scr.g.data(), out_rows);
    for (size_t m = 0; m < Msz; ++m) {
        const float eff_w = tok_wt[m].second * sd;
        float       *row  = out_rows + m * Esz;
        for (size_t e = 0; e < Esz; ++e) {
            row[e] *= eff_w;
        }
    }
}

uint64_t CpuRamExpertLane::eval_cpu_experts_host(const ExpertPool &pool, const HybridMoEArgs &args,
                                                 const float *h_x, float *h_out) {
    if (args.T <= 0 || args.E <= 0 || args.NFF <= 0 || args.k_used <= 0 || !h_x || !h_out || !args.h_sel || !args.h_wts) {
        throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: invalid args");
    }
    if (args.merged_gu && args.NFF > std::numeric_limits<int32_t>::max() / 2) {
        throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: merged NFF overflow");
    }
    if (args.group >= pool.policy().group_count()) {
        throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: group index out of range");
    }
    const uint32_t n_expert = pool.policy().group(args.group).n_expert;
    if (n_expert == 0u) {
        throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: empty expert group");
    }
    auto preflight_host_spec = [&](uint32_t tidx, int32_t exp_in, int32_t exp_out) {
        const auto &sp = pool.tensor_spec(args.group, tidx);
        if (sp.row_bytes == 0u || sp.n_in != exp_in || sp.n_out != exp_out) {
            throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: tensor spec dimension mismatch");
        }
        const size_t need_bytes =
            checked_mul_size(static_cast<size_t>(exp_out), static_cast<size_t>(sp.row_bytes), "preflight_host_spec");
        if (sp.slice_bytes > 0u && need_bytes > static_cast<size_t>(sp.slice_bytes)) {
            throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: tensor slice bounds exceeded");
        }
    };
    if (args.act == MoEActKind::Relu2Clamped) {
        preflight_host_spec(args.up_idx, args.E, args.NFF);
    } else if (args.merged_gu) {
        preflight_host_spec(args.gate_idx, args.E, 2 * args.NFF);
    } else {
        preflight_host_spec(args.gate_idx, args.E, args.NFF);
        preflight_host_spec(args.up_idx, args.E, args.NFF);
    }
    preflight_host_spec(args.down_idx, args.NFF, args.E);
    struct SlotRef {
        int32_t  t;
        uint32_t eid;
        float    wt;
    };
    const size_t max_slots =
        checked_mul_size(static_cast<size_t>(args.T), static_cast<size_t>(args.k_used), "eval_cpu_experts_host");
    std::vector<SlotRef> cpu_slots;
    if (pool.is_quarantined()) {
        throw std::runtime_error("CpuRamExpertLane::eval_cpu_experts_host: expert pool quarantined after failed drain");
    }
    cpu_slots.reserve(max_slots);
    for (int32_t t = 0; t < args.T; ++t) {
        for (int32_t k = 0; k < args.k_used; ++k) {
            const size_t  sidx = static_cast<size_t>(t) * static_cast<size_t>(args.k_used) + static_cast<size_t>(k);
            const int32_t raw  = args.h_sel[sidx];
            if (args.allow_masked_sel && raw == -1) {
                continue;
            }
            if (raw < 0 || static_cast<uint32_t>(raw) >= n_expert) {
                throw std::invalid_argument("CpuRamExpertLane::eval_cpu_experts_host: expert id out of range");
            }
            const uint32_t eid = static_cast<uint32_t>(raw);
            const float    wt  = args.h_wts[sidx];
            if (pool.is_ram_resident(args.group, eid)) {
                cpu_slots.push_back(SlotRef{t, eid, wt});
            }
        }
    }
    if (cpu_slots.empty()) return 0;

    const size_t n_slots = cpu_slots.size();
    const size_t E       = static_cast<size_t>(args.E);
    std::vector<float> partials(checked_mul_size(n_slots, E, "eval_cpu_experts_host_partials"), 0.0f);

    if (n_slots == 1u || !worker_pool_ || worker_pool_->size() <= 1) {
        LocalScratch scr;
        for (size_t i = 0; i < n_slots; ++i) {
            const auto &sr  = cpu_slots[i];
            const float *xr = h_x + static_cast<size_t>(sr.t) * E;
            eval_cpu_expert_into(pool, args, sr.eid, xr, sr.wt, scr, partials.data() + i * E,
                                 /*parallel_rows=*/(n_slots == 1u));
        }
    } else {
        // Evaluate all RAM experts concurrently across #2113 ExpertWorkerPool, writing into
        // disjoint per-slot partials so deterministic reduction order guarantees bit-exact parity.
        worker_pool_->parallel_for(
            n_slots,
            [&](size_t s0, size_t s1) {
                LocalScratch scr;
                for (size_t i = s0; i < s1; ++i) {
                    const auto &sr  = cpu_slots[i];
                    const float *xr = h_x + static_cast<size_t>(sr.t) * E;
                    eval_cpu_expert_into(pool, args, sr.eid, xr, sr.wt, scr, partials.data() + i * E,
                                         /*parallel_rows=*/false);
                }
            },
            /*min_chunk=*/1u);
    }

    // Deterministic slot-order reduction into h_out.
    for (size_t i = 0; i < n_slots; ++i) {
        float       *dst = h_out + static_cast<size_t>(cpu_slots[i].t) * E;
        const float *src = partials.data() + i * E;
        for (size_t e = 0; e < E; ++e) {
            dst[e] += src[e];
        }
    }
    cpu_expert_evals_.fetch_add(n_slots, std::memory_order_relaxed);
    return n_slots;
}

void CpuRamExpertLane::execute(q4_dev_ops &ops, const q4_launch &launch, ExpertPool &pool, const HybridMoEArgs &args) {
    if (args.T <= 0 || args.E <= 0 || args.NFF <= 0 || args.k_used <= 0 || !args.d_x || !args.d_out || !args.h_sel ||
        !args.h_wts) {
        throw std::invalid_argument("CpuRamExpertLane::execute: invalid shape or null buffer");
    }
    if (args.merged_gu && args.NFF > std::numeric_limits<int32_t>::max() / 2) {
        throw std::invalid_argument("CpuRamExpertLane::execute: merged NFF overflow");
    }
    if (args.act == MoEActKind::SiTU) {
        if (!std::isfinite(args.gate_cap) || args.gate_cap <= 0.0f || !std::isfinite(args.up_cap) || args.up_cap <= 0.0f) {
            throw std::invalid_argument("CpuRamExpertLane::execute: invalid SiTU caps");
        }
    } else if (args.act == MoEActKind::Relu2Clamped) {
        if (!std::isfinite(args.gate_cap)) {
            throw std::invalid_argument("CpuRamExpertLane::execute: non-finite Relu2Clamped cap");
        }
    } else {
        if (!std::isfinite(args.swiglu_clamp) || args.swiglu_clamp < 0.0f) {
            throw std::invalid_argument("CpuRamExpertLane::execute: invalid SwiGLU clamp");
        }
    }
    if (args.group >= pool.policy().group_count()) {
        throw std::invalid_argument("CpuRamExpertLane::execute: group index out of range");
    }
    const uint32_t n_expert = pool.policy().group(args.group).n_expert;
    if (n_expert == 0u) {
        throw std::invalid_argument("CpuRamExpertLane::execute: empty expert group");
    }
    pool.assert_not_quarantined(static_cast<int32_t>(args.group));

    const int32_t T      = args.T;
    const int32_t E      = args.E;
    const int32_t NFF    = args.NFF;
    const int32_t k_used = args.k_used;
    const size_t  n_sel  = checked_mul_size(static_cast<size_t>(T), static_cast<size_t>(k_used), "execute_n_sel");
    const size_t  Esz    = static_cast<size_t>(E);
    const size_t  NFFsz_pre = static_cast<size_t>(NFF);
    const size_t  te_n   = checked_mul_size(static_cast<size_t>(T), Esz, "execute_te_n");
    const size_t  te_b   = checked_mul_size(te_n, sizeof(float), "execute_te_b");
    // P1.3: Check ALL scratch, staging, and intermediate byte sizes BEFORE disk staging or GPU queue submission.
    (void)checked_mul_size(n_sel, sizeof(int32_t), "execute_sel_bytes_pre");
    (void)checked_mul_size(checked_mul_size(n_sel, Esz, "execute_partials_pre"), sizeof(float), "execute_partials_b_pre");
    const size_t gate_pre = checked_mul_size(n_sel, NFFsz_pre, "execute_gate_pre");
    const size_t up_mult_pre = (args.merged_gu && args.act != MoEActKind::Relu2Clamped) ? 2u : 1u;
    (void)checked_mul_size(checked_mul_size(gate_pre, up_mult_pre, "execute_up_pre"), sizeof(float), "execute_up_b_pre");
    (void)checked_mul_size(checked_mul_size(NFFsz_pre, 2u, "execute_nff2_pre"), sizeof(float), "execute_nff2_b_pre");

    // Preflight all expert IDs (both lower AND upper bounds, covering integrated and discrete devices),
    // routing weights, scales, and tensor specs BEFORE staging or queueing ANY GPU work.
    for (size_t i = 0; i < n_sel; ++i) {
        const int32_t raw = args.h_sel[i];
        if (!std::isfinite(args.h_wts[i])) {
            throw std::invalid_argument("CpuRamExpertLane::execute: non-finite routing weight");
        }
        if (args.allow_masked_sel && raw == -1) {
            continue;
        }
        if (raw < 0 || static_cast<uint32_t>(raw) >= n_expert) {
            throw std::invalid_argument("CpuRamExpertLane::execute: expert id out of range");
        }
        const uint32_t eid = static_cast<uint32_t>(raw);
        if (args.h_scale_g && !std::isfinite(args.h_scale_g[eid])) {
            throw std::invalid_argument("CpuRamExpertLane::execute: non-finite gate scale");
        }
        if (args.h_scale_u && !std::isfinite(args.h_scale_u[eid])) {
            throw std::invalid_argument("CpuRamExpertLane::execute: non-finite up scale");
        }
        if (args.h_scale_d && !std::isfinite(args.h_scale_d[eid])) {
            throw std::invalid_argument("CpuRamExpertLane::execute: non-finite down scale");
        }
    }
    auto preflight_tensor_spec = [&](uint32_t tidx, int32_t exp_in, int32_t exp_out) {
        const auto &sp = pool.tensor_spec(args.group, tidx);
        if (sp.row_bytes == 0u || sp.n_in != exp_in || sp.n_out != exp_out) {
            throw std::invalid_argument("CpuRamExpertLane::execute: tensor spec dimension mismatch");
        }
        const size_t need_bytes =
            checked_mul_size(static_cast<size_t>(exp_out), static_cast<size_t>(sp.row_bytes), "preflight_tensor_spec");
        if (sp.slice_bytes > 0u && need_bytes > static_cast<size_t>(sp.slice_bytes)) {
            throw std::invalid_argument("CpuRamExpertLane::execute: tensor slice bounds exceeded");
        }
    };
    if (args.act == MoEActKind::Relu2Clamped) {
        preflight_tensor_spec(args.up_idx, E, NFF);
    } else if (args.merged_gu) {
        preflight_tensor_spec(args.gate_idx, E, 2 * NFF);
    } else {
        preflight_tensor_spec(args.gate_idx, E, NFF);
        preflight_tensor_spec(args.up_idx, E, NFF);
    }
    preflight_tensor_spec(args.down_idx, NFF, E);

    std::lock_guard<std::mutex> lk(gpu_exec_mtx_);

    // P1.6: Withhold scratch reuse if a prior recovery drain failed until a recovery sync succeeds.
    if (pending_dirty_) {
        if (pending_ops_ && has_pending_gpu_) {
            try {
                pending_ops_->sync(pending_launch_);
                pending_dirty_      = false;
                has_pending_gpu_    = false;
                h_pinned_in_flight_ = false;
                pending_ops_        = nullptr;
            } catch (...) {
                throw std::runtime_error("CpuRamExpertLane::execute: GPU scratch withheld after failed recovery drain");
            }
        } else {
            throw std::runtime_error("CpuRamExpertLane::execute: GPU scratch withheld after failed recovery drain");
        }
    }

    // P1.6: Wait on previous queue before switching queues, devices, or ops handles.
    if (has_pending_gpu_ &&
        (pending_ops_ != &ops || pending_launch_.dev != launch.dev || pending_launch_.queue != launch.queue)) {
        try {
            pending_ops_->sync(pending_launch_);
            has_pending_gpu_    = false;
            h_pinned_in_flight_ = false;
            pending_ops_        = nullptr;
        } catch (...) {
            pending_dirty_ = true;
            throw;
        }
    }

    // F1.1: Partition CPU vs GPU experts FIRST, then prepare disk/ring staging ONLY for
    // experts the GPU will actually consume (so all-CPU selections never fail trying to
    // allocate a 32-expert VRAM ring when VRAM is tight!).
    struct SlotRef {
        int32_t  t;
        uint32_t eid;
        float    wt;
    };
    std::vector<SlotRef> gpu_slots;
    std::vector<SlotRef> cpu_slots;
    gpu_slots.reserve(n_sel);
    cpu_slots.reserve(n_sel);

    const bool     use_cpu_lane = pool.discrete_device();
    uint8_t        cpu_mask_stack[128];
    std::vector<uint8_t> cpu_mask_heap;
    uint8_t       *cpu_mask = cpu_mask_stack;
    if (n_sel > sizeof(cpu_mask_stack)) {
        cpu_mask_heap.resize(n_sel);
        cpu_mask = cpu_mask_heap.data();
    }
    uint64_t       step_vram_hits = 0u;
    uint64_t       step_ram_hits  = 0u;
    uint64_t       step_disk_hits = 0u;
    pool.classify_selection(args.group, args.h_sel, n_sel, cpu_mask,
                            step_vram_hits, step_ram_hits, step_disk_hits);
    int32_t        cpu_t0       = T;
    int32_t        cpu_t1       = 0;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < k_used; ++k) {
            const size_t  sidx = static_cast<size_t>(t) * static_cast<size_t>(k_used) + static_cast<size_t>(k);
            const int32_t raw  = args.h_sel[sidx];
            if (args.allow_masked_sel && raw == -1) {
                continue;
            }
            const uint32_t eid  = static_cast<uint32_t>(raw);
            const float    wt   = args.h_wts[sidx];
            if (use_cpu_lane && cpu_mask[sidx] != 0u) {
                cpu_slots.push_back(SlotRef{t, eid, wt});
                if (t < cpu_t0) cpu_t0 = t;
                if (t + 1 > cpu_t1) cpu_t1 = t + 1;
            } else {
                gpu_slots.push_back(SlotRef{t, eid, wt});
            }
        }
    }

    // Preflight GPU descriptors (generic path) and grouped CPU RAM views BEFORE disk staging or queueing GPU work.
    if (!gpu_slots.empty() && !args.gpu_vram_batch_fn) {
        auto preflight_wdesc = [&](uint32_t tidx) {
            const auto &wd = pool.wdesc(args.group, tidx);
            if (wd.data == nullptr && wd.experts == nullptr) {
                throw std::runtime_error("CpuRamExpertLane::execute: null GPU expert descriptor");
            }
        };
        if (args.act == MoEActKind::Relu2Clamped) {
            preflight_wdesc(args.up_idx);
        } else if (args.merged_gu) {
            preflight_wdesc(args.gate_idx);
        } else {
            preflight_wdesc(args.gate_idx);
            preflight_wdesc(args.up_idx);
        }
        preflight_wdesc(args.down_idx);
    }

    struct CpuExpertGroup {
        uint32_t                                eid = 0;
        std::vector<std::pair<int32_t, float>>  tok_wt;
        size_t                                  row_off = 0;
    };
    std::vector<CpuExpertGroup> groups;
    size_t                      total_rows = 0;
    if (!cpu_slots.empty()) {
        groups.reserve(cpu_slots.size());
        std::vector<size_t> order(cpu_slots.size());
        for (size_t i = 0; i < cpu_slots.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return cpu_slots[a].eid < cpu_slots[b].eid;
        });
        for (size_t idx : order) {
            const auto &sr = cpu_slots[idx];
            if (groups.empty() || groups.back().eid != sr.eid) {
                CpuExpertGroup g;
                g.eid = sr.eid;
                groups.push_back(std::move(g));
            }
            groups.back().tok_wt.emplace_back(sr.t, sr.wt);
        }
        for (auto &g : groups) {
            g.row_off = total_rows;
            total_rows += g.tok_wt.size();
            if (args.act == MoEActKind::Relu2Clamped) {
                (void)make_ram_wmat_view(pool, args.group, args.up_idx, g.eid, E, NFF);
            } else if (args.merged_gu) {
                (void)make_ram_wmat_view(pool, args.group, args.gate_idx, g.eid, E, 2 * NFF);
            } else {
                (void)make_ram_wmat_view(pool, args.group, args.gate_idx, g.eid, E, NFF);
                (void)make_ram_wmat_view(pool, args.group, args.up_idx, g.eid, E, NFF);
            }
            (void)make_ram_wmat_view(pool, args.group, args.down_idx, g.eid, NFF, E);
        }
    }

    if (!gpu_slots.empty() && !pool.all_gpu_accessible(args.group)) {
        std::vector<int32_t> gpu_eids;
        gpu_eids.reserve(gpu_slots.size());
        for (const auto &sr : gpu_slots) {
            gpu_eids.push_back(static_cast<int32_t>(sr.eid));
        }
        pool.prepare_disk_experts(ops, launch, args.group, gpu_eids.data(), gpu_eids.size());
    }

    total_steps_.fetch_add(1, std::memory_order_relaxed);
    auto launch_generic_gpu_vram = [&]() {
        if (gpu_slots.empty()) return;
        ensure_gpu_scratch_locked(ops, launch.dev, T, E, NFF);
        float *d_g   = static_cast<float *>(d_g_);
        float *d_u   = static_cast<float *>(d_u_);
        float *d_tmp = static_cast<float *>(d_tmp_);

        auto gpu_eval_expert = [&](uint32_t tidx, uint32_t eid, const float *x_in, float *y_out, int32_t n_in,
                                   int32_t n_out, int32_t epi, float alpha) {
            const auto &wd = pool.wdesc(args.group, tidx);
            q4a_mm m{};
            if (wd.data != nullptr) {
                m.w               = wd;
                m.w.data          = wd.data + static_cast<uint64_t>(eid) * wd.expert_stride;
                m.w.experts       = nullptr;
                m.w.expert_stride = 0;
            } else {
                m.w               = wd;
                m.w.data          = nullptr;
                m.w.experts       = wd.experts + eid;
                m.w.expert_stride = 0;
            }
            m.w.n_in  = n_in;
            m.w.n_out = n_out;
            m.x       = x_in;
            m.ldx     = n_in;
            m.y       = y_out;
            m.ldy     = n_out;
            m.T       = 1;
            m.epi     = epi;
            m.alpha   = alpha;
            ops.mm(launch, m);
        };

        auto gpu_scale_vec = [&](float *buf, int32_t n, float sc) {
            if (sc == 1.0f) return;
            q4a_elem es{};
            es.op    = q4_elem_scale;
            es.a     = buf;
            es.lda   = n;
            es.y     = buf;
            es.ldy   = n;
            es.rows  = 1;
            es.n     = n;
            es.alpha = sc;
            ops.elem(launch, es);
        };

        for (const auto &sr : gpu_slots) {
            const float *xt = args.d_x + static_cast<size_t>(sr.t) * Esz;
            float       *yt = args.d_out + static_cast<size_t>(sr.t) * Esz;
            const float  sg = args.h_scale_g ? args.h_scale_g[sr.eid] : 1.0f;
            const float  su = args.h_scale_u ? args.h_scale_u[sr.eid] : 1.0f;
            const float  sd = args.h_scale_d ? args.h_scale_d[sr.eid] : 1.0f;

            if (args.act == MoEActKind::Relu2Clamped) {
                gpu_eval_expert(args.up_idx, sr.eid, xt, d_u, E, NFF,
                                su != 1.0f ? q4_epi_scale : q4_epi_none, su);
                const float cap = args.gate_cap > 0.0f ? args.gate_cap : 16.0f;
                bool gpu_act_ok = false;
                try {
                    q4a_nc sq{};
                    sq.op          = q4_nc_sq_relu_clamp;
                    sq.T           = 1;
                    sq.E           = NFF;
                    sq.clamp_scale = cap;
                    sq.x           = d_u;
                    sq.out         = d_g;
                    ops.nc_ext(launch, sq);
                    gpu_act_ok = true;
                } catch (...) {
                    gpu_act_ok = false;
                }
                if (!gpu_act_ok) {
                    std::vector<float> hu(static_cast<size_t>(NFF));
                    ops.copy(launch, hu.data(), d_u, static_cast<size_t>(NFF) * sizeof(float));
                    ops.sync(launch);
                    const float inv_cap = 1.0f / cap;
                    for (int32_t i = 0; i < NFF; ++i) {
                        const float tv = cap * std::tanh(hu[i] * inv_cap);
                        const float rv = tv > 0.0f ? tv : 0.0f;
                        hu[i]          = rv * rv;
                    }
                    ops.copy(launch, d_g, hu.data(), static_cast<size_t>(NFF) * sizeof(float));
                    ops.sync(launch);
                }
            } else {
                if (args.merged_gu) {
                    gpu_eval_expert(args.gate_idx, sr.eid, xt, d_g, E, 2 * NFF, q4_epi_none, 1.0f);
                    gpu_scale_vec(d_g, NFF, sg);
                    gpu_scale_vec(d_g + NFF, NFF, su);
                } else {
                    gpu_eval_expert(args.gate_idx, sr.eid, xt, d_g, E, NFF,
                                    sg != 1.0f ? q4_epi_scale : q4_epi_none, sg);
                    gpu_eval_expert(args.up_idx, sr.eid, xt, d_u, E, NFF,
                                    su != 1.0f ? q4_epi_scale : q4_epi_none, su);
                }
                const float *up_ptr = args.merged_gu ? (d_g + NFF) : d_u;
                if (args.act == MoEActKind::SwiGLU && args.swiglu_clamp <= 0.0f) {
                    q4a_elem sw{};
                    sw.op   = q4_elem_swiglu;
                    sw.a    = d_g;
                    sw.lda  = NFF;
                    sw.b    = up_ptr;
                    sw.ldb  = NFF;
                    sw.y    = d_g;
                    sw.ldy  = NFF;
                    sw.rows = 1;
                    sw.n    = NFF;
                    ops.elem(launch, sw);
                } else {
                    bool gpu_act_ok = false;
                    try {
                        if (args.act == MoEActKind::SiTU) {
                            q4a_ik2 sa{};
                            sa.op       = q4_ik2_exl3_situ_act;
                            sa.T        = 1;
                            sa.n_ff     = NFF;
                            sa.gate_cap = args.gate_cap;
                            sa.up_cap   = args.up_cap;
                            sa.x        = d_g;
                            sa.y_in     = up_ptr;
                            sa.out      = d_g;
                            ops.ik2_ext(launch, sa);
                            gpu_act_ok = true;
                        } else {
                            q4a_glm53 sw{};
                            sw.op          = q4_glm53_swiglu_clamp;
                            sw.T           = 1;
                            sw.E           = NFF;
                            sw.clamp_limit = args.swiglu_clamp;
                            sw.x           = d_g;
                            sw.x2          = up_ptr;
                            sw.out         = d_g;
                            ops.glm53_ext(launch, sw);
                            gpu_act_ok = true;
                        }
                    } catch (...) {
                        gpu_act_ok = false;
                    }
                    if (!gpu_act_ok) {
                        std::vector<float> hg(static_cast<size_t>(NFF)), hu(static_cast<size_t>(NFF));
                        ops.copy(launch, hg.data(), d_g, static_cast<size_t>(NFF) * sizeof(float));
                        ops.copy(launch, hu.data(), up_ptr, static_cast<size_t>(NFF) * sizeof(float));
                        ops.sync(launch);
                        for (int32_t i = 0; i < NFF; ++i) {
                            if (args.act == MoEActKind::SiTU) {
                                hg[i] = (args.gate_cap * std::tanh(hg[i] / args.gate_cap) * host_sigmoid(hg[i])) *
                                        (args.up_cap * std::tanh(hu[i] / args.up_cap));
                            } else {
                                hg[i] = apply_swiglu_act(hg[i], hu[i], args.swiglu_clamp);
                            }
                        }
                        ops.copy(launch, d_g, hg.data(), static_cast<size_t>(NFF) * sizeof(float));
                        ops.sync(launch);
                    }
                }
            }

            gpu_eval_expert(args.down_idx, sr.eid, d_g, d_tmp, NFF, E, q4_epi_scale, sr.wt * sd);

            q4a_elem add{};
            add.op   = q4_elem_add;
            add.a    = yt;
            add.lda  = E;
            add.b    = d_tmp;
            add.ldb  = E;
            add.y    = yt;
            add.ldy  = E;
            add.rows = 1;
            add.n    = E;
            ops.elem(launch, add);
        }
    };

    gpu_expert_evals_.fetch_add(gpu_slots.size(), std::memory_order_relaxed);

    // P1.6: Unified queue ownership & exception-unwind drain tracking covering BOTH the
    // all-device fast path and the hybrid path (armed BEFORE the first pinned input copy).
    // Pending queue state is tracked independently of buffer ownership (buf_ops_ / buf_dev_).
    bool gpu_work_armed = false;
    struct GpuQueueDrainGuard {
        CpuRamExpertLane *self;
        q4_dev_ops       *ops;
        q4_launch         launch;
        bool             *armed;
        ~GpuQueueDrainGuard() noexcept {
            if (*armed) {
                self->pending_ops_     = ops;
                self->pending_launch_  = launch;
                self->has_pending_gpu_ = true;
                try {
                    ops->sync(launch);
                    self->has_pending_gpu_    = false;
                    self->h_pinned_in_flight_ = false;
                    self->pending_dirty_      = false;
                    self->pending_ops_        = nullptr;
                } catch (...) {
                    self->pending_dirty_ = true;
                }
            }
        }
    } gpu_drain_guard{this, &ops, launch, &gpu_work_armed};

    // Fast path: 100% of routed slots for this step are in VRAM! Zero d_x D2H, zero CPU work, zero sync!
    if (cpu_slots.empty()) {
        gpu_only_steps_.fetch_add(1, std::memory_order_relaxed);
        if (!args.gpu_vram_batch_fn && !gpu_slots.empty() && has_pending_gpu_ &&
            (buf_ops_ != &ops || buf_dev_ != launch.dev || T > cap_t_ || E > cap_e_ || NFF > cap_nff_)) {
            try {
                pending_ops_->sync(pending_launch_);
                has_pending_gpu_    = false;
                h_pinned_in_flight_ = false;
                pending_ops_        = nullptr;
            } catch (...) {
                pending_dirty_ = true;
                throw;
            }
        }
        gpu_work_armed = true;
        if (gpu_slots.empty()) {
            if (args.d_shared_add != nullptr) {
                ops.copy(launch, args.d_out, args.d_shared_add, te_b);
            } else {
                ops.fill(launch, args.d_out, 0, te_b);
            }
        } else if (args.gpu_vram_batch_fn) {
            if (!args.gpu_vram_inits_out) {
                if (args.d_shared_add != nullptr) {
                    ops.copy(launch, args.d_out, args.d_shared_add, te_b);
                } else {
                    ops.fill(launch, args.d_out, 0, te_b);
                }
            }
            args.gpu_vram_batch_fn(nullptr);
        } else {
            if (args.d_shared_add != nullptr) {
                ops.copy(launch, args.d_out, args.d_shared_add, te_b);
            } else {
                ops.fill(launch, args.d_out, 0, te_b);
            }
            launch_generic_gpu_vram();
        }
        if (args.allow_rebalance) {
            const uint32_t sw = pool.note_and_rebalance(ops, launch, args.group, args.h_sel, n_sel, args.max_swaps,
                                                        args.min_lead);
            promotions_.fetch_add(sw, std::memory_order_relaxed);
        } else {
            pool.record_lookup_summary(step_vram_hits, step_ram_hits, step_disk_hits);
        }
        // Normal async exit: record active queue ownership without disturbing buffer ownership.
        pending_ops_     = &ops;
        pending_launch_  = launch;
        has_pending_gpu_ = true;
        gpu_work_armed   = false;
        return;
    }

    // Hybrid path: overlap batched GPU VRAM experts (zero host syncs) with grouped CPU SIMD RAM experts.
    hybrid_steps_.fetch_add(1, std::memory_order_relaxed);
    const int32_t span_t = cpu_t1 - cpu_t0;
    const size_t  span_n = checked_mul_size(static_cast<size_t>(span_t), Esz, "execute_span_n");
    const size_t  span_b = checked_mul_size(span_n, sizeof(float), "execute_span_b");

    const bool need_masked_sel =
        static_cast<bool>(args.gpu_vram_batch_fn) && args.gpu_needs_masked_sel_prefill && (T > 8) && !gpu_slots.empty();
    const size_t sel_bytes = need_masked_sel ? checked_mul_size(n_sel, sizeof(int32_t), "execute_sel_bytes") : 0u;
    const bool need_grow_scratch =
        (buf_ops_ != &ops || buf_dev_ != launch.dev || span_t > cap_t_ || E > cap_e_ || NFF > cap_nff_ ||
         span_b > cap_hx_b_ || sel_bytes > cap_hsel_b_ || (need_masked_sel && sel_bytes > cap_sel_b_));
    if (need_grow_scratch) {
        if (has_pending_gpu_) {
            try {
                pending_ops_->sync(pending_launch_);
                has_pending_gpu_    = false;
                h_pinned_in_flight_ = false;
                pending_ops_        = nullptr;
            } catch (...) {
                pending_dirty_ = true;
                throw;
            }
        }
        if (buf_ops_ == &ops && buf_dev_ == launch.dev) {
            ops.sync(launch);
            h_pinned_in_flight_ = false;
        }
    }
    ensure_gpu_scratch_locked(ops, launch.dev, span_t, E, NFF);
    ensure_pinned_host_locked(ops, launch.dev, span_b, sel_bytes);

    std::vector<float> h_x_vec;
    std::vector<float> h_acc_vec;
    float             *h_x_ptr   = nullptr;
    float             *h_acc_ptr = nullptr;
    if (h_x_pinned_ != nullptr && h_acc_pinned_ != nullptr && cap_hx_b_ >= span_b) {
        h_x_ptr   = static_cast<float *>(h_x_pinned_);
        h_acc_ptr = static_cast<float *>(h_acc_pinned_);
    } else {
        h_x_vec.resize(span_n);
        h_acc_vec.resize(span_n);
        h_x_ptr   = h_x_vec.data();
        h_acc_ptr = h_acc_vec.data();
    }

    // Arm queue ownership/drain tracking BEFORE the first pinned input copy so any failure
    // during D2H, VRAM launch, CPU eval, or H2D upload drains `launch` before scratch reuse.
    gpu_work_armed = true;

    const float *h_x_in = nullptr;
    if (args.h_x_pre != nullptr) {
        // Caller already copied/synced host input [T, E]; only drain if persistent pinned buffers
        // (h_acc_pinned_ / h_sel_pinned_) from a prior async exit could still be in flight.
        if (h_pinned_in_flight_ && has_pending_gpu_ && pending_ops_ != nullptr) {
            pending_ops_->sync(pending_launch_);
            has_pending_gpu_    = false;
            h_pinned_in_flight_ = false;
            pending_ops_        = nullptr;
        }
        h_x_in = args.h_x_pre + static_cast<size_t>(cpu_t0) * Esz;
    } else {
        // Single batched D2H of only the token rows [cpu_t0, cpu_t1) needed by RAM experts.
        ops.copy(launch, h_x_ptr, args.d_x + static_cast<size_t>(cpu_t0) * Esz, span_b);
        ops.sync(launch);
        has_pending_gpu_    = false;
        h_pinned_in_flight_ = false;
        pending_ops_        = nullptr;
        h_x_in              = h_x_ptr;
    }

    // Enqueue ALL GPU VRAM-resident experts asynchronously on `launch` (zero host syncs!).
    if (gpu_slots.empty()) {
        if (args.d_shared_add != nullptr) {
            ops.copy(launch, args.d_out, args.d_shared_add, te_b);
        } else {
            ops.fill(launch, args.d_out, 0, te_b);
        }
    } else if (args.gpu_vram_batch_fn) {
        int32_t *d_sel_masked = nullptr;
        if (need_masked_sel) {
            ensure_sel_scratch_locked(ops, launch.dev, n_sel);
            std::vector<int32_t> h_sel_vec;
            int32_t             *h_sel_ptr = nullptr;
            if (h_sel_pinned_ != nullptr && cap_hsel_b_ >= sel_bytes) {
                h_sel_ptr = static_cast<int32_t *>(h_sel_pinned_);
            } else {
                h_sel_vec.resize(n_sel);
                h_sel_ptr = h_sel_vec.data();
            }
            for (size_t i = 0; i < n_sel; ++i) {
                h_sel_ptr[i] = (use_cpu_lane && cpu_mask[i] != 0u) ? -1 : args.h_sel[i];
            }
            ops.copy(launch, d_sel_vram_, h_sel_ptr, sel_bytes);
            if (h_sel_pinned_ == nullptr) {
                ops.sync(launch);
            }
            d_sel_masked = static_cast<int32_t *>(d_sel_vram_);
        }
        if (!args.gpu_vram_inits_out) {
            if (args.d_shared_add != nullptr) {
                ops.copy(launch, args.d_out, args.d_shared_add, te_b);
            } else {
                ops.fill(launch, args.d_out, 0, te_b);
            }
        }
        args.gpu_vram_batch_fn(d_sel_masked);
    } else {
        if (args.d_shared_add != nullptr) {
            ops.copy(launch, args.d_out, args.d_shared_add, te_b);
        } else {
            ops.fill(launch, args.d_out, 0, te_b);
        }
        launch_generic_gpu_vram();
    }

    const size_t partials_need = checked_mul_size(total_rows, Esz, "execute_partials");
    if (cpu_partials_.size() < partials_need) {
        cpu_partials_.resize(partials_need);
    }
    float       *partials_ptr = cpu_partials_.data();
    const size_t n_groups     = groups.size();
    const size_t nw           = (worker_pool_ && worker_pool_->size() > 1) ? static_cast<size_t>(worker_pool_->size()) : 1u;

    if (nw > 1u && n_groups < nw) {
        row_parallel_steps_.fetch_add(1, std::memory_order_relaxed);
        // Two-wave NUMA-aware row-parallel AVX-512 dispatch across ALL physical cores when fewer than nw
        // experts spill (T=1 decode & T=2..8 verify). Eliminates 3*n_groups sequential barriers!
        const size_t NFFsz = static_cast<size_t>(NFF);
        const size_t gate_need = checked_mul_size(total_rows, NFFsz, "execute_gate_buf");
        const size_t up_mult   = (args.merged_gu && args.act != MoEActKind::Relu2Clamped) ? 2u : 1u;
        const size_t up_need   = checked_mul_size(gate_need, up_mult, "execute_up_buf");
        if (cpu_x_pack_.size() < partials_need) cpu_x_pack_.resize(partials_need);
        if (cpu_gate_buf_.size() < gate_need) cpu_gate_buf_.resize(gate_need);
        if (cpu_up_buf_.size() < up_need) cpu_up_buf_.resize(up_need);

        for (size_t gi = 0; gi < n_groups; ++gi) {
            const auto &g = groups[gi];
            for (size_t m = 0; m < g.tok_wt.size(); ++m) {
                const float *xr = h_x_in + static_cast<size_t>(g.tok_wt[m].first - cpu_t0) * Esz;
                std::memcpy(cpu_x_pack_.data() + (g.row_off + m) * Esz, xr, Esz * sizeof(float));
            }
        }

        const int n_numa = (worker_pool_->numa_nodes() > 1) ? worker_pool_->numa_nodes() : 1;
        auto resolve_node = [&](const void *p) -> int {
            if (n_numa < 2 || !p) return 0;
            auto it = ram_numa_cache_.find(p);
            if (it != ram_numa_cache_.end()) return it->second;
            const int nd      = query_ptr_numa_node(p);
            const int clamped = (nd >= 0 && nd < n_numa) ? nd : 0;
            ram_numa_cache_.emplace(p, clamped);
            return clamped;
        };

        auto make_view = [&](uint32_t tidx, uint32_t eid, int32_t n_in, int32_t n_out) -> q4::cpu::wmat_view {
            return make_ram_wmat_view(pool, args.group, tidx, eid, n_in, n_out);
        };

        auto run_row_slice = [&](const q4::cpu::wmat_view &w, const float *x_in,
                                 const q4::cpu::HybridActPack *ap_pre, int64_t M,
                                 int64_t r0, int64_t r1, float *y_base, int64_t y_stride) {
            q4::cpu::wmat_view sub = w;
            sub.data               = static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r0) * w.rb;
            sub.n_out              = static_cast<int32_t>(r1 - r0);
            if (ap_pre != nullptr && ap_pre->block == q4::cpu::hybrid_act_block_elems(sub.type) &&
                ap_pre->n == sub.n_in && ap_pre->T == M) {
                q4::cpu::hybrid_gemm_prepacked(sub, *ap_pre, y_base + static_cast<size_t>(r0), y_stride, nullptr);
            } else if (use_hybrid_sprint_matvec(sub)) {
                q4::cpu::hybrid_gemm(sub, x_in, w.n_in, M, y_base + static_cast<size_t>(r0), y_stride, nullptr);
            } else {
                q4::cpu::matmul(lane_, nullptr, sub, x_in, w.n_in, M, y_base + static_cast<size_t>(r0), y_stride);
            }
        };

        // Pre-quantize Wave-1 input activations ONCE (shared read-only across all row slices & workers).
        const uint32_t w1_idx0  = (args.act == MoEActKind::Relu2Clamped) ? args.up_idx : args.gate_idx;
        const int      w1_blk0  = q4::cpu::hybrid_act_block_elems(pool.tensor_spec(args.group, w1_idx0).type);
        const int      w1_blk1  = (!args.merged_gu && args.act != MoEActKind::Relu2Clamped)
                                      ? q4::cpu::hybrid_act_block_elems(pool.tensor_spec(args.group, args.up_idx).type)
                                      : 0;
        const bool can_pack_w1_0 = (w1_blk0 > 0 && (E % w1_blk0) == 0);
        const bool can_pack_w1_1 = (w1_blk1 > 0 && w1_blk1 != w1_blk0 && (E % w1_blk1) == 0);
        bool shared_single_tok   = (span_t == 1);
        if (shared_single_tok) {
            for (size_t gi = 0; gi < n_groups; ++gi) {
                if (groups[gi].tok_wt.size() != 1u) {
                    shared_single_tok = false;
                    break;
                }
            }
        }
        if (can_pack_w1_0) {
            const size_t need_packs = shared_single_tok ? 1u : n_groups;
            if (cpu_up_packs_.size() < need_packs) cpu_up_packs_.resize(need_packs);
            if (shared_single_tok) {
                q4::cpu::hybrid_pack_activations(w1_blk0, h_x_in, E, 1, E, cpu_up_packs_[0]);
            } else {
                for (size_t gi = 0; gi < n_groups; ++gi) {
                    const auto &g = groups[gi];
                    q4::cpu::hybrid_pack_activations(w1_blk0, cpu_x_pack_.data() + g.row_off * Esz, E,
                                                     static_cast<int64_t>(g.tok_wt.size()), E, cpu_up_packs_[gi]);
                }
            }
        }
        if (can_pack_w1_1) {
            const size_t need_packs = shared_single_tok ? 1u : n_groups;
            if (cpu_up_packs_alt_.size() < need_packs) cpu_up_packs_alt_.resize(need_packs);
            if (shared_single_tok) {
                q4::cpu::hybrid_pack_activations(w1_blk1, h_x_in, E, 1, E, cpu_up_packs_alt_[0]);
            } else {
                for (size_t gi = 0; gi < n_groups; ++gi) {
                    const auto &g = groups[gi];
                    q4::cpu::hybrid_pack_activations(w1_blk1, cpu_x_pack_.data() + g.row_off * Esz, E,
                                                     static_cast<int64_t>(g.tok_wt.size()), E, cpu_up_packs_alt_[gi]);
                }
            }
        }

        struct RowTask {
            size_t  gi;
            int64_t r0;
            int64_t r1;
            uint8_t which;  // 0 = gate/merged/relu2-up, 1 = split-up
        };
        std::vector<RowTask> up_tasks[2];
        std::vector<RowTask> dn_tasks[2];
        const int64_t up_rows64 = (args.merged_gu && args.act != MoEActKind::Relu2Clamped)
                                      ? (static_cast<int64_t>(NFF) * 2LL)
                                      : static_cast<int64_t>(NFF);
        const int64_t e64       = static_cast<int64_t>(E);
        const int64_t nw64      = static_cast<int64_t>(nw);
        const int64_t up_tile   = std::max<int64_t>(32LL, std::min<int64_t>(128LL, (up_rows64 + nw64 - 1LL) / nw64));
        const int64_t dn_tile   = std::max<int64_t>(32LL, std::min<int64_t>(128LL, (e64 + nw64 - 1LL) / nw64));

        for (size_t gi = 0; gi < n_groups; ++gi) {
            const uint32_t eid   = groups[gi].eid;
            const uint32_t p_idx = (args.act == MoEActKind::Relu2Clamped) ? args.up_idx : args.gate_idx;
            const int      nd    = (resolve_node(pool.ram_host_ptr(args.group, p_idx, eid)) == 1 && n_numa >= 2) ? 1 : 0;
            for (int64_t r0 = 0; r0 < up_rows64; r0 += up_tile) {
                const int64_t r1 = std::min<int64_t>(r0 + up_tile, up_rows64);
                up_tasks[nd].push_back(RowTask{gi, r0, r1, 0u});
                if (!args.merged_gu && args.act != MoEActKind::Relu2Clamped) {
                    up_tasks[nd].push_back(RowTask{gi, r0, r1, 1u});
                }
            }
            for (int64_t r0 = 0; r0 < e64; r0 += dn_tile) {
                const int64_t r1 = std::min<int64_t>(r0 + dn_tile, e64);
                dn_tasks[nd].push_back(RowTask{gi, r0, r1, 0u});
            }
        }

        // Wave 1: Gate + Up across all physical cores with NUMA-local work-stealing.
        {
            std::atomic<size_t> next_up[2];
            next_up[0].store(0u, std::memory_order_relaxed);
            next_up[1].store(0u, std::memory_order_relaxed);
            const size_t lim0 = up_tasks[0].size();
            const size_t lim1 = up_tasks[1].size();
            auto exec_up = [&](const RowTask &tk) {
                const auto   &g    = groups[tk.gi];
                const int64_t M    = static_cast<int64_t>(g.tok_wt.size());
                const float  *xin  = cpu_x_pack_.data() + g.row_off * Esz;
                const size_t  pidx = shared_single_tok ? 0u : tk.gi;
                const q4::cpu::HybridActPack *ap0 = can_pack_w1_0 ? &cpu_up_packs_[pidx] : nullptr;
                const q4::cpu::HybridActPack *ap1 =
                    can_pack_w1_1 ? &cpu_up_packs_alt_[pidx] : ((w1_blk1 == w1_blk0 && can_pack_w1_0) ? ap0 : nullptr);
                if (args.act == MoEActKind::Relu2Clamped) {
                    const auto wu = make_view(args.up_idx, g.eid, E, NFF);
                    run_row_slice(wu, xin, ap0, M, tk.r0, tk.r1, cpu_gate_buf_.data() + g.row_off * NFFsz, NFF);
                } else if (args.merged_gu) {
                    const auto wgu = make_view(args.gate_idx, g.eid, E, 2 * NFF);
                    run_row_slice(wgu, xin, ap0, M, tk.r0, tk.r1, cpu_up_buf_.data() + g.row_off * 2u * NFFsz, 2LL * NFF);
                } else if (tk.which == 0u) {
                    const auto wg = make_view(args.gate_idx, g.eid, E, NFF);
                    run_row_slice(wg, xin, ap0, M, tk.r0, tk.r1, cpu_gate_buf_.data() + g.row_off * NFFsz, NFF);
                } else {
                    const auto wu = make_view(args.up_idx, g.eid, E, NFF);
                    run_row_slice(wu, xin, ap1, M, tk.r0, tk.r1, cpu_up_buf_.data() + g.row_off * NFFsz, NFF);
                }
            };
            worker_pool_->run_workers([&](int /*wid*/, int nd) {
                const int    pref  = (n_numa >= 2 && nd == 1) ? 1 : 0;
                const int    other = 1 - pref;
                const size_t lp    = (pref == 0) ? lim0 : lim1;
                const size_t lo    = (other == 0) ? lim0 : lim1;
                for (;;) {
                    const size_t idx = next_up[pref].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lp) break;
                    exec_up(up_tasks[pref][idx]);
                }
                for (;;) {
                    const size_t idx = next_up[other].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lo) break;
                    exec_up(up_tasks[other][idx]);
                }
            });
        }

        // Pre-size Wave-2 activation pack storage so run_act() can quantize each activated hidden buffer
        // once in parallel while it is hot in L1/L2 cache (zero per-slice re-quantization in Wave 2).
        const int  dn_blk      = q4::cpu::hybrid_act_block_elems(pool.tensor_spec(args.group, args.down_idx).type);
        const bool can_pack_dn = (dn_blk > 0 && (NFF % dn_blk) == 0);
        if (can_pack_dn && cpu_dn_packs_.size() < n_groups) {
            cpu_dn_packs_.resize(n_groups);
        }

        // Activation (AVX-512 vectorized SwiGLU, parallel across groups when n_groups >= 2) + Wave-2 pack.
        auto run_act = [&](size_t gi) {
            const auto  &g   = groups[gi];
            const size_t Msz = g.tok_wt.size();
            const float  sg  = args.h_scale_g ? args.h_scale_g[g.eid] : 1.0f;
            const float  su  = args.h_scale_u ? args.h_scale_u[g.eid] : 1.0f;
            float       *gptr = cpu_gate_buf_.data() + g.row_off * NFFsz;
            if (args.act == MoEActKind::Relu2Clamped) {
                const float  cap     = args.gate_cap > 0.0f ? args.gate_cap : 16.0f;
                const float  inv_cap = 1.0f / cap;
                const size_t mn      = Msz * NFFsz;
                for (size_t i = 0; i < mn; ++i) {
                    const float uv = gptr[i] * su;
                    if (uv <= 0.0f) {
                        gptr[i] = 0.0f;
                        continue;
                    }
                    const float rv = cap * std::tanh(uv * inv_cap);
                    gptr[i]        = rv * rv;
                }
            } else if (args.merged_gu) {
                for (size_t m = 0; m < Msz; ++m) {
                    const float *row = cpu_up_buf_.data() + (g.row_off + m) * 2u * NFFsz;
                    float       *dst = gptr + m * NFFsz;
                    if (args.act == MoEActKind::SwiGLU && sg == 1.0f && su == 1.0f) {
                        std::memcpy(dst, row, NFFsz * sizeof(float));
                        apply_swiglu_vec(dst, row + NFFsz, NFFsz, args.swiglu_clamp);
                    } else {
                        for (size_t i = 0; i < NFFsz; ++i) {
                            const float gv = row[i] * sg;
                            const float uv = row[NFFsz + i] * su;
                            if (args.act == MoEActKind::SiTU) {
                                const float gt = args.gate_cap * std::tanh(gv / args.gate_cap) * host_sigmoid(gv);
                                const float ut = args.up_cap * std::tanh(uv / args.up_cap);
                                dst[i]         = gt * ut;
                            } else {
                                dst[i] = apply_swiglu_act(gv, uv, args.swiglu_clamp);
                            }
                        }
                    }
                }
            } else {
                const float *uptr = cpu_up_buf_.data() + g.row_off * NFFsz;
                const size_t mn   = Msz * NFFsz;
                if (args.act == MoEActKind::SwiGLU && sg == 1.0f && su == 1.0f) {
                    apply_swiglu_vec(gptr, uptr, mn, args.swiglu_clamp);
                } else {
                    for (size_t i = 0; i < mn; ++i) {
                        const float gv = gptr[i] * sg;
                        const float uv = uptr[i] * su;
                        if (args.act == MoEActKind::SiTU) {
                            const float gt = args.gate_cap * std::tanh(gv / args.gate_cap) * host_sigmoid(gv);
                            const float ut = args.up_cap * std::tanh(uv / args.up_cap);
                            gptr[i]        = gt * ut;
                        } else {
                            gptr[i] = apply_swiglu_act(gv, uv, args.swiglu_clamp);
                        }
                    }
                }
            }
            if (can_pack_dn) {
                q4::cpu::hybrid_pack_activations(dn_blk, gptr, NFF, static_cast<int64_t>(Msz), NFF, cpu_dn_packs_[gi]);
            }
        };
        if (n_groups >= 2u) {
            std::atomic<size_t> next_act{0u};
            worker_pool_->run_workers([&](int /*wid*/, int /*nd*/) {
                for (;;) {
                    const size_t gi = next_act.fetch_add(1u, std::memory_order_relaxed);
                    if (gi >= n_groups) break;
                    run_act(gi);
                }
            });
        } else {
            run_act(0u);
        }

        // Wave 2: Down projection across all physical cores with NUMA-local work-stealing.
        {
            std::atomic<size_t> next_dn[2];
            next_dn[0].store(0u, std::memory_order_relaxed);
            next_dn[1].store(0u, std::memory_order_relaxed);
            const size_t lim0 = dn_tasks[0].size();
            const size_t lim1 = dn_tasks[1].size();
            auto exec_dn = [&](const RowTask &tk) {
                const auto   &g   = groups[tk.gi];
                const int64_t M   = static_cast<int64_t>(g.tok_wt.size());
                const auto    wd  = make_view(args.down_idx, g.eid, NFF, E);
                const q4::cpu::HybridActPack *ap_dn = can_pack_dn ? &cpu_dn_packs_[tk.gi] : nullptr;
                run_row_slice(wd, cpu_gate_buf_.data() + g.row_off * NFFsz, ap_dn, M, tk.r0, tk.r1,
                              partials_ptr + g.row_off * Esz, E);
            };
            worker_pool_->run_workers([&](int /*wid*/, int nd) {
                const int    pref  = (n_numa >= 2 && nd == 1) ? 1 : 0;
                const int    other = 1 - pref;
                const size_t lp    = (pref == 0) ? lim0 : lim1;
                const size_t lo    = (other == 0) ? lim0 : lim1;
                for (;;) {
                    const size_t idx = next_dn[pref].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lp) break;
                    exec_dn(dn_tasks[pref][idx]);
                }
                for (;;) {
                    const size_t idx = next_dn[other].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lo) break;
                    exec_dn(dn_tasks[other][idx]);
                }
            });
        }

        // Deterministic AVX-512 weighted accumulation directly into h_acc_ptr[0 .. span_t * E).
        std::memset(h_acc_ptr, 0, span_b);
        for (size_t gi = 0; gi < n_groups; ++gi) {
            const auto &g  = groups[gi];
            const float sd = args.h_scale_d ? args.h_scale_d[g.eid] : 1.0f;
            for (size_t m = 0; m < g.tok_wt.size(); ++m) {
                float       *dst = h_acc_ptr + static_cast<size_t>(g.tok_wt[m].first - cpu_t0) * Esz;
                const float *src = partials_ptr + (g.row_off + m) * Esz;
                add_weighted_f32_vec(dst, src, Esz, g.tok_wt[m].second * sd);
            }
        }
    } else {
        group_parallel_steps_.fetch_add(1, std::memory_order_relaxed);
        if (n_groups == 1u || nw <= 1u) {
            LocalScratch scr;
            for (size_t gi = 0; gi < n_groups; ++gi) {
                eval_cpu_expert_batch_into(pool, args, groups[gi].eid, h_x_in, cpu_t0, groups[gi].tok_wt, scr,
                                           partials_ptr + groups[gi].row_off * Esz);
            }
        } else {
            worker_pool_->parallel_for(
                n_groups,
                [&](size_t g0, size_t g1) {
                    LocalScratch scr;
                    for (size_t gi = g0; gi < g1; ++gi) {
                        eval_cpu_expert_batch_into(pool, args, groups[gi].eid, h_x_in, cpu_t0, groups[gi].tok_wt, scr,
                                                   partials_ptr + groups[gi].row_off * Esz);
                    }
                },
                /*min_chunk=*/1u);
        }

        // Deterministic accumulation into h_acc_ptr[0 .. span_t * E).
        std::memset(h_acc_ptr, 0, span_b);
        for (size_t gi = 0; gi < n_groups; ++gi) {
            const auto &g = groups[gi];
            for (size_t m = 0; m < g.tok_wt.size(); ++m) {
                float       *dst = h_acc_ptr + static_cast<size_t>(g.tok_wt[m].first - cpu_t0) * Esz;
                const float *src = partials_ptr + (g.row_off + m) * Esz;
                add_f32_vec(dst, src, Esz);
            }
        }
    }
    cpu_expert_evals_.fetch_add(cpu_slots.size(), std::memory_order_relaxed);

    // Single batched H2D upload of CPU partial and GPU accumulation into args.d_out[cpu_t0..cpu_t1).
    ops.copy(launch, d_cpu_part_, h_acc_ptr, span_b);
    q4a_elem add{};
    add.op   = q4_elem_add;
    add.a    = args.d_out + static_cast<size_t>(cpu_t0) * Esz;
    add.lda  = E;
    add.b    = static_cast<const float *>(d_cpu_part_);
    add.ldb  = E;
    add.y    = args.d_out + static_cast<size_t>(cpu_t0) * Esz;
    add.ldy  = E;
    add.rows = span_t;
    add.n    = E;
    ops.elem(launch, add);
    const bool acc_is_pinned = (h_acc_pinned_ != nullptr && h_acc_ptr == static_cast<float *>(h_acc_pinned_));
    if (!acc_is_pinned) {
        // Stack-backed fallback buffer must finish H2D copy before returning.
        ops.sync(launch);
        has_pending_gpu_    = false;
        h_pinned_in_flight_ = false;
        pending_ops_        = nullptr;
        gpu_work_armed      = false;
    } else {
        pending_ops_        = &ops;
        pending_launch_     = launch;
        has_pending_gpu_    = true;
        h_pinned_in_flight_ = true;
    }

    // Record routing picks & perform hysteresis-guarded RAM -> VRAM promotion behind #2166 fence.
    if (args.allow_rebalance) {
        gpu_work_armed = true;
        const uint32_t sw = pool.note_and_rebalance(ops, launch, args.group, args.h_sel, n_sel, args.max_swaps,
                                                    args.min_lead);
        promotions_.fetch_add(sw, std::memory_order_relaxed);
        pending_ops_     = &ops;
        pending_launch_  = launch;
        has_pending_gpu_ = true;
    } else {
        pool.record_lookup_summary(step_vram_hits, step_ram_hits, step_disk_hits);
    }
    gpu_work_armed = false;
}

namespace {

inline void exl3_cpu_relax() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

// Column-run splitter (DS4_CPU_SPLIT_COLS): chooses a divisor `s` of `bands` so a small
// cold-expert batch (1..4 experts) splits each K-piece across `s` equal column runs, keeping
// all physical cores balanced with zero straggler tail skew and bit-identical outputs.
constexpr int kExl3SplitJobs = 8;
inline int exl3_split_runs(int jobs, int threads, int bands) noexcept {
    if (jobs <= 0 || threads <= 1 || bands <= 1 || static_cast<long>(jobs) >= static_cast<long>(kExl3SplitJobs) * threads) {
        return 1;
    }
    int  best   = 1;
    long best_t = (static_cast<long>(jobs) + threads - 1L) / threads;
    for (int s = 2; s <= bands && static_cast<long>(jobs) * s <= static_cast<long>(kExl3SplitJobs) * threads; ++s) {
        if ((bands % s) != 0) continue;
        const long t = (static_cast<long>(jobs) * s + threads - 1L) / threads;
        if (t * best < best_t * s) {
            best   = s;
            best_t = t;
        }
    }
    return best;
}

inline bool exl3_split_cols_enabled() noexcept {
    static const bool on = []() {
        const char *v = std::getenv("MAYA_DS4_CPU_SPLIT_COLS");
        if (!v || !v[0]) v = std::getenv("DS4_CPU_SPLIT_COLS");
        return !v || !v[0] || std::atoi(v) != 0;
    }();
    return on;
}

inline void eval_piece_kslice_bands(const Exl3TrellisPieceRef &pc,
                                    const float *x_rot, uint32_t x_ld,
                                    float *y_dst, uint32_t y_ld, uint32_t M,
                                    uint32_t ks_begin, uint32_t ks_end,
                                    uint32_t gb0, uint32_t gb1,
                                    bool raw_mul1, bool x_kslice_local) {
    const uint32_t req_tc0 = gb0 * 8u;
    const uint32_t req_tc1 = gb1 * 8u;
    if (req_tc0 >= req_tc1) return;
    if (pc.numa_parts >= 1u && pc.numa_parts <= 2u) {
        for (uint8_t p = 0u; p < pc.numa_parts; ++p) {
            const uint32_t p0  = pc.numa_tc0[p];
            const uint32_t p1  = p0 + pc.numa_tcn[p];
            const uint32_t ov0 = std::max(req_tc0, p0);
            const uint32_t ov1 = std::min(req_tc1, p1);
            if (ov0 >= ov1 || pc.numa_part[p] == nullptr) continue;
            maya::exl3::trellis_mm_rows_kslice(
                pc.numa_part[p], pc.n_in, pc.numa_tcn[p] * 16u, pc.k2, pc.codebook,
                x_rot, x_ld,
                y_dst + static_cast<size_t>(ov0 - req_tc0) * 16u, y_ld, M,
                ks_begin, ks_end, ov0 - p0, ov1 - p0, raw_mul1, x_kslice_local);
        }
        return;
    }
    maya::exl3::trellis_mm_rows_kslice(
        pc.trellis, pc.n_in, pc.n_out, pc.k2, pc.codebook,
        x_rot, x_ld, y_dst, y_ld, M,
        ks_begin, ks_end, req_tc0, req_tc1, raw_mul1, x_kslice_local);
}

}  // namespace

uint64_t CpuRamExpertLane::eval_exl3_trellis_experts(const std::vector<Exl3CpuExpertTask> &tasks,
                                                     const float *h_x, uint32_t T, uint32_t E, uint32_t NFF,
                                                     float swiglu_limit, float *h_out) {
    if (tasks.empty() || T == 0u || E == 0u || NFF == 0u || !h_x || !h_out) return 0ull;
    if ((E & 127u) != 0u || (NFF & 127u) != 0u) {
        throw std::invalid_argument("eval_exl3_trellis_experts: E and NFF must be multiples of 128");
    }
    std::lock_guard<std::mutex> lock(exl3_exec_mtx_);

    // Split tasks into bounded <= 8-token entries (matching AVX-512 TM<=8 tiling & capping split-K scratch).
    struct LaneEntry {
        size_t   orig_ti = 0u;
        uint32_t m_begin = 0u;
        uint32_t n       = 0u;
        uint32_t slot0   = 0u;
    };
    constexpr uint32_t kMaxTokPerEnt = 8u;
    constexpr uint32_t kMaxWindowM   = 64u;

    std::vector<LaneEntry> all_ents;
    all_ents.reserve(tasks.size());
    uint64_t total_m = 0ull;
    for (size_t i = 0u; i < tasks.size(); ++i) {
        const uint32_t M = static_cast<uint32_t>(tasks[i].token_weights.size());
        total_m += M;
        for (uint32_t mb = 0u; mb < M; mb += kMaxTokPerEnt) {
            const uint32_t cnt = std::min<uint32_t>(kMaxTokPerEnt, M - mb);
            all_ents.push_back(LaneEntry{i, mb, cnt, 0u});
        }
    }
    if (all_ents.empty() || total_m == 0ull) return 0ull;

    const int nw  = worker_pool_ ? worker_pool_->size() : 1;
    const int nw0 = worker_pool_ ? worker_pool_->node_threads(0) : 1;
    const int nw1 = (worker_pool_ && worker_pool_->numa_nodes() >= 2) ? worker_pool_->node_threads(1) : 0;
    const int NH  = (nw > 1 && nw0 >= 1 && nw1 >= 1) ? 2 : 1;
    const int part_threads[2] = {(NH == 2) ? nw0 : nw, (NH == 2) ? nw1 : 0};

    const uint32_t EB       = E / 128u;
    const uint32_t FB       = NFF / 128u;
    const uint32_t g_blocks = (EB >= 2u && (EB % 2u) == 0u) ? 2u : 1u;
    const uint32_t g_kt     = g_blocks * 8u;  // 16 K-tiles (256 inputs) for DS4, 8 K-tiles for E=128
    const uint32_t GQ       = EB / g_blocks;
    const uint32_t DQ       = FB;             // 8 K-tiles (128 inputs) per down piece

    uint32_t gb_off[2] = {0u, 0u}, gb_cnt[2] = {0u, 0u};
    uint32_t db_off[2] = {0u, 0u}, db_cnt[2] = {0u, 0u};
    if (NH == 2) {
        if (FB >= 2u) {
            gb_off[0] = 0u;
            gb_cnt[0] = FB / 2u;
            gb_off[1] = FB / 2u;
            gb_cnt[1] = FB - FB / 2u;
        } else {
            gb_off[0] = 0u;
            gb_cnt[0] = FB;
            gb_off[1] = FB;
            gb_cnt[1] = 0u;
        }
        if (EB >= 2u) {
            db_off[0] = 0u;
            db_cnt[0] = EB / 2u;
            db_off[1] = EB / 2u;
            db_cnt[1] = EB - EB / 2u;
        } else {
            db_off[0] = 0u;
            db_cnt[0] = EB;
            db_off[1] = EB;
            db_cnt[1] = 0u;
        }
    } else {
        gb_off[0] = 0u;
        gb_cnt[0] = FB;
        db_off[0] = 0u;
        db_cnt[0] = EB;
    }

    const uint32_t ff_part_max = std::max(gb_cnt[0], gb_cnt[1]) * 128u;
    const uint32_t e_part_max  = std::max(db_cnt[0], db_cnt[1]) * 128u;
    const uint32_t eb_stride   = (EB + 15u) & ~15u;
    const uint32_t fb_stride   = (FB + 15u) & ~15u;
    const bool     split_on    = exl3_split_cols_enabled();

    // Process entries in bounded windows (<= 64 rows: single window for all T=1..4 decode calls!).
    size_t ent_cursor = 0u;
    std::vector<LaneEntry> win_ents;
    std::vector<uint32_t>  exec_ord;
    win_ents.reserve(std::min<size_t>(all_ents.size(), kMaxWindowM));
    exec_ord.reserve(std::min<size_t>(all_ents.size(), kMaxWindowM));

    while (ent_cursor < all_ents.size()) {
        win_ents.clear();
        uint32_t S = 0u;
        while (ent_cursor < all_ents.size()) {
            const LaneEntry &cand = all_ents[ent_cursor];
            if (!win_ents.empty() && S + cand.n > kMaxWindowM) break;
            LaneEntry copy = cand;
            copy.slot0     = S;
            S += copy.n;
            win_ents.push_back(copy);
            ++ent_cursor;
        }
        const uint32_t ne_win = static_cast<uint32_t>(win_ents.size());

        // Order execution by descending token multiplicity (LPTF) for T > 1;
        // final accumulation into h_out still iterates win_ents in original task order!
        exec_ord.resize(ne_win);
        for (uint32_t i = 0u; i < ne_win; ++i) exec_ord[i] = i;
        if (T > 1u && ne_win > 1u) {
            std::stable_sort(exec_ord.begin(), exec_ord.end(), [&](uint32_t a, uint32_t b) {
                return win_ents[a].n > win_ents[b].n;
            });
        }

        // Grow reusable flat buffers (zero alloc after warmup).
        const size_t need_xsb  = checked_mul_size(static_cast<size_t>(NH) * S * 2u, eb_stride, "exl3_xsb");
        const size_t need_acc  = checked_mul_size(static_cast<size_t>(NH) * 2u * GQ * S, ff_part_max, "exl3_acc");
        const size_t need_xhd  = checked_mul_size(static_cast<size_t>(S), NFF, "exl3_xhd");
        const size_t need_xsd  = checked_mul_size(static_cast<size_t>(S), fb_stride, "exl3_xsd");
        const size_t need_accd = checked_mul_size(static_cast<size_t>(NH) * DQ * S, e_part_max, "exl3_accd");
        const size_t need_out  = checked_mul_size(static_cast<size_t>(S), E, "exl3_out");
        if (exl3_xsb_.size() < need_xsb)   exl3_xsb_.resize(need_xsb);
        if (exl3_acc_.size() < need_acc)   exl3_acc_.resize(need_acc);
        if (exl3_xhd_.size() < need_xhd)   exl3_xhd_.resize(need_xhd);
        if (exl3_xsd_.size() < need_xsd)   exl3_xsd_.resize(need_xsd);
        if (exl3_accd_.size() < need_accd) exl3_accd_.resize(need_accd);
        if (exl3_out_.size() < need_out)   exl3_out_.resize(need_out);

        auto xsb = [&](int X, uint32_t sl, uint32_t r) -> float * {
            return exl3_xsb_.data() + ((static_cast<size_t>(X) * S + sl) * 2u + r) * eb_stride;
        };
        auto acc = [&](int X, uint32_t r, uint32_t q, uint32_t sl) -> float * {
            return exl3_acc_.data() + (((static_cast<size_t>(X) * 2u + r) * GQ + q) * S + sl) * ff_part_max;
        };
        auto xhd = [&](uint32_t sl) -> float * {
            return exl3_xhd_.data() + static_cast<size_t>(sl) * NFF;
        };
        auto xsd = [&](uint32_t sl) -> float * {
            return exl3_xsd_.data() + static_cast<size_t>(sl) * fb_stride;
        };
        auto accd = [&](int X, uint32_t q, uint32_t sl) -> float * {
            return exl3_accd_.data() + ((static_cast<size_t>(X) * DQ + q) * S + sl) * e_part_max;
        };

        const size_t acc_q_stride  = static_cast<size_t>(S) * ff_part_max;
        const size_t accd_q_stride = static_cast<size_t>(S) * e_part_max;

        const uint32_t R0[2] = {
            (split_on && gb_cnt[0] > 1u)
                ? static_cast<uint32_t>(exl3_split_runs(static_cast<int>(ne_win * 2u * GQ), part_threads[0], static_cast<int>(gb_cnt[0])))
                : 1u,
            (split_on && NH == 2 && gb_cnt[1] > 1u)
                ? static_cast<uint32_t>(exl3_split_runs(static_cast<int>(ne_win * 2u * GQ), part_threads[1], static_cast<int>(gb_cnt[1])))
                : 1u,
        };
        const uint32_t R2[2] = {
            (split_on && db_cnt[0] > 1u)
                ? static_cast<uint32_t>(exl3_split_runs(static_cast<int>(ne_win * DQ), part_threads[0], static_cast<int>(db_cnt[0])))
                : 1u,
            (split_on && NH == 2 && db_cnt[1] > 1u)
                ? static_cast<uint32_t>(exl3_split_runs(static_cast<int>(ne_win * DQ), part_threads[1], static_cast<int>(db_cnt[1])))
                : 1u,
        };

        // Step 0: gate/up split-K piece + column-run matmul with stack-local input preparation.
        auto run_step0 = [&](int X, uint32_t j) {
            const uint32_t r0x    = R0[X];
            const uint32_t u      = j % r0x;
            j /= r0x;
            const uint32_t oe     = j / (2u * GQ);
            const uint32_t rem    = j % (2u * GQ);
            const uint32_t r      = rem / GQ;
            const uint32_t q      = rem % GQ;
            const LaneEntry &en   = win_ents[exec_ord[oe]];
            const auto      &tk   = tasks[en.orig_ti];
            const auto      &pc   = (r == 0u) ? tk.w1 : tk.w3;
            const uint32_t run_b  = gb_cnt[X] / r0x;
            const uint32_t lb0    = u * run_b;
            const uint32_t gb0    = gb_off[X] + lb0;
            const uint32_t gb1    = gb0 + run_b;
            alignas(64) float xl[kMaxTokPerEnt][256];
            for (uint32_t i = 0u; i < en.n; ++i) {
                const uint32_t sl  = en.slot0 + i;
                const uint32_t tok = tk.token_weights[en.m_begin + i].first;
                const float   *xt  = h_x + static_cast<size_t>(tok) * E;
                for (uint32_t b = 0u; b < g_blocks; ++b) {
                    const uint32_t g = q * g_blocks + b;
                    const float    s = maya::exl3::trellis_pre_had128_block(
                        xt + static_cast<size_t>(g) * 128u,
                        pc.suh ? (pc.suh + static_cast<size_t>(g) * 128u) : nullptr,
                        xl[i] + static_cast<size_t>(b) * 128u);
                    if (u == 0u) xsb(X, sl, r)[g] = s;
                }
            }
            float *dst = acc(X, r, q, en.slot0) + static_cast<size_t>(lb0) * 128u;
            eval_piece_kslice_bands(pc, &xl[0][0], 256u, dst, ff_part_max, en.n,
                                    q * g_kt, (q + 1u) * g_kt, gb0, gb1,
                                    /*raw_mul1=*/(pc.codebook == 2u), /*x_kslice_local=*/true);
        };

        // Step 1: reduce gate/up split-K pieces for one 128-col band -> post-Had128 -> SwiGLU -> pre-Had128(w2).
        auto run_step1 = [&](int X, uint32_t j) {
            const uint32_t oe   = j / gb_cnt[X];
            const uint32_t lb   = j % gb_cnt[X];
            const uint32_t gb   = gb_off[X] + lb;
            const LaneEntry &en = win_ents[exec_ord[oe]];
            const auto      &tk = tasks[en.orig_ti];
            for (uint32_t i = 0u; i < en.n; ++i) {
                const uint32_t sl = en.slot0 + i;
                alignas(64) float a[128], y0[128], y1[128];
                maya::exl3::trellis_reduce_sum128(acc(X, 0u, 0u, sl) + static_cast<size_t>(lb) * 128u,
                                                  acc_q_stride, GQ, a);
                if (tk.w1.codebook == 2u) {
                    double xs = 0.0;
                    const float *xb = xsb(X, sl, 0u);
                    for (uint32_t k = 0u; k < EB; ++k) xs += xb[k];
                    maya::exl3::trellis_post_had128_band_mul1(
                        a, static_cast<float>(xs),
                        tk.w1.svh ? (tk.w1.svh + static_cast<size_t>(gb) * 128u) : nullptr, y0);
                } else {
                    maya::exl3::trellis_post_had128_band(
                        a, tk.w1.svh ? (tk.w1.svh + static_cast<size_t>(gb) * 128u) : nullptr, y0);
                }
                maya::exl3::trellis_reduce_sum128(acc(X, 1u, 0u, sl) + static_cast<size_t>(lb) * 128u,
                                                  acc_q_stride, GQ, a);
                if (tk.w3.codebook == 2u) {
                    double xs = 0.0;
                    const float *xb = xsb(X, sl, 1u);
                    for (uint32_t k = 0u; k < EB; ++k) xs += xb[k];
                    maya::exl3::trellis_post_had128_band_mul1(
                        a, static_cast<float>(xs),
                        tk.w3.svh ? (tk.w3.svh + static_cast<size_t>(gb) * 128u) : nullptr, y1);
                } else {
                    maya::exl3::trellis_post_had128_band(
                        a, tk.w3.svh ? (tk.w3.svh + static_cast<size_t>(gb) * 128u) : nullptr, y1);
                }
                apply_swiglu_vec(y0, y1, 128u, swiglu_limit);
                xsd(sl)[gb] = maya::exl3::trellis_pre_had128_block(
                    y0, tk.w2.suh ? (tk.w2.suh + static_cast<size_t>(gb) * 128u) : nullptr,
                    xhd(sl) + static_cast<size_t>(gb) * 128u);
            }
        };

        // Step 2: down projection split-K piece + column-run matmul.
        auto run_step2 = [&](int X, uint32_t j) {
            const uint32_t r2x   = R2[X];
            const uint32_t u     = j % r2x;
            j /= r2x;
            const uint32_t oe    = j / DQ;
            const uint32_t q     = j % DQ;
            const LaneEntry &en  = win_ents[exec_ord[oe]];
            const auto      &tk  = tasks[en.orig_ti];
            const uint32_t run_b = db_cnt[X] / r2x;
            const uint32_t lb0   = u * run_b;
            const uint32_t gb0   = db_off[X] + lb0;
            const uint32_t gb1   = gb0 + run_b;
            float *dst           = accd(X, q, en.slot0) + static_cast<size_t>(lb0) * 128u;
            eval_piece_kslice_bands(tk.w2, xhd(en.slot0), NFF, dst, e_part_max, en.n,
                                    q * 8u, (q + 1u) * 8u, gb0, gb1,
                                    /*raw_mul1=*/(tk.w2.codebook == 2u), /*x_kslice_local=*/false);
        };

        // Step 3: reduce down split-K pieces for one 128-col band -> post-Had128 -> exl3_out_.
        auto run_step3 = [&](int X, uint32_t j) {
            const uint32_t oe   = j / db_cnt[X];
            const uint32_t lb   = j % db_cnt[X];
            const uint32_t gb   = db_off[X] + lb;
            const LaneEntry &en = win_ents[exec_ord[oe]];
            const auto      &tk = tasks[en.orig_ti];
            for (uint32_t i = 0u; i < en.n; ++i) {
                const uint32_t sl = en.slot0 + i;
                alignas(64) float a[128];
                maya::exl3::trellis_reduce_sum128(accd(X, 0u, sl) + static_cast<size_t>(lb) * 128u,
                                                  accd_q_stride, DQ, a);
                float *out_band = exl3_out_.data() + static_cast<size_t>(sl) * E + static_cast<size_t>(gb) * 128u;
                if (tk.w2.codebook == 2u) {
                    double xs = 0.0;
                    const float *xd = xsd(sl);
                    for (uint32_t k = 0u; k < FB; ++k) xs += xd[k];
                    maya::exl3::trellis_post_had128_band_mul1(
                        a, static_cast<float>(xs),
                        tk.w2.svh ? (tk.w2.svh + static_cast<size_t>(gb) * 128u) : nullptr, out_band);
                } else {
                    maya::exl3::trellis_post_had128_band(
                        a, tk.w2.svh ? (tk.w2.svh + static_cast<size_t>(gb) * 128u) : nullptr, out_band);
                }
            }
        };

        const uint32_t J0[2] = {
            (gb_cnt[0] > 0u) ? (ne_win * 2u * GQ * R0[0]) : 0u,
            (NH == 2 && gb_cnt[1] > 0u) ? (ne_win * 2u * GQ * R0[1]) : 0u,
        };
        const uint32_t J1[2] = {
            ne_win * gb_cnt[0],
            (NH == 2) ? (ne_win * gb_cnt[1]) : 0u,
        };
        const uint32_t J2[2] = {
            (db_cnt[0] > 0u) ? (ne_win * DQ * R2[0]) : 0u,
            (NH == 2 && db_cnt[1] > 0u) ? (ne_win * DQ * R2[1]) : 0u,
        };
        const uint32_t J3[2] = {
            ne_win * db_cnt[0],
            (NH == 2) ? (ne_win * db_cnt[1]) : 0u,
        };

        if (!worker_pool_ || nw <= 1) {
            for (uint32_t j = 0u; j < J0[0]; ++j) run_step0(0, j);
            for (uint32_t j = 0u; j < J1[0]; ++j) run_step1(0, j);
            for (uint32_t j = 0u; j < J2[0]; ++j) run_step2(0, j);
            for (uint32_t j = 0u; j < J3[0]; ++j) run_step3(0, j);
        } else {
            // Single-batch lock-free Flow DAG across all physical cores (0 inter-phase barriers!).
            // Each NUMA partition has its own cache-line-padded atomic ticket and per-entry
            // padded completion counters. Step ordering guarantees zero deadlocks on NH=1 or NH=2.
            const size_t need_cnts = static_cast<size_t>(ne_win) * 5u;
            if (exl3_flow_cnt_cap_ < need_cnts) {
                exl3_flow_cnt_     = std::make_unique<PaddedAtomicInt[]>(need_cnts);
                exl3_flow_cnt_cap_ = need_cnts;
            }
            for (size_t k = 0u; k < need_cnts; ++k) {
                exl3_flow_cnt_[k].v.store(0, std::memory_order_relaxed);
            }
            auto c0 = [&](int X, uint32_t oe) -> std::atomic<int> & {
                return exl3_flow_cnt_[static_cast<size_t>(X) * ne_win + oe].v;
            };
            auto c1 = [&](uint32_t oe) -> std::atomic<int> & {
                return exl3_flow_cnt_[static_cast<size_t>(2u) * ne_win + oe].v;
            };
            auto c2 = [&](int X, uint32_t oe) -> std::atomic<int> & {
                return exl3_flow_cnt_[static_cast<size_t>(3u + static_cast<uint32_t>(X)) * ne_win + oe].v;
            };
            auto wait_ge = [](const std::atomic<int> &a, int target) {
                while (a.load(std::memory_order_acquire) < target) {
                    exl3_cpu_relax();
                }
            };

            struct alignas(64) PaddedTicket {
                std::atomic<uint32_t> next{0u};
            };
            PaddedTicket   tickets[2];
            const uint32_t tot_jobs[2] = {
                J0[0] + J1[0] + J2[0] + J3[0],
                (NH == 2) ? (J0[1] + J1[1] + J2[1] + J3[1]) : 0u,
            };
            const int need_c0[2] = {
                static_cast<int>(2u * GQ * R0[0]),
                static_cast<int>(2u * GQ * R0[1]),
            };
            const int need_c1    = static_cast<int>(FB);
            const int need_c2[2] = {
                static_cast<int>(DQ * R2[0]),
                static_cast<int>(DQ * R2[1]),
            };

            worker_pool_->run_workers([&](int /*wid*/, int nd) {
                const int      X   = (NH == 2 && nd == 1) ? 1 : 0;
                const uint32_t lim = tot_jobs[X];
                const uint32_t j0  = J0[X], j1 = J1[X], j2 = J2[X];
                const uint32_t step0_per_ent = 2u * GQ * R0[X];
                const uint32_t step2_per_ent = DQ * R2[X];
                for (;;) {
                    const uint32_t raw_j = tickets[X].next.fetch_add(1u, std::memory_order_relaxed);
                    if (raw_j >= lim) break;
                    uint32_t j = raw_j;
                    if (j < j0) {
                        run_step0(X, j);
                        c0(X, j / step0_per_ent).fetch_add(1, std::memory_order_release);
                        continue;
                    }
                    j -= j0;
                    if (j < j1) {
                        const uint32_t oe = j / gb_cnt[X];
                        wait_ge(c0(X, oe), need_c0[X]);
                        run_step1(X, j);
                        c1(oe).fetch_add(1, std::memory_order_release);
                        continue;
                    }
                    j -= j1;
                    if (j < j2) {
                        const uint32_t oe = j / step2_per_ent;
                        wait_ge(c1(oe), need_c1);
                        run_step2(X, j);
                        c2(X, oe).fetch_add(1, std::memory_order_release);
                        continue;
                    }
                    j -= j2;
                    const uint32_t oe = j / db_cnt[X];
                    wait_ge(c2(X, oe), need_c2[X]);
                    run_step3(X, j);
                }
            });
        }

        // Deterministic original-task-order weighted accumulation into h_out[T, E] using non-FMA AVX-512.
        for (const LaneEntry &en : win_ents) {
            const auto  &tk   = tasks[en.orig_ti];
            const float *rows = exl3_out_.data() + static_cast<size_t>(en.slot0) * E;
            for (uint32_t i = 0u; i < en.n; ++i) {
                const uint32_t tok = tk.token_weights[en.m_begin + i].first;
                const float    wt  = tk.token_weights[en.m_begin + i].second;
                if (tok < T) {
                    add_weighted_f32_vec(h_out + static_cast<size_t>(tok) * E,
                                         rows + static_cast<size_t>(i) * E, E, wt);
                }
            }
        }
    }

    cpu_expert_evals_.fetch_add(total_m, std::memory_order_relaxed);
    return total_m;
}

namespace {

inline void split_exl3_cols(uint32_t n_out, int n_parts, uint32_t (&tc0)[2], uint32_t (&tcn)[2],
                            uint8_t &actual_parts) noexcept {
    const uint32_t n_tiles = n_out / 16u;
    if (n_parts >= 2 && n_tiles >= 16u) {
        uint32_t mid = (n_tiles / 2u) & ~7u;
        if (mid == 0u || mid >= n_tiles) mid = n_tiles / 2u;
        tc0[0]       = 0u;
        tcn[0]       = mid;
        tc0[1]       = mid;
        tcn[1]       = n_tiles - mid;
        actual_parts = 2u;
    } else {
        tc0[0]       = 0u;
        tcn[0]       = n_tiles;
        tc0[1]       = 0u;
        tcn[1]       = 0u;
        actual_parts = 1u;
    }
}

}  // namespace

Exl3NumaColdStore::Exl3NumaColdStore(uint32_t n_layers, uint32_t n_experts, int numa_nodes, uint64_t budget_bytes)
    : n_layers_(n_layers),
      n_experts_(n_experts),
      n_parts_(numa_nodes >= 2 ? 2 : 1),
      budget_bytes_(budget_bytes) {
    const size_t total = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    if (total > 0u) {
        slots_ = std::make_unique<std::atomic<const StoredExpert *>[]>(total);
        for (size_t i = 0; i < total; ++i) {
            slots_[i].store(nullptr, std::memory_order_relaxed);
        }
        claimed_.assign(total, 0u);
    }
    const uint64_t half_b = (n_parts_ >= 2) ? (budget_bytes_ / 2ull) : budget_bytes_;
    if (half_b > 0ull && half_b < (64ull << 20)) {
        chunk_bytes_ = static_cast<size_t>(std::max<uint64_t>(4096ull, (half_b / 4096ull) * 4096ull));
    } else {
        chunk_bytes_ = 64ull << 20;
    }
}

Exl3NumaColdStore::~Exl3NumaColdStore() = default;

uint64_t Exl3NumaColdStore::remaining_capacity_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t cur_used = used_bytes_.load(std::memory_order_relaxed);
    uint64_t rem            = (budget_bytes_ > cur_used) ? (budget_bytes_ - cur_used) : 0ull;
    for (int nd = 0; nd < n_parts_; ++nd) {
        for (size_t ci = arena_cursor_[nd]; ci < arenas_[nd].size(); ++ci) {
            const auto &ck = arenas_[nd][ci];
            if (ck.buf.size() > ck.used) {
                rem += static_cast<uint64_t>(ck.buf.size() - ck.used);
            }
        }
    }
    return rem;
}

uint8_t *Exl3NumaColdStore::alloc_from_arena_locked(int node, size_t nbytes, size_t align) {
    if (nbytes == 0u) return nullptr;
    const int nd = (node == 1 && n_parts_ >= 2) ? 1 : 0;
    auto align_up = [](size_t v, size_t a) -> size_t {
        return (a <= 1u) ? v : ((v + a - 1u) & ~(a - 1u));
    };
    auto &chunks = arenas_[nd];
    while (arena_cursor_[nd] < chunks.size()) {
        auto &ck = chunks[arena_cursor_[nd]];
        const size_t off = align_up(ck.used, align);
        if (off <= ck.buf.size() && nbytes <= ck.buf.size() - off) {
            ck.used = off + nbytes;
            return static_cast<uint8_t *>(ck.buf.data()) + off;
        }
        ++arena_cursor_[nd];
    }
    const uint64_t cur_used = used_bytes_.load(std::memory_order_relaxed);
    if (budget_bytes_ == 0ull || cur_used >= budget_bytes_) return nullptr;
    const uint64_t rem = budget_bytes_ - cur_used;
    const size_t min_need = align_up(nbytes, 4096u);
    if (static_cast<uint64_t>(min_need) > rem) return nullptr;
    const size_t alloc_sz = static_cast<size_t>(std::min<uint64_t>(
        rem, std::max<uint64_t>(static_cast<uint64_t>(chunk_bytes_), static_cast<uint64_t>(min_need))));

    q4::os::host_alloc_options opt{};
    opt.lock         = false;
    opt.numa_node    = (n_parts_ >= 2) ? nd : -1;
    opt.huge_pages   = (alloc_sz >= (4ull << 20));
    opt.populate     = false;
    opt.check_commit = true;
    try {
        q4::os::host_buffer hb(alloc_sz, opt);
        if (!hb.data() || hb.size() < nbytes) return nullptr;
        used_bytes_.fetch_add(static_cast<uint64_t>(hb.size()), std::memory_order_relaxed);
        chunks.push_back(ArenaChunk{std::move(hb), nbytes});
        arena_cursor_[nd] = chunks.size() - 1u;
        return static_cast<uint8_t *>(chunks.back().buf.data());
    } catch (...) {
        return nullptr;
    }
}

void Exl3NumaColdStore::prepare_numa_arenas(uint64_t node0_bytes, uint64_t node1_bytes, ExpertWorkerPool *pool) {
    if (budget_bytes_ == 0ull) return;
    const bool copy_room_on = []() {
        const char *v = std::getenv("MAYA_DS4_COPY_ROOM");
        if (!v || !v[0]) v = std::getenv("DS4_COPY_ROOM");
        return !v || !v[0] || std::atoi(v) != 0;
    }();
    uint64_t req[2] = {node0_bytes, (n_parts_ >= 2) ? node1_bytes : 0ull};
    if (n_parts_ < 2) {
        req[0] = (node0_bytes <= UINT64_MAX - node1_bytes) ? (node0_bytes + node1_bytes) : UINT64_MAX;
        req[1] = 0ull;
    }

    // Account for already-available arena space on each node and clamp to remaining budget.
    std::vector<std::pair<void *, size_t>> to_touch[2];
    {
        std::lock_guard<std::mutex> lk(mtx_);
        uint64_t cur_free[2] = {0ull, 0ull};
        for (int nd = 0; nd < n_parts_; ++nd) {
            for (size_t ci = arena_cursor_[nd]; ci < arenas_[nd].size(); ++ci) {
                const auto &ck = arenas_[nd][ci];
                if (ck.buf.size() > ck.used) cur_free[nd] += (ck.buf.size() - ck.used);
            }
            req[nd] = (req[nd] > cur_free[nd]) ? (req[nd] - cur_free[nd]) : 0ull;
        }
        const uint64_t cur_used = used_bytes_.load(std::memory_order_relaxed);
        if (cur_used >= budget_bytes_) return;
        const uint64_t rem = budget_bytes_ - cur_used;
        const uint64_t sum = (req[0] <= UINT64_MAX - req[1]) ? (req[0] + req[1]) : UINT64_MAX;
        if (sum == 0ull) return;
        if (sum > rem) {
            if (n_parts_ >= 2 && req[0] > 0ull && req[1] > 0ull) {
                req[0] = static_cast<uint64_t>((static_cast<double>(req[0]) / static_cast<double>(sum)) * static_cast<double>(rem));
                req[0] = (req[0] / 4096ull) * 4096ull;
                req[1] = (rem > req[0]) ? ((rem - req[0]) / 4096ull) * 4096ull : 0ull;
            } else if (req[0] > 0ull) {
                req[0] = (rem / 4096ull) * 4096ull;
                req[1] = 0ull;
            } else {
                req[1] = (rem / 4096ull) * 4096ull;
            }
        }

        // Proactively release clean file cache on each NUMA node before allocating THP arenas.
        if (n_parts_ >= 2 && copy_room_on) {
            for (int nd = 0; nd < n_parts_; ++nd) {
                if (req[nd] >= (256ull << 20)) {
                    (void) q4::os::make_numa_room(nd, req[nd]);
                }
            }
        }

        // Scale arena chunk size up to 1 GiB for multi-tens-of-GiB bulk pre-allocations to keep
        // per-chunk tail slack low (~0.25 GiB across 222 GiB) while preserving ~4-5 chunks/worker.
        const uint64_t max_req   = std::max(req[0], req[1]);
        const size_t   min_chunk = std::max<size_t>(chunk_bytes_, 256ull << 20);
        const size_t   max_chunk = std::max<size_t>(min_chunk, 1024ull << 20);
        const size_t   pre_chunk = static_cast<size_t>(
            std::clamp<uint64_t>(max_req / 32ull, static_cast<uint64_t>(min_chunk), static_cast<uint64_t>(max_chunk)));
        for (int nd = 0; nd < n_parts_; ++nd) {
            uint64_t left = req[nd];
            while (left > 0ull) {
                const uint64_t u_now = used_bytes_.load(std::memory_order_relaxed);
                if (u_now >= budget_bytes_) break;
                const uint64_t avail_b = budget_bytes_ - u_now;
                const uint64_t want_sz = std::min<uint64_t>(left, static_cast<uint64_t>(pre_chunk));
                const uint64_t aligned = (want_sz + 4095ull) & ~4095ull;
                const size_t   sz      = static_cast<size_t>(std::min<uint64_t>(aligned, avail_b));
                if (sz < 4096u) break;
                q4::os::host_alloc_options opt{};
                opt.lock         = false;
                opt.numa_node    = (n_parts_ >= 2) ? nd : -1;
                opt.huge_pages   = (sz >= (4ull << 20));
                opt.populate     = false;
                opt.check_commit = true;
                try {
                    q4::os::host_buffer hb(sz, opt);
                    if (!hb.data() || hb.size() == 0u) break;
                    used_bytes_.fetch_add(static_cast<uint64_t>(hb.size()), std::memory_order_relaxed);
                    to_touch[nd].emplace_back(hb.data(), hb.size());
                    arenas_[nd].push_back(ArenaChunk{std::move(hb), 0u});
                    left = (left > sz) ? (left - sz) : 0ull;
                } catch (...) {
                    break;
                }
            }
        }
    }

    if (to_touch[0].empty() && to_touch[1].empty()) return;

    // First-touch fresh arenas strictly on local-socket workers while per-node room is clean
    // so 2 MB THP pages land 100% on their home socket without cross-NUMA spills.
    const bool strict_numa_touch = (n_parts_ >= 2 && pool && pool->numa_nodes() >= 2 && pool->node_threads(1) > 0);
    if (pool && pool->size() > 1) {
        std::lock_guard<std::mutex> clk(copy_mtx_);
        std::atomic<size_t> next_t[2];
        next_t[0].store(0u, std::memory_order_relaxed);
        next_t[1].store(0u, std::memory_order_relaxed);
        const size_t lim0 = to_touch[0].size();
        const size_t lim1 = to_touch[1].size();
        const int    np   = n_parts_;
        pool->run_workers([&](int /*wid*/, int nd) {
            const int    pref  = (np >= 2 && nd == 1) ? 1 : 0;
            const size_t lp    = (pref == 0) ? lim0 : lim1;
            for (;;) {
                const size_t idx = next_t[pref].fetch_add(1u, std::memory_order_relaxed);
                if (idx >= lp) break;
                q4::os::populate_fresh_pages(to_touch[pref][idx].first, to_touch[pref][idx].second);
            }
            if (np >= 2 && !strict_numa_touch) {
                const int    other = 1 - pref;
                const size_t lo    = (other == 0) ? lim0 : lim1;
                for (;;) {
                    const size_t idx = next_t[other].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lo) break;
                    q4::os::populate_fresh_pages(to_touch[other][idx].first, to_touch[other][idx].second);
                }
            }
        });
    } else {
        for (int nd = 0; nd < 2; ++nd) {
            for (const auto &seg : to_touch[nd]) {
                q4::os::populate_fresh_pages(seg.first, seg.second);
            }
        }
    }
}

size_t Exl3NumaColdStore::ensure_layer_experts(uint32_t il, const std::vector<Exl3ColdExpertSpec> &specs,
                                               ExpertWorkerPool *pool, bool release_mmap_pages) {
    if (il >= n_layers_ || specs.empty() || !slots_ || budget_bytes_ == 0ull) return 0u;
    const size_t base = static_cast<size_t>(il) * static_cast<size_t>(n_experts_);

    // Lock-free fast path: check whether any requested expert is missing.
    bool any_missing = false;
    for (const auto &sp : specs) {
        if (sp.expert_id >= n_experts_) continue;
        if (slots_[base + sp.expert_id].load(std::memory_order_acquire) == nullptr) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) return 0u;

    struct CopyJob {
        size_t              slot_idx = 0;
        StoredExpert       *node     = nullptr;
        Exl3TrellisPieceRef src[3]{};
        uint8_t            *dst_part[3][2]{};
        uint16_t           *dst_suh[3]{};
        uint16_t           *dst_svh[3]{};
    };
    std::vector<CopyJob> jobs;
    jobs.reserve(specs.size());

    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto &sp : specs) {
            if (sp.expert_id >= n_experts_) continue;
            const size_t sidx = base + sp.expert_id;
            if (slots_[sidx].load(std::memory_order_relaxed) != nullptr || claimed_[sidx] != 0u) continue;
            const Exl3TrellisPieceRef pcs[3] = {sp.w1, sp.w3, sp.w2};
            bool ok_dims = true;
            for (int m = 0; m < 3; ++m) {
                if (!pcs[m].trellis || !pcs[m].suh || !pcs[m].svh ||
                    pcs[m].n_in == 0u || pcs[m].n_out == 0u ||
                    (pcs[m].n_in & 15u) != 0u || (pcs[m].n_out & 15u) != 0u || pcs[m].k2 == 0u) {
                    ok_dims = false;
                    break;
                }
            }
            if (!ok_dims) continue;

            CopyJob jb{};
            jb.slot_idx = sidx;
            auto nd_uptr = std::make_unique<StoredExpert>();
            bool alloc_ok = true;
            for (int m = 0; m < 3 && alloc_ok; ++m) {
                jb.src[m] = pcs[m];
                auto &sm  = nd_uptr->mats[m];
                sm.n_in     = pcs[m].n_in;
                sm.n_out    = pcs[m].n_out;
                sm.k2       = pcs[m].k2;
                sm.codebook = pcs[m].codebook;
                split_exl3_cols(pcs[m].n_out, n_parts_, sm.part_tc0, sm.part_tcn, sm.n_parts);
                const size_t k_tiles = static_cast<size_t>(pcs[m].n_in / 16u);
                const size_t tile_b  = static_cast<size_t>(4u * pcs[m].k2) * sizeof(uint32_t);
                for (uint8_t p = 0u; p < sm.n_parts; ++p) {
                    const size_t pb = k_tiles * static_cast<size_t>(sm.part_tcn[p]) * tile_b;
                    uint8_t *ptr    = alloc_from_arena_locked(static_cast<int>(p), pb, 64u);
                    if (!ptr) {
                        alloc_ok = false;
                        break;
                    }
                    jb.dst_part[m][p]  = ptr;
                    sm.part_trellis[p] = ptr;
                }
                if (!alloc_ok) break;
                const size_t suh_b = static_cast<size_t>(pcs[m].n_in) * sizeof(uint16_t);
                const size_t svh_b = static_cast<size_t>(pcs[m].n_out) * sizeof(uint16_t);
                uint8_t *pu        = alloc_from_arena_locked(0, suh_b, 64u);
                uint8_t *pv        = alloc_from_arena_locked(0, svh_b, 64u);
                if (!pu || !pv) {
                    alloc_ok = false;
                    break;
                }
                jb.dst_suh[m] = reinterpret_cast<uint16_t *>(pu);
                jb.dst_svh[m] = reinterpret_cast<uint16_t *>(pv);
                sm.suh        = jb.dst_suh[m];
                sm.svh        = jb.dst_svh[m];
            }
            if (!alloc_ok) break;  // Budget exhausted; remaining experts stay on direct mmap fallback.
            claimed_[sidx] = 1u;
            jb.node        = nd_uptr.get();
            owned_nodes_.push_back(std::move(nd_uptr));
            jobs.push_back(jb);
        }
    }

    if (jobs.empty()) return 0u;

    auto copy_part_job = [&](const CopyJob &jb, int target_part) {
        for (int m = 0; m < 3; ++m) {
            const auto &src = jb.src[m];
            const auto &sm  = jb.node->mats[m];
            const size_t k_tiles = static_cast<size_t>(src.n_in / 16u);
            const size_t n_tiles = static_cast<size_t>(src.n_out / 16u);
            const size_t tile_b  = static_cast<size_t>(4u * src.k2) * sizeof(uint32_t);
            const size_t src_row_b = n_tiles * tile_b;
            if (target_part == 0) {
                std::memcpy(jb.dst_suh[m], src.suh, static_cast<size_t>(src.n_in) * sizeof(uint16_t));
                std::memcpy(jb.dst_svh[m], src.svh, static_cast<size_t>(src.n_out) * sizeof(uint16_t));
            }
            if (target_part < static_cast<int>(sm.n_parts)) {
                const uint8_t p      = static_cast<uint8_t>(target_part);
                const size_t dst_rb  = static_cast<size_t>(sm.part_tcn[p]) * tile_b;
                const size_t col_off = static_cast<size_t>(sm.part_tc0[p]) * tile_b;
                uint8_t *dst_base    = jb.dst_part[m][p];
                if (sm.n_parts == 1u) {
                    std::memcpy(dst_base, src.trellis, k_tiles * src_row_b);
                } else {
                    for (size_t ks = 0; ks < k_tiles; ++ks) {
                        std::memcpy(dst_base + ks * dst_rb, src.trellis + ks * src_row_b + col_off, dst_rb);
                    }
                }
            }
        }
    };

    if (pool && pool->size() > 1 && (jobs.size() >= 2u || n_parts_ >= 2)) {
        // Serialize pool->run_workers across concurrent stage/rank callers (single-caller barrier).
        std::lock_guard<std::mutex> clk(copy_mtx_);
        // First-touch each NUMA part strictly from workers pinned to that NUMA node (NO cross-node
        // work-stealing when both sockets have workers!) so physical pages land strictly on the matching socket!
        const bool strict_numa_copy = (n_parts_ >= 2 && pool->numa_nodes() >= 2 && pool->node_threads(1) > 0);
        std::atomic<size_t> next_p[2];
        next_p[0].store(0u, std::memory_order_relaxed);
        next_p[1].store(0u, std::memory_order_relaxed);
        const size_t n_j = jobs.size();
        const int np     = n_parts_;
        pool->run_workers([&](int /*wid*/, int nd) {
            const int pref  = (np >= 2 && nd == 1) ? 1 : 0;
            const int other = 1 - pref;
            for (;;) {
                const size_t idx = next_p[pref].fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_j) break;
                copy_part_job(jobs[idx], pref);
            }
            if (np >= 2 && !strict_numa_copy) {
                for (;;) {
                    const size_t idx = next_p[other].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_j) break;
                    copy_part_job(jobs[idx], other);
                }
            }
        });
    } else {
        for (const auto &jb : jobs) {
            copy_part_job(jb, 0);
            if (n_parts_ >= 2) copy_part_job(jb, 1);
        }
    }

    if (release_mmap_pages) {
        for (const auto &jb : jobs) {
            for (int m = 0; m < 3; ++m) {
                const auto &src = jb.src[m];
                const size_t tr_b = static_cast<size_t>(src.n_in / 16u) * static_cast<size_t>(src.n_out / 16u) *
                                    static_cast<size_t>(4u * src.k2) * sizeof(uint32_t);
                q4::os::advise_dontneed_mapping(src.trellis, tr_b);
            }
        }
    }

    for (const auto &jb : jobs) {
        slots_[jb.slot_idx].store(jb.node, std::memory_order_release);
    }
    stored_experts_.fetch_add(static_cast<uint64_t>(jobs.size()), std::memory_order_relaxed);
    return jobs.size();
}

bool Exl3NumaColdStore::lookup_piece(uint32_t il, uint32_t eid, uint32_t mat_idx,
                                     Exl3TrellisPieceRef &out) const noexcept {
    if (il >= n_layers_ || eid >= n_experts_ || mat_idx >= 3u || !slots_) return false;
    const StoredExpert *node =
        slots_[static_cast<size_t>(il) * static_cast<size_t>(n_experts_) + eid].load(std::memory_order_acquire);
    if (!node) return false;
    const auto &sm     = node->mats[mat_idx];
    out.trellis        = sm.part_trellis[0];
    out.suh            = sm.suh;
    out.svh            = sm.svh;
    out.n_in           = sm.n_in;
    out.n_out          = sm.n_out;
    out.k2             = sm.k2;
    out.codebook       = sm.codebook;
    out.numa_part[0]   = sm.part_trellis[0];
    out.numa_part[1]   = sm.part_trellis[1];
    out.numa_tc0[0]    = sm.part_tc0[0];
    out.numa_tc0[1]    = sm.part_tc0[1];
    out.numa_tcn[0]    = sm.part_tcn[0];
    out.numa_tcn[1]    = sm.part_tcn[1];
    out.numa_parts     = sm.n_parts;
    return true;
}

bool Exl3NumaColdStore::copy_piece_slice(uint32_t il, uint32_t eid, uint32_t mat_idx,
                                         uint32_t k_off, uint32_t k_len, uint32_t n_off, uint32_t n_len,
                                         uint8_t *dst_trellis, uint16_t *dst_suh,
                                         uint16_t *dst_svh) const noexcept {
    if (il >= n_layers_ || eid >= n_experts_ || mat_idx >= 3u || !slots_ ||
        !dst_trellis || !dst_suh || !dst_svh) {
        return false;
    }
    const StoredExpert *node =
        slots_[static_cast<size_t>(il) * static_cast<size_t>(n_experts_) + eid].load(std::memory_order_acquire);
    if (!node) return false;
    const auto &sm = node->mats[mat_idx];
    if ((k_off & 15u) != 0u || (k_len & 15u) != 0u || (n_off & 15u) != 0u || (n_len & 15u) != 0u ||
        k_off + k_len > sm.n_in || n_off + n_len > sm.n_out) {
        return false;
    }
    const uint32_t ks0    = k_off / 16u;
    const uint32_t kt_req = k_len / 16u;
    const uint32_t req0   = n_off / 16u;
    const uint32_t req1   = (n_off + n_len) / 16u;
    const uint32_t nt_req = req1 - req0;
    const size_t   tile_b = static_cast<size_t>(4u * sm.k2) * sizeof(uint32_t);
    const size_t   dst_rb = static_cast<size_t>(nt_req) * tile_b;

    for (uint8_t p = 0u; p < sm.n_parts; ++p) {
        const uint32_t p0  = sm.part_tc0[p];
        const uint32_t p1  = p0 + sm.part_tcn[p];
        const uint32_t ov0 = std::max(req0, p0);
        const uint32_t ov1 = std::min(req1, p1);
        if (ov0 >= ov1) continue;
        const size_t seg_b   = static_cast<size_t>(ov1 - ov0) * tile_b;
        const size_t src_rb  = static_cast<size_t>(sm.part_tcn[p]) * tile_b;
        const size_t src_col = static_cast<size_t>(ov0 - p0) * tile_b;
        const size_t dst_col = static_cast<size_t>(ov0 - req0) * tile_b;
        const uint8_t *src_p = sm.part_trellis[p];
        if (ov0 == req0 && ov1 == req1 && ov0 == p0 && ov1 == p1) {
            std::memcpy(dst_trellis, src_p + static_cast<size_t>(ks0) * src_rb,
                        static_cast<size_t>(kt_req) * src_rb);
        } else {
            for (uint32_t ks = 0; ks < kt_req; ++ks) {
                std::memcpy(dst_trellis + static_cast<size_t>(ks) * dst_rb + dst_col,
                            src_p + static_cast<size_t>(ks0 + ks) * src_rb + src_col, seg_b);
            }
        }
    }
    std::memcpy(dst_suh, sm.suh + k_off, static_cast<size_t>(k_len) * sizeof(uint16_t));
    std::memcpy(dst_svh, sm.svh + n_off, static_cast<size_t>(n_len) * sizeof(uint16_t));
    return true;
}

}  // namespace maya::exec
