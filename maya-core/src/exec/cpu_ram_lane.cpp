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
#include <sys/mman.h>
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
    // Respect explicit thread counts and MAYA_CPU_RAM_LANE_THREADS / MAYA_CPU_THREADS BEFORE auto-pinning.
    if (requested_threads > 0 || env_threads > 0) return false;
    // When auto-sizing (requested_threads <= 0 and no env override) on multi-core / multi-socket hosts
    // (>= 12 physical cores), automatically enable NUMA physical-core pinning + fast spin-wait so AVX-512
    // cold-expert overlap sustains full multi-socket memory bandwidth instead of capping at 16 unpinned threads.
    return q4::physical_core_count() >= 12;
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
    const int  env_threads  = resolve_env_cpu_lane_threads();
    const bool eff_numa_pin = resolve_cpu_lane_numa_pin(n_threads, env_threads, numa_pin);
    const int  req_threads  = (eff_numa_pin && n_threads <= 0 && env_threads <= 0)
                                  ? 0
                                  : resolve_cpu_lane_threads(n_threads, eff_numa_pin);
    worker_pool_            = std::make_unique<ExpertWorkerPool>(req_threads, eff_numa_pin);
    n_threads_              = worker_pool_ ? worker_pool_->size() : 1;
}

CpuRamExpertLane::~CpuRamExpertLane() {
    std::lock_guard<std::mutex> lk(gpu_exec_mtx_);
    if (pending_ops_ && (has_pending_gpu_ || pending_dirty_)) {
        try {
            pending_ops_->sync(pending_launch_);
            has_pending_gpu_ = false;
            pending_dirty_   = false;
            pending_ops_     = nullptr;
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
            has_pending_gpu_ = false;
            pending_dirty_   = false;
            pending_ops_     = nullptr;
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
        case q4::T_IQ1_S:
        case q4::T_IQ1_M:
            return true;
        case q4::T_IQ2_XXS:
        case q4::T_IQ2_XS:
        case q4::T_IQ2_S:
            // On AVX2 without AVX-512, pre-quantized gemm256_sgn_multirow beats hybrid_gemm by ~20%
            // and avoids per-tile activation re-quantization.
#if defined(__AVX512F__)
            return true;
#else
            return false;
#endif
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
            const float tv = cap * std::tanh(uv * inv_cap);
            const float rv = tv > 0.0f ? tv : 0.0f;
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
            for (int64_t m = 0; m < M; ++m) {
                q4::cpu::matvec(lane_, nullptr, w, x_in + static_cast<size_t>(m) * static_cast<size_t>(w.n_in),
                                y_out + static_cast<size_t>(m) * static_cast<size_t>(w.n_out));
            }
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
            const float tv = cap * std::tanh(uv * inv_cap);
            const float rv = tv > 0.0f ? tv : 0.0f;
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
        run_gemm(wg, scr.dn.data(), scr.g.data());
        run_gemm(wu, scr.dn.data(), scr.u.data());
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
        if (raw < 0 || static_cast<uint32_t>(raw) >= n_expert) {
            throw std::invalid_argument("CpuRamExpertLane::execute: expert id out of range");
        }
        const uint32_t eid = static_cast<uint32_t>(raw);
        if (!std::isfinite(args.h_wts[i])) {
            throw std::invalid_argument("CpuRamExpertLane::execute: non-finite routing weight");
        }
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
                pending_dirty_   = false;
                has_pending_gpu_ = false;
                pending_ops_     = nullptr;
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
            has_pending_gpu_ = false;
            pending_ops_     = nullptr;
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
    int32_t        cpu_t0       = T;
    int32_t        cpu_t1       = 0;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < k_used; ++k) {
            const size_t   sidx = static_cast<size_t>(t) * static_cast<size_t>(k_used) + static_cast<size_t>(k);
            const uint32_t eid  = static_cast<uint32_t>(args.h_sel[sidx]);
            const float    wt   = args.h_wts[sidx];
            if (use_cpu_lane && pool.is_ram_resident(args.group, eid)) {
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
                    self->has_pending_gpu_ = false;
                    self->pending_dirty_   = false;
                    self->pending_ops_     = nullptr;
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
                has_pending_gpu_ = false;
                pending_ops_     = nullptr;
            } catch (...) {
                pending_dirty_ = true;
                throw;
            }
        }
        gpu_work_armed = true;
        if (args.gpu_vram_batch_fn) {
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
                has_pending_gpu_ = false;
                pending_ops_     = nullptr;
            } catch (...) {
                pending_dirty_ = true;
                throw;
            }
        }
        if (buf_ops_ == &ops && buf_dev_ == launch.dev) {
            ops.sync(launch);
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

    // Single batched D2H of only the token rows [cpu_t0, cpu_t1) needed by RAM experts.
    ops.copy(launch, h_x_ptr, args.d_x + static_cast<size_t>(cpu_t0) * Esz, span_b);
    ops.sync(launch);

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
                const uint32_t eid = static_cast<uint32_t>(args.h_sel[i]);
                h_sel_ptr[i]       = (use_cpu_lane && pool.is_ram_resident(args.group, eid)) ? -1 : args.h_sel[i];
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

    if (nw > 1u && n_groups < nw * 4u) {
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
                const float *xr = h_x_ptr + static_cast<size_t>(g.tok_wt[m].first - cpu_t0) * Esz;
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

        // Pre-quantize input activations ONCE per expert group before Wave 1 so row-parallel slices
        // never redundantly re-quantize the same rows across every 128-row tile.
        std::vector<q4::cpu::act_rows>   up_acts(n_groups);
        std::vector<q4::cpu::act_format> up_fmts(n_groups, q4::cpu::act_format::none);
        for (size_t gi = 0; gi < n_groups; ++gi) {
            const auto &g = groups[gi];
            const auto w0 = make_view(args.act == MoEActKind::Relu2Clamped ? args.up_idx : args.gate_idx, g.eid, E, NFF);
            if (!use_hybrid_sprint_matvec(w0) && w0.type != q4::T_FITQ) {
                const auto fmt = q4::cpu::act_format_of(w0.type);
                if (fmt != q4::cpu::act_format::none) {
                    const int64_t M = static_cast<int64_t>(g.tok_wt.size());
                    up_acts[gi].prepare(lane_, fmt, cpu_x_pack_.data() + g.row_off * Esz, E, M, E);
                    up_fmts[gi] = fmt;
                }
            }
        }

        auto run_row_slice = [&](const q4::cpu::wmat_view &w, const float *x_in, const q4::cpu::act_rows *pre,
                                 q4::cpu::act_format pre_fmt, int64_t M,
                                 int64_t r0, int64_t r1, float *y_base, int64_t y_stride) {
            q4::cpu::wmat_view sub = w;
            sub.data               = static_cast<const uint8_t *>(w.data) + static_cast<size_t>(r0) * w.rb;
            sub.n_out              = static_cast<int32_t>(r1 - r0);
            if (use_hybrid_sprint_matvec(sub)) {
                q4::cpu::hybrid_gemm(sub, x_in, w.n_in, M, y_base + static_cast<size_t>(r0), y_stride, nullptr);
            } else if (pre != nullptr && pre_fmt != q4::cpu::act_format::none &&
                       w.type != q4::T_FITQ && q4::cpu::act_format_of(w.type) == pre_fmt) {
                q4::cpu::matmul_prequant(lane_, nullptr, sub, pre->rows(), M,
                                         y_base + static_cast<size_t>(r0), y_stride);
            } else {
                q4::cpu::matmul(lane_, nullptr, sub, x_in, w.n_in, M, y_base + static_cast<size_t>(r0), y_stride);
            }
        };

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
                const auto   &g   = groups[tk.gi];
                const int64_t M   = static_cast<int64_t>(g.tok_wt.size());
                const float  *xin = cpu_x_pack_.data() + g.row_off * Esz;
                const q4::cpu::act_rows *pre = (up_fmts[tk.gi] != q4::cpu::act_format::none) ? &up_acts[tk.gi] : nullptr;
                const auto pfmt              = up_fmts[tk.gi];
                if (args.act == MoEActKind::Relu2Clamped) {
                    const auto wu = make_view(args.up_idx, g.eid, E, NFF);
                    run_row_slice(wu, xin, pre, pfmt, M, tk.r0, tk.r1, cpu_gate_buf_.data() + g.row_off * NFFsz, NFF);
                } else if (args.merged_gu) {
                    const auto wgu = make_view(args.gate_idx, g.eid, E, 2 * NFF);
                    run_row_slice(wgu, xin, pre, pfmt, M, tk.r0, tk.r1, cpu_up_buf_.data() + g.row_off * 2u * NFFsz, 2LL * NFF);
                } else if (tk.which == 0u) {
                    const auto wg = make_view(args.gate_idx, g.eid, E, NFF);
                    run_row_slice(wg, xin, pre, pfmt, M, tk.r0, tk.r1, cpu_gate_buf_.data() + g.row_off * NFFsz, NFF);
                } else {
                    const auto wu = make_view(args.up_idx, g.eid, E, NFF);
                    run_row_slice(wu, xin, pre, pfmt, M, tk.r0, tk.r1, cpu_up_buf_.data() + g.row_off * NFFsz, NFF);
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

        // Activation (AVX-512 vectorized SwiGLU, parallel across groups when n_groups >= 2).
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
                    const float tv = cap * std::tanh(uv * inv_cap);
                    const float rv = tv > 0.0f ? tv : 0.0f;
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

        // Pre-quantize post-activation rows ONCE per expert group before Wave 2.
        std::vector<q4::cpu::act_rows>   dn_acts(n_groups);
        std::vector<q4::cpu::act_format> dn_fmts(n_groups, q4::cpu::act_format::none);
        for (size_t gi = 0; gi < n_groups; ++gi) {
            const auto &g = groups[gi];
            const auto wd = make_view(args.down_idx, g.eid, NFF, E);
            if (!use_hybrid_sprint_matvec(wd) && wd.type != q4::T_FITQ) {
                const auto fmt = q4::cpu::act_format_of(wd.type);
                if (fmt != q4::cpu::act_format::none) {
                    const int64_t M = static_cast<int64_t>(g.tok_wt.size());
                    dn_acts[gi].prepare(lane_, fmt, cpu_gate_buf_.data() + g.row_off * NFFsz, NFF, M, NFF);
                    dn_fmts[gi] = fmt;
                }
            }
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
                const q4::cpu::act_rows *pre = (dn_fmts[tk.gi] != q4::cpu::act_format::none) ? &dn_acts[tk.gi] : nullptr;
                run_row_slice(wd, cpu_gate_buf_.data() + g.row_off * NFFsz, pre, dn_fmts[tk.gi], M, tk.r0, tk.r1,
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
                eval_cpu_expert_batch_into(pool, args, groups[gi].eid, h_x_ptr, cpu_t0, groups[gi].tok_wt, scr,
                                           partials_ptr + groups[gi].row_off * Esz);
            }
        } else {
            worker_pool_->parallel_for(
                n_groups,
                [&](size_t g0, size_t g1) {
                    LocalScratch scr;
                    for (size_t gi = g0; gi < g1; ++gi) {
                        eval_cpu_expert_batch_into(pool, args, groups[gi].eid, h_x_ptr, cpu_t0, groups[gi].tok_wt, scr,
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
    ops.sync(launch);
    has_pending_gpu_ = false;
    pending_ops_     = nullptr;
    gpu_work_armed   = false;

    // Record routing picks & perform hysteresis-guarded RAM -> VRAM promotion behind #2166 fence.
    if (args.allow_rebalance) {
        gpu_work_armed = true;
        const uint32_t sw = pool.note_and_rebalance(ops, launch, args.group, args.h_sel, n_sel, args.max_swaps,
                                                    args.min_lead);
        promotions_.fetch_add(sw, std::memory_order_relaxed);
        pending_ops_     = &ops;
        pending_launch_  = launch;
        has_pending_gpu_ = true;
        gpu_work_armed   = false;
    }
}

uint64_t CpuRamExpertLane::eval_exl3_trellis_experts(const std::vector<Exl3CpuExpertTask> &tasks,
                                                     const float *h_x, uint32_t T, uint32_t E, uint32_t NFF,
                                                     float swiglu_limit, float *h_out) {
    if (tasks.empty() || T == 0u || E == 0u || NFF == 0u || !h_x || !h_out) return 0ull;
    std::lock_guard<std::mutex> lock(exl3_exec_mtx_);

    const size_t n_tasks = tasks.size();
    const int    nw      = worker_pool_ ? worker_pool_->size() : 1;
    const int    n_numa  = (worker_pool_ && worker_pool_->numa_nodes() > 1) ? worker_pool_->numa_nodes() : 1;

    // Order tasks by descending M (LPTF) for T > 1 so large prompt experts finish with <1% tail skew!
    // Output accumulation still iterates in original task order (0..n_tasks-1) for 100% deterministic sum.
    std::vector<size_t> order(n_tasks);
    for (size_t i = 0; i < n_tasks; ++i) order[i] = i;
    if (T > 1u && n_tasks > 1u) {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return tasks[a].token_weights.size() > tasks[b].token_weights.size();
        });
    }

    // Compute prefix offsets across all tasks' M-token slices so all scratch lives in flat grow-only vectors!
    std::vector<size_t> m_off(n_tasks + 1u, 0u);
    for (size_t i = 0; i < n_tasks; ++i) {
        m_off[i + 1u] = m_off[i] + tasks[i].token_weights.size();
    }
    const size_t total_m = m_off[n_tasks];
    if (total_m == 0u) return 0ull;

    const size_t need_e   = checked_mul_size(total_m, static_cast<size_t>(E), "exl3_need_e");
    const size_t need_nff = checked_mul_size(total_m, static_cast<size_t>(NFF), "exl3_need_nff");
    if (exl3_mx_.size() < need_e) exl3_mx_.resize(need_e);
    if (exl3_xrot1_.size() < need_e) exl3_xrot1_.resize(need_e);
    if (exl3_xrot3_.size() < need_e) exl3_xrot3_.resize(need_e);
    if (exl3_mg_.size() < need_nff) exl3_mg_.resize(need_nff);
    if (exl3_mu_.size() < need_nff) exl3_mu_.resize(need_nff);
    if (exl3_xrot2_.size() < need_nff) exl3_xrot2_.resize(need_nff);
    if (exl3_out_.size() < need_e) exl3_out_.resize(need_e);

    // Resolve cached NUMA node for each task's trellis pages (1 syscall ONCE per cold expert).
    std::vector<int> task_node(n_tasks, 0);
    if (n_numa >= 2) {
        for (size_t i = 0; i < n_tasks; ++i) {
            const void *p = tasks[i].w1.trellis;
            auto it = exl3_numa_cache_.find(p);
            if (it != exl3_numa_cache_.end()) {
                task_node[i] = it->second;
            } else {
                const int nd = query_ptr_numa_node(p);
                const int clamped = (nd >= 0 && nd < n_numa) ? nd : 0;
                exl3_numa_cache_.emplace(p, clamped);
                task_node[i] = clamped;
            }
        }
    }

    auto prep_w13 = [&](size_t i) {
        const auto &tk = tasks[i];
        const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
        if (M == 0u) return;
        float *mx = exl3_mx_.data() + m_off[i] * static_cast<size_t>(E);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(mx + static_cast<size_t>(m) * E,
                        h_x + static_cast<size_t>(tk.token_weights[m].first) * E,
                        static_cast<size_t>(E) * sizeof(float));
        }
        maya::exl3::trellis_pre_had128(mx, E, tk.w1.suh, exl3_xrot1_.data() + m_off[i] * static_cast<size_t>(E), E, M);
        maya::exl3::trellis_pre_had128(mx, E, tk.w3.suh, exl3_xrot3_.data() + m_off[i] * static_cast<size_t>(E), E, M);
    };

    auto mid_swiglu = [&](size_t i) {
        const auto &tk = tasks[i];
        const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
        if (M == 0u) return;
        float *mg = exl3_mg_.data() + m_off[i] * static_cast<size_t>(NFF);
        float *mu = exl3_mu_.data() + m_off[i] * static_cast<size_t>(NFF);
        maya::exl3::trellis_post_had128(mg, tk.w1.svh, mg, NFF, NFF, M, false, nullptr);
        maya::exl3::trellis_post_had128(mu, tk.w3.svh, mu, NFF, NFF, M, false, nullptr);
        const size_t mn = static_cast<size_t>(M) * NFF;
        apply_swiglu_vec(mg, mu, mn, swiglu_limit);
        maya::exl3::trellis_pre_had128(mg, NFF, tk.w2.suh,
                                       exl3_xrot2_.data() + m_off[i] * static_cast<size_t>(NFF), NFF, M);
    };

    auto post_w2 = [&](size_t i) {
        const auto &tk = tasks[i];
        const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
        if (M == 0u) return;
        float *yr = exl3_out_.data() + m_off[i] * static_cast<size_t>(E);
        maya::exl3::trellis_post_had128(yr, tk.w2.svh, yr, E, E, M, false, nullptr);
    };

    // Build NUMA-partitioned work item lists for w1+w3 and w2 (4-tile blocks align with 4-tc AVX-512 kernel!).
    const uint32_t nff_tiles = NFF / 16u;
    const uint32_t blk_up    = (n_tasks <= 16u) ? 4u : 8u;
    const uint32_t nblk_up   = static_cast<uint32_t>((static_cast<uint64_t>(nff_tiles) + blk_up - 1u) / blk_up);
    const uint32_t e_tiles   = E / 16u;
    const uint32_t blk_dn    = (n_tasks <= 16u) ? 4u : 8u;
    const uint32_t nblk_dn   = static_cast<uint32_t>((static_cast<uint64_t>(e_tiles) + blk_dn - 1u) / blk_dn);

    struct SliceItem {
        size_t   ti;
        uint32_t tc0;
        uint32_t tc1;
        uint8_t  is_w3;
        int8_t   part_idx;  // -1 = direct trellis, 0/1 = NUMA column-split part
    };

    std::vector<SliceItem> up_node[2];
    std::vector<SliceItem> dn_node[2];
    up_node[0].reserve(n_tasks * 2u * nblk_up);
    dn_node[0].reserve(n_tasks * nblk_dn);
    auto push_piece_slices = [&](size_t ti, const Exl3TrellisPieceRef &pc, uint32_t full_tiles, uint32_t blk,
                                 uint8_t is_w3, int fallback_nd, std::vector<SliceItem> (&dst)[2]) {
        if (pc.numa_parts >= 1u && pc.numa_parts <= 2u) {
            for (uint8_t p = 0u; p < pc.numa_parts; ++p) {
                const uint32_t p_tiles = pc.numa_tcn[p];
                if (p_tiles == 0u || pc.numa_part[p] == nullptr) continue;
                const int nd = (n_numa >= 2 && p == 1u) ? 1 : 0;
                const uint32_t nb = static_cast<uint32_t>((static_cast<uint64_t>(p_tiles) + blk - 1u) / blk);
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint64_t tc0 = static_cast<uint64_t>(b) * blk;
                    const uint64_t tc1 = std::min<uint64_t>(tc0 + blk, p_tiles);
                    dst[nd].push_back(SliceItem{ti, static_cast<uint32_t>(tc0), static_cast<uint32_t>(tc1),
                                                is_w3, static_cast<int8_t>(p)});
                }
            }
            return;
        }
        const uint32_t nb = static_cast<uint32_t>((static_cast<uint64_t>(full_tiles) + blk - 1u) / blk);
        for (uint32_t b = 0; b < nb; ++b) {
            const uint64_t tc0 = static_cast<uint64_t>(b) * blk;
            const uint64_t tc1 = std::min<uint64_t>(tc0 + blk, full_tiles);
            dst[fallback_nd].push_back(SliceItem{ti, static_cast<uint32_t>(tc0), static_cast<uint32_t>(tc1),
                                                 is_w3, static_cast<int8_t>(-1)});
        }
    };
    for (size_t oi = 0; oi < n_tasks; ++oi) {
        const size_t ti = order[oi];
        if (tasks[ti].token_weights.empty()) continue;
        const int nd = (n_numa >= 2 && task_node[ti] == 1) ? 1 : 0;
        push_piece_slices(ti, tasks[ti].w1, nff_tiles, blk_up, 0u, nd, up_node);
        push_piece_slices(ti, tasks[ti].w3, nff_tiles, blk_up, 1u, nd, up_node);
        push_piece_slices(ti, tasks[ti].w2, e_tiles, blk_dn, 0u, nd, dn_node);
    }

    auto run_up = [&](const SliceItem &it) {
        const auto &tk   = tasks[it.ti];
        const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
        const auto &pc   = it.is_w3 ? tk.w3 : tk.w1;
        const float *xr  = (it.is_w3 ? exl3_xrot3_.data() : exl3_xrot1_.data()) + m_off[it.ti] * static_cast<size_t>(E);
        float       *yr  = (it.is_w3 ? exl3_mu_.data() : exl3_mg_.data()) + m_off[it.ti] * static_cast<size_t>(NFF);
        if (it.part_idx >= 0) {
            const uint8_t p = static_cast<uint8_t>(it.part_idx);
            maya::exl3::trellis_mm_nslice(pc.numa_part[p], pc.n_in, pc.numa_tcn[p] * 16u, pc.k2, pc.codebook,
                                          xr, yr + static_cast<size_t>(pc.numa_tc0[p]) * 16u, M,
                                          it.tc0, it.tc1, pc.n_out);
        } else {
            maya::exl3::trellis_mm_nslice(pc.trellis, pc.n_in, pc.n_out, pc.k2, pc.codebook, xr, yr, M, it.tc0, it.tc1);
        }
    };
    auto run_dn = [&](const SliceItem &it) {
        const auto &tk   = tasks[it.ti];
        const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
        const auto &pc   = tk.w2;
        const float *xr  = exl3_xrot2_.data() + m_off[it.ti] * static_cast<size_t>(NFF);
        float       *yr  = exl3_out_.data() + m_off[it.ti] * static_cast<size_t>(E);
        if (it.part_idx >= 0) {
            const uint8_t p = static_cast<uint8_t>(it.part_idx);
            maya::exl3::trellis_mm_nslice(pc.numa_part[p], pc.n_in, pc.numa_tcn[p] * 16u, pc.k2, pc.codebook,
                                          xr, yr + static_cast<size_t>(pc.numa_tc0[p]) * 16u, M,
                                          it.tc0, it.tc1, pc.n_out);
        } else {
            maya::exl3::trellis_mm_nslice(pc.trellis, pc.n_in, pc.n_out, pc.k2, pc.codebook,
                                          xr, yr, M, it.tc0, it.tc1);
        }
    };

    if (!worker_pool_ || nw <= 1) {
        for (size_t i = 0; i < n_tasks; ++i) prep_w13(i);
        for (int nd = 0; nd < 2; ++nd) {
            for (const auto &it : up_node[nd]) run_up(it);
        }
        for (size_t i = 0; i < n_tasks; ++i) mid_swiglu(i);
        for (int nd = 0; nd < 2; ++nd) {
            for (const auto &it : dn_node[nd]) run_dn(it);
        }
        for (size_t i = 0; i < n_tasks; ++i) post_w2(i);
    } else {
        // Step 1: Parallel pre-Had128 across tasks (fast spin-barrier).
        if (n_tasks >= 2u) {
            std::atomic<size_t> prep_next{0u};
            worker_pool_->run_workers([&](int /*wid*/, int /*nd*/) {
                for (;;) {
                    const size_t i = prep_next.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= n_tasks) break;
                    prep_w13(i);
                }
            });
        } else {
            prep_w13(0u);
        }

        // Step 2: NUMA-local work-stealing w1+w3 across all physical cores (local node first, then help peer!).
        {
            std::atomic<size_t> next_up[2];
            next_up[0].store(0u, std::memory_order_relaxed);
            next_up[1].store(0u, std::memory_order_relaxed);
            const size_t lim0 = up_node[0].size();
            const size_t lim1 = up_node[1].size();
            worker_pool_->run_workers([&](int /*wid*/, int nd) {
                const int pref  = (n_numa >= 2 && nd == 1) ? 1 : 0;
                const int other = 1 - pref;
                const size_t lp = (pref == 0) ? lim0 : lim1;
                const size_t lo = (other == 0) ? lim0 : lim1;
                for (;;) {
                    const size_t idx = next_up[pref].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lp) break;
                    run_up(up_node[pref][idx]);
                }
                for (;;) {
                    const size_t idx = next_up[other].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lo) break;
                    run_up(up_node[other][idx]);
                }
            });
        }

        // Step 3: Parallel post-Had128(w1/w3) + SwiGLU + pre-Had128(w2).
        if (n_tasks >= 2u) {
            std::atomic<size_t> mid_next{0u};
            worker_pool_->run_workers([&](int /*wid*/, int /*nd*/) {
                for (;;) {
                    const size_t i = mid_next.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= n_tasks) break;
                    mid_swiglu(i);
                }
            });
        } else {
            mid_swiglu(0u);
        }

        // Step 4: NUMA-local work-stealing w2 across all physical cores.
        {
            std::atomic<size_t> next_dn[2];
            next_dn[0].store(0u, std::memory_order_relaxed);
            next_dn[1].store(0u, std::memory_order_relaxed);
            const size_t lim0 = dn_node[0].size();
            const size_t lim1 = dn_node[1].size();
            worker_pool_->run_workers([&](int /*wid*/, int nd) {
                const int pref  = (n_numa >= 2 && nd == 1) ? 1 : 0;
                const int other = 1 - pref;
                const size_t lp = (pref == 0) ? lim0 : lim1;
                const size_t lo = (other == 0) ? lim0 : lim1;
                for (;;) {
                    const size_t idx = next_dn[pref].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lp) break;
                    run_dn(dn_node[pref][idx]);
                }
                for (;;) {
                    const size_t idx = next_dn[other].fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lo) break;
                    run_dn(dn_node[other][idx]);
                }
            });
        }

        // Step 5: Parallel post-Had128(w2).
        if (n_tasks >= 2u) {
            std::atomic<size_t> post_next{0u};
            worker_pool_->run_workers([&](int /*wid*/, int /*nd*/) {
                for (;;) {
                    const size_t i = post_next.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= n_tasks) break;
                    post_w2(i);
                }
            });
        } else {
            post_w2(0u);
        }
    }

    // Step 6: Deterministic original-task-order weighted accumulation into h_out[T, E].
    // Parallelize across disjoint token ranges for T >= 8 (zero atomics, identical accumulation order!).
    if (worker_pool_ && nw > 1 && T >= 8u && total_m >= 16u) {
        std::vector<std::vector<std::pair<const float *, float>>> tok_contribs(T);
        for (size_t i = 0; i < n_tasks; ++i) {
            const auto &tk   = tasks[i];
            const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
            const float *rows = exl3_out_.data() + m_off[i] * static_cast<size_t>(E);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t tok = tk.token_weights[m].first;
                if (tok < T) {
                    tok_contribs[tok].emplace_back(rows + static_cast<size_t>(m) * E, tk.token_weights[m].second);
                }
            }
        }
        std::atomic<uint32_t> next_t{0u};
        worker_pool_->run_workers([&](int /*wid*/, int /*nd*/) {
            for (;;) {
                const uint32_t tok = next_t.fetch_add(1u, std::memory_order_relaxed);
                if (tok >= T) break;
                const auto &cs = tok_contribs[tok];
                if (cs.empty()) continue;
                float *dst = h_out + static_cast<size_t>(tok) * E;
                for (const auto &pr : cs) {
                    const float *src = pr.first;
                    const float  wt  = pr.second;
                    for (uint32_t e = 0; e < E; ++e) {
                        dst[e] += src[e] * wt;
                    }
                }
            }
        });
    } else {
        for (size_t i = 0; i < n_tasks; ++i) {
            const auto &tk   = tasks[i];
            const uint32_t M = static_cast<uint32_t>(tk.token_weights.size());
            const float *rows = exl3_out_.data() + m_off[i] * static_cast<size_t>(E);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t tok = tk.token_weights[m].first;
                const float    wt  = tk.token_weights[m].second;
                float       *dst   = h_out + static_cast<size_t>(tok) * E;
                const float *src   = rows + static_cast<size_t>(m) * E;
                for (uint32_t e = 0; e < E; ++e) {
                    dst[e] += src[e] * wt;
                }
            }
        }
    }

    cpu_expert_evals_.fetch_add(total_m, std::memory_order_relaxed);
    return total_m;
}

namespace {

inline void advise_dontneed_interior(const void *ptr, size_t nbytes) noexcept {
#if defined(__linux__)
    if (!ptr || nbytes < 8192u) return;
    const size_t pg = q4::os::page_size();
    if (pg == 0u) return;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t end   = start + nbytes;
    const uintptr_t p0    = (start + pg - 1u) & ~(pg - 1u);
    const uintptr_t p1    = end & ~(pg - 1u);
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void *>(p0), static_cast<size_t>(p1 - p0), MADV_DONTNEED);
    }
#else
    (void) ptr;
    (void) nbytes;
#endif
}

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
    const uint64_t half_b = budget_bytes_ / 2ull;
    if (half_b > 0ull && half_b < (64ull << 20)) {
        chunk_bytes_ = static_cast<size_t>(std::max<uint64_t>(4ull << 20, half_b));
    } else {
        chunk_bytes_ = 64ull << 20;
    }
}

Exl3NumaColdStore::~Exl3NumaColdStore() = default;

uint8_t *Exl3NumaColdStore::alloc_from_arena_locked(int node, size_t nbytes, size_t align) {
    if (nbytes == 0u) return nullptr;
    const int nd = (node == 1 && n_parts_ >= 2) ? 1 : 0;
    auto align_up = [](size_t v, size_t a) -> size_t {
        return (a <= 1u) ? v : ((v + a - 1u) & ~(a - 1u));
    };
    auto &chunks = arenas_[nd];
    if (!chunks.empty()) {
        auto &bk = chunks.back();
        const size_t off = align_up(bk.used, align);
        if (off <= bk.buf.size() && nbytes <= bk.buf.size() - off) {
            bk.used = off + nbytes;
            return static_cast<uint8_t *>(bk.buf.data()) + off;
        }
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
        return static_cast<uint8_t *>(chunks.back().buf.data());
    } catch (...) {
        return nullptr;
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
        // First-touch each NUMA part from workers pinned to that NUMA node so physical pages
        // land strictly on the matching socket!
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
            if (np >= 2) {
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
                advise_dontneed_interior(src.trellis, tr_b);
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
