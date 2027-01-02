// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// multi_gpu_tp.cpp - Reusable intra-layer TP (TP=2/3/4/8) & asymmetric Lead+Helper
// execution primitives wired directly to TpA2aCommunicator (1-hop P2P BF16 AllReduce
// + automatic cross-device read-probe fallback to P2pA2aCopy / HostSummerBf16),
// TP graph coordination, replicated shared experts, and homogeneous head_tp with
// the mandatory DFly2.1 guard (012242b5).
#include "multi_gpu_tp.h"

#include "ds4_v1243_policy.h"
#include "expert_pool.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_norm.h"
#include "q4_quant.h"
#include "src/draft/draft_policy_h41k.h"
#include "tp_worker_pool.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#define MAYA_TP_AR_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define MAYA_TP_AR_X86 0
#endif

namespace maya::exec {

namespace {

std::atomic<uint64_t> g_live_tp_comms{0};
std::atomic<uint64_t> g_total_tp_comms_created{0};
std::atomic<uint64_t> g_total_tp_destroy_failures{0};

q4_launch make_launch(int dev, bool repeatable) {
    q4_launch l{};
    l.dev   = dev;
    l.queue = q4_queue_compute;
    if (!repeatable) {
        l.mode.fast        = 1;
        l.mode.any_fast    = 1;
        l.mode.prompt_fast = 1;
    }
    return l;
}

TpAllReduceTransport env_override_transport(TpAllReduceTransport requested, bool repeatable) {
    const char *mode = requested == TpAllReduceTransport::Auto ? std::getenv("MAYA_TP_ALLREDUCE_MODE") : nullptr;
    return resolve_tp_allreduce_transport(requested, repeatable, std::getenv("MAYA_Q4_GPU_PEER"), mode);
}

// Convert our transport enum to maya::tp::AllReduceMode wire value:
//   0 = Auto, 1 = P2pA2aDirect, 2 = P2pA2aCopy, 3 = HostSummerBf16
uint8_t transport_to_a2a_mode(TpAllReduceTransport t) {
    switch (t) {
        case TpAllReduceTransport::P2pBf16Direct: return 1u;
        case TpAllReduceTransport::P2pBf16Copy:   return 2u;
        case TpAllReduceTransport::HostBf16:      return 3u;
        case TpAllReduceTransport::Auto:
        case TpAllReduceTransport::ExactFp64:
        default:                                  return 0u;
    }
}

TpAllReduceTransport a2a_mode_to_transport(uint8_t m) {
    switch (m) {
        case 1u: return TpAllReduceTransport::P2pBf16Direct;
        case 2u: return TpAllReduceTransport::P2pBf16Copy;
        case 3u: return TpAllReduceTransport::HostBf16;
        default: return TpAllReduceTransport::HostBf16;
    }
}

template <typename ActiveFn, typename WorkFn>
void run_ranks_with_join_guard(size_t n_ranks, size_t main_rank, ActiveFn &&is_active, WorkFn &&work) {
    std::vector<std::thread> workers;
    workers.reserve(n_ranks);
    std::mutex         err_mu;
    std::exception_ptr first_err;
    auto capture_err = [&](std::exception_ptr ep) noexcept {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = ep;
    };
    struct JoinGuard {
        std::vector<std::thread> &threads;
        ~JoinGuard() {
            for (auto &t : threads) {
                if (t.joinable()) t.join();
            }
        }
    } join_guard{workers};

    for (size_t r = 0u; r < n_ranks; ++r) {
        if (r == main_rank || !is_active(r)) continue;
        workers.emplace_back([&, r]() {
            try {
                work(r);
            } catch (...) {
                capture_err(std::current_exception());
            }
        });
    }
    if (is_active(main_rank)) {
        try {
            work(main_rank);
        } catch (...) {
            capture_err(std::current_exception());
        }
    }
    for (auto &t : workers) {
        if (t.joinable()) t.join();
    }
    if (first_err) {
        std::rethrow_exception(first_err);
    }
}

bool is_timeout_message(const char *msg) noexcept {
    if (!msg) return false;
    std::string lo(msg);
    for (char &c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return lo.find("timeout") != std::string::npos || lo.find("timed out") != std::string::npos;
}

// Exact IEEE-754 deterministic FP64 reduction over [begin, end):
//   out[i] = float((((0.0 + double(ptrs[0][i])) + double(ptrs[1][i])) + ...) + double(ptrs[m-1][i]))
// Preserves strict ascending rank order (no reassociation) and sign-of-zero identity.
void reduce_fp64_scalar(const float *const *ptrs, size_t m, float *out, size_t begin, size_t end) noexcept {
    for (size_t i = begin; i < end; ++i) {
        double acc = 0.0;
        for (size_t k = 0u; k < m; ++k) {
            acc += static_cast<double>(ptrs[k][i]);
        }
        out[i] = static_cast<float>(acc);
    }
}

#if MAYA_TP_AR_X86
bool tp_ar_has_avx512() noexcept {
#if defined(_MSC_VER)
    int info1[4] = {};
    __cpuid(info1, 1);
    const bool osxsave = (info1[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    if ((_xgetbv(0) & 0xE6u) != 0xE6u) return false;
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 16)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

bool tp_ar_has_avx2() noexcept {
#if defined(_MSC_VER)
    int info1[4] = {};
    __cpuid(info1, 1);
    const bool osxsave = (info1[2] & (1 << 27)) != 0;
    const bool avx     = (info1[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    if ((_xgetbv(0) & 0x06u) != 0x06u) return false;
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
void reduce_fp64_avx512(const float *const *ptrs, size_t m, float *out, size_t begin, size_t end) noexcept {
    size_t i = begin;
    const __m512d zero = _mm512_setzero_pd();
    if (m == 4u) {
        const float *p0 = ptrs[0];
        const float *p1 = ptrs[1];
        const float *p2 = ptrs[2];
        const float *p3 = ptrs[3];
        for (; i + 16u <= end; i += 16u) {
            __m512d a0 = _mm512_add_pd(zero, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + i)));
            __m512d a1 = _mm512_add_pd(zero, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + i + 8u)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + i)));
            a1         = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + i + 8u)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p2 + i)));
            a1         = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_loadu_ps(p2 + i + 8u)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p3 + i)));
            a1         = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_loadu_ps(p3 + i + 8u)));
            _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(a0));
            _mm256_storeu_ps(out + i + 8u, _mm512_cvtpd_ps(a1));
        }
        for (; i + 8u <= end; i += 8u) {
            __m512d a0 = _mm512_add_pd(zero, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + i)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + i)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p2 + i)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p3 + i)));
            _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(a0));
        }
    } else if (m == 2u) {
        const float *p0 = ptrs[0];
        const float *p1 = ptrs[1];
        for (; i + 16u <= end; i += 16u) {
            __m512d a0 = _mm512_add_pd(zero, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + i)));
            __m512d a1 = _mm512_add_pd(zero, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + i + 8u)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + i)));
            a1         = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + i + 8u)));
            _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(a0));
            _mm256_storeu_ps(out + i + 8u, _mm512_cvtpd_ps(a1));
        }
        for (; i + 8u <= end; i += 8u) {
            __m512d a0 = _mm512_add_pd(zero, _mm512_cvtps_pd(_mm256_loadu_ps(p0 + i)));
            a0         = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p1 + i)));
            _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(a0));
        }
    } else {
        for (; i + 8u <= end; i += 8u) {
            __m512d a0 = zero;
            for (size_t k = 0u; k < m; ++k) {
                a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(ptrs[k] + i)));
            }
            _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(a0));
        }
    }
    if (i < end) {
        reduce_fp64_scalar(ptrs, m, out, i, end);
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void reduce_fp64_avx2(const float *const *ptrs, size_t m, float *out, size_t begin, size_t end) noexcept {
    size_t i = begin;
    const __m256d zero = _mm256_setzero_pd();
    if (m == 4u) {
        const float *p0 = ptrs[0];
        const float *p1 = ptrs[1];
        const float *p2 = ptrs[2];
        const float *p3 = ptrs[3];
        for (; i + 8u <= end; i += 8u) {
            __m256d a0 = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(p0 + i)));
            __m256d a1 = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(p0 + i + 4u)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p1 + i)));
            a1         = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_loadu_ps(p1 + i + 4u)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p2 + i)));
            a1         = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_loadu_ps(p2 + i + 4u)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p3 + i)));
            a1         = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_loadu_ps(p3 + i + 4u)));
            _mm_storeu_ps(out + i, _mm256_cvtpd_ps(a0));
            _mm_storeu_ps(out + i + 4u, _mm256_cvtpd_ps(a1));
        }
        for (; i + 4u <= end; i += 4u) {
            __m256d a0 = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(p0 + i)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p1 + i)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p2 + i)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p3 + i)));
            _mm_storeu_ps(out + i, _mm256_cvtpd_ps(a0));
        }
    } else if (m == 2u) {
        const float *p0 = ptrs[0];
        const float *p1 = ptrs[1];
        for (; i + 8u <= end; i += 8u) {
            __m256d a0 = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(p0 + i)));
            __m256d a1 = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(p0 + i + 4u)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p1 + i)));
            a1         = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_loadu_ps(p1 + i + 4u)));
            _mm_storeu_ps(out + i, _mm256_cvtpd_ps(a0));
            _mm_storeu_ps(out + i + 4u, _mm256_cvtpd_ps(a1));
        }
        for (; i + 4u <= end; i += 4u) {
            __m256d a0 = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(p0 + i)));
            a0         = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p1 + i)));
            _mm_storeu_ps(out + i, _mm256_cvtpd_ps(a0));
        }
    } else {
        for (; i + 4u <= end; i += 4u) {
            __m256d a0 = zero;
            for (size_t k = 0u; k < m; ++k) {
                a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(ptrs[k] + i)));
            }
            _mm_storeu_ps(out + i, _mm256_cvtpd_ps(a0));
        }
    }
    if (i < end) {
        reduce_fp64_scalar(ptrs, m, out, i, end);
    }
}
#endif

void reduce_fp64_range(const float *const *ptrs, size_t m, float *out, size_t begin, size_t end) noexcept {
    if (begin >= end || m == 0u) return;
#if MAYA_TP_AR_X86
    static const bool has_avx512 = tp_ar_has_avx512();
    static const bool has_avx2   = tp_ar_has_avx2();
    if (has_avx512) {
        reduce_fp64_avx512(ptrs, m, out, begin, end);
        return;
    }
    if (has_avx2) {
        reduce_fp64_avx2(ptrs, m, out, begin, end);
        return;
    }
#endif
    reduce_fp64_scalar(ptrs, m, out, begin, end);
}

}  // namespace

const char *tp_allreduce_transport_name(TpAllReduceTransport t) {
    switch (t) {
        case TpAllReduceTransport::Auto:          return "auto";
        case TpAllReduceTransport::P2pBf16Direct: return "p2p-bf16-direct";
        case TpAllReduceTransport::P2pBf16Copy:   return "p2p-bf16-copy";
        case TpAllReduceTransport::HostBf16:      return "host-bf16";
        case TpAllReduceTransport::ExactFp64:     return "host-fp64";
    }
    return "unknown";
}

TpAllReduceTransport parse_tp_allreduce_transport(const std::string &name) {
    return tp_allreduce_mode(name);
}

std::vector<std::vector<int>> partition_tp_device_groups(const std::vector<int> &devices,
                                                         const std::vector<uint64_t> &total_vram_bytes) {
    std::vector<std::vector<int>> groups;
    const size_t n = devices.size();
    if (n == 0u) return groups;
    if (total_vram_bytes.size() != n) {
        groups.push_back(devices);
        return groups;
    }
    std::vector<uint8_t> assigned(n, 0u);
    for (size_t i = 0u; i < n; ++i) {
        if (assigned[i] != 0u) continue;
        assigned[i] = 1u;
        std::vector<int> grp;
        grp.push_back(devices[i]);
        const size_t ref_bytes = static_cast<size_t>(total_vram_bytes[i]);
        for (size_t j = i + 1u; j < n; ++j) {
            if (assigned[j] != 0u) continue;
            if (tp_same_kind(ref_bytes, static_cast<size_t>(total_vram_bytes[j]))) {
                assigned[j] = 1u;
                grp.push_back(devices[j]);
            }
        }
        groups.push_back(std::move(grp));
    }
    return groups;
}

int ds4_ar_zc_max_env() noexcept {
    const char *e = std::getenv("MAYA_DS4_AR_ZC");
    if (!e || !e[0]) e = std::getenv("DS4_AR_ZC");
    if (!e || !e[0]) return 4;
    const int v = std::atoi(e);
    return (v >= 0) ? v : 4;
}

ChunkArTransport chunk_ar_transport(const ChunkArConfig &cfg) noexcept {
    if (cfg.nm <= 1) return ChunkArTransport::kNone;
    if (cfg.peer_arb_on) return ChunkArTransport::kPeer;
    if (cfg.dma && cfg.has_hred) return ChunkArTransport::kHost;
    if (cfg.dma && cfg.nm >= 2 && cfg.has_sums && cfg.has_bflags) {
        if (!cfg.ar_f16) return ChunkArTransport::kDmaF32;
        const int zc_lim = std::min(8, cfg.zc_max);
        return (cfg.nm <= zc_lim) ? ChunkArTransport::kDmaF16Zc : ChunkArTransport::kDmaF16Stage;
    }
    return ChunkArTransport::kGeneric;
}

const char *chunk_ar_transport_name(ChunkArTransport t) noexcept {
    switch (t) {
        case ChunkArTransport::kNone:        return "none";
        case ChunkArTransport::kPeer:        return "peer";
        case ChunkArTransport::kHost:        return "host";
        case ChunkArTransport::kDmaF32:      return "dma-f32";
        case ChunkArTransport::kDmaF16Zc:    return "dma-f16-zc";
        case ChunkArTransport::kDmaF16Stage: return "dma-f16-stage";
        case ChunkArTransport::kGeneric:     return "generic";
    }
    return "unknown";
}

size_t chunk_ar_scratch_raw_bytes(const ChunkArConfig &cfg, size_t n_floats) noexcept {
    if (n_floats == 0u) return 0u;
    const size_t n4 = (n_floats + 3u) / 4u;
    switch (chunk_ar_transport(cfg)) {
        case ChunkArTransport::kHost:
        case ChunkArTransport::kDmaF16Zc:
            return 8u * n4;
        case ChunkArTransport::kDmaF16Stage: {
            const size_t nm = static_cast<size_t>(std::max(1, cfg.nm));
            const size_t cq = (n4 + nm - 1u) / nm;
            return 8u * (n4 + nm * cq);
        }
        case ChunkArTransport::kNone:
        case ChunkArTransport::kPeer:
        case ChunkArTransport::kDmaF32:
        case ChunkArTransport::kGeneric:
            return 0u;
    }
    return 0u;
}

size_t chunk_ar_slot_bytes(const ChunkArConfig &cfg, size_t n_floats) noexcept {
    const size_t raw = chunk_ar_scratch_raw_bytes(cfg, n_floats);
    return (raw > 0u) ? ((raw + 128u + 255u) & ~size_t(255u)) : 0u;
}

size_t chunk_ar_reserve_bytes(const ChunkArConfig &cfg, size_t n_floats, int fd_slots) noexcept {
    const size_t slot = chunk_ar_slot_bytes(cfg, n_floats);
    if (slot == 0u) return 0u;
    const int n_slots = (chunk_ar_transport(cfg) == ChunkArTransport::kHost && fd_slots >= 2) ? fd_slots : 1;
    return static_cast<size_t>(n_slots) * slot;
}

// =============================================================================
// MultiGpuAllReduce (wired to TpA2aCommunicator + fixed-order BF16 fallback)
// =============================================================================

namespace {
std::atomic<uint64_t> g_next_tp_comm_lifetime_token{1ull};
constexpr size_t kMaxTpCommDestroyObservers = 16u;
std::mutex g_tp_comm_destroy_observers_mtx;
std::atomic<MultiGpuAllReduce::DestroyObserverFn> g_tp_comm_destroy_observers[kMaxTpCommDestroyObservers]{};
} // namespace

void MultiGpuAllReduce::register_destroy_observer(DestroyObserverFn fn) noexcept {
    if (!fn) return;
    std::lock_guard<std::mutex> lk(g_tp_comm_destroy_observers_mtx);
    for (size_t i = 0u; i < kMaxTpCommDestroyObservers; ++i) {
        const auto cur = g_tp_comm_destroy_observers[i].load(std::memory_order_relaxed);
        if (cur == fn) return;
        if (cur == nullptr) {
            g_tp_comm_destroy_observers[i].store(fn, std::memory_order_release);
            return;
        }
    }
}

MultiGpuAllReduce::MultiGpuAllReduce(q4_dev_ops &ops, std::vector<int> devices, int root_rank, bool repeatable,
                                     size_t max_floats, TpAllReduceTransport preferred)
    : ops_(ops),
      devices_(std::move(devices)),
      root_rank_(root_rank),
      repeatable_(repeatable),
      preferred_transport_(preferred),
      lifetime_token_(g_next_tp_comm_lifetime_token.fetch_add(1ull, std::memory_order_relaxed)) {
    if (devices_.empty()) throw std::invalid_argument("MultiGpuAllReduce: empty device list");
    rank_acct_.assign(devices_.size(), RankAcctDelta{});
    if (root_rank_ < 0 || static_cast<size_t>(root_rank_) >= devices_.size()) {
        throw std::invalid_argument("MultiGpuAllReduce: root_rank out of range");
    }
    const TpAllReduceTransport req_init = env_override_transport(preferred_transport_, repeatable_);
    if (req_init == TpAllReduceTransport::ExactFp64) {
        effective_transport_ = TpAllReduceTransport::ExactFp64;
    } else if (devices_.size() > 1u && devices_.size() <= 8u) {
        ensure_tp_comm(max_floats > 0u ? max_floats : 8192u);
    } else {
        effective_transport_ = TpAllReduceTransport::HostBf16;
    }
}

MultiGpuAllReduce::~MultiGpuAllReduce() {
    for (size_t i = 0u; i < kMaxTpCommDestroyObservers; ++i) {
        const auto fn = g_tp_comm_destroy_observers[i].load(std::memory_order_acquire);
        if (fn) fn(this);
    }
    notify_coordinators_invalidating();
    for (TpGraphCoordinator *c : coordinators_) {
        if (c) c->on_comm_invalidated(/*comm_destroying=*/true);
    }
    coordinators_.clear();
    fp64_reduce_pool_.reset();
    release_fp64_pinned_pool();
    release_f16_zc_pool();
    destroy_tp_comm(/*rethrow_errors=*/false);
}

uint64_t MultiGpuAllReduce::live_comm_count() noexcept {
    return g_live_tp_comms.load(std::memory_order_relaxed);
}

uint64_t MultiGpuAllReduce::total_comms_created() noexcept {
    return g_total_tp_comms_created.load(std::memory_order_relaxed);
}

uint64_t MultiGpuAllReduce::total_destroy_failures() noexcept {
    return g_total_tp_destroy_failures.load(std::memory_order_relaxed);
}

void MultiGpuAllReduce::attach_graph_coordinator(TpGraphCoordinator *coord) {
    if (!coord) return;
    if (std::find(coordinators_.begin(), coordinators_.end(), coord) == coordinators_.end()) {
        coordinators_.push_back(coord);
    }
}

void MultiGpuAllReduce::detach_graph_coordinator(TpGraphCoordinator *coord) noexcept {
    auto it = std::remove(coordinators_.begin(), coordinators_.end(), coord);
    coordinators_.erase(it, coordinators_.end());
}

void MultiGpuAllReduce::notify_coordinators_invalidating() noexcept {
    for (TpGraphCoordinator *c : coordinators_) {
        if (c) c->on_comm_invalidated(/*comm_destroying=*/false);
    }
}

void MultiGpuAllReduce::ensure_capacity(size_t n_floats) {
    ensure_tp_comm(n_floats);
}

void MultiGpuAllReduce::destroy_tp_comm(bool rethrow_errors) {
    // P1-11: invalidate all dependent coordinator graphs BEFORE destroying the communicator
    // so provider graph handles are freed against the still-valid comm_id_.
    notify_coordinators_invalidating();

    std::exception_ptr first_err;
    const int32_t cid = comm_id_;
    if (cid >= 0) {
        // Free every live provider graph handle associated with the current communicator generation.
        std::unordered_map<int, PublicGraphHandle> remaining_handles;
        for (auto &kv : graph_handles_) {
            auto &h = kv.second;
            if (h.live && h.comm_gen == comm_generation_ && h.raw_gid >= 0) {
                try {
                    ops_.tp_comm_free_graph(cid, h.raw_gid);
                    h.live = false;
                } catch (...) {
                    if (!first_err) first_err = std::current_exception();
                    remaining_handles.emplace(kv.first, h);
                }
            }
        }
        graph_handles_ = std::move(remaining_handles);
        std::vector<CachedArGraph> remaining_cached;
        for (const auto &entry : cached_ar_graphs_) {
            if (graph_handles_.find(entry.graph_id) != graph_handles_.end()) {
                remaining_cached.push_back(entry);
            }
        }
        cached_ar_graphs_ = std::move(remaining_cached);
    } else {
        cached_ar_graphs_.clear();
        graph_handles_.clear();
    }
    cached_ar_graph_disarmed_ = false;
    if (cid >= 0) {
        bool destroyed = false;
        try {
            ops_.tp_comm_destroy(cid);
            destroyed = true;
        } catch (const std::exception &e) {
            ++stats_.comm_destroy_failures;
            g_total_tp_destroy_failures.fetch_add(1ull, std::memory_order_relaxed);
            if (!rethrow_errors) {
                std::fprintf(stderr, "maya-core: tp_comm_destroy(%d) failed: %s\n", cid, e.what());
            }
            if (!first_err) first_err = std::current_exception();
        } catch (...) {
            ++stats_.comm_destroy_failures;
            g_total_tp_destroy_failures.fetch_add(1ull, std::memory_order_relaxed);
            if (!rethrow_errors) {
                std::fprintf(stderr, "maya-core: tp_comm_destroy(%d) failed with unknown error\n", cid);
            }
            if (!first_err) first_err = std::current_exception();
        }
        ++comm_generation_;
        if (destroyed) {
            comm_id_         = -1;
            comm_max_floats_ = 0;
            cached_ar_graphs_.clear();
            graph_handles_.clear();
            g_live_tp_comms.fetch_sub(1ull, std::memory_order_relaxed);
        }
        // P1-11: on failed provider destroy, retain recoverable comm_id_ / comm_max_floats_
        // so later retry or destructor cleanup can still destroy the live provider handle.
    } else {
        comm_max_floats_ = 0;
        graph_handles_.clear();
    }
    if (rethrow_errors && first_err) {
        std::rethrow_exception(first_err);
    }
}

void MultiGpuAllReduce::ensure_tp_comm(size_t n_floats) {
    const TpAllReduceTransport req = env_override_transport(preferred_transport_, repeatable_);
    if (req == TpAllReduceTransport::ExactFp64) {
        effective_transport_ = TpAllReduceTransport::ExactFp64;
        return;
    }
    if (devices_.size() <= 1u || devices_.size() > 8u) {
        effective_transport_ = TpAllReduceTransport::HostBf16;
        return;
    }
    const size_t want = std::max<size_t>(n_floats, 4096u);
    if (comm_probed_ && comm_id_ >= 0 && comm_max_floats_ >= want) {
        return;
    }
    if (comm_probed_ && comm_id_ < 0) {
        // Backend does not implement native TpA2aCommunicator -> stay on CPU BF16 HostSummer.
        effective_transport_ = TpAllReduceTransport::HostBf16;
        return;
    }
    const size_t prev_max = comm_max_floats_;
    if (comm_id_ >= 0) {
        destroy_tp_comm(/*rethrow_errors=*/true);
    }

    std::vector<int32_t> dev32(devices_.size());
    for (size_t i = 0; i < devices_.size(); ++i) dev32[i] = static_cast<int32_t>(devices_[i]);

    int32_t cid  = -1;
    uint8_t emod = 3u;
    bool    fp2p = false;
    const size_t alloc_floats = std::max<size_t>(want, prev_max * 2u);
    const bool high_prio = !repeatable_ && maya::ds4::stream_prio_enabled();
    const bool ok = ops_.tp_comm_create(dev32.data(), dev32.size(), alloc_floats,
                                        transport_to_a2a_mode(req), high_prio,
                                        &cid, &emod, &fp2p);
    comm_probed_ = true;
    // P1-11: invalidate every cache tied to a replaced/new communicator.
    notify_coordinators_invalidating();
    cached_ar_graphs_.clear();
    cached_ar_graph_disarmed_ = false;
    graph_handles_.clear();
    if (ok && cid >= 0) {
        comm_id_             = cid;
        comm_max_floats_     = alloc_floats;
        full_p2p_            = fp2p;
        effective_transport_ = a2a_mode_to_transport(emod);
        g_live_tp_comms.fetch_add(1ull, std::memory_order_relaxed);
        g_total_tp_comms_created.fetch_add(1ull, std::memory_order_relaxed);
        ++comm_generation_;
    } else {
        comm_id_             = -1;
        comm_max_floats_     = 0;
        full_p2p_            = false;
        effective_transport_ = TpAllReduceTransport::HostBf16;
        ++comm_generation_;
    }
}

void MultiGpuAllReduce::run_cpu_bf16_host_summer(const std::vector<const float *> &rank_in,
                                                 const std::vector<float *> &rank_out,
                                                 uint64_t n_floats,
                                                 const std::vector<const float *> &rank_residual,
                                                 const std::vector<uint8_t> *active_mask,
                                                 bool broadcast) {
    const size_t n_ranks = devices_.size();
    const size_t nf      = static_cast<size_t>(n_floats);
    const size_t f32_b   = nf * sizeof(float);
    const size_t bf16_b  = nf * sizeof(uint16_t);

    h_partials_.resize(n_ranks);
    h_bf16_partials_.resize(n_ranks);
    std::vector<uint8_t> used(n_ranks, 0u);
    for (size_t r = 0; r < n_ranks; ++r) {
        if (active_mask && (*active_mask)[r] == 0u) continue;
        used[r] = 1u;
        h_partials_[r].resize(nf);
        h_bf16_partials_[r].resize(nf);
        ops_.copy(make_launch(devices_[r], false), h_partials_[r].data(), rank_in[r], f32_b);
        for (size_t i = 0; i < nf; ++i) {
            h_bf16_partials_[r][i] = q4::fp32_to_bf16(h_partials_[r][i]);
        }
        if (static_cast<int>(r) != root_rank_) {
            ++stats_.peer_copies;
            stats_.peer_bytes += bf16_b;
        }
    }

    // Fixed rank-order 0..N-1 FP32 accumulation over BF16 wire values -> BF16 broadcast buffer
    // (bit-identical to TpA2aCommunicator::HostSummerBf16).
    h_bf16_reduced_.resize(nf);
    h_reduced_.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
        float acc = 0.0f;
        for (size_t r = 0; r < n_ranks; ++r) {
            if (!used[r]) continue;
            acc = acc + q4::bf16_to_fp32(h_bf16_partials_[r][i]);
        }
        const uint16_t b = q4::fp32_to_bf16(acc);
        h_bf16_reduced_[i] = b;
        h_reduced_[i]      = q4::bf16_to_fp32(b);
    }

    auto write_rank = [&](size_t r) {
        if (!rank_residual.empty() && rank_residual[r] != nullptr) {
            h_res_tmp_.resize(nf);
            ops_.copy(make_launch(devices_[r], false), h_res_tmp_.data(), rank_residual[r], f32_b);
            for (size_t i = 0; i < nf; ++i) {
                h_res_tmp_[i] = h_reduced_[i] + h_res_tmp_[i];
            }
            ops_.copy(make_launch(devices_[r], false), rank_out[r], h_res_tmp_.data(), f32_b);
        } else {
            ops_.copy(make_launch(devices_[r], false), rank_out[r], h_reduced_.data(), f32_b);
        }
    };

    if (broadcast) {
        for (size_t r = 0; r < n_ranks; ++r) {
            write_rank(r);
            if (static_cast<int>(r) != root_rank_) {
                ++stats_.peer_copies;
                stats_.peer_bytes += bf16_b;
            }
        }
    } else {
        write_rank(static_cast<size_t>(root_rank_));
    }
    stats_.wire_bytes += 2ull * static_cast<uint64_t>(n_ranks) * static_cast<uint64_t>(bf16_b);
}

void MultiGpuAllReduce::all_reduce_bf16(const std::vector<const float *> &rank_in,
                                        const std::vector<float *> &rank_out,
                                        uint64_t n_floats,
                                        const std::vector<const float *> &rank_residual,
                                        bool sync_after) {
    const size_t n_ranks = devices_.size();
    if (rank_in.size() != n_ranks || rank_out.size() != n_ranks) {
        throw std::invalid_argument("all_reduce_bf16: rank_in/rank_out size mismatch");
    }
    if (!rank_residual.empty() && rank_residual.size() != n_ranks) {
        throw std::invalid_argument("all_reduce_bf16: rank_residual size mismatch");
    }
    if (n_floats == 0u) return;

    ++stats_.all_reduce_calls;
    if (n_ranks == 1u) {
        const size_t nf = static_cast<size_t>(n_floats);
        if (rank_in[0] != rank_out[0]) {
            ops_.copy(make_launch(devices_[0], repeatable_), rank_out[0], rank_in[0], nf * sizeof(float));
        }
        if (!rank_residual.empty() && rank_residual[0] != nullptr) {
            q4a_elem add{};
            add.op   = q4_elem_add;
            add.a    = rank_out[0];
            add.lda  = static_cast<int32_t>(nf);
            add.b    = rank_residual[0];
            add.ldb  = static_cast<int32_t>(nf);
            add.y    = rank_out[0];
            add.ldy  = static_cast<int32_t>(nf);
            add.rows = 1;
            add.n    = static_cast<int32_t>(nf);
            ops_.elem(make_launch(devices_[0], repeatable_), add);
        }
        if (sync_after) ops_.sync(make_launch(devices_[0], repeatable_));
        return;
    }

    ensure_tp_comm(static_cast<size_t>(n_floats));
    if (comm_id_ >= 0) {
        ops_.tp_comm_all_reduce(comm_id_, rank_in.data(), rank_out.data(), static_cast<size_t>(n_floats),
                                rank_residual.empty() ? nullptr : rank_residual.data(), sync_after);
        ++stats_.tp_a2a_calls;
        q4_dev_ops::q4_tp_comm_last_call lc{};
        if (ops_.tp_comm_get_last_call(comm_id_, &lc) && lc.valid) {
            stats_.wire_bytes += lc.wire_bytes;
            if (!lc.used_host_path && lc.peer_wire_bytes > 0u) {
                const uint64_t nr = static_cast<uint64_t>(n_ranks);
                stats_.peer_copies += nr * (nr - 1ull);
                stats_.peer_bytes  += lc.peer_wire_bytes;
            }
        } else {
            const uint64_t bf16_b = n_floats * sizeof(uint16_t);
            const uint64_t nr     = static_cast<uint64_t>(n_ranks);
            if (effective_transport_ == TpAllReduceTransport::HostBf16) {
                stats_.wire_bytes += 2ull * nr * bf16_b;
            } else {
                stats_.wire_bytes += nr * (nr - 1ull) * bf16_b;
                stats_.peer_copies += nr * (nr - 1ull);
                stats_.peer_bytes  += nr * (nr - 1ull) * bf16_b;
            }
        }
        return;
    }

    run_cpu_bf16_host_summer(rank_in, rank_out, n_floats, rank_residual, nullptr, /*broadcast=*/true);
}

ChunkArTransport MultiGpuAllReduce::chunk_ar_transport_tier() const noexcept {
    const int nm = static_cast<int>(devices_.size());
    if (nm <= 1) return ChunkArTransport::kNone;
    ChunkArConfig cfg{};
    cfg.nm          = nm;
    cfg.dma         = true;
    cfg.peer_arb_on = full_p2p_ && (effective_transport_ == TpAllReduceTransport::P2pBf16Direct ||
                                    effective_transport_ == TpAllReduceTransport::P2pBf16Copy);
    cfg.has_hred    = (effective_transport_ == TpAllReduceTransport::ExactFp64);
    cfg.has_sums    = !repeatable_ && !f16_zc_disabled_;
    cfg.has_bflags  = !repeatable_ && !f16_zc_disabled_;
    cfg.ar_f16      = !repeatable_;
    cfg.zc_max      = ds4_ar_zc_max_env();
    return chunk_ar_transport(cfg);
}

bool MultiGpuAllReduce::ensure_f16_zc_pool(size_t n_floats) {
    if (f16_zc_disabled_ || n_floats == 0u || devices_.empty()) return false;
    if (f16_zc_cap_floats_ >= n_floats && f16_zc_out_ != nullptr && f16_zc_in_.size() == devices_.size()) {
        return true;
    }
    release_f16_zc_pool();
    const size_t cap    = std::max<size_t>(n_floats, 4096u);
    const size_t bytes  = cap * sizeof(uint16_t);
    const size_t nranks = devices_.size();
    f16_zc_in_.assign(nranks, nullptr);
    try {
        for (size_t r = 0u; r < nranks; ++r) {
            f16_zc_in_[r] = static_cast<uint16_t *>(ops_.alloc(devices_[r], bytes, q4_mem::host_mapped));
            if (!f16_zc_in_[r]) {
                release_f16_zc_pool();
                f16_zc_disabled_ = true;
                return false;
            }
        }
        f16_zc_out_ = static_cast<uint16_t *>(ops_.alloc(devices_[static_cast<size_t>(root_rank_)], bytes,
                                                         q4_mem::host_mapped));
        if (!f16_zc_out_) {
            release_f16_zc_pool();
            f16_zc_disabled_ = true;
            return false;
        }
        f16_zc_cap_floats_ = cap;
        return true;
    } catch (...) {
        release_f16_zc_pool();
        f16_zc_disabled_ = true;
        return false;
    }
}

void MultiGpuAllReduce::release_f16_zc_pool() noexcept {
    for (size_t r = 0u; r < f16_zc_in_.size(); ++r) {
        if (f16_zc_in_[r] != nullptr && r < devices_.size()) {
            try { ops_.release(devices_[r], f16_zc_in_[r], q4_mem::host_mapped); } catch (...) {}
            f16_zc_in_[r] = nullptr;
        }
    }
    f16_zc_in_.clear();
    if (f16_zc_out_ != nullptr && static_cast<size_t>(root_rank_) < devices_.size()) {
        try {
            ops_.release(devices_[static_cast<size_t>(root_rank_)], f16_zc_out_, q4_mem::host_mapped);
        } catch (...) {}
        f16_zc_out_ = nullptr;
    }
    f16_zc_cap_floats_ = 0u;
}

void MultiGpuAllReduce::all_reduce_f16_zc(const std::vector<const float *> &rank_in,
                                          const std::vector<float *> &rank_out,
                                          uint64_t n_floats,
                                          const std::vector<const float *> &rank_residual) {
    const size_t n_ranks = devices_.size();
    if (rank_in.size() != n_ranks || rank_out.size() != n_ranks) {
        throw std::invalid_argument("all_reduce_f16_zc: rank_in/rank_out size mismatch");
    }
    if (!rank_residual.empty() && rank_residual.size() != n_ranks) {
        throw std::invalid_argument("all_reduce_f16_zc: rank_residual size mismatch");
    }
    if (n_floats == 0u) return;

    const int zc_lim = std::min(8, ds4_ar_zc_max_env());
    if (repeatable_ || n_ranks <= 1u || static_cast<int>(n_ranks) > zc_lim ||
        !ensure_f16_zc_pool(static_cast<size_t>(n_floats))) {
        all_reduce_bf16(rank_in, rank_out, n_floats, rank_residual, false);
        return;
    }

    ++stats_.all_reduce_calls;
    const size_t nf    = static_cast<size_t>(n_floats);
    const size_t f32_b = nf * sizeof(float);
    const size_t f16_b = nf * sizeof(uint16_t);

    h_partials_.resize(n_ranks);
    for (size_t r = 0u; r < n_ranks; ++r) {
        h_partials_[r].resize(nf);
        ops_.copy(make_launch(devices_[r], false), h_partials_[r].data(), rank_in[r], f32_b);
        ops_.sync(make_launch(devices_[r], false));
        uint16_t *dst_zc = f16_zc_in_[r];
        for (size_t i = 0u; i < nf; ++i) {
            dst_zc[i] = q4::fp32_to_fp16(h_partials_[r][i]);
        }
        if (static_cast<int>(r) != root_rank_) {
            ++stats_.peer_copies;
            stats_.peer_bytes += f16_b;
        }
    }

    // Fixed ascending rank-order FP32 accumulation over zero-copy FP16 wire values.
    h_reduced_.resize(nf);
    for (size_t i = 0u; i < nf; ++i) {
        float acc = 0.0f;
        for (size_t r = 0u; r < n_ranks; ++r) {
            acc += q4::fp16_to_fp32(f16_zc_in_[r][i]);
        }
        const uint16_t h16 = q4::fp32_to_fp16(acc);
        f16_zc_out_[i]     = h16;
        h_reduced_[i]      = q4::fp16_to_fp32(h16);
    }

    for (size_t r = 0u; r < n_ranks; ++r) {
        if (!rank_residual.empty() && rank_residual[r] != nullptr) {
            h_res_tmp_.resize(nf);
            ops_.copy(make_launch(devices_[r], false), h_res_tmp_.data(), rank_residual[r], f32_b);
            ops_.sync(make_launch(devices_[r], false));
            for (size_t i = 0u; i < nf; ++i) {
                h_res_tmp_[i] = h_reduced_[i] + h_res_tmp_[i];
            }
            ops_.copy(make_launch(devices_[r], false), rank_out[r], h_res_tmp_.data(), f32_b);
        } else {
            ops_.copy(make_launch(devices_[r], false), rank_out[r], h_reduced_.data(), f32_b);
        }
        if (static_cast<int>(r) != root_rank_) {
            ++stats_.peer_copies;
            stats_.peer_bytes += f16_b;
        }
    }
    stats_.wire_bytes += 2ull * static_cast<uint64_t>(n_ranks) * static_cast<uint64_t>(f16_b);
}

void MultiGpuAllReduce::all_reduce_bf16_graphed(const std::vector<const float *> &rank_in,
                                                const std::vector<float *> &rank_out,
                                                uint64_t n_floats,
                                                const std::vector<const float *> &rank_residual) {
    if (devices_.size() <= 1u || n_floats == 0u || repeatable_ ||
        preferred_transport_ == TpAllReduceTransport::ExactFp64 || cached_ar_graph_disarmed_) {
        all_reduce_bf16(rank_in, rank_out, n_floats, rank_residual, false);
        return;
    }
    ensure_tp_comm(static_cast<size_t>(n_floats));
    if (comm_id_ < 0 || effective_transport_ == TpAllReduceTransport::HostBf16 || !full_p2p_) {
        all_reduce_bf16(rank_in, rank_out, n_floats, rank_residual, false);
        return;
    }
    q4_dev_ops::q4_tp_comm_meta meta{};
    const bool has_meta = ops_.tp_comm_get_meta(comm_id_, &meta) && meta.valid;
    if (has_meta && meta.peer_disabled) {
        all_reduce_bf16(rank_in, rank_out, n_floats, rank_residual, false);
        return;
    }
    uint64_t cur_scratch_gen = 0u;
    for (int d : devices_) {
        cur_scratch_gen ^= ops_.graph_scratch_generation(d) + 0x9e3779b97f4a7c15ull + (cur_scratch_gen << 6) +
                           (cur_scratch_gen >> 2);
    }
    for (auto it = cached_ar_graphs_.begin(); it != cached_ar_graphs_.end(); ) {
        const bool gen_stale =
            (it->comm_gen != comm_generation_) || (it->scratch_gen != cur_scratch_gen) ||
            (has_meta && (it->instance_id != meta.instance_id ||
                          it->direct_graph_gen != meta.direct_graph_gen ||
                          it->rs_graph_gen != meta.rs_graph_gen));
        if (gen_stale) {
            free_captured(it->graph_id);
            it = cached_ar_graphs_.erase(it);
            continue;
        }
        if (it->n_floats == n_floats && it->rank_in == rank_in && it->rank_out == rank_out &&
            it->rank_residual == rank_residual && it->graph_id >= 0) {
            replay_captured(it->graph_id);
            return;
        }
        ++it;
    }
    // Bound cache size (e.g. 8 static signatures per communicator) so pointer changes never leak graphs.
    if (cached_ar_graphs_.size() >= 8u) {
        free_captured(cached_ar_graphs_.front().graph_id);
        cached_ar_graphs_.erase(cached_ar_graphs_.begin());
    }
    const int gid = capture_all_reduce(rank_in, rank_out, n_floats, rank_residual);
    if (gid >= 0) {
        q4_dev_ops::q4_tp_comm_meta cap_meta{};
        (void) ops_.tp_comm_get_meta(comm_id_, &cap_meta);
        cached_ar_graphs_.push_back(CachedArGraph{rank_in, rank_out, rank_residual, n_floats, comm_generation_,
                                                  cap_meta.instance_id, cap_meta.direct_graph_gen,
                                                  cap_meta.rs_graph_gen, cur_scratch_gen, gid});
        replay_captured(gid);
        return;
    }
    cached_ar_graph_disarmed_ = true;
    all_reduce_bf16(rank_in, rank_out, n_floats, rank_residual, false);
}

void MultiGpuAllReduce::wait_fp64_bank(size_t bank, bool rethrow_errors) {
    if (bank >= 2u) return;
    auto &bk = fp64_banks_[bank];
    const size_t n_ev = std::min(bk.ev_h2d.size(), bk.has_ev.size());
    std::exception_ptr first_err;
    for (size_t r = 0u; r < n_ev; ++r) {
        if (bk.has_ev[r] == 0u) continue;
        const int ev = bk.ev_h2d[r];
        bk.has_ev[r] = 0u;
        bk.ev_h2d[r] = 0;
        try {
            if (!ops_.event_done(ev)) {
                q4_dev_wait(ops_, ev);
            }
        } catch (...) {
            if (!first_err) first_err = std::current_exception();
        }
        try {
            ops_.event_free(ev);
        } catch (...) {
            if (!first_err) first_err = std::current_exception();
        }
    }
    if (rethrow_errors && first_err) {
        std::rethrow_exception(first_err);
    }
}

void MultiGpuAllReduce::release_fp64_pinned_pool() noexcept {
    for (size_t b = 0u; b < 2u; ++b) {
        wait_fp64_bank(b, /*rethrow_errors=*/false);
        auto &bk = fp64_banks_[b];
        for (size_t r = 0u; r < bk.h_in.size(); ++r) {
            if (bk.h_in[r] != nullptr) {
                try {
                    ops_.release(devices_[r], bk.h_in[r], q4_mem::host_pinned);
                } catch (...) {
                }
                bk.h_in[r] = nullptr;
            }
        }
        bk.h_in.clear();
        if (bk.h_out != nullptr) {
            try {
                ops_.release(devices_[static_cast<size_t>(root_rank_)], bk.h_out, q4_mem::host_pinned);
            } catch (...) {
            }
            bk.h_out = nullptr;
        }
        bk.ev_h2d.clear();
        bk.has_ev.clear();
    }
    fp64_cap_floats_ = 0u;
}

bool MultiGpuAllReduce::ensure_fp64_pinned_pool(size_t n_floats) {
    if (fp64_pinned_disabled_ || n_floats == 0u) return false;
    if (fp64_cap_floats_ >= n_floats && fp64_banks_[0].h_out != nullptr && fp64_banks_[1].h_out != nullptr &&
        fp64_banks_[0].h_in.size() == devices_.size() && fp64_banks_[1].h_in.size() == devices_.size()) {
        return true;
    }

    const size_t prev_cap = fp64_cap_floats_;
    // Wait for both banks' in-flight H2D transfers before freeing/growing the staging buffers.
    wait_fp64_bank(0u, /*rethrow_errors=*/true);
    wait_fp64_bank(1u, /*rethrow_errors=*/true);
    release_fp64_pinned_pool();

    size_t want = n_floats;
    if (want <= 65536u) {
        const size_t doubled = (prev_cap <= (std::numeric_limits<size_t>::max() / 2u)) ? (prev_cap * 2u) : prev_cap;
        want = std::max<size_t>(want, std::max<size_t>(8192u, doubled));
    } else {
        // Align large prefill buffers cleanly to 4096 floats (16 KiB) without 2x oversizing.
        if (want <= std::numeric_limits<size_t>::max() - 4095u) {
            want = (want + 4095u) & ~size_t{4095u};
        }
    }
    if (want > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }
    const size_t bytes   = want * sizeof(float);
    const size_t n_ranks = devices_.size();

    try {
        for (size_t b = 0u; b < 2u; ++b) {
            auto &bk = fp64_banks_[b];
            bk.h_in.assign(n_ranks, nullptr);
            bk.ev_h2d.assign(n_ranks, 0);
            bk.has_ev.assign(n_ranks, 0u);
            for (size_t r = 0u; r < n_ranks; ++r) {
                void *p = ops_.alloc(devices_[r], bytes, q4_mem::host_pinned);
                if (!p) throw std::bad_alloc();
                bk.h_in[r] = static_cast<float *>(p);
            }
            void *po = ops_.alloc(devices_[static_cast<size_t>(root_rank_)], bytes, q4_mem::host_pinned);
            if (!po) throw std::bad_alloc();
            bk.h_out = static_cast<float *>(po);
        }
        fp64_cap_floats_ = want;
        return true;
    } catch (...) {
        release_fp64_pinned_pool();
        if (prev_cap == 0u && want <= 8192u) {
            // Backend likely does not support host_pinned allocations; avoid repeated throws on small calls.
            fp64_pinned_disabled_ = true;
        }
        return false;
    }
}

void MultiGpuAllReduce::reduce_fp64_parallel(const float *const *in_ptrs, size_t n_active, float *out,
                                             size_t n_floats, ExpertWorkerPool *pool) {
    constexpr size_t kParallelMinFloats = 65536u;
    constexpr size_t kMinSliceFloats    = 16384u;
    if (n_floats == 0u || n_active == 0u) return;

    if (n_floats < kParallelMinFloats) {
        reduce_fp64_range(in_ptrs, n_active, out, 0u, n_floats);
        return;
    }

    if (pool != nullptr && pool->size() > 1) {
        const size_t n_use = std::min<size_t>(static_cast<size_t>(pool->size()),
                                              std::max<size_t>(1u, n_floats / kMinSliceFloats));
        if (n_use <= 1u) {
            reduce_fp64_range(in_ptrs, n_active, out, 0u, n_floats);
            return;
        }
        const size_t chunk = (((n_floats + n_use - 1u) / n_use) + 15u) & ~size_t{15u};
        pool->run_workers([&](int wid, int /*numa_node*/) {
            if (wid < 0 || static_cast<size_t>(wid) >= n_use) return;
            const size_t lo = static_cast<size_t>(wid) * chunk;
            if (lo >= n_floats) return;
            const size_t hi = std::min(n_floats, lo + chunk);
            reduce_fp64_range(in_ptrs, n_active, out, lo, hi);
        });
        return;
    }

    const unsigned hw          = std::thread::hardware_concurrency();
    const size_t   max_threads = (hw > 1u) ? std::min<size_t>(static_cast<size_t>(hw), 16u) : 1u;
    const size_t   n_use       = std::min<size_t>(max_threads, std::max<size_t>(1u, n_floats / kMinSliceFloats));
    if (n_use <= 1u) {
        reduce_fp64_range(in_ptrs, n_active, out, 0u, n_floats);
        return;
    }
    if (!fp64_reduce_pool_) {
        fp64_reduce_pool_ = std::make_unique<TpWorkerPool>();
    }
    const size_t chunk = (((n_floats + n_use - 1u) / n_use) + 15u) & ~size_t{15u};
    fp64_reduce_pool_->run(n_use, [&](size_t wid) {
        const size_t lo = wid * chunk;
        if (lo >= n_floats) return;
        const size_t hi = std::min(n_floats, lo + chunk);
        reduce_fp64_range(in_ptrs, n_active, out, lo, hi);
    });
}

void MultiGpuAllReduce::all_reduce_fp64_pinned(const std::vector<float *> &rank_bufs, uint64_t n_floats,
                                               bool broadcast, ExpertWorkerPool *pool) {
    all_reduce_fp64_impl(rank_bufs, n_floats, broadcast, nullptr, pool);
}

void MultiGpuAllReduce::all_reduce_fp32_fast(const std::vector<float *> &rank_bufs, uint64_t n_floats,
                                             bool broadcast, ExpertWorkerPool *pool) {
    const size_t n_ranks = devices_.size();
    if (rank_bufs.size() != n_ranks) {
        throw std::invalid_argument("all_reduce_fp32_fast: rank_bufs size mismatch");
    }
    if (n_ranks <= 1u || n_floats == 0u) return;

    if (broadcast && !repeatable_ && n_floats <= 8192u &&
        preferred_transport_ != TpAllReduceTransport::ExactFp64 &&
        effective_transport_ != TpAllReduceTransport::ExactFp64) {
        ensure_tp_comm(static_cast<size_t>(n_floats));
        if (comm_id_ >= 0 && effective_transport_ != TpAllReduceTransport::HostBf16 &&
            effective_transport_ != TpAllReduceTransport::ExactFp64 && n_ranks <= 8u) {
            bool all_ptrs_valid = true;
            const float *in_ptrs[8] = {};
            for (size_t r = 0u; r < n_ranks; ++r) {
                if (rank_bufs[r] == nullptr) {
                    all_ptrs_valid = false;
                    break;
                }
                in_ptrs[r] = rank_bufs[r];
            }
            if (all_ptrs_valid &&
                ops_.tp_comm_all_reduce_fp32(comm_id_, in_ptrs, rank_bufs.data(),
                                             static_cast<size_t>(n_floats), nullptr,
                                             /*sync_after=*/false)) {
                ++stats_.all_reduce_calls;
                ++stats_.logical_collectives;
                ++stats_.tp_a2a_calls;
                stats_.wire_bytes += static_cast<uint64_t>(n_ranks) * n_floats * sizeof(float);
                return;
            }
        }
    }

    all_reduce_fp64_pinned(rank_bufs, n_floats, broadcast, pool);
}

void MultiGpuAllReduce::all_reduce_fp64_impl(const std::vector<float *> &rank_bufs, uint64_t n_floats,
                                             bool broadcast, const std::vector<uint8_t> *active_mask,
                                             ExpertWorkerPool *pool) {
    const size_t n_ranks = devices_.size();
    if (rank_bufs.size() != n_ranks) {
        throw std::invalid_argument("all_reduce_fp64_pinned: rank_bufs size mismatch");
    }
    if (active_mask && active_mask->size() != n_ranks) {
        throw std::invalid_argument("all_reduce_fp64_pinned: active_mask size mismatch");
    }
    if (n_ranks <= 1u || n_floats == 0u) return;
    if (n_floats > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float))) {
        throw std::overflow_error("all_reduce_fp64_pinned: byte size overflow");
    }

    ++stats_.all_reduce_calls;

    std::vector<size_t> active_ranks;
    active_ranks.reserve(n_ranks);
    for (size_t r = 0u; r < n_ranks; ++r) {
        if (active_mask && (*active_mask)[r] == 0u) continue;
        if (rank_bufs[r] == nullptr) {
            throw std::invalid_argument("all_reduce_fp64_pinned: null device buffer for active rank");
        }
        active_ranks.push_back(r);
    }
    if (active_ranks.empty()) return;

    if (broadcast) {
        for (size_t r = 0u; r < n_ranks; ++r) {
            if (rank_bufs[r] == nullptr) {
                throw std::invalid_argument("all_reduce_fp64_pinned: null destination buffer for broadcast");
            }
        }
    } else if (rank_bufs[static_cast<size_t>(root_rank_)] == nullptr) {
        throw std::invalid_argument("all_reduce_fp64_pinned: null root destination buffer");
    }

    const size_t nf    = static_cast<size_t>(n_floats);
    const size_t bytes = nf * sizeof(float);

    if (ensure_fp64_pinned_pool(nf)) {
        const size_t bank = static_cast<size_t>(fp64_bank_ & 1u);
        ++fp64_bank_;
        wait_fp64_bank(bank, /*rethrow_errors=*/true);

        auto &bk = fp64_banks_[bank];
        size_t d2h_issued = 0u;
        try {
            for (size_t idx = 0u; idx < active_ranks.size(); ++idx) {
                const size_t r = active_ranks[idx];
                ops_.copy(make_launch(devices_[r], /*repeatable=*/true), bk.h_in[r], rank_bufs[r], bytes);
                d2h_issued = idx + 1u;
                if (static_cast<int>(r) != root_rank_) {
                    ++stats_.peer_copies;
                    stats_.peer_bytes += bytes;
                }
            }
            for (size_t r : active_ranks) {
                ops_.sync(make_launch(devices_[r], /*repeatable=*/true));
            }
        } catch (...) {
            for (size_t idx = 0u; idx < d2h_issued; ++idx) {
                try {
                    ops_.sync(make_launch(devices_[active_ranks[idx]], /*repeatable=*/true));
                } catch (...) {
                }
            }
            throw;
        }

        std::vector<const float *> in_ptrs;
        in_ptrs.reserve(active_ranks.size());
        for (size_t r : active_ranks) in_ptrs.push_back(bk.h_in[r]);
        reduce_fp64_parallel(in_ptrs.data(), in_ptrs.size(), bk.h_out, nf, pool);

        auto issue_h2d = [&](size_t r) {
            const q4_launch l = make_launch(devices_[r], /*repeatable=*/true);
            ops_.copy(l, rank_bufs[r], bk.h_out, bytes);
            try {
                bk.ev_h2d[r] = ops_.event_record(l);
                bk.has_ev[r] = 1u;
            } catch (...) {
                ops_.sync(l);
                bk.ev_h2d[r] = 0;
                bk.has_ev[r] = 0u;
            }
        };

        if (broadcast) {
            for (size_t r = 0u; r < n_ranks; ++r) {
                issue_h2d(r);
                if (static_cast<int>(r) != root_rank_) {
                    ++stats_.peer_copies;
                    stats_.peer_bytes += bytes;
                }
            }
        } else {
            issue_h2d(static_cast<size_t>(root_rank_));
        }
        stats_.wire_bytes += 2ull * static_cast<uint64_t>(n_ranks) * static_cast<uint64_t>(bytes);
        return;
    }

    // Fallback path when host_pinned allocations are unavailable: pageable staging with identical
    // deterministic FP64 reduction (AVX-512/AVX2/scalar + parallel) and synchronous H2D.
    h_partials_.resize(n_ranks);
    std::vector<const float *> in_ptrs;
    in_ptrs.reserve(active_ranks.size());
    for (size_t r : active_ranks) {
        h_partials_[r].resize(nf);
        ops_.copy(make_launch(devices_[r], /*repeatable=*/true), h_partials_[r].data(), rank_bufs[r], bytes);
        in_ptrs.push_back(h_partials_[r].data());
        if (static_cast<int>(r) != root_rank_) {
            ++stats_.peer_copies;
            stats_.peer_bytes += bytes;
        }
    }
    for (size_t r : active_ranks) {
        ops_.sync(make_launch(devices_[r], /*repeatable=*/true));
    }

    h_reduced_.resize(nf);
    reduce_fp64_parallel(in_ptrs.data(), in_ptrs.size(), h_reduced_.data(), nf, pool);

    const int root_dev = devices_[static_cast<size_t>(root_rank_)];
    ops_.copy(make_launch(root_dev, /*repeatable=*/true), rank_bufs[static_cast<size_t>(root_rank_)],
              h_reduced_.data(), bytes);
    if (broadcast) {
        for (size_t r = 0u; r < n_ranks; ++r) {
            if (static_cast<int>(r) == root_rank_) continue;
            ops_.copy(make_launch(devices_[r], /*repeatable=*/true), rank_bufs[r], h_reduced_.data(), bytes);
            ++stats_.peer_copies;
            stats_.peer_bytes += bytes;
        }
        for (size_t r = 0u; r < n_ranks; ++r) {
            ops_.sync(make_launch(devices_[r], /*repeatable=*/true));
        }
    } else {
        ops_.sync(make_launch(root_dev, /*repeatable=*/true));
    }
    stats_.wire_bytes += 2ull * static_cast<uint64_t>(n_ranks) * static_cast<uint64_t>(bytes);
}

void MultiGpuAllReduce::all_reduce_sum(const std::vector<float *> &rank_bufs, uint64_t n_floats, bool broadcast,
                                       const std::vector<uint8_t> *active_mask) {
    const size_t n_ranks = devices_.size();
    if (rank_bufs.size() != n_ranks) throw std::invalid_argument("all_reduce_sum: rank_bufs size mismatch");
    if (n_ranks <= 1u || n_floats == 0u) return;

    if (env_override_transport(preferred_transport_, repeatable_) == TpAllReduceTransport::ExactFp64) {
        // Exact deterministic FP64 host all-reduce in fixed rank order via fast pinned double-buffered pool.
        all_reduce_fp64_impl(rank_bufs, n_floats, broadcast, active_mask, nullptr);
        return;
    }

    const size_t bytes = static_cast<size_t>(n_floats) * sizeof(float);
    ++stats_.all_reduce_calls;

    // Live fast path: upgrade slow FP32 star gather to 1-hop P2P BF16 AllReduce via TpA2aCommunicator
    // (with automatic cross-device read-probe fallback to p2p-bf16-copy / host-bf16).
    ensure_tp_comm(static_cast<size_t>(n_floats));

    bool all_ptrs_valid = true;
    for (size_t r = 0; r < n_ranks; ++r) {
        if (rank_bufs[r] == nullptr) {
            all_ptrs_valid = false;
            break;
        }
    }

    if (comm_id_ >= 0 && all_ptrs_valid) {
        if (active_mask) {
            for (size_t r = 0; r < n_ranks; ++r) {
                if ((*active_mask)[r] == 0u) {
                    ops_.fill(make_launch(devices_[r], false), rank_bufs[r], 0, bytes);
                }
            }
        }
        std::vector<const float *> in_ptrs(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) in_ptrs[r] = rank_bufs[r];
        ops_.tp_comm_all_reduce(comm_id_, in_ptrs.data(), rank_bufs.data(), static_cast<size_t>(n_floats),
                                nullptr, /*sync_after=*/false);
        ++stats_.tp_a2a_calls;
        const uint64_t bf16_b = n_floats * sizeof(uint16_t);
        const uint64_t nr     = static_cast<uint64_t>(n_ranks);
        if (effective_transport_ == TpAllReduceTransport::HostBf16) {
            stats_.wire_bytes += 2ull * nr * bf16_b;
        } else {
            stats_.wire_bytes += nr * (nr - 1ull) * bf16_b;
        }
        stats_.peer_copies += nr * (nr - 1ull);
        stats_.peer_bytes  += nr * (nr - 1ull) * bf16_b;
        return;
    }

    // Fallback when TpA2aCommunicator is unavailable (CPU build / EMU / SYCL / sparse null pointers):
    // fixed rank-order BF16 host summer (bit-identical across ranks).
    std::vector<const float *> in_ptrs(n_ranks);
    for (size_t r = 0; r < n_ranks; ++r) in_ptrs[r] = rank_bufs[r];
    run_cpu_bf16_host_summer(in_ptrs, rank_bufs, n_floats, {}, active_mask, broadcast);
}

int MultiGpuAllReduce::capture_all_reduce(const std::vector<const float *> &rank_in,
                                          const std::vector<float *> &rank_out,
                                          uint64_t n_floats,
                                          const std::vector<const float *> &rank_residual) {
    const size_t n_ranks = devices_.size();
    if (rank_in.size() != n_ranks || rank_out.size() != n_ranks || n_floats == 0u) return -1;
    if (!rank_residual.empty() && rank_residual.size() != n_ranks) return -1;
    if (repeatable_ || preferred_transport_ == TpAllReduceTransport::ExactFp64) return -1;

    ensure_tp_comm(static_cast<size_t>(n_floats));
    if (comm_id_ < 0 || effective_transport_ == TpAllReduceTransport::HostBf16) return -1;

    const int32_t raw_gid = ops_.tp_comm_capture(comm_id_, rank_in.data(), rank_out.data(),
                                                 static_cast<size_t>(n_floats),
                                                 rank_residual.empty() ? nullptr : rank_residual.data());
    if (raw_gid < 0) return -1;

    // P1-11: encode communicator generation into every public graph handle ID so handles
    // from an older communicator generation can never alias newly allocated raw IDs.
    const uint32_t raw_gen = static_cast<uint32_t>(comm_generation_ & 0x7fffu);
    const uint32_t gen_tag = (raw_gen == 0u) ? 1u : raw_gen;
    const uint32_t seq_tag = (next_graph_seq_++ & 0xffffu);
    int pub_id = static_cast<int>((gen_tag << 16) | (seq_tag == 0u ? 1u : seq_tag));
    while (graph_handles_.find(pub_id) != graph_handles_.end()) {
        const uint32_t s2 = (next_graph_seq_++ & 0xffffu);
        pub_id = static_cast<int>((gen_tag << 16) | (s2 == 0u ? 1u : s2));
    }
    graph_handles_.emplace(pub_id, PublicGraphHandle{comm_generation_, raw_gid, n_floats, true});
    ++stats_.graph_captures;
    return pub_id;
}

void MultiGpuAllReduce::replay_captured(int graph_id) {
    if (comm_id_ < 0 || graph_id <= 0) {
        throw std::invalid_argument("MultiGpuAllReduce::replay_captured: invalid graph handle");
    }
    const auto it = graph_handles_.find(graph_id);
    if (it == graph_handles_.end() || !it->second.live || it->second.comm_gen != comm_generation_ ||
        it->second.raw_gid < 0) {
        throw std::invalid_argument(
            "MultiGpuAllReduce::replay_captured: stale or invalid graph handle (communicator generation mismatch)");
    }
    ops_.tp_comm_replay(comm_id_, it->second.raw_gid);
    ++stats_.graph_replays;
    ++stats_.all_reduce_calls;
    ++stats_.tp_a2a_calls;
    q4_dev_ops::q4_tp_comm_last_call lc{};
    if (ops_.tp_comm_get_last_call(comm_id_, &lc) && lc.valid) {
        stats_.wire_bytes += lc.wire_bytes;
        if (!lc.used_host_path && lc.peer_wire_bytes > 0u) {
            const uint64_t nr = static_cast<uint64_t>(devices_.size());
            stats_.peer_copies += nr * (nr - 1ull);
            stats_.peer_bytes  += lc.peer_wire_bytes;
        }
    } else {
        const uint64_t nr     = static_cast<uint64_t>(devices_.size());
        const uint64_t bf16_b = it->second.n_floats * sizeof(uint16_t);
        stats_.wire_bytes += (nr > 1u) ? (nr * (nr - 1ull) * bf16_b) : 0ull;
    }
}

void MultiGpuAllReduce::free_captured(int graph_id) {
    if (comm_id_ < 0 || graph_id <= 0) return;
    const auto it = graph_handles_.find(graph_id);
    if (it == graph_handles_.end() || !it->second.live || it->second.comm_gen != comm_generation_ ||
        it->second.raw_gid < 0) {
        // Stale handle from an older communicator generation: ignore without touching current comm graphs.
        return;
    }
    const int32_t raw_gid = it->second.raw_gid;
    it->second.live = false;
    graph_handles_.erase(it);
    ops_.tp_comm_free_graph(comm_id_, raw_gid);
    ++stats_.graph_invalidations;
}

bool MultiGpuAllReduce::supports_graph_barrier(size_t *max_floats_out) const {
    if (repeatable_ || comm_id_ < 0 || devices_.size() < 2u) {
        if (max_floats_out) *max_floats_out = 0u;
        return false;
    }
    return ops_.tp_comm_graph_barrier_info(comm_id_, max_floats_out);
}

void MultiGpuAllReduce::graph_barrier_begin_step(uint32_t seq_stride) {
    if (comm_id_ < 0) throw std::runtime_error("MultiGpuAllReduce::graph_barrier_begin_step: no comm");
    if (!supports_graph_barrier(nullptr)) {
        throw std::runtime_error(
            "MultiGpuAllReduce::graph_barrier_begin_step: fault-checked graph-barrier transport unavailable on this backend");
    }
    ops_.tp_comm_graph_barrier_begin_step(comm_id_, seq_stride);
}

void MultiGpuAllReduce::graph_barrier_all_reduce_rank(int rank, const float *in_ptr, float *out_ptr,
                                                      uint64_t n_floats, uint32_t seq_off,
                                                      const float *residual_ptr, bool capturing) {
    if (comm_id_ < 0) throw std::runtime_error("MultiGpuAllReduce::graph_barrier_all_reduce_rank: no comm");
    if (!supports_graph_barrier(nullptr)) {
        throw std::runtime_error(
            "MultiGpuAllReduce::graph_barrier_all_reduce_rank: fault-checked graph-barrier transport unavailable on this backend");
    }
    if (rank < 0 || static_cast<size_t>(rank) >= devices_.size()) {
        throw std::out_of_range("MultiGpuAllReduce::graph_barrier_all_reduce_rank: rank out of range");
    }
    ops_.tp_comm_graph_barrier_rank(comm_id_, rank, in_ptr, out_ptr, static_cast<size_t>(n_floats), seq_off,
                                    residual_ptr);
    // P1.5: Write strictly to pre-sized rank-local bucket (safe across concurrent rank worker threads).
    auto &ra = rank_acct_[static_cast<size_t>(rank)];
    if (capturing) {
        ++ra.capture_submissions;
    } else {
        ++ra.eager_submissions;
        ra.eager_wire_bytes += static_cast<uint64_t>(devices_.size() > 0 ? devices_.size() - 1u : 0u) * n_floats *
                               sizeof(uint16_t);
    }
}

void MultiGpuAllReduce::graph_barrier_commit_step_stats(bool from_graph_replay, uint32_t replayed_collectives,
                                                        uint64_t replayed_floats_per_collective,
                                                        uint64_t exact_total_floats) {
    const uint64_t n = static_cast<uint64_t>(devices_.size());
    uint64_t eager_subs = 0u, cap_subs = 0u, eager_wb = 0u;
    for (auto &ra : rank_acct_) {
        eager_subs += ra.eager_submissions;
        cap_subs   += ra.capture_submissions;
        eager_wb   += ra.eager_wire_bytes;
        ra.eager_submissions   = 0u;
        ra.capture_submissions = 0u;
        ra.eager_wire_bytes    = 0u;
    }
    if (eager_subs > 0u) {
        const uint64_t logical = (n > 0u) ? (eager_subs / n) : eager_subs;
        stats_.rank_submissions    += eager_subs;
        stats_.logical_collectives += logical;
        stats_.all_reduce_calls    += logical;
        stats_.tp_a2a_calls        += logical;
        stats_.wire_bytes          += eager_wb;
    }
    if (cap_subs > 0u) {
        stats_.graph_captures += (n > 0u) ? (cap_subs / n) : cap_subs;
    }
    const uint64_t total_floats =
        (exact_total_floats > 0u)
            ? exact_total_floats
            : (static_cast<uint64_t>(replayed_collectives) * replayed_floats_per_collective);
    const uint64_t replay_wb =
        (n > 1u) ? (total_floats * n * (n - 1u) * sizeof(uint16_t)) : 0u;
    if (from_graph_replay && replayed_collectives > 0u) {
        stats_.graph_replays       += 1u;
        stats_.logical_collectives += replayed_collectives;
        stats_.rank_submissions    += static_cast<uint64_t>(replayed_collectives) * n;
        stats_.all_reduce_calls    += replayed_collectives;
        stats_.tp_a2a_calls        += replayed_collectives;
        stats_.wire_bytes          += replay_wb;
    }
    if (comm_id_ >= 0) {
        ops_.tp_comm_flush_rank_accounting(comm_id_, from_graph_replay, replayed_collectives, replay_wb);
    }
}

bool MultiGpuAllReduce::check_barrier_fault(uint32_t *seq_out, uint32_t *rank_out,
                                            uint32_t *peer_out, uint32_t *block_out) {
    if (comm_id_ < 0) return false;
    return ops_.tp_comm_check_barrier_fault(comm_id_, seq_out, rank_out, peer_out, block_out);
}

void MultiGpuAllReduce::sync_all() {
    if (comm_id_ >= 0) {
        ops_.tp_comm_sync(comm_id_);
    }
    for (int d : devices_) {
        ops_.sync(make_launch(d, repeatable_));
    }
    wait_fp64_bank(0u, /*rethrow_errors=*/false);
    wait_fp64_bank(1u, /*rethrow_errors=*/false);
}

bool MultiGpuAllReduce::supports_device_sync_rank(uint64_t n_floats) const {
    if (repeatable_ || effective_transport_ == TpAllReduceTransport::ExactFp64 || comm_id_ < 0 || n_floats == 0u) {
        return false;
    }
    // P1-11 + Phase 5B Workers: require fault-checked barrier support whenever bounded completion is required.
    if (require_bounded_completion_ && !ops_.tp_comm_graph_barrier_info(comm_id_, nullptr)) {
        return false;
    }
    return ops_.tp_comm_supports_rank_sync(comm_id_, static_cast<size_t>(n_floats));
}

bool MultiGpuAllReduce::all_reduce_bf16_rank(size_t rank, const q4_launch &l, const float *in_ptr, float *out_ptr,
                                             uint64_t n_floats, const float *residual_ptr) {
    if (rank >= devices_.size() || !supports_device_sync_rank(n_floats)) {
        return false;
    }
    return ops_.tp_comm_all_reduce_rank(comm_id_, l, static_cast<int32_t>(rank), in_ptr, out_ptr,
                                        static_cast<size_t>(n_floats), residual_ptr);
}

bool MultiGpuAllReduce::all_reduce_bf16_rank_hc(size_t rank, const q4_launch &l, const float *in_ptr, float *out_ptr,
                                                uint64_t n_floats, float *hc_streams, const float *hc_post,
                                                const float *hc_norm_w, uint32_t hc_E, int32_t hc_count, float hc_eps) {
    if (rank >= devices_.size() || !supports_device_sync_rank(n_floats)) {
        return false;
    }
    return ops_.tp_comm_all_reduce_rank_hc(comm_id_, l, static_cast<int32_t>(rank), in_ptr, out_ptr,
                                           static_cast<size_t>(n_floats), hc_streams, hc_post, hc_norm_w, hc_E,
                                           hc_count, hc_eps);
}

// =============================================================================
// TpColumnParallelLinear (Q/K/V, Gate/Up, Homogeneous Sharded LM Head)
// =============================================================================

TpColumnParallelLinear::TpColumnParallelLinear(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype,
                                               int32_t n_in, int32_t n_out, bool repeatable)
    : TpColumnParallelLinear(ops, devices, wtype, n_in, n_out,
                             maya::multigpu::plan_uneven_tp(static_cast<uint32_t>(std::max<size_t>(1u, devices.size())),
                                                            static_cast<uint64_t>(std::max<int32_t>(0, n_out))),
                             repeatable) {}

TpColumnParallelLinear::TpColumnParallelLinear(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype,
                                               int32_t n_in, int32_t n_out,
                                               const maya::multigpu::tp_plan &custom_plan, bool repeatable)
    : ops_(ops),
      devices_(std::move(devices)),
      wtype_(wtype),
      n_in_(n_in),
      n_out_(n_out),
      repeatable_(repeatable),
      plan_(custom_plan) {
    if (devices_.empty()) throw std::invalid_argument("TpColumnParallelLinear: empty device list");
    if (n_in_ <= 0 || n_out_ <= 0) throw std::invalid_argument("TpColumnParallelLinear: invalid dimensions");
    const std::string perr = plan_.check();
    if (!perr.empty() || plan_.devices != devices_.size() || plan_.total != static_cast<uint64_t>(n_out_)) {
        throw std::invalid_argument("TpColumnParallelLinear: invalid custom tp_plan: " + perr);
    }
    d_weights_.assign(devices_.size(), nullptr);
    d_scratch_.assign(devices_.size(), nullptr);
    scratch_t_cap_.assign(devices_.size(), 0);
    rank_vram_.assign(devices_.size(), 0ull);
    if (!repeatable_) {
        for (int d : devices_) ops_.reserve_fast(d, 1u << 16);
    }
}

TpColumnParallelLinear::~TpColumnParallelLinear() {
    for (size_t r = 0; r < devices_.size(); ++r) {
        if (d_weights_[r]) {
            try {
                ops_.release(devices_[r], d_weights_[r], q4_mem::device);
            } catch (...) {
            }
        }
        if (d_scratch_[r]) {
            try {
                ops_.release(devices_[r], d_scratch_[r], q4_mem::device);
            } catch (...) {
            }
        }
    }
}

void TpColumnParallelLinear::upload_column_parallel(const uint8_t *host_weight, uint64_t row_bytes) {
    if (!host_weight || row_bytes == 0u) {
        throw std::invalid_argument("TpColumnParallelLinear::upload_column_parallel: invalid weight");
    }
    row_bytes_ = row_bytes;
    for (size_t r = 0; r < devices_.size(); ++r) {
        const uint64_t r0 = plan_.shards[r].begin;
        const uint64_t rc = plan_.shards[r].count();
        if (d_weights_[r]) {
            ops_.release(devices_[r], d_weights_[r], q4_mem::device);
            d_weights_[r] = nullptr;
        }
        if (rc == 0u) {
            rank_vram_[r] = 0ull;
            continue;
        }
        const size_t bytes = static_cast<size_t>(rc) * static_cast<size_t>(row_bytes_);
        d_weights_[r] = ops_.alloc(devices_[r], bytes, q4_mem::device);
        ops_.copy(make_launch(devices_[r], repeatable_), d_weights_[r],
                  host_weight + static_cast<size_t>(r0) * static_cast<size_t>(row_bytes_), bytes);
        rank_vram_[r] = bytes;
    }
}

void TpColumnParallelLinear::ensure_scratch(size_t r, int32_t T) {
    if (T <= scratch_t_cap_[r]) return;
    const uint64_t rc = plan_.shards[r].count();
    if (rc == 0u) return;
    if (d_scratch_[r]) {
        ops_.release(devices_[r], d_scratch_[r], q4_mem::device);
        d_scratch_[r] = nullptr;
    }
    const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(rc) * sizeof(float);
    d_scratch_[r]      = ops_.alloc(devices_[r], bytes, q4_mem::device);
    scratch_t_cap_[r]  = T;
}

uint64_t TpColumnParallelLinear::total_vram_bytes() const {
    uint64_t s = 0;
    for (uint64_t v : rank_vram_) s += v;
    return s;
}

void TpColumnParallelLinear::forward_sharded(const std::vector<const float *> &rank_xs,
                                             const std::vector<float *> &rank_outs, int32_t T) {
    const size_t n_ranks = devices_.size();
    if (rank_xs.size() != n_ranks || rank_outs.size() != n_ranks) {
        throw std::invalid_argument("TpColumnParallelLinear::forward_sharded: rank vector mismatch");
    }
    if (T <= 0) return;

    auto run_rank = [&](size_t r) {
        const int32_t loc_out = static_cast<int32_t>(plan_.shards[r].count());
        if (loc_out == 0) return;
        q4a_mm m{};
        m.w.data      = static_cast<const uint8_t *>(d_weights_[r]);
        m.w.type      = wtype_;
        m.w.n_in      = n_in_;
        m.w.n_out     = loc_out;
        m.w.row_bytes = row_bytes_;
        m.x           = rank_xs[r];
        m.ldx         = n_in_;
        m.y           = rank_outs[r];
        m.ldy         = loc_out;
        m.T           = T;
        m.epi         = q4_epi_none;
        m.alpha       = 1.0f;
        ops_.mm(make_launch(devices_[r], repeatable_), m);
    };

    if (n_ranks == 1u) {
        run_rank(0u);
        return;
    }
    run_ranks_with_join_guard(
        n_ranks, 0u, [](size_t) { return true; }, run_rank);
}

void TpColumnParallelLinear::forward_gather(const std::vector<const float *> &rank_xs, int32_t T,
                                            std::vector<float> &host_out) {
    const size_t n_ranks = devices_.size();
    if (rank_xs.size() != n_ranks) {
        throw std::invalid_argument("TpColumnParallelLinear::forward_gather: rank_xs mismatch");
    }
    if (T <= 0) {
        host_out.clear();
        return;
    }
    std::vector<float *> r_outs(n_ranks, nullptr);
    for (size_t r = 0; r < n_ranks; ++r) {
        ensure_scratch(r, T);
        r_outs[r] = static_cast<float *>(d_scratch_[r]);
    }
    forward_sharded(rank_xs, r_outs, T);

    host_out.resize(static_cast<size_t>(T) * static_cast<size_t>(n_out_));
    std::vector<float> tmp;
    for (size_t r = 0; r < n_ranks; ++r) {
        const uint64_t r0 = plan_.shards[r].begin;
        const uint64_t rc = plan_.shards[r].count();
        if (rc == 0u) continue;
        tmp.resize(static_cast<size_t>(T) * static_cast<size_t>(rc));
        const q4_launch l = make_launch(devices_[r], repeatable_);
        ops_.sync(l);
        ops_.copy(l, tmp.data(), d_scratch_[r], tmp.size() * sizeof(float));
        ops_.sync(l);
        for (int32_t t = 0; t < T; ++t) {
            std::memcpy(host_out.data() + static_cast<size_t>(t) * static_cast<size_t>(n_out_) + r0,
                        tmp.data() + static_cast<size_t>(t) * static_cast<size_t>(rc),
                        static_cast<size_t>(rc) * sizeof(float));
        }
    }
}

uint32_t TpColumnParallelLinear::forward_argmax(const std::vector<const float *> &rank_xs) {
    const size_t n_ranks = devices_.size();
    if (rank_xs.size() != n_ranks) {
        throw std::invalid_argument("TpColumnParallelLinear::forward_argmax: rank_xs mismatch");
    }
    std::vector<float *> r_outs(n_ranks, nullptr);
    for (size_t r = 0; r < n_ranks; ++r) {
        ensure_scratch(r, 1);
        r_outs[r] = static_cast<float *>(d_scratch_[r]);
    }
    forward_sharded(rank_xs, r_outs, 1);

    float    best_v  = -std::numeric_limits<float>::infinity();
    uint32_t best_id = 0u;
    std::vector<float> tmp;
    for (size_t r = 0; r < n_ranks; ++r) {
        const uint64_t r0 = plan_.shards[r].begin;
        const uint64_t rc = plan_.shards[r].count();
        if (rc == 0u) continue;
        tmp.resize(static_cast<size_t>(rc));
        const q4_launch l = make_launch(devices_[r], repeatable_);
        ops_.sync(l);
        ops_.copy(l, tmp.data(), d_scratch_[r], tmp.size() * sizeof(float));
        ops_.sync(l);
        for (uint64_t i = 0; i < rc; ++i) {
            if (!std::isfinite(tmp[static_cast<size_t>(i)])) {
                throw std::runtime_error("TpColumnParallelLinear::forward_argmax: non-finite logit");
            }
            if (tmp[static_cast<size_t>(i)] > best_v) {
                best_v  = tmp[static_cast<size_t>(i)];
                best_id = static_cast<uint32_t>(r0 + i);
            }
        }
    }
    return best_id;
}

// =============================================================================
// TpRowParallelLinear
// =============================================================================

TpRowParallelLinear::TpRowParallelLinear(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_in,
                                         int32_t n_out, bool repeatable, TpAllReduceTransport transport)
    : ops_(ops),
      devices_(devices),
      wtype_(wtype),
      n_in_(n_in),
      n_out_(n_out),
      repeatable_(repeatable),
      comm_(ops, std::move(devices), 0, repeatable, static_cast<size_t>(std::max<int32_t>(1, n_out)) * 32u, transport) {
    if (devices_.empty()) throw std::invalid_argument("TpRowParallelLinear: empty device list");
    if (n_in_ <= 0 || n_out_ <= 0) throw std::invalid_argument("TpRowParallelLinear: invalid dimensions");
    d_weights_.assign(devices_.size(), nullptr);
    local_row_bytes_.assign(devices_.size(), 0ull);
    rank_vram_.assign(devices_.size(), 0ull);
    if (!repeatable_) {
        for (int d : devices_) ops_.reserve_fast(d, 1u << 16);
    }
}

TpRowParallelLinear::~TpRowParallelLinear() {
    for (size_t r = 0; r < devices_.size(); ++r) {
        if (d_weights_[r]) {
            try {
                ops_.release(devices_[r], d_weights_[r], q4_mem::device);
            } catch (...) {
            }
        }
    }
}

uint64_t TpRowParallelLinear::total_vram_bytes() const {
    uint64_t s = 0;
    for (uint64_t v : rank_vram_) s += v;
    return s;
}

void TpRowParallelLinear::upload_row_parallel(const uint8_t *host_weight, uint64_t full_row_bytes,
                                              uint32_t block_elems) {
    if (!host_weight || full_row_bytes == 0u || n_in_ <= 0 || n_out_ <= 0) {
        throw std::invalid_argument("TpRowParallelLinear: invalid weight or dimensions");
    }
    if (block_elems == 0u || (static_cast<uint64_t>(n_in_) % block_elems) != 0u) {
        throw std::invalid_argument("TpRowParallelLinear: n_in not divisible by block_elems");
    }
    const uint64_t n_blocks  = static_cast<uint64_t>(n_in_) / block_elems;
    if (n_blocks < devices_.size()) {
        throw std::invalid_argument("TpRowParallelLinear: fewer quant blocks than TP ranks");
    }
    const uint64_t blk_bytes = full_row_bytes / n_blocks;
    if (blk_bytes == 0u || blk_bytes * n_blocks != full_row_bytes) {
        throw std::invalid_argument("TpRowParallelLinear: full_row_bytes mismatch");
    }

    const auto ranges = maya::draft::split_tp_quant_ranges(
        wtype_, static_cast<uint64_t>(n_in_), static_cast<uint32_t>(devices_.size()));
    if (ranges.size() != devices_.size() || ranges[0].block_elems != block_elems ||
        ranges[0].block_bytes != blk_bytes) {
        throw std::invalid_argument("TpRowParallelLinear: quant-block TP range alignment mismatch");
    }
    plan_.devices = static_cast<uint32_t>(devices_.size());
    plan_.total   = static_cast<uint64_t>(n_in_);
    plan_.shards.resize(devices_.size());

    for (size_t r = 0; r < devices_.size(); ++r) {
        const auto rg = maya::draft::align_tp_byte_range(wtype_, ranges[r].begin_byte, ranges[r].end_byte,
                                                         full_row_bytes);
        if (!rg.aligned() || rg.elem_count() == 0u || rg.byte_len() == 0u) {
            throw std::invalid_argument("TpRowParallelLinear: misaligned or zero-width TP shard");
        }
        plan_.shards[r] = maya::multigpu::tp_shard{static_cast<uint32_t>(r), rg.begin_elem, rg.end_elem};
        const uint64_t lrb = rg.byte_len();
        local_row_bytes_[r] = lrb;
        const size_t total_b = static_cast<size_t>(n_out_) * static_cast<size_t>(lrb);
        if (d_weights_[r]) {
            ops_.release(devices_[r], d_weights_[r], q4_mem::device);
            d_weights_[r] = nullptr;
        }
        std::vector<uint8_t> shard_host(total_b);
        const uint64_t byte_off = rg.begin_byte;
        for (int32_t row = 0; row < n_out_; ++row) {
            std::memcpy(shard_host.data() + static_cast<size_t>(row) * static_cast<size_t>(lrb),
                        host_weight + static_cast<size_t>(row) * static_cast<size_t>(full_row_bytes) + byte_off,
                        static_cast<size_t>(lrb));
        }
        d_weights_[r] = ops_.alloc(devices_[r], total_b, q4_mem::device);
        ops_.copy(make_launch(devices_[r], repeatable_), d_weights_[r], shard_host.data(), total_b);
        rank_vram_[r] = total_b;
    }
}

void TpRowParallelLinear::upload_row_parallel(const uint8_t *host_weight, uint64_t full_row_bytes,
                                              uint32_t block_elems, const maya::multigpu::tp_plan &custom_plan) {
    if (!host_weight || full_row_bytes == 0u || n_in_ <= 0 || n_out_ <= 0) {
        throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): invalid weight or dimensions");
    }
    if (block_elems == 0u || (static_cast<uint64_t>(n_in_) % block_elems) != 0u) {
        throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): n_in not divisible by block_elems");
    }
    const size_t n_ranks    = devices_.size();
    const uint64_t n_blocks = static_cast<uint64_t>(n_in_) / block_elems;
    if (n_blocks < n_ranks) {
        throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): fewer quant blocks than TP ranks");
    }
    const uint64_t blk_bytes = full_row_bytes / n_blocks;
    if (blk_bytes == 0u || blk_bytes * n_blocks != full_row_bytes) {
        throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): full_row_bytes mismatch");
    }
    // Validate quant block geometry against wtype_ so block_elems/blk_bytes match the quant format.
    const auto qinfo = maya::draft::split_tp_quant_ranges(wtype_, static_cast<uint64_t>(n_in_), 1u);
    if (qinfo.empty() || qinfo[0].block_elems != block_elems || qinfo[0].block_bytes != blk_bytes) {
        throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): quant-block alignment mismatch");
    }
    const std::string perr = custom_plan.check();
    if (!perr.empty() || custom_plan.devices != n_ranks || custom_plan.shards.size() != n_ranks ||
        custom_plan.total != static_cast<uint64_t>(n_in_)) {
        throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): invalid tp_plan: " + perr);
    }
    for (size_t r = 0; r < n_ranks; ++r) {
        const auto &sh = custom_plan.shards[r];
        if (sh.count() == 0u || (sh.begin % block_elems) != 0u || (sh.end % block_elems) != 0u) {
            throw std::invalid_argument(
                "TpRowParallelLinear::upload_row_parallel(plan): misaligned or zero-width shard");
        }
        const uint64_t b0 = sh.begin / block_elems;
        const uint64_t b1 = sh.end / block_elems;
        const auto rg = maya::draft::align_tp_byte_range(wtype_, b0 * blk_bytes, b1 * blk_bytes, full_row_bytes);
        if (!rg.aligned() || rg.begin_elem != sh.begin || rg.end_elem != sh.end || rg.byte_len() == 0u) {
            throw std::invalid_argument("TpRowParallelLinear::upload_row_parallel(plan): quant byte-range mismatch");
        }
    }
    plan_ = custom_plan;

    for (size_t r = 0; r < n_ranks; ++r) {
        const uint64_t b0  = plan_.shards[r].begin / block_elems;
        const uint64_t b1  = plan_.shards[r].end / block_elems;
        const uint64_t lrb = (b1 - b0) * blk_bytes;
        local_row_bytes_[r] = lrb;
        if (d_weights_[r]) {
            ops_.release(devices_[r], d_weights_[r], q4_mem::device);
            d_weights_[r] = nullptr;
        }
        const size_t total_b = static_cast<size_t>(n_out_) * static_cast<size_t>(lrb);
        std::vector<uint8_t> shard_host(total_b);
        const uint64_t byte_off = b0 * blk_bytes;
        for (int32_t row = 0; row < n_out_; ++row) {
            std::memcpy(shard_host.data() + static_cast<size_t>(row) * static_cast<size_t>(lrb),
                        host_weight + static_cast<size_t>(row) * static_cast<size_t>(full_row_bytes) + byte_off,
                        static_cast<size_t>(lrb));
        }
        d_weights_[r] = ops_.alloc(devices_[r], total_b, q4_mem::device);
        ops_.copy(make_launch(devices_[r], repeatable_), d_weights_[r], shard_host.data(), total_b);
        rank_vram_[r] = total_b;
    }
}

void TpRowParallelLinear::validate_producer_plan(const maya::multigpu::tp_plan &producer_plan) const {
    if (plan_.shards.empty()) {
        throw std::invalid_argument("TpRowParallelLinear::validate_producer_plan: row operator not uploaded");
    }
    const std::string perr = producer_plan.check();
    if (!perr.empty()) {
        throw std::invalid_argument("TpRowParallelLinear::validate_producer_plan: invalid producer plan: " + perr);
    }
    if (producer_plan.devices != plan_.devices || producer_plan.total != plan_.total ||
        producer_plan.shards.size() != plan_.shards.size()) {
        throw std::invalid_argument("TpRowParallelLinear::validate_producer_plan: producer/row plan geometry mismatch");
    }
    for (size_t r = 0u; r < plan_.shards.size(); ++r) {
        if (producer_plan.shards[r].begin != plan_.shards[r].begin ||
            producer_plan.shards[r].end != plan_.shards[r].end) {
            throw std::invalid_argument(
                "TpRowParallelLinear::validate_producer_plan: producer/row shard range mismatch on rank " +
                std::to_string(r));
        }
    }
}

void TpRowParallelLinear::forward(const std::vector<const float *> &rank_xs, const std::vector<float *> &rank_outs,
                                  int32_t T, bool broadcast, const maya::multigpu::tp_plan *producer_plan) {
    const size_t n_ranks = devices_.size();
    if (rank_xs.size() != n_ranks || rank_outs.size() != n_ranks) {
        throw std::invalid_argument("TpRowParallelLinear::forward: rank vector mismatch");
    }
    if (producer_plan != nullptr) {
        validate_producer_plan(*producer_plan);
    }
    auto run_rank = [&](size_t r) {
        const int32_t loc_in = static_cast<int32_t>(plan_.shards[r].count());
        if (loc_in == 0) {
            ops_.fill(make_launch(devices_[r], repeatable_), rank_outs[r], 0,
                      static_cast<size_t>(T) * static_cast<size_t>(n_out_) * sizeof(float));
            return;
        }
        q4a_mm m{};
        m.w.data      = static_cast<const uint8_t *>(d_weights_[r]);
        m.w.type      = wtype_;
        m.w.n_in      = loc_in;
        m.w.n_out     = n_out_;
        m.w.row_bytes = local_row_bytes_[r];
        m.x           = rank_xs[r];
        m.ldx         = loc_in;
        m.y           = rank_outs[r];
        m.ldy         = n_out_;
        m.T           = T;
        m.epi         = q4_epi_none;
        m.alpha       = 1.0f;
        ops_.mm(make_launch(devices_[r], repeatable_), m);
    };

    if (n_ranks == 1u) {
        run_rank(0u);
        return;
    }
    run_ranks_with_join_guard(
        n_ranks, 0u, [](size_t) { return true; }, run_rank);

    comm_.all_reduce_sum(rank_outs, static_cast<uint64_t>(T) * static_cast<uint64_t>(n_out_), broadcast);
}

// =============================================================================
// TpReplicatedSharedExpert (zero-AllReduce replicated shared experts in TP)
// =============================================================================

TpReplicatedSharedExpert::TpReplicatedSharedExpert(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype,
                                                   int32_t n_embd, int32_t n_sff, bool repeatable)
    : ops_(ops), wtype_(wtype), E_(n_embd), NSFF_(n_sff), repeatable_(repeatable) {
    if (devices.empty()) throw std::invalid_argument("TpReplicatedSharedExpert: empty device list");
    ranks_.resize(devices.size());
    rank_vram_.assign(devices.size(), 0ull);
    for (size_t r = 0; r < devices.size(); ++r) {
        ranks_[r].dev = devices[r];
        if (!repeatable_) ops_.reserve_fast(devices[r], 1u << 16);
    }
}

TpReplicatedSharedExpert::~TpReplicatedSharedExpert() {
    for (auto &rs : ranks_) {
        auto rel = [&](void *&p) {
            if (p) {
                try {
                    ops_.release(rs.dev, p, q4_mem::device);
                } catch (...) {
                }
                p = nullptr;
            }
        };
        rel(rs.d_gate);
        rel(rs.d_up);
        rel(rs.d_down);
        rel(rs.d_g);
        rel(rs.d_u);
        rel(rs.d_tmp);
    }
}

void TpReplicatedSharedExpert::upload(const uint8_t *host_gate, const uint8_t *host_up, const uint8_t *host_down,
                                      uint64_t up_row_bytes, uint64_t down_row_bytes) {
    up_rb_ = up_row_bytes;
    dn_rb_ = down_row_bytes;
    const size_t up_bytes = static_cast<size_t>(NSFF_) * static_cast<size_t>(up_rb_);
    const size_t dn_bytes = static_cast<size_t>(E_) * static_cast<size_t>(dn_rb_);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        auto &rs = ranks_[r];
        const q4_launch l = make_launch(rs.dev, repeatable_);
        rs.d_gate = ops_.alloc(rs.dev, up_bytes, q4_mem::device);
        rs.d_up   = ops_.alloc(rs.dev, up_bytes, q4_mem::device);
        rs.d_down = ops_.alloc(rs.dev, dn_bytes, q4_mem::device);
        ops_.copy(l, rs.d_gate, host_gate, up_bytes);
        ops_.copy(l, rs.d_up, host_up, up_bytes);
        ops_.copy(l, rs.d_down, host_down, dn_bytes);
        rank_vram_[r] = 2ull * up_bytes + dn_bytes;
    }
}

void TpReplicatedSharedExpert::ensure_scratch(size_t r, int32_t T) {
    auto &rs = ranks_[r];
    if (T <= rs.t_cap) return;
    auto realloc_f32 = [&](void *&p, size_t n) {
        if (p) {
            ops_.release(rs.dev, p, q4_mem::device);
            p = nullptr;
        }
        p = ops_.alloc(rs.dev, n * sizeof(float), q4_mem::device);
    };
    realloc_f32(rs.d_g, static_cast<size_t>(T) * static_cast<size_t>(NSFF_));
    realloc_f32(rs.d_u, static_cast<size_t>(T) * static_cast<size_t>(NSFF_));
    realloc_f32(rs.d_tmp, static_cast<size_t>(T) * static_cast<size_t>(E_));
    rs.t_cap = T;
}

bool TpReplicatedSharedExpert::is_replicated_across_ranks() const {
    if (rank_vram_.empty() || rank_vram_[0] == 0u) return false;
    for (size_t r = 1; r < rank_vram_.size(); ++r) {
        if (rank_vram_[r] != rank_vram_[0]) return false;
    }
    return true;
}

void TpReplicatedSharedExpert::forward(const std::vector<const float *> &rank_xs,
                                       const std::vector<float *> &rank_outs, int32_t T, bool add_to_out) {
    const size_t n_ranks = ranks_.size();
    if (rank_xs.size() != n_ranks || rank_outs.size() != n_ranks) {
        throw std::invalid_argument("TpReplicatedSharedExpert::forward: rank vector mismatch");
    }
    if (T <= 0) return;
    ++stats_.shared_expert_calls;

    for (size_t r = 0; r < n_ranks; ++r) ensure_scratch(r, T);

    auto run_rank = [&](size_t r) {
        auto &rs          = ranks_[r];
        const q4_launch l = make_launch(rs.dev, repeatable_);
        float *g_buf      = static_cast<float *>(rs.d_g);
        float *u_buf      = static_cast<float *>(rs.d_u);
        float *out_dst    = add_to_out ? static_cast<float *>(rs.d_tmp) : rank_outs[r];

        q4a_mm mg{};
        mg.w.data      = static_cast<const uint8_t *>(rs.d_gate);
        mg.w.type      = wtype_;
        mg.w.n_in      = E_;
        mg.w.n_out     = NSFF_;
        mg.w.row_bytes = up_rb_;
        mg.x           = rank_xs[r];
        mg.ldx         = E_;
        mg.y           = g_buf;
        mg.ldy         = NSFF_;
        mg.T           = T;
        mg.epi         = q4_epi_none;
        ops_.mm(l, mg);

        q4a_mm mu = mg;
        mu.w.data = static_cast<const uint8_t *>(rs.d_up);
        mu.y      = u_buf;
        ops_.mm(l, mu);

        q4a_elem sw{};
        sw.op   = q4_elem_swiglu;
        sw.a    = g_buf;
        sw.lda  = NSFF_;
        sw.b    = u_buf;
        sw.ldb  = NSFF_;
        sw.y    = g_buf;
        sw.ldy  = NSFF_;
        sw.rows = T;
        sw.n    = NSFF_;
        ops_.elem(l, sw);

        q4a_mm md{};
        md.w.data      = static_cast<const uint8_t *>(rs.d_down);
        md.w.type      = wtype_;
        md.w.n_in      = NSFF_;
        md.w.n_out     = E_;
        md.w.row_bytes = dn_rb_;
        md.x           = g_buf;
        md.ldx         = NSFF_;
        md.y           = out_dst;
        md.ldy         = E_;
        md.T           = T;
        md.epi         = q4_epi_none;
        ops_.mm(l, md);

        if (add_to_out) {
            q4a_elem add{};
            add.op   = q4_elem_add;
            add.a    = rank_outs[r];
            add.lda  = E_;
            add.b    = out_dst;
            add.ldb  = E_;
            add.y    = rank_outs[r];
            add.ldy  = E_;
            add.rows = T;
            add.n    = E_;
            ops_.elem(l, add);
        }
    };

    if (n_ranks == 1u) {
        run_rank(0u);
        return;
    }
    run_ranks_with_join_guard(
        n_ranks, 0u, [](size_t) { return true; }, run_rank);
}

// =============================================================================
// TpHeadShard (Homogeneous head_tp with DFly2.1 guard)
// =============================================================================

TpHeadShard::TpHeadShard(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_embd, int32_t n_vocab,
                         const HeadTpDecision &decision, bool repeatable)
    : ops_(ops),
      devices_(std::move(devices)),
      wtype_(wtype),
      E_(n_embd),
      V_(n_vocab),
      decision_(decision),
      repeatable_(repeatable) {
    if (devices_.empty()) throw std::invalid_argument("TpHeadShard: empty device list");
    if (decision_.enabled) {
        sharded_ = std::make_unique<TpColumnParallelLinear>(ops_, devices_, wtype_, E_, V_, repeatable_);
    } else if (!repeatable_) {
        ops_.reserve_fast(devices_[0], 1u << 16);
    }
}

TpHeadShard::~TpHeadShard() {
    if (d_full_head_) {
        try {
            ops_.release(devices_[0], d_full_head_, q4_mem::device);
        } catch (...) {
        }
    }
    if (d_full_logits_) {
        try {
            ops_.release(devices_[0], d_full_logits_, q4_mem::device);
        } catch (...) {
        }
    }
}

void TpHeadShard::upload(const uint8_t *host_lm_head, uint64_t row_bytes) {
    row_bytes_ = row_bytes;
    if (sharded_) {
        sharded_->upload_column_parallel(host_lm_head, row_bytes);
        return;
    }
    if (d_full_head_) {
        ops_.release(devices_[0], d_full_head_, q4_mem::device);
        d_full_head_ = nullptr;
    }
    const size_t bytes = static_cast<size_t>(V_) * static_cast<size_t>(row_bytes_);
    d_full_head_ = ops_.alloc(devices_[0], bytes, q4_mem::device);
    ops_.copy(make_launch(devices_[0], repeatable_), d_full_head_, host_lm_head, bytes);
    full_vram_ = bytes;
}

uint64_t TpHeadShard::rank_vram_bytes(size_t rank) const {
    if (sharded_) return sharded_->rank_vram_bytes(rank);
    return (rank == 0u) ? full_vram_ : 0ull;
}

void TpHeadShard::forward_logits(const std::vector<const float *> &rank_hidden, int32_t T,
                                 std::vector<float> &logits_out) {
    ++stats_.head_tp_calls;
    if (sharded_) {
        sharded_->forward_gather(rank_hidden, T, logits_out);
        return;
    }
    if (rank_hidden.empty() || rank_hidden[0] == nullptr || T <= 0) {
        logits_out.clear();
        return;
    }
    if (T > full_t_cap_) {
        if (d_full_logits_) {
            ops_.release(devices_[0], d_full_logits_, q4_mem::device);
            d_full_logits_ = nullptr;
        }
        d_full_logits_ = ops_.alloc(devices_[0], static_cast<size_t>(T) * static_cast<size_t>(V_) * sizeof(float),
                                    q4_mem::device);
        full_t_cap_ = T;
    }
    const q4_launch l = make_launch(devices_[0], repeatable_);
    q4a_mm m{};
    m.w.data      = static_cast<const uint8_t *>(d_full_head_);
    m.w.type      = wtype_;
    m.w.n_in      = E_;
    m.w.n_out     = V_;
    m.w.row_bytes = row_bytes_;
    m.x           = rank_hidden[0];
    m.ldx         = E_;
    m.y           = static_cast<float *>(d_full_logits_);
    m.ldy         = V_;
    m.T           = T;
    m.epi         = q4_epi_none;
    m.alpha       = 1.0f;
    ops_.mm(l, m);
    logits_out.resize(static_cast<size_t>(T) * static_cast<size_t>(V_));
    ops_.sync(l);
    ops_.copy(l, logits_out.data(), d_full_logits_, logits_out.size() * sizeof(float));
    ops_.sync(l);
}

uint32_t TpHeadShard::forward_argmax(const std::vector<const float *> &rank_hidden) {
    ++stats_.head_tp_calls;
    if (sharded_) {
        return sharded_->forward_argmax(rank_hidden);
    }
    std::vector<float> logits;
    forward_logits(rank_hidden, 1, logits);
    float    best_v  = -std::numeric_limits<float>::infinity();
    uint32_t best_id = 0u;
    for (uint32_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v  = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

// =============================================================================
// TpMoELayer (homogeneous TP=2/3/4/8 and asymmetric Lead+Helper)
// =============================================================================

TpMoELayer::TpMoELayer(q4_dev_ops &ops, std::vector<int> devices, const maya::multigpu::ep_plan &ep, int lead_rank,
                       uint32_t wtype, int32_t n_embd, int32_t n_ff, bool repeatable,
                       float swiglu_limit, TpAllReduceTransport transport)
    : ops_(ops),
      devices_(devices),
      ep_(ep),
      lead_rank_(lead_rank),
      wtype_(wtype),
      E_(n_embd),
      NFF_(n_ff),
      repeatable_(repeatable),
      swiglu_limit_(swiglu_limit),
      comm_(ops, std::move(devices), lead_rank, repeatable, static_cast<size_t>(n_embd) * 32u, transport) {
    const std::string err = ep_.check();
    if (!err.empty()) throw std::invalid_argument("TpMoELayer: invalid ep_plan: " + err);
    if (ep_.devices != devices_.size()) throw std::invalid_argument("TpMoELayer: ep_plan device mismatch");
    ranks_.resize(devices_.size());
    rank_vram_.assign(devices_.size(), 0ull);
    for (size_t r = 0; r < devices_.size(); ++r) {
        ranks_[r].dev = devices_[r];
        ranks_[r].global_to_local.assign(ep_.experts, -1);
        if (!repeatable_) ops_.reserve_fast(devices_[r], 1u << 16);
    }
    for (uint32_t e = 0; e < ep_.experts; ++e) {
        const uint32_t r = ep_.owner[e];
        ranks_[r].global_to_local[e] = static_cast<int32_t>(ranks_[r].local_eids.size());
        ranks_[r].local_eids.push_back(e);
    }
}

TpMoELayer::~TpMoELayer() {
    for (auto &rs : ranks_) {
        auto rel = [&](void *&p) {
            if (p) {
                try {
                    ops_.release(rs.dev, p, q4_mem::device);
                } catch (...) {
                }
                p = nullptr;
            }
        };
        rel(rs.d_gate);
        rel(rs.d_up);
        rel(rs.d_down);
        rel(rs.d_x);
        rel(rs.d_g);
        rel(rs.d_u);
        rel(rs.d_tmp);
        rel(rs.d_acc);
    }
}

void TpMoELayer::upload_experts(const uint8_t *host_gate, const uint8_t *host_up, const uint8_t *host_down,
                                uint64_t up_row_bytes, uint64_t down_row_bytes) {
    up_rb_ = up_row_bytes;
    dn_rb_ = down_row_bytes;
    up_eb_ = static_cast<uint64_t>(NFF_) * up_rb_;
    dn_eb_ = static_cast<uint64_t>(E_) * dn_rb_;

    for (size_t r = 0; r < ranks_.size(); ++r) {
        auto &rs = ranks_[r];
        const size_t n_loc = rs.local_eids.size();
        if (n_loc == 0u) continue;
        const size_t up_tot = n_loc * static_cast<size_t>(up_eb_);
        const size_t dn_tot = n_loc * static_cast<size_t>(dn_eb_);

        std::vector<uint8_t> hg(up_tot), hu(up_tot), hd(dn_tot);
        for (size_t li = 0; li < n_loc; ++li) {
            const uint32_t ge = rs.local_eids[li];
            std::memcpy(hg.data() + li * static_cast<size_t>(up_eb_),
                        host_gate + static_cast<size_t>(ge) * static_cast<size_t>(up_eb_), static_cast<size_t>(up_eb_));
            std::memcpy(hu.data() + li * static_cast<size_t>(up_eb_),
                        host_up + static_cast<size_t>(ge) * static_cast<size_t>(up_eb_), static_cast<size_t>(up_eb_));
            std::memcpy(hd.data() + li * static_cast<size_t>(dn_eb_),
                        host_down + static_cast<size_t>(ge) * static_cast<size_t>(dn_eb_), static_cast<size_t>(dn_eb_));
        }
        const q4_launch l = make_launch(rs.dev, repeatable_);
        rs.d_gate = ops_.alloc(rs.dev, up_tot, q4_mem::device);
        rs.d_up   = ops_.alloc(rs.dev, up_tot, q4_mem::device);
        rs.d_down = ops_.alloc(rs.dev, dn_tot, q4_mem::device);
        ops_.copy(l, rs.d_gate, hg.data(), up_tot);
        ops_.copy(l, rs.d_up, hu.data(), up_tot);
        ops_.copy(l, rs.d_down, hd.data(), dn_tot);
        rank_vram_[r] = 2ull * up_tot + dn_tot;
    }
}

void TpMoELayer::ensure_scratch(size_t r, int32_t T) {
    auto &rs = ranks_[r];
    if (T <= rs.t_cap) return;
    auto realloc_f32 = [&](void *&p, size_t n) {
        if (p) {
            ops_.release(rs.dev, p, q4_mem::device);
            p = nullptr;
        }
        p = ops_.alloc(rs.dev, n * sizeof(float), q4_mem::device);
    };
    if (static_cast<int>(r) != lead_rank_) {
        realloc_f32(rs.d_x, static_cast<size_t>(T) * static_cast<size_t>(E_));
    }
    realloc_f32(rs.d_g, static_cast<size_t>(T) * static_cast<size_t>(NFF_));
    realloc_f32(rs.d_u, static_cast<size_t>(T) * static_cast<size_t>(NFF_));
    realloc_f32(rs.d_tmp, static_cast<size_t>(T) * static_cast<size_t>(E_));
    realloc_f32(rs.d_acc, static_cast<size_t>(T) * static_cast<size_t>(E_));
    rs.t_cap = T;
}

uint64_t TpMoELayer::total_vram_bytes() const {
    uint64_t s = 0;
    for (uint64_t v : rank_vram_) s += v;
    return s;
}

void TpMoELayer::forward(const float *d_x_lead, int32_t T, int32_t k_used, const int32_t *sel, const float *wts,
                         float *d_out_lead) {
    if (T < 0 || k_used < 0) {
        throw std::invalid_argument("TpMoELayer::forward: negative T or k_used");
    }
    if (T == 0 || k_used == 0) {
        return;
    }
    if (sel == nullptr || wts == nullptr) {
        throw std::invalid_argument("TpMoELayer::forward: null sel or wts");
    }
    ++stats_.moe_steps;
    const size_t n_ranks  = ranks_.size();
    const size_t te_bytes = static_cast<size_t>(T) * static_cast<size_t>(E_) * sizeof(float);

    // Determine which ranks own at least one selected expert in this step.
    std::vector<uint8_t> active(n_ranks, 0u);
    uint32_t n_active = 0u;
    const int64_t n_sel = static_cast<int64_t>(T) * static_cast<int64_t>(k_used);
    for (int64_t i = 0; i < n_sel; ++i) {
        const int32_t raw_ge = sel[i];
        if (raw_ge < 0 || static_cast<uint32_t>(raw_ge) >= ep_.experts ||
            static_cast<size_t>(raw_ge) >= ep_.owner.size()) {
            throw std::out_of_range("TpMoELayer::forward: expert index " + std::to_string(raw_ge) +
                                    " out of range [0, " + std::to_string(ep_.experts) + ")");
        }
        const uint32_t ge = static_cast<uint32_t>(raw_ge);
        const uint32_t r  = ep_.owner[ge];
        if (r >= n_ranks) {
            throw std::out_of_range("TpMoELayer::forward: owner rank " + std::to_string(r) + " out of range");
        }
        if (!active[r]) {
            active[r] = 1u;
            ++n_active;
        }
    }

    const bool lead_only = (n_active == 1u && active[static_cast<size_t>(lead_rank_)] != 0u);
    if (lead_only) {
        ++stats_.lead_only_fast_hits;
    } else {
        ++stats_.parallel_moe_steps;
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        if (active[r] || static_cast<int>(r) == lead_rank_) {
            ensure_scratch(r, T);
        }
    }

    // Send input activations from Lead ONLY to active peer GPUs (zero peer traffic on lead-only fast hits!).
    const int lead_dev = ranks_[static_cast<size_t>(lead_rank_)].dev;
    if (!lead_only) {
        for (size_t r = 0; r < n_ranks; ++r) {
            if (static_cast<int>(r) == lead_rank_ || !active[r]) continue;
            ops_.copy_peer(ranks_[r].dev, ranks_[r].d_x, lead_dev, d_x_lead, te_bytes);
            ++stats_.peer_copies;
            stats_.peer_bytes += te_bytes;
        }
    }

    auto run_rank = [&](size_t r) {
        auto &rs          = ranks_[r];
        const q4_launch l = make_launch(rs.dev, repeatable_);
        float *const acc  = (static_cast<int>(r) == lead_rank_) ? d_out_lead : static_cast<float *>(rs.d_acc);
        ops_.fill(l, acc, 0, te_bytes);
        if (!active[r]) return;

        const float *x_in = (static_cast<int>(r) == lead_rank_) ? d_x_lead : static_cast<const float *>(rs.d_x);
        float *g_buf      = static_cast<float *>(rs.d_g);
        float *u_buf      = static_cast<float *>(rs.d_u);
        float *tmp_buf    = static_cast<float *>(rs.d_tmp);

        for (int32_t t = 0; t < T; ++t) {
            const float *xt = x_in + static_cast<size_t>(t) * static_cast<size_t>(E_);
            float *acct     = acc + static_cast<size_t>(t) * static_cast<size_t>(E_);
            for (int32_t k = 0; k < k_used; ++k) {
                const int32_t ge = sel[t * k_used + k];
                if (ge < 0 || static_cast<size_t>(ge) >= rs.global_to_local.size()) continue;
                const int32_t li = rs.global_to_local[static_cast<size_t>(ge)];
                if (li < 0) continue;
                const float wt = wts[t * k_used + k];

                q4a_mm mg{};
                mg.w.data      = static_cast<const uint8_t *>(rs.d_gate) + static_cast<uint64_t>(li) * up_eb_;
                mg.w.type      = wtype_;
                mg.w.n_in      = E_;
                mg.w.n_out     = NFF_;
                mg.w.row_bytes = up_rb_;
                mg.x           = xt;
                mg.ldx         = E_;
                mg.y           = g_buf;
                mg.ldy         = NFF_;
                mg.T           = 1;
                mg.epi         = q4_epi_none;
                ops_.mm(l, mg);

                q4a_mm mu = mg;
                mu.w.data = static_cast<const uint8_t *>(rs.d_up) + static_cast<uint64_t>(li) * up_eb_;
                mu.y      = u_buf;
                ops_.mm(l, mu);

                if (swiglu_limit_ > 0.0f) {
                    q4a_ds4 sw{};
                    sw.op         = q4_ds4_swiglu_clamp;
                    sw.T          = 1;
                    sw.E          = NFF_;
                    sw.swiglu_lim = swiglu_limit_;
                    sw.x          = g_buf;
                    sw.x2         = u_buf;
                    sw.out        = g_buf;
                    ops_.ds4_ext(l, sw);
                } else {
                    q4a_elem sw{};
                    sw.op   = q4_elem_swiglu;
                    sw.a    = g_buf;
                    sw.lda  = NFF_;
                    sw.b    = u_buf;
                    sw.ldb  = NFF_;
                    sw.y    = g_buf;
                    sw.ldy  = NFF_;
                    sw.rows = 1;
                    sw.n    = NFF_;
                    ops_.elem(l, sw);
                }

                q4a_mm md{};
                md.w.data      = static_cast<const uint8_t *>(rs.d_down) + static_cast<uint64_t>(li) * dn_eb_;
                md.w.type      = wtype_;
                md.w.n_in      = NFF_;
                md.w.n_out     = E_;
                md.w.row_bytes = dn_rb_;
                md.x           = g_buf;
                md.ldx         = NFF_;
                md.y           = tmp_buf;
                md.ldy         = E_;
                md.T           = 1;
                md.epi         = q4_epi_scale;
                md.alpha       = wt;
                ops_.mm(l, md);

                q4a_elem add{};
                add.op   = q4_elem_add;
                add.a    = acct;
                add.lda  = E_;
                add.b    = tmp_buf;
                add.ldb  = E_;
                add.y    = acct;
                add.ldy  = E_;
                add.rows = 1;
                add.n    = E_;
                ops_.elem(l, add);
            }
        }
    };

    if (lead_only) {
        run_rank(static_cast<size_t>(lead_rank_));
        return;
    }

    // Launch all active ranks concurrently across worker threads with exception-safe join guard.
    run_ranks_with_join_guard(
        n_ranks, static_cast<size_t>(lead_rank_),
        [&](size_t r) { return static_cast<int>(r) == lead_rank_ || active[r] != 0u; },
        run_rank);

    std::vector<float *> rank_bufs(n_ranks, nullptr);
    for (size_t r = 0; r < n_ranks; ++r) {
        rank_bufs[r] = (static_cast<int>(r) == lead_rank_) ? d_out_lead : static_cast<float *>(ranks_[r].d_acc);
    }
    const uint64_t prev_pc = comm_.stats().peer_copies;
    const uint64_t prev_pb = comm_.stats().peer_bytes;
    comm_.all_reduce_sum(rank_bufs, static_cast<uint64_t>(T) * static_cast<uint64_t>(E_), /*broadcast=*/false, &active);
    stats_.all_reduce_calls = comm_.stats().all_reduce_calls;
    stats_.tp_a2a_calls     = comm_.stats().tp_a2a_calls;
    stats_.wire_bytes       = comm_.stats().wire_bytes;
    stats_.peer_copies     += (comm_.stats().peer_copies - prev_pc);
    stats_.peer_bytes      += (comm_.stats().peer_bytes - prev_pb);
}

// =============================================================================
// TpGraphCoordinator (Per-Rank TP Graph Capture, Replay & KV-Grow Invalidation)
// =============================================================================

TpGraphCoordinator::TpGraphCoordinator(q4_dev_ops &ops, std::vector<int> devices, MultiGpuAllReduce *comm,
                                       bool enabled)
    : ops_(ops), devices_(std::move(devices)), comm_(comm), enabled_(enabled) {
    rank_graphs_.assign(devices_.size(), -1);
    all_dev_graphs_ = !devices_.empty();
    for (int d : devices_) {
        if (!ops_.info(d).graphs) {
            all_dev_graphs_ = false;
            break;
        }
    }
    if (comm_ != nullptr) {
        comm_->attach_graph_coordinator(this);
    }
}

TpGraphCoordinator::~TpGraphCoordinator() {
    invalidate();
    if (comm_ != nullptr) {
        comm_->detach_graph_coordinator(this);
        comm_ = nullptr;
    }
}

void TpGraphCoordinator::on_comm_invalidated(bool comm_destroying) noexcept {
    invalidate();
    if (comm_destroying) {
        comm_          = nullptr;
        comm_detached_ = true;
    }
}

void TpGraphCoordinator::set_enabled(bool enable) {
    if (!enable) invalidate();
    enabled_ = enable;
}

void TpGraphCoordinator::invalidate() noexcept {
    bool any = false;
    for (size_t r = 0; r < rank_graphs_.size(); ++r) {
        if (rank_graphs_[r] >= 0) {
            try {
                ops_.graph_free(rank_graphs_[r]);
            } catch (...) {
            }
            rank_graphs_[r] = -1;
            any = true;
        }
    }
    if (ar_graph_id_ >= 0 && comm_ != nullptr) {
        if (comm_->comm_generation() == captured_comm_gen_) {
            try {
                comm_->free_captured(ar_graph_id_);
            } catch (...) {
            }
        }
        ar_graph_id_ = -1;
        any = true;
    }
    captured_             = false;
    captured_key_         = StepGraphKey{};
    captured_comm_gen_    = 0;
    captured_want_ar_     = false;
    captured_ar_n_floats_ = 0;
    captured_ar_in_.clear();
    captured_ar_out_.clear();
    captured_ar_residual_.clear();
    if (any) {
        ++stats_.graph_invalidations;
    }
}

void TpGraphCoordinator::bump_generation() noexcept {
    ++generation_;
    invalidate();
}

void TpGraphCoordinator::run_step(const StepGraphKey &key, bool can_capture, const RankEmitFn &emit_rank,
                                  const std::vector<const float *> &ar_in,
                                  const std::vector<float *> &ar_out,
                                  uint64_t ar_n_floats,
                                  const std::vector<const float *> &ar_residual) {
    // P1-20: never silently turn non-empty reduction requests into no-ops after detachment or without comm_.
    const bool requested_ar = (ar_n_floats > 0u || !ar_in.empty() || !ar_out.empty() || !ar_residual.empty());
    if (requested_ar) {
        if (comm_ == nullptr) {
            throw std::runtime_error(
                comm_detached_
                    ? "TpGraphCoordinator::run_step: communicator was detached/destroyed; cannot execute AllReduce"
                    : "TpGraphCoordinator::run_step: non-empty AllReduce requested without communicator");
        }
        if (ar_n_floats == 0u || ar_in.size() != devices_.size() || ar_out.size() != devices_.size()) {
            throw std::invalid_argument(
                "TpGraphCoordinator::run_step: AllReduce length or rank pointer count mismatch");
        }
        if (!ar_residual.empty() && ar_residual.size() != devices_.size()) {
            throw std::invalid_argument("TpGraphCoordinator::run_step: AllReduce residual pointer count mismatch");
        }
    }
    const bool want_ar   = requested_ar;
    const bool use_graph = enabled_ && all_dev_graphs_ && can_capture;

    if (use_graph) {
        // P1-11: grow communicator BEFORE computing effective key and capturing rank graphs so
        // communicator growth invalidates stale dependent graphs cleanly up front.
        if (want_ar) {
            comm_->ensure_capacity(static_cast<size_t>(ar_n_floats));
        }
        const uint64_t cur_comm_gen = comm_ ? comm_->comm_generation() : 0ull;
        StepGraphKey eff_key        = key;
        eff_key.generation ^= (generation_ * 0x9e3779b97f4a7c15ull) ^ (cur_comm_gen * 0xbf58476d1ce4e5b9ull);

        // P1-11: check reduction presence, length, input/output addresses, and residual addresses
        // (not only StepGraphKey and communicator capacity/generation) before replaying captured graphs!
        const bool ar_sig_changed =
            (want_ar != captured_want_ar_) ||
            (want_ar && (ar_n_floats != captured_ar_n_floats_ ||
                         ar_in != captured_ar_in_ ||
                         ar_out != captured_ar_out_ ||
                         ar_residual != captured_ar_residual_));
        if (captured_ && (eff_key != captured_key_ || cur_comm_gen != captured_comm_gen_ || ar_sig_changed)) {
            invalidate();
        }
        if (!captured_) {
            bool ok = true;
            std::exception_ptr fatal_err;
            for (size_t r = 0; r < devices_.size(); ++r) {
                const q4_launch l = make_launch(devices_[r], false);
                try {
                    ops_.graph_begin(l);
                    emit_rank(r, l);
                    rank_graphs_[r] = ops_.graph_end(l);
                } catch (const std::exception &e) {
                    try {
                        const int ab = ops_.graph_end(l);
                        if (ab >= 0) ops_.graph_free(ab);
                    } catch (...) {
                    }
                    if (is_timeout_message(e.what())) {
                        fatal_err = std::current_exception();
                    }
                    ok = false;
                    break;
                } catch (...) {
                    try {
                        const int ab = ops_.graph_end(l);
                        if (ab >= 0) ops_.graph_free(ab);
                    } catch (...) {
                    }
                    ok = false;
                    break;
                }
            }
            if (ok && want_ar) {
                try {
                    ar_graph_id_ = comm_->capture_all_reduce(ar_in, ar_out, ar_n_floats, ar_residual);
                } catch (const std::exception &e) {
                    if (is_timeout_message(e.what())) {
                        fatal_err = std::current_exception();
                    }
                    ok = false;
                } catch (...) {
                    ok = false;
                }
            }
            if (ok) {
                captured_             = true;
                captured_comm_gen_    = comm_ ? comm_->comm_generation() : 0ull;
                captured_key_         = eff_key;
                captured_want_ar_     = want_ar;
                captured_ar_n_floats_ = want_ar ? ar_n_floats : 0u;
                captured_ar_in_       = want_ar ? ar_in : std::vector<const float *>{};
                captured_ar_out_      = want_ar ? ar_out : std::vector<float *>{};
                captured_ar_residual_ = want_ar ? ar_residual : std::vector<const float *>{};
                ++stats_.graph_captures;
            } else {
                invalidate();
                if (fatal_err) {
                    std::rethrow_exception(fatal_err);
                }
            }
        }
        if (captured_) {
            try {
                for (size_t r = 0; r < devices_.size(); ++r) {
                    ops_.graph_launch(make_launch(devices_[r], false), rank_graphs_[r]);
                }
                if (want_ar) {
                    if (ar_graph_id_ >= 0) {
                        comm_->replay_captured(ar_graph_id_);
                    } else {
                        comm_->all_reduce_bf16(ar_in, ar_out, ar_n_floats, ar_residual, false);
                    }
                }
            } catch (...) {
                invalidate();
                throw;
            }
            ++stats_.graph_replays;
            return;
        }
    }

    // Eager fallback (always safe on HostBf16, repeatable, or non-graph backends).
    for (size_t r = 0; r < devices_.size(); ++r) {
        emit_rank(r, make_launch(devices_[r], false));
    }
    if (want_ar) {
        comm_->all_reduce_bf16(ar_in, ar_out, ar_n_floats, ar_residual, false);
    }
}

}  // namespace maya::exec
