// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_tp_allreduce.cu - CUDA / HIP / Q4_GPU_EMU implementation of 1-hop P2P A2A BF16
// AllReduce, Pinned Host Summer BF16 fallback, and multi-GPU TP Graph capture/replay.
//
// Uses exclusively q4_gpu.h runtime abstractions (Q4G, Q4G_CHECK, q4g_malloc_host,
// q4g_graph_instantiate, Q4_LAUNCH, Q4_LAUNCH_BOUNDS) so the same source builds cleanly
// for CUDA, HIP, Windows, and CPU emulation.

#include "q4g_tp_allreduce.h"
#include "q4k_tp_allreduce.h"
#include "q4g_ctx.h"
#include "../q4_quant.h"
#include "../src/exec/tp_worker_pool.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#endif
#if defined(__linux__)
#    include <pthread.h>
#    include <sched.h>
#endif

namespace {

constexpr size_t kFast1kMaxFloats     = 16384u;
constexpr size_t kFast1kFp32MaxFloats = kFast1kMaxFloats / 2u;  // 8192u (32 KB/rank, reuses existing fast_1k buf)
constexpr size_t kFast1kFlagStrideU64 = 8u;                      // 64B cache-line spacing for host-mapped flags

struct q4a_tp_allreduce_1k {
    const float * d_in                        = nullptr;
    const float * d_res                       = nullptr;
    float *       d_out                       = nullptr;
    uint16_t *    peer_buf[q4k_tp_max_ranks]  = {};
    uint16_t *    local_buf[q4k_tp_max_ranks] = {};
    uint64_t *    peer_flag[q4k_tp_max_ranks] = {};
    uint64_t *    local_flag                  = nullptr;
    uint32_t *    d_fault                     = nullptr;  // [8] host-mapped fault record
    uint32_t *    d_fault_winner              = nullptr;  // device-local HBM single-winner CAS flag
    uint64_t      timeout_ticks               = 0;        // 0 => default (1ULL << 32)
    uint64_t      seq                         = 0;
    uint32_t      n                           = 0;
    int32_t       my_rank                     = 0;
    int32_t       n_ranks                     = 0;
    uint32_t      single_write_shared         = 0;        // 1 => host-mapped shared buf (1 write + 1 flag + ld.cv)
    uint32_t      local_flag_stride           = 1;        // 1 in P2P VRAM mode, 8 (64B) in host-mapped mode
};

struct q4a_tp_allreduce_1k_fused {
    q4a_tp_allreduce_1k base{};
    q4a_tp_2pc_header   commit_hdr{};
    float *             d_final_dst = nullptr;
};

constexpr uint32_t kProbeHostMagicBase = 0x51a7c300u;
constexpr uint64_t kProbeCas64Expected = 0x87654321fedcba98ull;

struct q4a_tp_probe_signal {
    uint64_t * dst_payload  = nullptr;
    uint64_t * dst_flag     = nullptr;
    uint32_t * dst_cas_word = nullptr;
    uint64_t * dst_cas64    = nullptr;
    uint32_t * dst_host_rec = nullptr;  // [10] host-mapped words: [0]=ready, [1..7]=payload, [8]=host_ack, [9]=ack_seen
    uint64_t   magic        = 0;
    uint64_t   ack_timeout  = 0;
};

struct q4a_tp_probe_observe {
    const uint64_t * src_payload   = nullptr;
    const uint64_t * src_flag      = nullptr;
    const uint32_t * src_cas_word  = nullptr;
    const uint64_t * src_cas64     = nullptr;
    uint64_t *       out_result    = nullptr;  // [0]=observed_ok, [1]=payload, [2]=cas32, [3]=cas64
    uint64_t         expected_flag = 0;
    uint64_t         timeout_ticks = 0;
};

// B04: Competing two-device 64-round system-scope 64-bit atomic CAS arbitration probe.
static constexpr uint32_t kProbeCasArbRounds = 64u;
struct q4a_tp_probe_cas_arb {
    uint64_t * shared_slots   = nullptr;  // [kProbeCasArbRounds] on remote_dev
    uint32_t * shared_go      = nullptr;  // [1] atomic arrival counter on remote_dev (0->1->2)
    uint32_t * out_won        = nullptr;  // [kProbeCasArbRounds] local per-round win bit (0 or 1)
    uint64_t * out_observed   = nullptr;  // [kProbeCasArbRounds] local observed winner tag
    uint32_t * out_barrier_ok = nullptr;  // [1] local arrival-barrier proof (1 iff both sides arrived before timeout)
    uint32_t   side           = 0u;       // 0 = exec_dev, 1 = remote_dev
    uint64_t   timeout_ticks  = 0ull;
};

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_tp_probe_signal_entry(const q4a_tp_probe_signal a) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *a.dst_payload = a.magic;
        // B04: Verify system-scope 32-bit winner CAS, 64-bit 2PC decision CAS, and live host-mapped
        // payload-before-ready visibility (with pre-completion host ack handshake on live GPUs).
        if (a.dst_cas_word != nullptr) {
            (void) q4k_tp_cas_sys_u32(a.dst_cas_word, 0u, 1u);
        }
        if (a.dst_cas64 != nullptr) {
            (void) q4k_tp_cas_sys_u64(a.dst_cas64, 0ull, kProbeCas64Expected);
        }
        if (a.dst_host_rec != nullptr) {
            for (uint32_t k = 1u; k < (uint32_t) q4k_tp_fault_words; ++k) {
                a.dst_host_rec[k] = kProbeHostMagicBase ^ (k * 0x01010101u) ^ (uint32_t) (a.magic & 0xffffu);
            }
            q4k_tp_threadfence_system();
            q4k_tp_st_rel_sys_u32(&a.dst_host_rec[0], 1u);
#if !defined(Q4_GPU_EMU)
            if (a.ack_timeout > 0ull) {
                const uint64_t t0 = q4k_tp_clock64();
                while (q4k_tp_ld_acq_u32(&a.dst_host_rec[8]) != 1u) {
                    if ((uint64_t) (q4k_tp_clock64() - t0) >= a.ack_timeout) {
                        break;
                    }
                }
                if (q4k_tp_ld_acq_u32(&a.dst_host_rec[8]) == 1u) {
                    q4k_tp_st_rel_sys_u32(&a.dst_host_rec[9], 1u);
                }
            }
#else
            q4k_tp_st_rel_sys_u32(&a.dst_host_rec[9], 1u);
#endif
        }
        q4k_tp_threadfence_system();
        q4k_tp_st_release_sys_u64(a.dst_flag, a.magic ^ 0x5a5a5a5a5a5a5a5aull);
    }
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_tp_probe_cas_arb_entry(const q4a_tp_probe_cas_arb a) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        bool barrier_ok = true;
#if !defined(Q4_GPU_EMU)
        const uint64_t limit = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 29);
        if (a.shared_go != nullptr) {
            // B04: Order-independent atomic arrival counter; both sides MUST arrive before entering 64-slot loop.
            (void) q4k_tp_atomic_add_sys_u32(a.shared_go, 1u);
            const uint64_t t0 = q4k_tp_clock64();
            while (q4k_tp_ld_acq_u32(a.shared_go) < 2u) {
                if ((uint64_t) (q4k_tp_clock64() - t0) >= limit) {
                    barrier_ok = false;
                    break;
                }
            }
        }
#endif
        if (a.out_barrier_ok != nullptr) {
            *a.out_barrier_ok = barrier_ok ? 1u : 0u;
        }
        if (!barrier_ok) {
            for (uint32_t r = 0u; r < kProbeCasArbRounds; ++r) {
                a.out_won[r]      = 0u;
                a.out_observed[r] = 0ull;
            }
            return;
        }
        for (uint32_t r = 0u; r < kProbeCasArbRounds; ++r) {
            const uint64_t tag = ((uint64_t) (r + 1u) << 8) | (uint64_t) (a.side + 1u);
            const uint64_t old = q4k_tp_cas_sys_u64(&a.shared_slots[r], 0ull, tag);
            a.out_won[r]       = (old == 0ull) ? 1u : 0u;
            a.out_observed[r]  = (old == 0ull) ? tag : old;
        }
    }
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_tp_probe_observe_entry(const q4a_tp_probe_observe a) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint64_t limit = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 30);
        const uint64_t t0    = q4k_tp_clock64();
        while (q4k_tp_ld_acquire_sys_u64(a.src_flag) != a.expected_flag) {
            if ((uint64_t) (q4k_tp_clock64() - t0) >= limit) {
                a.out_result[0] = 0ull;
                a.out_result[1] = 0ull;
                a.out_result[2] = 0ull;
                a.out_result[3] = 0ull;
                return;
            }
        }
        q4k_tp_threadfence_system();
        const uint64_t observed = *reinterpret_cast<const volatile uint64_t *>(a.src_payload);
        const uint32_t cas_val  = (a.src_cas_word != nullptr) ? q4k_tp_ld_acq_u32(a.src_cas_word) : 0u;
        const uint64_t cas64    = (a.src_cas64 != nullptr) ? q4k_tp_ld_acquire_sys_u64(a.src_cas64) : 0ull;
        a.out_result[1]         = observed;
        a.out_result[2]         = (uint64_t) cas_val;
        a.out_result[3]         = cas64;
        a.out_result[0]         = 1ull;
    }
}

// A05 / R31 / R33: Checked stream-capture status query (never swallows runtime errors; works in EMU too).
bool q4g_tp_stream_is_capturing_checked(q4g_stream_t s) {
    Q4G(StreamCaptureStatus) cst = Q4G(StreamCaptureStatusNone);
    Q4G_CHECK(Q4G(StreamIsCapturing)(s, &cst));
    return cst != Q4G(StreamCaptureStatusNone);
}

inline uint32_t q4g_tp_host_load_acq_u32(const uint32_t * p) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32_t>(
        _InterlockedCompareExchange(reinterpret_cast<volatile long *>(const_cast<uint32_t *>(p)), 0L, 0L));
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

inline void q4g_tp_host_store_rel_u32(uint32_t * p, uint32_t v) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    (void) _InterlockedExchange(reinterpret_cast<volatile long *>(p), static_cast<long>(v));
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

Q4_DEV uint2 q4g_tp_ldcg_u2(const uint2 *p) {
#if defined(__CUDA_ARCH__)
    return __ldcg(p);
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile const uint32_t *vp = reinterpret_cast<volatile const uint32_t *>(p);
    uint2 out;
    out.x = vp[0];
    out.y = vp[1];
    return out;
#else
    const uint32_t *up = reinterpret_cast<const uint32_t *>(p);
    uint2 out;
    out.x = up[0];
    out.y = up[1];
    return out;
#endif
}

Q4_DEV uint16_t q4g_tp_ldcg_u16(const uint16_t *p) {
#if defined(__CUDA_ARCH__)
    return __ldcg(p);
#elif defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<volatile const uint16_t *>(p);
#else
    return *p;
#endif
}

Q4_DEV void q4g_tp_st_wt_u2(uint2 *p, uint2 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" : : "l"(p), "r"(v.x), "r"(v.y) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile uint32_t *vp = reinterpret_cast<volatile uint32_t *>(p);
    vp[0] = v.x;
    vp[1] = v.y;
#else
    uint32_t *up = reinterpret_cast<uint32_t *>(p);
    up[0] = v.x;
    up[1] = v.y;
#endif
}

Q4_DEV void q4g_tp_st_wt_u16(uint16_t *p, uint16_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u16 [%0], %1;" : : "l"(p), "h"(v) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<volatile uint16_t *>(p) = v;
#else
    *p = v;
#endif
}

// L2-bypassing system-coherent loads for zero-copy host-mapped peer buffers:
// GPU L2 is NOT snooped by peer GPUs' PCIe writes to host RAM, so host-mapped reads MUST use
// ld.global.cv (not ld.global.cg) to guarantee fresh reads across bank reuse.
Q4_DEV uint2 q4g_tp_ldcv_u2(const uint2 *p) {
#if defined(__CUDA_ARCH__)
    uint2 out;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(out.x), "=r"(out.y) : "l"(p) : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile const uint32_t *vp = reinterpret_cast<volatile const uint32_t *>(p);
    uint2 out;
    out.x = vp[0];
    out.y = vp[1];
    return out;
#else
    const uint32_t *up = reinterpret_cast<const uint32_t *>(p);
    uint2 out;
    out.x = up[0];
    out.y = up[1];
    return out;
#endif
}

Q4_DEV uint16_t q4g_tp_ldcv_u16(const uint16_t *p) {
#if defined(__CUDA_ARCH__)
    uint16_t out;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(out) : "l"(p) : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<volatile const uint16_t *>(p);
#else
    return *p;
#endif
}

Q4_DEV float4 q4g_tp_ldcg_f4(const float4 *p) {
#if defined(__CUDA_ARCH__)
    float4 out;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(p)
                 : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile const float *vp = reinterpret_cast<volatile const float *>(p);
    float4 out;
    out.x = vp[0];
    out.y = vp[1];
    out.z = vp[2];
    out.w = vp[3];
    return out;
#else
    const float *fp = reinterpret_cast<const float *>(p);
    float4 out;
    out.x = fp[0];
    out.y = fp[1];
    out.z = fp[2];
    out.w = fp[3];
    return out;
#endif
}

Q4_DEV float q4g_tp_ldcg_f32(const float *p) {
#if defined(__CUDA_ARCH__)
    float out;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(out) : "l"(p) : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<volatile const float *>(p);
#else
    return *p;
#endif
}

Q4_DEV float4 q4g_tp_ldcv_f4(const float4 *p) {
#if defined(__CUDA_ARCH__)
    float4 out;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(p)
                 : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile const float *vp = reinterpret_cast<volatile const float *>(p);
    float4 out;
    out.x = vp[0];
    out.y = vp[1];
    out.z = vp[2];
    out.w = vp[3];
    return out;
#else
    const float *fp = reinterpret_cast<const float *>(p);
    float4 out;
    out.x = fp[0];
    out.y = fp[1];
    out.z = fp[2];
    out.w = fp[3];
    return out;
#endif
}

Q4_DEV float q4g_tp_ldcv_f32(const float *p) {
#if defined(__CUDA_ARCH__)
    float out;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(out) : "l"(p) : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<volatile const float *>(p);
#else
    return *p;
#endif
}

Q4_DEV void q4g_tp_st_wt_f4(float4 *p, float4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile float *vp = reinterpret_cast<volatile float *>(p);
    vp[0] = v.x;
    vp[1] = v.y;
    vp[2] = v.z;
    vp[3] = v.w;
#else
    float *fp = reinterpret_cast<float *>(p);
    fp[0] = v.x;
    fp[1] = v.y;
    fp[2] = v.z;
    fp[3] = v.w;
#endif
}

Q4_DEV void q4g_tp_st_wt_f32(float *p, float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<volatile float *>(p) = v;
#else
    *p = v;
#endif
}

// 16-byte coalesced PCIe burst helpers (8 BF16s per transaction) for fast-1k BF16 AllReduce.
Q4_DEV uint4 q4g_tp_ldcg_u4(const uint4 *p) {
#if defined(__CUDA_ARCH__)
    uint4 out;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(p)
                 : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile const uint32_t *vp = reinterpret_cast<volatile const uint32_t *>(p);
    uint4 out;
    out.x = vp[0];
    out.y = vp[1];
    out.z = vp[2];
    out.w = vp[3];
    return out;
#else
    const uint32_t *up = reinterpret_cast<const uint32_t *>(p);
    uint4 out;
    out.x = up[0];
    out.y = up[1];
    out.z = up[2];
    out.w = up[3];
    return out;
#endif
}

Q4_DEV uint4 q4g_tp_ldcv_u4(const uint4 *p) {
#if defined(__CUDA_ARCH__)
    uint4 out;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(p)
                 : "memory");
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile const uint32_t *vp = reinterpret_cast<volatile const uint32_t *>(p);
    uint4 out;
    out.x = vp[0];
    out.y = vp[1];
    out.z = vp[2];
    out.w = vp[3];
    return out;
#else
    const uint32_t *up = reinterpret_cast<const uint32_t *>(p);
    uint4 out;
    out.x = up[0];
    out.y = up[1];
    out.z = up[2];
    out.w = up[3];
    return out;
#endif
}

Q4_DEV void q4g_tp_st_wt_u4(uint4 *p, uint4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#elif defined(__HIP_DEVICE_COMPILE__)
    volatile uint32_t *vp = reinterpret_cast<volatile uint32_t *>(p);
    vp[0] = v.x;
    vp[1] = v.y;
    vp[2] = v.z;
    vp[3] = v.w;
#else
    uint32_t *up = reinterpret_cast<uint32_t *>(p);
    up[0] = v.x;
    up[1] = v.y;
    up[2] = v.z;
    up[3] = v.w;
#endif
}

// R31 / A04 / N05: Portable fast-1k BF16 P2P / zero-copy host-mapped push-barrier Phase-1 reduction.
// Uses 16-byte coalesced uint4 PCIe bursts (8 BF16s/tx) when 16B-aligned with uint2/uint16_t tail fallback,
// writes ONLY to bank-isolated `a.d_out` (never caller destination directly), and optionally overlaps
// follower 2PC OK vote with reduction when called from the fused 1-kernel entry.
template <int NT>
Q4_DEV bool q4g_tp_fast_1k_phase1_bf16(const q4_item & it, unsigned char * lds, const q4a_tp_allreduce_1k & a,
                                       const q4a_tp_2pc_header * commit_hdr, bool * out_vote_sent) {
    const uint32_t   tid          = (uint32_t) it.tid();
    const uint32_t   n            = a.n;
    uint32_t * const s_fault_peer = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const s_abort      = reinterpret_cast<uint32_t *>(lds + 4);
    if (tid == 0u) *s_fault_peer = 0xffffffffu;

    uintptr_t ptr_bits = (uintptr_t) a.d_in | (uintptr_t) a.d_out | (uintptr_t) a.d_res;
    if (a.single_write_shared != 0u) {
        ptr_bits |= (uintptr_t) a.peer_buf[0];
        for (int32_t p = 0; p < a.n_ranks; ++p) ptr_bits |= (uintptr_t) a.local_buf[p];
    } else {
        for (int32_t p = 0; p < a.n_ranks; ++p) {
            ptr_bits |= (uintptr_t) a.peer_buf[p] | (uintptr_t) a.local_buf[p];
        }
    }
    const bool     aligned16 = ((ptr_bits & 15u) == 0u);
    const uint32_t n8        = aligned16 ? (n >> 3) : 0u;
    const uint32_t n4        = aligned16 ? (n >> 2) : 0u;
    const uint32_t tail4_lo  = n8 << 1;
    const uint32_t tail0     = n4 << 2;

    if (a.seq == 0ull) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, 0ull, (uint32_t) a.my_rank, 0xffffffffu, 0u,
                                 q4k_tp_algo_fast_1k, q4k_tp_fault_bad_gen);
        }
        q4_sync(it);
    } else {
        if (a.single_write_shared != 0u) {
            if (n8 > 0u) {
                const float4 *in4 = reinterpret_cast<const float4 *>(a.d_in);
                uint4 *dst4       = reinterpret_cast<uint4 *>(a.peer_buf[0]);
                for (uint32_t i = tid; i < n8; i += (uint32_t) NT) {
                    const float4 v0 = in4[(i << 1) + 0u];
                    const float4 v1 = in4[(i << 1) + 1u];
                    uint4 pk;
                    pk.x = (uint32_t) q4_f32_to_bf16(v0.x) | ((uint32_t) q4_f32_to_bf16(v0.y) << 16);
                    pk.y = (uint32_t) q4_f32_to_bf16(v0.z) | ((uint32_t) q4_f32_to_bf16(v0.w) << 16);
                    pk.z = (uint32_t) q4_f32_to_bf16(v1.x) | ((uint32_t) q4_f32_to_bf16(v1.y) << 16);
                    pk.w = (uint32_t) q4_f32_to_bf16(v1.z) | ((uint32_t) q4_f32_to_bf16(v1.w) << 16);
                    q4g_tp_st_wt_u4(dst4 + i, pk);
                }
            }
            if (n4 > tail4_lo) {
                const float4 *in4 = reinterpret_cast<const float4 *>(a.d_in);
                uint2 *dst2       = reinterpret_cast<uint2 *>(a.peer_buf[0]);
                for (uint32_t i = tail4_lo + tid; i < n4; i += (uint32_t) NT) {
                    const float4 v = in4[i];
                    uint2 pk;
                    pk.x = (uint32_t) q4_f32_to_bf16(v.x) | ((uint32_t) q4_f32_to_bf16(v.y) << 16);
                    pk.y = (uint32_t) q4_f32_to_bf16(v.z) | ((uint32_t) q4_f32_to_bf16(v.w) << 16);
                    q4g_tp_st_wt_u2(dst2 + i, pk);
                }
            }
            for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
                q4g_tp_st_wt_u16(a.peer_buf[0] + i, q4_f32_to_bf16(a.d_in[i]));
            }
        } else {
            if (n8 > 0u) {
                const float4 *in4 = reinterpret_cast<const float4 *>(a.d_in);
                for (uint32_t i = tid; i < n8; i += (uint32_t) NT) {
                    const float4 v0 = in4[(i << 1) + 0u];
                    const float4 v1 = in4[(i << 1) + 1u];
                    uint4 pk;
                    pk.x = (uint32_t) q4_f32_to_bf16(v0.x) | ((uint32_t) q4_f32_to_bf16(v0.y) << 16);
                    pk.y = (uint32_t) q4_f32_to_bf16(v0.z) | ((uint32_t) q4_f32_to_bf16(v0.w) << 16);
                    pk.z = (uint32_t) q4_f32_to_bf16(v1.x) | ((uint32_t) q4_f32_to_bf16(v1.y) << 16);
                    pk.w = (uint32_t) q4_f32_to_bf16(v1.z) | ((uint32_t) q4_f32_to_bf16(v1.w) << 16);
                    for (int32_t p = 0; p < a.n_ranks; ++p) {
                        q4g_tp_st_wt_u4(reinterpret_cast<uint4 *>(a.peer_buf[p]) + i, pk);
                    }
                }
            }
            if (n4 > tail4_lo) {
                const float4 *in4 = reinterpret_cast<const float4 *>(a.d_in);
                for (uint32_t i = tail4_lo + tid; i < n4; i += (uint32_t) NT) {
                    const float4 v = in4[i];
                    uint2 pk;
                    pk.x = (uint32_t) q4_f32_to_bf16(v.x) | ((uint32_t) q4_f32_to_bf16(v.y) << 16);
                    pk.y = (uint32_t) q4_f32_to_bf16(v.z) | ((uint32_t) q4_f32_to_bf16(v.w) << 16);
                    for (int32_t p = 0; p < a.n_ranks; ++p) {
                        q4g_tp_st_wt_u2(reinterpret_cast<uint2 *>(a.peer_buf[p]) + i, pk);
                    }
                }
            }
            for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
                const uint16_t b = q4_f32_to_bf16(a.d_in[i]);
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    q4g_tp_st_wt_u16(a.peer_buf[p] + i, b);
                }
            }
        }

        const uint64_t wait_limit  = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 32);
        const uint32_t flag_stride = (a.local_flag_stride > 0u) ? a.local_flag_stride : 1u;

        q4k_tp_threadfence_system();
        q4_sync(it);
        if (a.single_write_shared != 0u) {
            if (tid == 0u) {
                q4k_tp_st_release_sys_u64(a.peer_flag[0], a.seq);
            }
        } else if (tid < (uint32_t) a.n_ranks) {
            q4k_tp_st_release_sys_u64(a.peer_flag[tid], a.seq);
        }
        if (tid < (uint32_t) a.n_ranks) {
            if (a.single_write_shared == 0u || (int32_t) tid != a.my_rank) {
                const uint64_t *lf = a.local_flag + (size_t) tid * (size_t) flag_stride;
                const uint64_t  t0 = q4k_tp_clock64();
                while (q4k_tp_ld_acquire_sys_u64(lf) < a.seq) {
                    if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                        q4k_tp_atomic_min_u32(s_fault_peer, tid);
                        break;
                    }
                }
            }
        }
        q4_sync(it);
        if (*s_fault_peer != 0xffffffffu) {
            if (tid == 0u) {
                q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, a.seq, (uint32_t) a.my_rank, *s_fault_peer, 0u,
                                     q4k_tp_algo_fast_1k, q4k_tp_fault_timeout);
            }
            q4_sync(it);
        }
    }

    const bool prior_fault = q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner);
    const bool aborted     = (a.seq == 0ull) || (*s_fault_peer != 0xffffffffu) || prior_fault;
    if (aborted) {
        return false;
    }

    q4k_tp_threadfence_system();
    if (commit_hdr != nullptr && out_vote_sent != nullptr && tid == 0u) {
        *out_vote_sent = q4k_tp_2pc_post_ok_vote_lane0(*commit_hdr, a.seq);
    }

    if (a.single_write_shared != 0u) {
        if (n8 > 0u) {
            const float4 *in4  = reinterpret_cast<const float4 *>(a.d_in);
            float4 *out4       = reinterpret_cast<float4 *>(a.d_out);
            const float4 *res4 = a.d_res ? reinterpret_cast<const float4 *>(a.d_res) : nullptr;
            for (uint32_t i = tid; i < n8; i += (uint32_t) NT) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    if (p == a.my_rank) {
                        const float4 v0 = in4[(i << 1) + 0u];
                        const float4 v1 = in4[(i << 1) + 1u];
                        a0 = a0 + q4_bf16_to_f32(q4_f32_to_bf16(v0.x));
                        a1 = a1 + q4_bf16_to_f32(q4_f32_to_bf16(v0.y));
                        a2 = a2 + q4_bf16_to_f32(q4_f32_to_bf16(v0.z));
                        a3 = a3 + q4_bf16_to_f32(q4_f32_to_bf16(v0.w));
                        a4 = a4 + q4_bf16_to_f32(q4_f32_to_bf16(v1.x));
                        a5 = a5 + q4_bf16_to_f32(q4_f32_to_bf16(v1.y));
                        a6 = a6 + q4_bf16_to_f32(q4_f32_to_bf16(v1.z));
                        a7 = a7 + q4_bf16_to_f32(q4_f32_to_bf16(v1.w));
                    } else {
                        const uint4 pk = q4g_tp_ldcv_u4(reinterpret_cast<const uint4 *>(a.local_buf[p]) + i);
                        a0 = a0 + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                        a1 = a1 + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                        a2 = a2 + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                        a3 = a3 + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                        a4 = a4 + q4_bf16_to_f32((uint16_t) (pk.z & 0xffffu));
                        a5 = a5 + q4_bf16_to_f32((uint16_t) (pk.z >> 16));
                        a6 = a6 + q4_bf16_to_f32((uint16_t) (pk.w & 0xffffu));
                        a7 = a7 + q4_bf16_to_f32((uint16_t) (pk.w >> 16));
                    }
                }
                if (res4 != nullptr) {
                    const float4 rv0 = res4[(i << 1) + 0u];
                    const float4 rv1 = res4[(i << 1) + 1u];
                    a0 = a0 + rv0.x;
                    a1 = a1 + rv0.y;
                    a2 = a2 + rv0.z;
                    a3 = a3 + rv0.w;
                    a4 = a4 + rv1.x;
                    a5 = a5 + rv1.y;
                    a6 = a6 + rv1.z;
                    a7 = a7 + rv1.w;
                }
                out4[(i << 1) + 0u] = make_float4(a0, a1, a2, a3);
                out4[(i << 1) + 1u] = make_float4(a4, a5, a6, a7);
            }
        }
        if (n4 > tail4_lo) {
            const float4 *in4  = reinterpret_cast<const float4 *>(a.d_in);
            float4 *out4       = reinterpret_cast<float4 *>(a.d_out);
            const float4 *res4 = a.d_res ? reinterpret_cast<const float4 *>(a.d_res) : nullptr;
            for (uint32_t i = tail4_lo + tid; i < n4; i += (uint32_t) NT) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    if (p == a.my_rank) {
                        const float4 v = in4[i];
                        a0 = a0 + q4_bf16_to_f32(q4_f32_to_bf16(v.x));
                        a1 = a1 + q4_bf16_to_f32(q4_f32_to_bf16(v.y));
                        a2 = a2 + q4_bf16_to_f32(q4_f32_to_bf16(v.z));
                        a3 = a3 + q4_bf16_to_f32(q4_f32_to_bf16(v.w));
                    } else {
                        const uint2 pk = q4g_tp_ldcv_u2(reinterpret_cast<const uint2 *>(a.local_buf[p]) + i);
                        a0 = a0 + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                        a1 = a1 + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                        a2 = a2 + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                        a3 = a3 + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                    }
                }
                if (res4 != nullptr) {
                    const float4 rv = res4[i];
                    a0 = a0 + rv.x;
                    a1 = a1 + rv.y;
                    a2 = a2 + rv.z;
                    a3 = a3 + rv.w;
                }
                out4[i] = make_float4(a0, a1, a2, a3);
            }
        }
        for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
            float acc = 0.0f;
            for (int32_t p = 0; p < a.n_ranks; ++p) {
                const uint16_t bv = (p == a.my_rank) ? q4_f32_to_bf16(a.d_in[i]) : q4g_tp_ldcv_u16(a.local_buf[p] + i);
                acc = acc + q4_bf16_to_f32(bv);
            }
            if (a.d_res != nullptr) {
                acc = acc + a.d_res[i];
            }
            a.d_out[i] = acc;
        }
    } else {
        if (n8 > 0u) {
            float4 *out4       = reinterpret_cast<float4 *>(a.d_out);
            const float4 *res4 = a.d_res ? reinterpret_cast<const float4 *>(a.d_res) : nullptr;
            for (uint32_t i = tid; i < n8; i += (uint32_t) NT) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    const uint4 pk = q4g_tp_ldcg_u4(reinterpret_cast<const uint4 *>(a.local_buf[p]) + i);
                    a0 = a0 + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                    a1 = a1 + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                    a2 = a2 + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                    a3 = a3 + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                    a4 = a4 + q4_bf16_to_f32((uint16_t) (pk.z & 0xffffu));
                    a5 = a5 + q4_bf16_to_f32((uint16_t) (pk.z >> 16));
                    a6 = a6 + q4_bf16_to_f32((uint16_t) (pk.w & 0xffffu));
                    a7 = a7 + q4_bf16_to_f32((uint16_t) (pk.w >> 16));
                }
                if (res4 != nullptr) {
                    const float4 rv0 = res4[(i << 1) + 0u];
                    const float4 rv1 = res4[(i << 1) + 1u];
                    a0 = a0 + rv0.x;
                    a1 = a1 + rv0.y;
                    a2 = a2 + rv0.z;
                    a3 = a3 + rv0.w;
                    a4 = a4 + rv1.x;
                    a5 = a5 + rv1.y;
                    a6 = a6 + rv1.z;
                    a7 = a7 + rv1.w;
                }
                out4[(i << 1) + 0u] = make_float4(a0, a1, a2, a3);
                out4[(i << 1) + 1u] = make_float4(a4, a5, a6, a7);
            }
        }
        if (n4 > tail4_lo) {
            float4 *out4       = reinterpret_cast<float4 *>(a.d_out);
            const float4 *res4 = a.d_res ? reinterpret_cast<const float4 *>(a.d_res) : nullptr;
            for (uint32_t i = tail4_lo + tid; i < n4; i += (uint32_t) NT) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    const uint2 pk = q4g_tp_ldcg_u2(reinterpret_cast<const uint2 *>(a.local_buf[p]) + i);
                    a0 = a0 + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                    a1 = a1 + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                    a2 = a2 + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                    a3 = a3 + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                }
                if (res4 != nullptr) {
                    const float4 rv = res4[i];
                    a0 = a0 + rv.x;
                    a1 = a1 + rv.y;
                    a2 = a2 + rv.z;
                    a3 = a3 + rv.w;
                }
                out4[i] = make_float4(a0, a1, a2, a3);
            }
        }
        for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
            float acc = 0.0f;
            for (int32_t p = 0; p < a.n_ranks; ++p) {
                acc = acc + q4_bf16_to_f32(q4g_tp_ldcg_u16(a.local_buf[p] + i));
            }
            if (a.d_res != nullptr) {
                acc = acc + a.d_res[i];
            }
            a.d_out[i] = acc;
        }
    }
    return true;
}

// Exact IEEE FP32 wire fast-1k P2P / zero-copy host-mapped push-barrier Phase-1 reduction (24-bit mantissa,
// zero BF16 rounding, fixed ascending rank order 0..n_ranks-1, same 2PC staged publication contract).
template <int NT>
Q4_DEV bool q4g_tp_fast_1k_phase1_fp32(const q4_item & it, unsigned char * lds, const q4a_tp_allreduce_1k & a,
                                       const q4a_tp_2pc_header * commit_hdr, bool * out_vote_sent) {
    const uint32_t   tid          = (uint32_t) it.tid();
    const uint32_t   n            = a.n;
    uint32_t * const s_fault_peer = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const s_abort      = reinterpret_cast<uint32_t *>(lds + 4);
    if (tid == 0u) *s_fault_peer = 0xffffffffu;

    uintptr_t ptr_bits = (uintptr_t) a.d_in | (uintptr_t) a.d_out | (uintptr_t) a.d_res;
    if (a.single_write_shared != 0u) {
        ptr_bits |= (uintptr_t) a.peer_buf[0];
        for (int32_t p = 0; p < a.n_ranks; ++p) ptr_bits |= (uintptr_t) a.local_buf[p];
    } else {
        for (int32_t p = 0; p < a.n_ranks; ++p) {
            ptr_bits |= (uintptr_t) a.peer_buf[p] | (uintptr_t) a.local_buf[p];
        }
    }
    const bool     aligned16 = ((ptr_bits & 15u) == 0u);
    const uint32_t n4        = aligned16 ? (n >> 2) : 0u;
    const uint32_t tail0     = n4 << 2;

    if (a.seq == 0ull) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, 0ull, (uint32_t) a.my_rank, 0xffffffffu, 0u,
                                 q4k_tp_algo_fast_1k, q4k_tp_fault_bad_gen);
        }
        q4_sync(it);
    } else {
        if (a.single_write_shared != 0u) {
            if (n4 > 0u) {
                const float4 *in4 = reinterpret_cast<const float4 *>(a.d_in);
                float4 *dst4      = reinterpret_cast<float4 *>(a.peer_buf[0]);
                for (uint32_t i = tid; i < n4; i += (uint32_t) NT) {
                    q4g_tp_st_wt_f4(dst4 + i, in4[i]);
                }
            }
            for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
                q4g_tp_st_wt_f32(reinterpret_cast<float *>(a.peer_buf[0]) + i, a.d_in[i]);
            }
        } else {
            if (n4 > 0u) {
                const float4 *in4 = reinterpret_cast<const float4 *>(a.d_in);
                for (uint32_t i = tid; i < n4; i += (uint32_t) NT) {
                    const float4 v = in4[i];
                    for (int32_t p = 0; p < a.n_ranks; ++p) {
                        q4g_tp_st_wt_f4(reinterpret_cast<float4 *>(a.peer_buf[p]) + i, v);
                    }
                }
            }
            for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
                const float v = a.d_in[i];
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    q4g_tp_st_wt_f32(reinterpret_cast<float *>(a.peer_buf[p]) + i, v);
                }
            }
        }

        const uint64_t wait_limit  = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 32);
        const uint32_t flag_stride = (a.local_flag_stride > 0u) ? a.local_flag_stride : 1u;

        q4k_tp_threadfence_system();
        q4_sync(it);
        if (a.single_write_shared != 0u) {
            if (tid == 0u) {
                q4k_tp_st_release_sys_u64(a.peer_flag[0], a.seq);
            }
        } else if (tid < (uint32_t) a.n_ranks) {
            q4k_tp_st_release_sys_u64(a.peer_flag[tid], a.seq);
        }
        if (tid < (uint32_t) a.n_ranks) {
            if (a.single_write_shared == 0u || (int32_t) tid != a.my_rank) {
                const uint64_t *lf = a.local_flag + (size_t) tid * (size_t) flag_stride;
                const uint64_t  t0 = q4k_tp_clock64();
                while (q4k_tp_ld_acquire_sys_u64(lf) < a.seq) {
                    if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                        q4k_tp_atomic_min_u32(s_fault_peer, tid);
                        break;
                    }
                }
            }
        }
        q4_sync(it);
        if (*s_fault_peer != 0xffffffffu) {
            if (tid == 0u) {
                q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, a.seq, (uint32_t) a.my_rank, *s_fault_peer, 0u,
                                     q4k_tp_algo_fast_1k, q4k_tp_fault_timeout);
            }
            q4_sync(it);
        }
    }

    const bool prior_fault = q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner);
    const bool aborted     = (a.seq == 0ull) || (*s_fault_peer != 0xffffffffu) || prior_fault;
    if (aborted) {
        return false;
    }

    q4k_tp_threadfence_system();
    if (commit_hdr != nullptr && out_vote_sent != nullptr && tid == 0u) {
        *out_vote_sent = q4k_tp_2pc_post_ok_vote_lane0(*commit_hdr, a.seq);
    }

    if (a.single_write_shared != 0u) {
        if (n4 > 0u) {
            const float4 *in4  = reinterpret_cast<const float4 *>(a.d_in);
            float4 *out4       = reinterpret_cast<float4 *>(a.d_out);
            const float4 *res4 = a.d_res ? reinterpret_cast<const float4 *>(a.d_res) : nullptr;
            for (uint32_t i = tid; i < n4; i += (uint32_t) NT) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    const float4 v =
                        (p == a.my_rank) ? in4[i] : q4g_tp_ldcv_f4(reinterpret_cast<const float4 *>(a.local_buf[p]) + i);
                    a0 = a0 + v.x;
                    a1 = a1 + v.y;
                    a2 = a2 + v.z;
                    a3 = a3 + v.w;
                }
                if (res4 != nullptr) {
                    const float4 rv = res4[i];
                    a0 = a0 + rv.x;
                    a1 = a1 + rv.y;
                    a2 = a2 + rv.z;
                    a3 = a3 + rv.w;
                }
                out4[i] = make_float4(a0, a1, a2, a3);
            }
        }
        for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
            float acc = 0.0f;
            for (int32_t p = 0; p < a.n_ranks; ++p) {
                const float v = (p == a.my_rank) ? a.d_in[i] : q4g_tp_ldcv_f32(reinterpret_cast<const float *>(a.local_buf[p]) + i);
                acc = acc + v;
            }
            if (a.d_res != nullptr) {
                acc = acc + a.d_res[i];
            }
            a.d_out[i] = acc;
        }
    } else {
        if (n4 > 0u) {
            float4 *out4       = reinterpret_cast<float4 *>(a.d_out);
            const float4 *res4 = a.d_res ? reinterpret_cast<const float4 *>(a.d_res) : nullptr;
            for (uint32_t i = tid; i < n4; i += (uint32_t) NT) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int32_t p = 0; p < a.n_ranks; ++p) {
                    const float4 v = q4g_tp_ldcg_f4(reinterpret_cast<const float4 *>(a.local_buf[p]) + i);
                    a0 = a0 + v.x;
                    a1 = a1 + v.y;
                    a2 = a2 + v.z;
                    a3 = a3 + v.w;
                }
                if (res4 != nullptr) {
                    const float4 rv = res4[i];
                    a0 = a0 + rv.x;
                    a1 = a1 + rv.y;
                    a2 = a2 + rv.z;
                    a3 = a3 + rv.w;
                }
                out4[i] = make_float4(a0, a1, a2, a3);
            }
        }
        for (uint32_t i = tail0 + tid; i < n; i += (uint32_t) NT) {
            float acc = 0.0f;
            for (int32_t p = 0; p < a.n_ranks; ++p) {
                acc = acc + q4g_tp_ldcg_f32(reinterpret_cast<const float *>(a.local_buf[p]) + i);
            }
            if (a.d_res != nullptr) {
                acc = acc + a.d_res[i];
            }
            a.d_out[i] = acc;
        }
    }
    return true;
}

// A04 / R31: Inline 2PC commit copy executed inside the fused fast-1k block.
// Waits for all Phase-1 writes to `d_stage`, runs authoritative `q4k_tp_2pc_agree`, and publishes
// `d_stage -> d_final_dst` ONLY on mutually exclusive 2PC COMMIT.
template <int NT>
Q4_DEV void q4g_tp_fast_1k_commit_copy(const q4_item & it, unsigned char * lds, const q4a_tp_2pc_header & hdr,
                                       bool vote_sent, float * d_final_dst, const float * d_stage, uint32_t n) {
    q4_sync(it);
    if (!q4k_tp_2pc_agree(it, lds, hdr, vote_sent)) return;
    if (n == 0u || d_final_dst == nullptr || d_stage == nullptr) return;
    const uint32_t tid = (uint32_t) it.tid();
    if ((((uintptr_t) d_final_dst | (uintptr_t) d_stage) & 15u) == 0u) {
        const uint32_t       n4 = n >> 2;
        float4 * const       d4 = reinterpret_cast<float4 *>(d_final_dst);
        const float4 * const s4 = reinterpret_cast<const float4 *>(d_stage);
        for (uint32_t v = tid; v < n4; v += (uint32_t) NT) {
            d4[v] = s4[v];
        }
        for (uint32_t i = (n4 << 2) + tid; i < n; i += (uint32_t) NT) {
            d_final_dst[i] = d_stage[i];
        }
        return;
    }
    for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
        d_final_dst[i] = d_stage[i];
    }
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_allreduce_1k_entry(const q4a_tp_allreduce_1k a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    (void) q4g_tp_fast_1k_phase1_bf16<NT>(q4_item(), lds, a, nullptr, nullptr);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_allreduce_1k_fp32_entry(const q4a_tp_allreduce_1k a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    (void) q4g_tp_fast_1k_phase1_fp32<NT>(q4_item(), lds, a, nullptr, nullptr);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_allreduce_1k_fused_entry(const q4a_tp_allreduce_1k_fused af) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it        = q4_item();
    bool          vote_sent = false;
    (void) q4g_tp_fast_1k_phase1_bf16<NT>(it, lds, af.base, &af.commit_hdr, &vote_sent);
    q4g_tp_fast_1k_commit_copy<NT>(it, lds, af.commit_hdr, vote_sent, af.d_final_dst, af.base.d_out, af.base.n);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_allreduce_1k_fp32_fused_entry(const q4a_tp_allreduce_1k_fused af) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it        = q4_item();
    bool          vote_sent = false;
    (void) q4g_tp_fast_1k_phase1_fp32<NT>(it, lds, af.base, &af.commit_hdr, &vote_sent);
    q4g_tp_fast_1k_commit_copy<NT>(it, lds, af.commit_hdr, vote_sent, af.d_final_dst, af.base.d_out, af.base.n);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_pack_bf16_entry(const q4a_tp_pack_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_pack_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_pack_push_bf16_entry(const q4a_tp_pack_push_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_pack_push_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_reduce_bf16_entry(const q4a_tp_reduce_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_reduce_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_unpack_bf16_entry(const q4a_tp_unpack_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_unpack_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_pack_q8s512_entry(const q4a_tp_pack_q8s512 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_pack_q8s512<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_unpack_q8s512_entry(const q4a_tp_unpack_q8s512 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_unpack_q8s512<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_rs_scatter_bf16_entry(const q4a_tp_rs_scatter_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_rs_scatter_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_rs_reduce_ag_f32_entry(const q4a_tp_rs_reduce_ag_f32 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_rs_reduce_ag_f32<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_CUDA_LB(NT, 2) q4g_tp_push_sync_bf16_entry(const q4a_tp_push_sync_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_push_sync_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_push_sync_hier_bf16_entry(const q4a_tp_push_sync_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_push_sync_hier_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_CUDA_LB(NT, 2) q4g_tp_push_barrier_bf16_entry(const q4a_tp_push_barrier_bf16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_push_barrier_bf16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_commit_stage_f32_entry(const q4a_tp_commit_stage_f32 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_commit_stage_f32<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_tp_commit_hc_f32_entry(const q4a_tp_commit_hc_f32 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_commit_hc_f32<NT>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_tp_set_seq_entry(uint32_t * d_seq, uint32_t val, uint32_t * d_fault) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_seq = val;
        (void) d_fault;
    }
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_tp_bump_seq_entry(uint64_t * d_seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_seq[0] = d_seq[0] + 1ull;
    }
}

void launch_pack_bf16(q4g_stream_t s, uint16_t *dst, const float *src, size_t n) {
    if (n == 0u) return;
    q4a_tp_pack_bf16 a{};
    a.dst = dst;
    a.src = src;
    a.n   = (uint32_t) n;
    void (*k)(const q4a_tp_pack_bf16) = &q4g_tp_pack_bf16_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(q4k_tp_grid_x(a.n), 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_pack_push_bf16(q4g_stream_t s, uint16_t *const *dsts, const float *src, int n_ranks, size_t n) {
    if (n == 0u) return;
    q4a_tp_pack_push_bf16 a{};
    a.src     = src;
    a.n       = (uint32_t) n;
    a.n_ranks = n_ranks;
    for (int p = 0; p < n_ranks; ++p) {
        a.dst[p] = dsts[p];
    }
    void (*k)(const q4a_tp_pack_push_bf16) = &q4g_tp_pack_push_bf16_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(q4k_tp_grid_x(a.n), 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_reduce_bf16(q4g_stream_t s,
                        float *dst,
                        const float *residual,
                        const uint16_t *const *srcs,
                        int n_ranks,
                        size_t n) {
    if (n == 0u) return;
    q4a_tp_reduce_bf16 a{};
    a.dst      = dst;
    a.residual = residual;
    a.n        = (uint32_t) n;
    a.n_ranks  = n_ranks;
    for (int r = 0; r < n_ranks; ++r) {
        a.src[r] = srcs[r];
    }
    void (*k)(const q4a_tp_reduce_bf16) = &q4g_tp_reduce_bf16_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(q4k_tp_grid_x(a.n), 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_unpack_bf16(q4g_stream_t s, float *dst, const uint16_t *src, const float *residual, size_t n) {
    if (n == 0u) return;
    q4a_tp_unpack_bf16 a{};
    a.dst      = dst;
    a.src      = src;
    a.residual = residual;
    a.n        = (uint32_t) n;
    void (*k)(const q4a_tp_unpack_bf16) = &q4g_tp_unpack_bf16_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(q4k_tp_grid_x(a.n), 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_pack_q8s512(q4g_stream_t s, uint8_t *dst, const float *src, size_t n) {
    if (n == 0u) return;
    q4a_tp_pack_q8s512 a{};
    a.dst = dst;
    a.src = src;
    a.n   = (uint32_t) n;
    const uint32_t n_sb = a.n >> 9;
    void (*k)(const q4a_tp_pack_q8s512) = &q4g_tp_pack_q8s512_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(n_sb > 0u ? n_sb : 1u, 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_unpack_q8s512(q4g_stream_t s, float *dst, const uint8_t *src, const float *residual, size_t n) {
    if (n == 0u) return;
    q4a_tp_unpack_q8s512 a{};
    a.dst      = dst;
    a.src      = src;
    a.residual = residual;
    a.n        = (uint32_t) n;
    const uint32_t n_sb = a.n >> 9;
    void (*k)(const q4a_tp_unpack_q8s512) = &q4g_tp_unpack_q8s512_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(n_sb > 0u ? n_sb : 1u, 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

[[maybe_unused]] void launch_rs_scatter_bf16(q4g_stream_t s, const q4a_tp_rs_scatter_bf16 & a) {
    if (a.n == 0u || a.chunk_elems == 0u || a.n_ranks <= 0) return;
    const uint32_t v8 = (a.chunk_elems + 7u) >> 3;
    const uint32_t gx = (v8 + (uint32_t) q4k_tp_nt - 1u) / (uint32_t) q4k_tp_nt;
    void (*k)(const q4a_tp_rs_scatter_bf16) = &q4g_tp_rs_scatter_bf16_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(gx > 0u ? gx : 1u, (unsigned) a.n_ranks, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_rs_reduce_ag_f32(q4g_stream_t s, const q4a_tp_rs_reduce_ag_f32 & a) {
    if (a.chunk_len == 0u || a.n_ranks <= 0) return;
    const uint32_t v8 = (a.chunk_len + 7u) >> 3;
    const uint32_t gx = (v8 + (uint32_t) q4k_tp_nt - 1u) / (uint32_t) q4k_tp_nt;
    void (*k)(const q4a_tp_rs_reduce_ag_f32) = &q4g_tp_rs_reduce_ag_f32_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(gx > 0u ? gx : 1u, 1u, 1u), dim3((unsigned) q4k_tp_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_commit_stage_f32(q4g_stream_t s, const q4a_tp_commit_stage_f32 & a) {
    // R39: Reject invalid mandatory commit arguments on the host instead of silently skipping publication.
    if (a.n == 0u || a.dst == nullptr || a.stage_src == nullptr) {
        throw std::invalid_argument("launch_commit_stage_f32: invalid mandatory commit arguments (null dst/stage or n==0)");
    }
    void (*k)(const q4a_tp_commit_stage_f32) = &q4g_tp_commit_stage_f32_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_tp_nt), q4k_tp_sync_lds_bytes, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_commit_hc_f32(q4g_stream_t s, const q4a_tp_commit_hc_f32 & a) {
    // R39: Reject invalid mandatory HC commit arguments on the host instead of silently skipping publication.
    if (a.stage_src == nullptr || a.hc_streams == nullptr || a.hc_post == nullptr ||
        a.hc_tokens == 0u || a.hc_E == 0u || a.hc_count <= 0) {
        throw std::invalid_argument("launch_commit_hc_f32: invalid mandatory HC commit arguments");
    }
    void (*k)(const q4a_tp_commit_hc_f32) = &q4g_tp_commit_hc_f32_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_tp_nt), q4k_tp_sync_lds_bytes, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void launch_push_sync_bf16(q4g_stream_t s, q4a_tp_push_sync_bf16 a) {
    if (a.n == 0u || a.n_ranks <= 0) return;
    const uint32_t gx  = (a.hc_streams != nullptr && a.hc_E > 0u) ? (a.n / a.hc_E) : q4k_tp_sync_grid_x(a.n);
    const size_t   lds = q4k_tp_sync_lds_bytes;
    // A06: Always bump the unified per-rank logical generation in a dedicated single-thread op before Phase 1
    // when using local_seq across multiple CTAs or a separate Phase 2 2PC commit kernel. Single-CTA inline 2PC
    // bumps local_seq[0] directly inside CTA 0 tid 0 with zero extra kernel launch.
    if (a.explicit_gen == 0ull && a.local_seq != nullptr && !(gx == 1u && a.use_inline_2pc != 0u)) {
        Q4_LAUNCH((&q4g_tp_bump_seq_entry), dim3(1u, 1u, 1u), dim3(64u), 0, s, a.local_seq);
        Q4G_CHECK(Q4G(GetLastError)());
        a.use_shared_seq = 1u;
    }
    void (*k)(const q4a_tp_push_sync_bf16) =
        (a.hier_my_isl >= 0) ? &q4g_tp_push_sync_hier_bf16_entry<q4k_tp_nt> : &q4g_tp_push_sync_bf16_entry<q4k_tp_nt>;
    Q4_LAUNCH(k, dim3(gx > 0u ? gx : 1u, 1u, 1u), dim3((unsigned) q4k_tp_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

bool q4g_tp_ascii_ieq(const char * s, const char * lit) {
    if (s == nullptr || lit == nullptr) return false;
    while (*s != '\0' && *lit != '\0') {
        char a = *s++;
        char b = *lit++;
        if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
        if (a != b) return false;
    }
    return *s == '\0' && *lit == '\0';
}

bool q4g_tp_parse_bool_env(const char * name, bool default_val) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') return default_val;
    if (q4g_tp_ascii_ieq(e, "1") || q4g_tp_ascii_ieq(e, "on") || q4g_tp_ascii_ieq(e, "yes") ||
        q4g_tp_ascii_ieq(e, "true")) {
        return true;
    }
    if (q4g_tp_ascii_ieq(e, "0") || q4g_tp_ascii_ieq(e, "off") || q4g_tp_ascii_ieq(e, "no") ||
        q4g_tp_ascii_ieq(e, "false")) {
        return false;
    }
    return default_val;
}

// A01 / B03: Strict unsigned decimal env parser. Rejects empty, signed, whitespace-padded,
// trailing-garbage, or out-of-range strings so malformed input never silently coerces to 0.
uint64_t q4g_tp_parse_u64_strict(const char * raw, uint64_t default_val, bool allow_zero, uint64_t max_val) {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    if (raw[0] < '0' || raw[0] > '9') return default_val;
    uint64_t acc = 0u;
    for (const char * p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return default_val;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (UINT64_MAX - d) / 10ull) return default_val;
        acc = acc * 10ull + d;
    }
    if (!allow_zero && acc == 0ull) return default_val;
    if (max_val > 0ull && acc > max_val) return default_val;
    return acc;
}

uint64_t q4g_tp_worker_watchdog_ms() {
    return maya::exec::tp_pool_resolve_watchdog_ms(
        std::getenv("MAYA_TP_WORKER_WATCHDOG_MS"),
        std::getenv("MAYA_Q4_WATCHDOG_S"),
        30000ull);
}

bool q4g_tp_rs_ag_enabled() {
    return q4g_tp_parse_bool_env("MAYA_TP_P2P_RS_AG", true);
}

[[maybe_unused]] bool q4g_tp_device_sync_enabled() {
    return q4g_tp_parse_bool_env("MAYA_TP_DEVICE_SYNC", true);
}

bool q4g_tp_hier_sync_enabled() {
    return q4g_tp_parse_bool_env("MAYA_TP_HIER_SYNC", true);
}

bool q4g_tp_large_dma_enabled(int n_ranks) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool def = (n_ranks >= 3);
#else
    const bool def = (n_ranks >= 5);
#endif
    return q4g_tp_parse_bool_env("MAYA_TP_LARGE_DMA", def);
}

bool q4g_tp_large_q8_enabled(int n_ranks) {
    return q4g_tp_parse_bool_env("MAYA_TP_LARGE_Q8", n_ranks >= 5);
}

// Parse MAYA_TP_AR_FAST_HOSTMAP=auto|1|0:
//   0 => force original GPU-BAR P2P fast-1k path
//   1 => force zero-copy host-mapped fast-1k when host_map_supported
//   2 => auto (default: ON when is_multi_numa && n >= 5 && host_map_supported; n <= 4 P2P uint4 beats hostmap under AVX-512 DRAM load)
[[maybe_unused]] int q4g_tp_fast_hostmap_mode() {
    const char * e = std::getenv("MAYA_TP_AR_FAST_HOSTMAP");
    if (e == nullptr || *e == '\0' || q4g_tp_ascii_ieq(e, "auto")) return 2;
    if (q4g_tp_ascii_ieq(e, "1") || q4g_tp_ascii_ieq(e, "on") || q4g_tp_ascii_ieq(e, "yes") ||
        q4g_tp_ascii_ieq(e, "true")) {
        return 1;
    }
    if (q4g_tp_ascii_ieq(e, "0") || q4g_tp_ascii_ieq(e, "off") || q4g_tp_ascii_ieq(e, "no") ||
        q4g_tp_ascii_ieq(e, "false")) {
        return 0;
    }
    return 2;
}

int q4g_tp_device_numa_node(int dev) {
#if defined(Q4_GPU_CUDA)
#if !defined(Q4_GPU_EMU) && defined(__linux__)
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    for (char *p = bdf; *p; ++p) {
        if (*p >= 'A' && *p <= 'Z') *p = (char) (*p - 'A' + 'a');
    }
    std::string path = std::string("/sys/bus/pci/devices/") + bdf + "/numa_node";
    std::ifstream f(path);
    int node = -1;
    if (f >> node) return node;
    return -1;
#else
    (void) dev;
    return -1;
#endif
#else
    (void) dev;
    return -1;
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__linux__)
static int q4g_tp_first_cpu_of_numa(int numa_node) {
    if (numa_node < 0) return -1;
    std::string path = "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream f(path);
    int cpu = -1;
    if (f >> cpu) return cpu;
    return -1;
}
#endif

}  // namespace

namespace maya::tp::detail {

struct TpPinnedHostBuf {
    uint16_t * ptr        = nullptr;
    bool       registered = false;
};

static TpPinnedHostBuf q4g_tp_alloc_numa_pinned(size_t bytes, int numa_node) {
    TpPinnedHostBuf out{};
    if (bytes == 0u) return out;
#if defined(Q4_GPU_CUDA)
#if !defined(Q4_GPU_EMU) && defined(__linux__)
    const int cpu = q4g_tp_first_cpu_of_numa(numa_node);
    if (cpu >= 0) {
        void * raw = nullptr;
        const size_t aligned_b = (bytes + 4095u) & ~size_t(4095u);
        if (posix_memalign(&raw, 4096u, aligned_b) == 0 && raw != nullptr) {
            try {
                std::thread touch_thr([raw, aligned_b, cpu]() noexcept {
                    try {
                        cpu_set_t cs;
                        CPU_ZERO(&cs);
                        CPU_SET(cpu, &cs);
                        (void) pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                        std::memset(raw, 0, aligned_b);
                    } catch (...) {
                    }
                });
                touch_thr.join();
            } catch (...) {
                std::free(raw);
                raw = nullptr;
            }
            if (raw != nullptr) {
                if (cudaHostRegister(raw, aligned_b, cudaHostRegisterPortable) == cudaSuccess) {
                    out.ptr        = static_cast<uint16_t *>(raw);
                    out.registered = true;
                    return out;
                }
                (void) cudaGetLastError();
                std::free(raw);
            }
        }
    }
#else
    (void) numa_node;
#endif
#else
    (void) numa_node;
#endif
    void * raw = nullptr;
    Q4G_CHECK(q4g_malloc_host(&raw, bytes));
    out.ptr        = static_cast<uint16_t *>(raw);
    out.registered = false;
    return out;
}

static void q4g_tp_free_numa_pinned(TpPinnedHostBuf & b) noexcept {
    if (b.ptr == nullptr) return;
#if defined(Q4_GPU_CUDA)
#if !defined(Q4_GPU_EMU) && defined(__linux__)
    if (b.registered) {
        (void) cudaHostUnregister(b.ptr);
        std::free(b.ptr);
        b.ptr        = nullptr;
        b.registered = false;
        return;
    }
#endif
#endif
    (void) q4g_free_host(b.ptr);
    b.ptr        = nullptr;
    b.registered = false;
}

static_assert(q4k_tp_max_ranks == 8, "q4g_tp_host_sum.cpp expects q4k_tp_max_ranks == 8");
static_assert(q4k_tp_q8s512_bytes == 544u, "q4g_tp_host_sum.cpp expects q4k_tp_q8s512_bytes == 544");

static inline void q4g_tp_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#endif
}

#if defined(Q4_GPU_EMU)
// CPU-EMU's q4_gpu_emu.h stores hipGetLastError() in a process-global non-atomic static variable;
// serialize concurrent multi-rank EMU runtime calls under TSan without altering real CUDA/HIP builds.
inline std::mutex & q4g_tp_emu_rt_mu() {
    static std::mutex m;
    return m;
}
#endif

// N07: Allocation-free, noexcept NUMA affinity binding safe to call from worker thread entries.
static void q4g_tp_bind_thread_numa(int numa_node) noexcept {
#if defined(__linux__)
    if (numa_node < 0) return;
    char path[128];
    const int pn = std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", numa_node);
    if (pn <= 0 || static_cast<size_t>(pn) >= sizeof(path)) return;
    std::FILE * f = std::fopen(path, "r");
    if (f == nullptr) return;
    char spec[512];
    const bool ok = (std::fgets(spec, sizeof(spec), f) != nullptr);
    std::fclose(f);
    if (!ok || spec[0] == '\0') return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    int added = 0;
    const char * p = spec;
    while (*p != '\0' && *p != '\n' && *p != '\r') {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0' || *p == '\n' || *p == '\r') break;
        char * end1 = nullptr;
        const long lo = std::strtol(p, &end1, 10);
        if (end1 == p) {
            while (*p != '\0' && *p != ',') ++p;
            continue;
        }
        p = end1;
        long hi = lo;
        if (*p == '-') {
            ++p;
            char * end2 = nullptr;
            const long v2 = std::strtol(p, &end2, 10);
            if (end2 != p) {
                hi = v2;
                p  = end2;
            }
        }
        for (long c = lo; c <= hi && c < CPU_SETSIZE; ++c) {
            if (c >= 0) {
                CPU_SET(static_cast<int>(c), &cs);
                ++added;
            }
        }
        if (*p == ',') ++p;
    }
    if (added > 0) {
        (void) pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
#else
    (void) numa_node;
#endif
}

// Dynamically count logical CPUs belonging to a NUMA node (portable fallback on non-Linux / single-NUMA / Windows).
static int q4g_tp_numa_cpu_count(int numa_node) {
    const int hw = std::max<int>(1, (int) std::thread::hardware_concurrency());
#if defined(__linux__)
    if (numa_node >= 0) {
        std::string   path = "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
        std::ifstream f(path);
        std::string   line;
        if (f && std::getline(f, line) && !line.empty()) {
            int    cnt = 0;
            size_t pos = 0u;
            while (pos < line.size()) {
                size_t      comma = line.find(',', pos);
                std::string tok =
                    (comma == std::string::npos) ? line.substr(pos) : line.substr(pos, comma - pos);
                size_t dash = tok.find('-');
                if (dash != std::string::npos) {
                    const int lo = std::atoi(tok.substr(0, dash).c_str());
                    const int hi = std::atoi(tok.substr(dash + 1).c_str());
                    if (hi >= lo && lo >= 0) cnt += (hi - lo + 1);
                } else if (!tok.empty()) {
                    ++cnt;
                }
                if (comma == std::string::npos) break;
                pos = comma + 1u;
            }
            if (cnt > 0) return std::min<int>(cnt, hw);
        }
    }
#else
    (void) numa_node;
#endif
    return hw;
}

// Persistent dual-socket pool for fast pinned-host BF16 / Q8S512 prefill reduction (W1 / B3 / A01 / R37):
//   - Owned inline pointer tables inside DispatchJob (zero borrowed stack arrays on unwind/timeout)
//   - Wakeup predicate published under mu_ with unconditional cv_.notify_all() after unlock (zero lost wakeups)
//   - Thread-creation rollback preserves workers_.size() == slots_.size()
//   - Independent supervisor monitors inline, caller, and worker deadlines without holding dispatch locks
//   - Per-generation infrastructure exception capture stored BEFORE finish-guard ack and collected on wait (R37)
class TpHostSummerPool {
public:
    enum class EscalationPolicy : uint8_t {
        LogAndWait        = 0,
        InvokeHookAndWait = 1,
        Terminate         = 2,
    };
    using EscalationHook = std::function<void(uint64_t, uint64_t)>;

    TpHostSummerPool() = default;
    ~TpHostSummerPool() { shutdown(); }

    void set_numa_nodes(int n0, int n1, int primary = -1) {
        numa0_   = n0;
        numa1_   = n1;
        primary_ = (primary >= 0) ? primary : n0;
    }

    void set_watchdog_ms(uint64_t ms) {
        watchdog_override_ms_.store(static_cast<int64_t>(ms), std::memory_order_release);
    }
    uint64_t watchdog_ms() const noexcept {
        const int64_t ov = watchdog_override_ms_.load(std::memory_order_acquire);
        return (ov >= 0) ? static_cast<uint64_t>(ov) : q4g_tp_worker_watchdog_ms();
    }
    void set_escalation_policy(EscalationPolicy policy, EscalationHook hook = nullptr) {
        auto cfg = std::make_shared<EscalationConfig>(EscalationConfig{ policy, std::move(hook) });
        std::lock_guard<std::mutex> clk(cfg_mu_);
        escalation_cfg_ = std::move(cfg);
    }
    uint64_t escalation_count() const noexcept {
        return escalation_count_.load(std::memory_order_acquire);
    }
    bool   is_poisoned() const { return poisoned_.load(std::memory_order_acquire); }
    // A01: Lock-free atomic worker/slot accessors so escalation hooks can NEVER deadlock on run_mu_!
    size_t worker_count() const noexcept { return worker_count_.load(std::memory_order_acquire); }
    size_t slot_count() const noexcept { return slot_count_.load(std::memory_order_acquire); }
    int    last_workers_used() const noexcept { return last_workers_used_.load(std::memory_order_acquire); }
    void   set_test_fail_supervisor_spawn(bool fail) {
        test_fail_sup_spawn_.store(fail, std::memory_order_release);
    }
    void set_test_fail_spawn_at(int worker_idx) {
        std::lock_guard<std::mutex> rlk(run_mu_);
        test_fail_spawn_at_ = worker_idx;
    }
    void set_test_spin_iters(int iters) {
        std::lock_guard<std::mutex> rlk(run_mu_);
        test_spin_iters_.store(iters, std::memory_order_release);
    }
    void set_test_pre_sleep_hook(std::function<void(int)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_pre_sleep_hook_ = std::move(fn);
    }
    void set_test_wait_lock_hook(std::function<void(int)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_wait_lock_hook_ = std::move(fn);
    }
    void set_test_pause_hook(std::function<void(int, uint64_t)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_pause_hook_ = std::move(fn);
    }
    void set_test_running_pause_hook(std::function<void(int, uint64_t)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_running_pause_hook_ = std::move(fn);
    }
    void set_test_inline_pause_hook(std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        test_inline_pause_hook_ = std::move(fn);
    }

    void run_range(const uint16_t *const *srcs, uint16_t *dst0, uint16_t *dst1, int nr, size_t off, size_t n_floats,
                   int force_threads = 0) {
        // A01: Enforce poison check BEFORE any inline shortcut.
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpHostSummerPool: pool is quarantined after previous worker fault");
        }
        if (nr < 0 || nr > q4k_tp_max_ranks) {
            throw std::invalid_argument("TpHostSummerPool::run_range: invalid rank count");
        }
        if (force_threads <= 1 && n_floats < 16384u) {
            last_workers_used_.store(0, std::memory_order_release);
            const uint64_t wd_ms = watchdog_ms();
            const uint64_t gen   = inline_gen_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            std::function<void()> in_hook;
            {
                std::lock_guard<std::mutex> clk(cfg_mu_);
                in_hook = test_inline_pause_hook_;
            }
            SupervisorGuard sup(*this, gen, wd_ms);
            if (in_hook) in_hook();
            maya::tp::q4g_tp_sum_bf16_chunk(srcs, dst0, dst1, nr, off, off + n_floats);
            sup.disarm();
            if (sup.escalated()) {
                poisoned_.store(true, std::memory_order_release);
                throw std::runtime_error("TpHostSummerPool: inline watchdog timeout; pool quarantined");
            }
            return;
        }
        std::lock_guard<std::mutex> rlk(run_mu_);
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpHostSummerPool: pool is quarantined after previous worker fault");
        }
        const int maxt = (force_threads > 0) ? force_threads : compute_dynamic_max_threads();
        const int want = (force_threads > 0)
                             ? force_threads
                             : (int) std::min<size_t>((size_t) maxt, std::max<size_t>(2u, n_floats / 16384u));
        if (want <= 1) {
            last_workers_used_.store(0, std::memory_order_release);
            const uint64_t wd_ms = watchdog_ms();
            const uint64_t gen   = ++dispatch_gen_;
            std::function<void()> in_hook;
            {
                std::lock_guard<std::mutex> clk(cfg_mu_);
                in_hook = test_inline_pause_hook_;
            }
            SupervisorGuard sup(*this, gen, wd_ms);
            if (in_hook) in_hook();
            maya::tp::q4g_tp_sum_bf16_chunk(srcs, dst0, dst1, nr, off, off + n_floats);
            sup.disarm();
            if (sup.escalated()) {
                poisoned_.store(true, std::memory_order_release);
                throw std::runtime_error("TpHostSummerPool: inline watchdog timeout; pool quarantined");
            }
            return;
        }
        ensure_workers(want);
        const int nt  = std::min<int>(want, (int) workers_.size() + 1);
        last_workers_used_.store(std::max(0, nt - 1), std::memory_order_release);
        auto      job = std::make_shared<DispatchJob>();
        for (int r = 0; r < nr; ++r) {
            job->srcs_copy[r] = srcs[r];
        }
        job->dst0    = dst0;
        job->dst1    = dst1;
        job->nr      = nr;
        job->off     = off;
        job->n       = n_floats;
        job->nt      = nt;
        job->mode_q8 = false;
        dispatch_and_wait(std::const_pointer_cast<const DispatchJob>(job), nt, [&]() {
            std::function<void()> in_hook;
            {
                std::lock_guard<std::mutex> clk(cfg_mu_);
                in_hook = test_inline_pause_hook_;
            }
            if (in_hook) in_hook();
            const size_t chunk = ((n_floats + (size_t) nt - 1u) / (size_t) nt + 15u) & ~size_t(15u);
            maya::tp::q4g_tp_sum_bf16_chunk(job->srcs_copy, dst0, dst1, nr, off, off + std::min(n_floats, chunk));
        });
    }

    void run_q8s512_range(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_off,
                          size_t n_sb, int force_threads = 0) {
        // A01: Enforce poison check BEFORE any inline shortcut.
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpHostSummerPool: pool is quarantined after previous worker fault");
        }
        if (nr < 0 || nr > q4k_tp_max_ranks) {
            throw std::invalid_argument("TpHostSummerPool::run_q8s512_range: invalid rank count");
        }
        if (force_threads <= 1 && n_sb < 16u) {
            last_workers_used_.store(0, std::memory_order_release);
            const uint64_t wd_ms = watchdog_ms();
            const uint64_t gen   = inline_gen_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            SupervisorGuard sup(*this, gen, wd_ms);
            maya::tp::q4g_tp_sum_q8s512_chunk(srcs, dst0, dst1, nr, sb_off, sb_off + n_sb);
            sup.disarm();
            if (sup.escalated()) {
                poisoned_.store(true, std::memory_order_release);
                throw std::runtime_error("TpHostSummerPool: inline watchdog timeout; pool quarantined");
            }
            return;
        }
        std::lock_guard<std::mutex> rlk(run_mu_);
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpHostSummerPool: pool is quarantined after previous worker fault");
        }
        const int maxt = (force_threads > 0) ? force_threads : compute_dynamic_max_threads();
        const int want = (force_threads > 0)
                             ? force_threads
                             : (int) std::min<size_t>((size_t) maxt, std::max<size_t>(2u, n_sb / 16u));
        if (want <= 1) {
            last_workers_used_.store(0, std::memory_order_release);
            const uint64_t wd_ms = watchdog_ms();
            const uint64_t gen   = ++dispatch_gen_;
            SupervisorGuard sup(*this, gen, wd_ms);
            maya::tp::q4g_tp_sum_q8s512_chunk(srcs, dst0, dst1, nr, sb_off, sb_off + n_sb);
            sup.disarm();
            if (sup.escalated()) {
                poisoned_.store(true, std::memory_order_release);
                throw std::runtime_error("TpHostSummerPool: inline watchdog timeout; pool quarantined");
            }
            return;
        }
        ensure_workers(want);
        const int nt  = std::min<int>(want, (int) workers_.size() + 1);
        last_workers_used_.store(std::max(0, nt - 1), std::memory_order_release);
        auto      job = std::make_shared<DispatchJob>();
        for (int r = 0; r < nr; ++r) {
            job->q8_srcs_copy[r] = srcs[r];
        }
        job->q8_dst0 = dst0;
        job->q8_dst1 = dst1;
        job->nr      = nr;
        job->off     = sb_off;
        job->n       = n_sb;
        job->nt      = nt;
        job->mode_q8 = true;
        dispatch_and_wait(std::const_pointer_cast<const DispatchJob>(job), nt, [&]() {
            const size_t chunk = (n_sb + (size_t) nt - 1u) / (size_t) nt;
            maya::tp::q4g_tp_sum_q8s512_chunk(job->q8_srcs_copy, dst0, dst1, nr, sb_off,
                                              sb_off + std::min(n_sb, chunk));
        });
    }

    void shutdown() noexcept {
        std::lock_guard<std::mutex> rlk(run_mu_);
        stop_supervisor();
        if (workers_.empty() && slots_.empty()) {
            quarantined_job_.reset();
            poisoned_.store(false, std::memory_order_release);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        slots_.clear();
        worker_count_.store(0u, std::memory_order_release);
        slot_count_.store(0u, std::memory_order_release);
        quarantined_job_.reset();
        stop_.store(false, std::memory_order_release);
        poisoned_.store(false, std::memory_order_release);
    }

private:
    static constexpr uint8_t kSlotIdle      = 0u;
    static constexpr uint8_t kSlotPending   = 1u;
    static constexpr uint8_t kSlotRunning   = 2u;
    static constexpr uint8_t kSlotCancelled = 3u;
    static constexpr uint8_t kSlotDone      = 4u;

    struct DispatchJob {
        const uint16_t * srcs_copy[q4k_tp_max_ranks]    = {};
        uint16_t *       dst0                           = nullptr;
        uint16_t *       dst1                           = nullptr;
        const uint8_t *  q8_srcs_copy[q4k_tp_max_ranks] = {};
        uint8_t *        q8_dst0                        = nullptr;
        uint8_t *        q8_dst1                        = nullptr;
        bool             mode_q8                        = false;
        int              nr                             = 0;
        int              nt                             = 1;
        size_t           off                            = 0;
        size_t           n                              = 0;
    };

#if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t>              req_gen{0u};
        std::atomic<uint64_t>              ack_gen{0u};
        std::atomic<uint8_t>               exec_state{kSlotIdle};
        std::shared_ptr<const DispatchJob> job;
        std::mutex                         err_mu;
        std::exception_ptr                 infra_err;
        uint64_t                           infra_err_gen{0u};
    };
#if defined(_MSC_VER)
#    pragma warning(pop)
#endif
    static_assert(alignof(WorkerSlot) == 64, "WorkerSlot must remain 64-byte cache-line aligned");

    struct EscalationConfig {
        EscalationPolicy policy = EscalationPolicy::LogAndWait;
        EscalationHook   hook;
    };

    // A01: Independent deadline supervisor constructed BEFORE publishing jobs; preserves was_escalated across disarm().
    struct SupervisorGuard {
        TpHostSummerPool & pool;
        uint64_t           token         = 0u;
        bool               armed         = false;
        bool               was_escalated = false;
        SupervisorGuard(TpHostSummerPool & p, uint64_t gen, uint64_t wd_ms) : pool(p) {
            if (wd_ms == 0u) return;
            pool.ensure_supervisor_started();
            {
                std::lock_guard<std::mutex> slk(pool.sup_mu_);
                token              = ++pool.sup_seq_;
                pool.sup_active_   = true;
                pool.sup_gen_      = gen;
                pool.sup_wd_ms_    = wd_ms;
                pool.sup_fired_    = false;
                pool.sup_deadline_ = maya::exec::tp_pool_safe_deadline(std::chrono::steady_clock::now(), wd_ms);
            }
            pool.sup_cv_.notify_one();
            armed = true;
        }
        void disarm() noexcept {
            if (!armed) return;
            {
                std::lock_guard<std::mutex> slk(pool.sup_mu_);
                if (pool.sup_seq_ == token) {
                    was_escalated    = was_escalated || pool.sup_fired_;
                    pool.sup_active_ = false;
                }
            }
            pool.sup_cv_.notify_one();
            armed = false;
        }
        bool escalated() const noexcept {
            if (was_escalated) return true;
            if (!armed) return false;
            std::lock_guard<std::mutex> slk(pool.sup_mu_);
            return (pool.sup_seq_ == token) && pool.sup_fired_;
        }
        ~SupervisorGuard() noexcept { disarm(); }
    };

    void ensure_supervisor_started() {
        std::lock_guard<std::mutex> slk(sup_mu_);
        if (test_fail_sup_spawn_.exchange(false, std::memory_order_acq_rel)) {
            throw std::runtime_error("TpHostSummerPool: injected supervisor spawn failure");
        }
        if (sup_thread_.joinable()) return;
        sup_stop_   = false;
        sup_thread_ = std::thread([this]() noexcept { supervisor_loop(); });
    }

    void stop_supervisor() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> slk(sup_mu_);
            sup_stop_   = true;
            sup_active_ = false;
            to_join     = std::move(sup_thread_);
        }
        sup_cv_.notify_all();
        if (to_join.joinable()) to_join.join();
    }

    void fire_escalation_unlocked(uint64_t gen, uint64_t wd_ms) noexcept {
        // A01: Single-fire per generation + noexcept shared_ptr copy (zero throwing std::function copy!).
        uint64_t prev = last_fired_gen_.load(std::memory_order_acquire);
        while (prev != gen) {
            if (last_fired_gen_.compare_exchange_weak(prev, gen, std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                break;
            }
        }
        if (prev == gen) return;
        escalation_count_.fetch_add(1u, std::memory_order_acq_rel);
        std::shared_ptr<const EscalationConfig> cfg;
        {
            std::lock_guard<std::mutex> clk(cfg_mu_);
            cfg = escalation_cfg_;
        }
        const EscalationPolicy pol = cfg ? cfg->policy : EscalationPolicy::LogAndWait;
        if (pol == EscalationPolicy::Terminate) {
            std::fprintf(stderr,
                         "TpHostSummerPool: watchdog escalated (gen=%llu, timeout=%llu ms); terminating\n",
                         static_cast<unsigned long long>(gen), static_cast<unsigned long long>(wd_ms));
            std::fflush(stderr);
            std::abort();
        }
        if (pol == EscalationPolicy::InvokeHookAndWait && cfg && cfg->hook) {
            try {
                cfg->hook(gen, wd_ms);
            } catch (...) {
            }
            return;
        }
        std::fprintf(stderr,
                     "TpHostSummerPool: watchdog escalated (gen=%llu, timeout=%llu ms); keeping storage pinned\n",
                     static_cast<unsigned long long>(gen), static_cast<unsigned long long>(wd_ms));
    }

    void supervisor_loop() noexcept {
        std::unique_lock<std::mutex> slk(sup_mu_);
        for (;;) {
            if (sup_stop_) return;
            if (!sup_active_ || sup_fired_) {
                sup_cv_.wait(slk, [this]() { return sup_stop_ || (sup_active_ && !sup_fired_); });
                continue;
            }
            const auto dl = sup_deadline_;
            if (dl == std::chrono::steady_clock::time_point::max()) {
                sup_cv_.wait(slk, [this]() { return sup_stop_ || !sup_active_ || sup_fired_; });
                continue;
            }
            if (sup_cv_.wait_until(slk, dl, [this]() { return sup_stop_ || !sup_active_ || sup_fired_; })) {
                continue;
            }
            if (sup_active_ && !sup_fired_ && std::chrono::steady_clock::now() >= sup_deadline_) {
                sup_fired_           = true;
                const uint64_t gen   = sup_gen_;
                const uint64_t wd_ms = sup_wd_ms_;
                slk.unlock();
                fire_escalation_unlocked(gen, wd_ms);
                slk.lock();
            }
        }
    }

    int compute_dynamic_max_threads() const {
        const int hw = std::max<int>(1, (int) std::thread::hardware_concurrency());
        if (primary_ >= 0) {
            const int node_cpus = q4g_tp_numa_cpu_count(primary_);
            const int phys_est  = (node_cpus >= 8) ? (node_cpus / 2) : node_cpus;
            return std::max<int>(1, std::min<int>(phys_est, hw));
        }
        const int def_t = (hw >= 8) ? (hw / 2) : hw;
        return std::max<int>(1, std::min<int>(def_t, 32));
    }

    void ensure_workers(int n_thr) {
        const size_t need = (n_thr > 1) ? (size_t) (n_thr - 1) : 0u;
        if (workers_.size() >= need) return;
        slots_.reserve(need);
        workers_.reserve(need);
        while (workers_.size() < need) {
            const int w       = (int) workers_.size() + 1;
            const int bind_nd = (primary_ >= 0)
                                    ? primary_
                                    : ((numa0_ >= 0 && numa1_ >= 0) ? ((w & 1) ? numa1_ : numa0_) : -1);
            slots_.push_back(std::make_unique<WorkerSlot>());
            WorkerSlot *ws = slots_.back().get();
            try {
                if (test_fail_spawn_at_ == w) {
                    test_fail_spawn_at_ = -1;
                    throw std::runtime_error("TpHostSummerPool: injected worker thread spawn failure");
                }
                workers_.emplace_back([this, w, ws, bind_nd]() noexcept {
                    auto record_infra_err = [&](uint64_t gen, std::exception_ptr ep) noexcept {
                        {
                            std::lock_guard<std::mutex> elk(ws->err_mu);
                            ws->infra_err     = ep;
                            ws->infra_err_gen = gen;
                        }
                        poisoned_.store(true, std::memory_order_release);
                    };
                    try {
                        if (bind_nd >= 0) q4g_tp_bind_thread_numa(bind_nd);
                        uint64_t seen = 0u;
                        for (;;) {
                            const int spin_lim = test_spin_iters_.load(std::memory_order_acquire);
                            bool      woke     = false;
                            for (int sp = 0; sp < spin_lim; ++sp) {
                                if (ws->req_gen.load(std::memory_order_acquire) != seen ||
                                    stop_.load(std::memory_order_acquire)) {
                                    woke = true;
                                    break;
                                }
                                q4g_tp_cpu_pause();
                            }
                            if (!woke) {
                                std::function<void(int)> pre_sleep;
                                {
                                    std::lock_guard<std::mutex> lk(mu_);
                                    pre_sleep = test_pre_sleep_hook_;
                                }
                                if (pre_sleep) pre_sleep(w);
                                std::unique_lock<std::mutex> lk(mu_);
                                if (test_wait_lock_hook_) test_wait_lock_hook_(w);
                                cv_.wait(lk, [&]() {
                                    return stop_.load(std::memory_order_acquire) ||
                                           ws->req_gen.load(std::memory_order_acquire) != seen;
                                });
                            }
                            if (stop_.load(std::memory_order_acquire)) return;
                            const uint64_t g = ws->req_gen.load(std::memory_order_acquire);
                            if (g == seen) continue;
                            seen = g;
                            std::shared_ptr<const DispatchJob> job = ws->job;
                            try {
                                std::function<void(int, uint64_t)> pause_hook;
                                std::function<void(int, uint64_t)> running_hook;
                                {
                                    std::lock_guard<std::mutex> lk(mu_);
                                    pause_hook   = test_pause_hook_;
                                    running_hook = test_running_pause_hook_;
                                }
                                if (pause_hook) pause_hook(w, g);
                                uint8_t expected = kSlotPending;
                                if (ws->exec_state.compare_exchange_strong(expected, kSlotRunning,
                                                                           std::memory_order_acq_rel,
                                                                           std::memory_order_acquire)) {
                                    struct SlotFinishGuard {
                                        WorkerSlot *                         slot;
                                        std::shared_ptr<const DispatchJob> * j;
                                        uint64_t                             gen;
                                        ~SlotFinishGuard() noexcept {
                                            slot->exec_state.store(kSlotDone, std::memory_order_release);
                                            if (j) j->reset();
                                            slot->ack_gen.store(gen, std::memory_order_release);
                                        }
                                    } fin_guard{ ws, &job, g };
                                    // R37: Capture any running-hook or infrastructure exception BEFORE finish-guard ack!
                                    try {
                                        if (running_hook) running_hook(w, g);
                                        if (job && w < job->nt) {
                                            const size_t base = job->off;
                                            const size_t nf   = job->n;
                                            const int    nt   = job->nt;
                                            if (job->mode_q8) {
                                                const size_t chunk = (nf + (size_t) nt - 1u) / (size_t) nt;
                                                const size_t lo    = base + (size_t) w * chunk;
                                                const size_t hi    = base + std::min(nf, (size_t) (w + 1) * chunk);
                                                if (lo < hi) {
                                                    maya::tp::q4g_tp_sum_q8s512_chunk(job->q8_srcs_copy, job->q8_dst0,
                                                                                      job->q8_dst1, job->nr, lo, hi);
                                                }
                                            } else {
                                                const size_t chunk =
                                                    ((nf + (size_t) nt - 1u) / (size_t) nt + 15u) & ~size_t(15u);
                                                const size_t lo = base + (size_t) w * chunk;
                                                const size_t hi = base + std::min(nf, (size_t) (w + 1) * chunk);
                                                if (lo < hi) {
                                                    maya::tp::q4g_tp_sum_bf16_chunk(job->srcs_copy, job->dst0,
                                                                                    job->dst1, job->nr, lo, hi);
                                                }
                                            }
                                        }
                                    } catch (...) {
                                        record_infra_err(g, std::current_exception());
                                    }
                                } else {
                                    job.reset();
                                    ws->ack_gen.store(g, std::memory_order_release);
                                }
                            } catch (...) {
                                // R37: Store per-generation failure BEFORE acknowledging!
                                record_infra_err(g, std::current_exception());
                                job.reset();
                                ws->exec_state.store(kSlotDone, std::memory_order_release);
                                ws->ack_gen.store(g, std::memory_order_release);
                            }
                        }
                    } catch (...) {
                        const uint64_t g = ws->req_gen.load(std::memory_order_acquire);
                        record_infra_err(g, std::current_exception());
                        ws->exec_state.store(kSlotDone, std::memory_order_release);
                        ws->ack_gen.store(g, std::memory_order_release);
                    }
                });
                slot_count_.store(slots_.size(), std::memory_order_release);
                worker_count_.store(workers_.size(), std::memory_order_release);
            } catch (...) {
                slots_.pop_back();
                slot_count_.store(slots_.size(), std::memory_order_release);
                worker_count_.store(workers_.size(), std::memory_order_release);
                throw;
            }
        }
    }

    template <typename LocalFn>
    void dispatch_and_wait(std::shared_ptr<const DispatchJob> job, int nt, LocalFn && local_fn) {
        const uint64_t g          = ++dispatch_gen_;
        const int      n_active   = nt - 1;
        const uint64_t wd_ms      = watchdog_ms();
        // A01: Construct/start supervisor BEFORE publishing job or waking any worker so spawn failure
        // leaves zero abandoned jobs!
        SupervisorGuard sup(*this, g, wd_ms);
        const auto      wait_start = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int wi = 0; wi < n_active; ++wi) {
                WorkerSlot &ws = *slots_[(size_t) wi];
                {
                    std::lock_guard<std::mutex> elk(ws.err_mu);
                    ws.infra_err     = nullptr;
                    ws.infra_err_gen = 0u;
                }
                ws.job = job;
                ws.exec_state.store(kSlotPending, std::memory_order_release);
                ws.req_gen.store(g, std::memory_order_release);
            }
        }
        cv_.notify_all();

        // A01: Guarantee every published worker retires or cancels before unwinding on ANY exception.
        struct PublishRollbackGuard {
            TpHostSummerPool *                 pool;
            std::shared_ptr<const DispatchJob> job_pin;
            int                                n_act;
            uint64_t                           gen;
            bool                               armed = true;
            ~PublishRollbackGuard() noexcept {
                if (!armed) return;
                pool->poisoned_.store(true, std::memory_order_release);
                pool->quarantined_job_ = job_pin;
                for (int wi = 0; wi < n_act; ++wi) {
                    WorkerSlot & ws       = *pool->slots_[(size_t) wi];
                    uint8_t      expected = kSlotPending;
                    if (!ws.exec_state.compare_exchange_strong(expected, kSlotCancelled,
                                                               std::memory_order_acq_rel,
                                                               std::memory_order_acquire)) {
                        if (expected == kSlotRunning) {
                            while (ws.ack_gen.load(std::memory_order_acquire) != gen) {
                                std::this_thread::yield();
                            }
                        }
                    }
                }
            }
        } pub_guard{ this, job, n_active, g, true };

        std::exception_ptr local_err;
        try {
            local_fn();
        } catch (...) {
            local_err = std::current_exception();
        }

        const auto deadline  = maya::exec::tp_pool_safe_deadline(wait_start, wd_ms);
        bool       timed_out = (wd_ms > 0u && std::chrono::steady_clock::now() >= deadline) || sup.escalated();
        if (!timed_out) {
            for (int wi = 0; wi < n_active; ++wi) {
                WorkerSlot &ws    = *slots_[(size_t) wi];
                uint32_t    spins = 0u;
                while (ws.ack_gen.load(std::memory_order_acquire) != g) {
                    q4g_tp_cpu_pause();
                    if (wd_ms > 0u && ((++spins & 1023u) == 0u)) {
                        if (std::chrono::steady_clock::now() >= deadline || sup.escalated()) {
                            timed_out = true;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                if (timed_out) break;
            }
        }
        if (timed_out) {
            // pub_guard cancels unstarted workers and joins every kSlotRunning worker on throw.
            throw std::runtime_error("TpHostSummerPool: worker watchdog timeout; pool quarantined");
        }
        pub_guard.armed = false;
        sup.disarm();
        // R37: Collect any per-generation worker infrastructure exception BEFORE returning!
        std::exception_ptr infra_err;
        for (int wi = 0; wi < n_active; ++wi) {
            WorkerSlot &ws = *slots_[(size_t) wi];
            ws.job.reset();
            std::lock_guard<std::mutex> elk(ws.err_mu);
            if (!infra_err && ws.infra_err_gen == g && ws.infra_err) {
                infra_err = ws.infra_err;
            }
            ws.infra_err     = nullptr;
            ws.infra_err_gen = 0u;
        }
        if (infra_err) {
            poisoned_.store(true, std::memory_order_release);
            std::rethrow_exception(infra_err);
        }
        if (local_err) {
            std::rethrow_exception(local_err);
        }
    }

    int                                      numa0_                = -1;
    int                                      numa1_                = -1;
    int                                      primary_              = -1;
    uint64_t                                 dispatch_gen_         = 0u;
    std::atomic<uint64_t>                    inline_gen_{0u};
    std::atomic<int64_t>                     watchdog_override_ms_{-1};
    int                                      test_fail_spawn_at_   = -1;
    std::atomic<bool>                        test_fail_sup_spawn_{false};
    std::atomic<int>                         test_spin_iters_{400000};
    std::atomic<size_t>                      worker_count_{0u};
    std::atomic<size_t>                      slot_count_{0u};
    std::atomic<int>                         last_workers_used_{0};
    std::vector<std::unique_ptr<WorkerSlot>> slots_;
    std::vector<std::thread>                 workers_;
    std::shared_ptr<const DispatchJob>       quarantined_job_;
    mutable std::mutex                       run_mu_;
    mutable std::mutex                       cfg_mu_;
    std::mutex                               mu_;
    std::condition_variable                  cv_;
    std::shared_ptr<const EscalationConfig>  escalation_cfg_{std::make_shared<const EscalationConfig>()};
    std::atomic<uint64_t>                    last_fired_gen_{0u};
    std::atomic<uint64_t>                    escalation_count_{0u};
    mutable std::mutex                       sup_mu_;
    std::condition_variable                  sup_cv_;
    std::thread                              sup_thread_;
    bool                                     sup_stop_             = false;
    bool                                     sup_active_           = false;
    bool                                     sup_fired_            = false;
    uint64_t                                 sup_seq_              = 0u;
    uint64_t                                 sup_gen_              = 0u;
    uint64_t                                 sup_wd_ms_            = 0u;
    std::chrono::steady_clock::time_point    sup_deadline_{};
    std::function<void(int)>                 test_pre_sleep_hook_;
    std::function<void(int)>                 test_wait_lock_hook_;
    std::function<void(int, uint64_t)>       test_pause_hook_;
    std::function<void(int, uint64_t)>       test_running_pause_hook_;
    std::function<void()>                    test_inline_pause_hook_;
    std::atomic<bool>                        stop_{false};
    std::atomic<bool>                        poisoned_{false};
};

// Persistent per-rank dispatcher pool (W1 / B3 / A01 / A02 / R37):
//   - Publishes ready_/active() ONLY after ALL requested ranks spawn AND bind their devices cleanly
//   - Rolls back completely on partial spawn or bind failure so the next call retries init() cleanly
//   - Independent supervisor monitors worker deadlines outside dispatch locks (A01)
//   - Per-generation infrastructure exception stored BEFORE finish-guard ack and collected on wait (R37)
class TpRankWorkerPool {
public:
    enum class EscalationPolicy : uint8_t {
        LogAndWait        = 0,
        InvokeHookAndWait = 1,
        Terminate         = 2,
    };
    using EscalationHook = std::function<void(uint64_t, uint64_t)>;

    TpRankWorkerPool() = default;
    ~TpRankWorkerPool() { shutdown(); }

    void set_watchdog_ms(uint64_t ms) {
        watchdog_override_ms_.store(static_cast<int64_t>(ms), std::memory_order_release);
    }
    uint64_t watchdog_ms() const noexcept {
        const int64_t ov = watchdog_override_ms_.load(std::memory_order_acquire);
        return (ov >= 0) ? static_cast<uint64_t>(ov) : q4g_tp_worker_watchdog_ms();
    }
    void set_escalation_policy(EscalationPolicy policy, EscalationHook hook = nullptr) {
        auto cfg = std::make_shared<EscalationConfig>(EscalationConfig{ policy, std::move(hook) });
        std::lock_guard<std::mutex> clk(cfg_mu_);
        escalation_cfg_ = std::move(cfg);
    }
    uint64_t escalation_count() const noexcept {
        return escalation_count_.load(std::memory_order_acquire);
    }
    bool   is_poisoned() const { return poisoned_.load(std::memory_order_acquire); }
    bool   active() const { return ready_ && n_ranks_ > 0 && threads_.size() == (size_t) n_ranks_; }
    bool   active_for(int want) const { return ready_ && want > 0 && n_ranks_ == want && threads_.size() == (size_t) want; }
    bool   has_active_job() const noexcept { return active_job_ != nullptr; }
    // A01: Lock-free atomic worker/slot counts so escalation hooks never contend on locks.
    size_t worker_count() const noexcept { return worker_count_.load(std::memory_order_acquire); }
    size_t slot_count() const noexcept { return slot_count_.load(std::memory_order_acquire); }
    void   set_test_fail_supervisor_spawn(bool fail) {
        test_fail_sup_spawn_.store(fail, std::memory_order_release);
    }
    void   set_test_fail_spawn_at(int rank_idx) { test_fail_spawn_at_ = rank_idx; }
    void   set_test_fail_bind_at(int rank_idx) { test_fail_bind_at_ = rank_idx; }
    void   set_test_spin_iters(int iters) { test_spin_iters_.store(iters, std::memory_order_release); }
    void   set_test_pre_sleep_hook(std::function<void(int)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_pre_sleep_hook_ = std::move(fn);
    }
    void set_test_wait_lock_hook(std::function<void(int)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_wait_lock_hook_ = std::move(fn);
    }
    void set_test_pause_hook(std::function<void(int, uint64_t)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_pause_hook_ = std::move(fn);
    }
    void set_test_running_pause_hook(std::function<void(int, uint64_t)> fn) {
        std::lock_guard<std::mutex> lk(mu_);
        test_running_pause_hook_ = std::move(fn);
    }

    void init(const std::vector<int> & devs, const std::vector<int> & numa_nodes) {
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpRankWorkerPool: pool is quarantined");
        }
        if (devs.size() <= 1u) return;
        const size_t want = devs.size();
        if (active_for((int) want)) return;
        // A02: Ensure clean slate before starting rank workers.
        if (!threads_.empty() || !slots_.empty()) {
            shutdown();
        }
        // N07: Fixed POD handshake fields (zero std::string allocations inside worker threads!).
        struct InitHandshake {
            std::mutex              m;
            std::condition_variable cv;
            int                     bound_done    = 0;
            bool                    any_fail      = false;
            bool                    fail_injected = false;
            int                     fail_rank     = -1;
            int                     fail_dev      = -1;
            int                     fail_code     = 0;
            std::exception_ptr      fail_exc;
        };
        auto hs = std::make_shared<InitHandshake>();
        slots_.reserve(want);
        threads_.reserve(want);
        try {
            for (size_t idx = 0u; idx < want; ++idx) {
                const int  r         = (int) idx;
                const int  dev       = devs[idx];
                const int  nd        = (idx < numa_nodes.size()) ? numa_nodes[idx] : -1;
                const bool fail_bind = (test_fail_bind_at_ == r);
                if (fail_bind) test_fail_bind_at_ = -1;
                slots_.push_back(std::make_unique<WorkerSlot>());
                WorkerSlot *ws = slots_.back().get();
                if (test_fail_spawn_at_ == r) {
                    test_fail_spawn_at_ = -1;
                    slots_.pop_back();
                    throw std::runtime_error("TpRankWorkerPool: injected rank worker spawn failure");
                }
                threads_.emplace_back([this, r, dev, nd, ws, hs, fail_bind]() noexcept {
                    bool signaled = false;
                    auto signal_handshake = [&](bool ok, bool injected, int code, std::exception_ptr exc) noexcept {
                        if (signaled) return;
                        signaled = true;
                        {
                            std::lock_guard<std::mutex> hlk(hs->m);
                            if (!ok && !hs->any_fail) {
                                hs->any_fail      = true;
                                hs->fail_injected = injected;
                                hs->fail_rank     = r;
                                hs->fail_dev      = dev;
                                hs->fail_code     = code;
                                hs->fail_exc      = exc;
                            }
                            ++hs->bound_done;
                        }
                        hs->cv.notify_all();
                    };
                    auto record_infra_err = [&](uint64_t gen, std::exception_ptr ep) noexcept {
                        {
                            std::lock_guard<std::mutex> elk(ws->err_mu);
                            ws->infra_err     = ep;
                            ws->infra_err_gen = gen;
                        }
                        poisoned_.store(true, std::memory_order_release);
                    };
                    try {
                        if (nd >= 0) q4g_tp_bind_thread_numa(nd);
                        bool bind_ok = false;
                        if (fail_bind) {
                            signal_handshake(false, true, -1, nullptr);
                            return;
                        }
                        q4g_error_t e = Q4G(Success);
                        {
#if defined(Q4_GPU_EMU)
                            std::lock_guard<std::mutex> emu_lk(q4g_tp_emu_rt_mu());
#endif
                            e = Q4G(SetDevice)(dev);
                            if (e != Q4G(Success)) {
                                (void) Q4G(GetLastError)();
                            }
                        }
                        if (e == Q4G(Success)) {
                            bind_ok = true;
                        } else {
                            signal_handshake(false, false, static_cast<int>(e), nullptr);
                            return;
                        }
                        signal_handshake(bind_ok, false, 0, nullptr);

                        uint64_t seen = 0u;
                        for (;;) {
                            const int spin_lim = test_spin_iters_.load(std::memory_order_acquire);
                            bool      woke     = false;
                            for (int sp = 0; sp < spin_lim; ++sp) {
                                if (ws->req_gen.load(std::memory_order_acquire) != seen ||
                                    stop_.load(std::memory_order_acquire)) {
                                    woke = true;
                                    break;
                                }
                                q4g_tp_cpu_pause();
                            }
                            if (!woke) {
                                std::function<void(int)> pre_sleep;
                                {
                                    std::lock_guard<std::mutex> lk(mu_);
                                    pre_sleep = test_pre_sleep_hook_;
                                }
                                if (pre_sleep) pre_sleep(r);
                                std::unique_lock<std::mutex> lk(mu_);
                                if (test_wait_lock_hook_) test_wait_lock_hook_(r);
                                cv_.wait(lk, [&]() {
                                    return stop_.load(std::memory_order_acquire) ||
                                           ws->req_gen.load(std::memory_order_acquire) != seen;
                                });
                            }
                            if (stop_.load(std::memory_order_acquire)) return;
                            const uint64_t g = ws->req_gen.load(std::memory_order_acquire);
                            if (g == seen) continue;
                            seen = g;
                            std::shared_ptr<RankJob> job = ws->job;
                            try {
                                std::function<void(int, uint64_t)> pause_hook;
                                std::function<void(int, uint64_t)> running_hook;
                                {
                                    std::lock_guard<std::mutex> lk(mu_);
                                    pause_hook   = test_pause_hook_;
                                    running_hook = test_running_pause_hook_;
                                }
                                if (pause_hook) pause_hook(r, g);
                                uint8_t expected = kSlotPending;
                                if (ws->exec_state.compare_exchange_strong(expected, kSlotRunning,
                                                                           std::memory_order_acq_rel,
                                                                           std::memory_order_acquire)) {
                                    struct SlotFinishGuard {
                                        WorkerSlot *               slot;
                                        std::shared_ptr<RankJob> * j;
                                        uint64_t                   gen;
                                        ~SlotFinishGuard() noexcept {
                                            slot->exec_state.store(kSlotDone, std::memory_order_release);
                                            if (j) j->reset();
                                            slot->ack_gen.store(gen, std::memory_order_release);
                                        }
                                    } fin_guard{ ws, &job, g };
                                    // R37: Separate normal job->fn exceptions from infrastructure/running-hook exceptions!
                                    try {
                                        if (running_hook) running_hook(r, g);
                                        if (job) {
                                            try {
                                                job->fn(r);
                                            } catch (...) {
                                                std::lock_guard<std::mutex> elk(job->err_mu);
                                                if (!job->first_err) job->first_err = std::current_exception();
                                            }
                                        }
                                    } catch (...) {
                                        record_infra_err(g, std::current_exception());
                                    }
                                } else {
                                    job.reset();
                                    ws->ack_gen.store(g, std::memory_order_release);
                                }
                            } catch (...) {
                                // R37: Capture pre-running infrastructure exception BEFORE ack!
                                record_infra_err(g, std::current_exception());
                                job.reset();
                                ws->exec_state.store(kSlotDone, std::memory_order_release);
                                ws->ack_gen.store(g, std::memory_order_release);
                            }
                        }
                    } catch (...) {
                        // N07 / R37: Guarantee handshake completion and record infra exception before ack.
                        const uint64_t g = ws->req_gen.load(std::memory_order_acquire);
                        signal_handshake(false, false, -2, std::current_exception());
                        record_infra_err(g, std::current_exception());
                        ws->exec_state.store(kSlotDone, std::memory_order_release);
                        ws->ack_gen.store(g, std::memory_order_release);
                    }
                });
            }
            {
                std::unique_lock<std::mutex> hlk(hs->m);
                hs->cv.wait(hlk, [&]() { return hs->bound_done == (int) want; });
            }
            if (hs->any_fail) {
                if (hs->fail_exc) {
                    std::rethrow_exception(hs->fail_exc);
                }
                if (hs->fail_injected) {
                    throw std::runtime_error("TpRankWorkerPool: injected SetDevice bind failure on rank " +
                                             std::to_string(hs->fail_rank));
                }
                const char * txt = Q4G(GetErrorString)(static_cast<q4g_error_t>(hs->fail_code));
                throw std::runtime_error(std::string("TpRankWorkerPool: SetDevice(") + std::to_string(hs->fail_dev) +
                                         ") failed on rank " + std::to_string(hs->fail_rank) + ": " +
                                         (txt ? txt : "unknown"));
            }
        } catch (...) {
            // A02: Complete rollback on partial spawn or bind failure so active() stays false and retry works.
            shutdown();
            throw;
        }
        n_ranks_ = (int) want;
        ready_   = true;
        worker_count_.store(threads_.size(), std::memory_order_release);
        slot_count_.store(slots_.size(), std::memory_order_release);
    }

    template <typename Fn>
    void begin(Fn && f) {
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpRankWorkerPool: pool is quarantined after previous worker fault");
        }
        if (!active()) {
            throw std::runtime_error("TpRankWorkerPool::begin: pool is not initialized");
        }
        if (active_job_) {
            throw std::runtime_error("TpRankWorkerPool::begin: previous job has not retired");
        }
        auto           job   = std::make_shared<RankJob>();
        job->fn              = std::forward<Fn>(f);
        const uint64_t g     = dispatch_gen_ + 1u;
        const uint64_t wd_ms = watchdog_ms();
        // A01: Start/arm supervisor BEFORE publishing job or waking any worker so spawn failure leaves 0 abandoned jobs!
        if (wd_ms > 0u) {
            arm_supervisor(g, wd_ms);
        }
        dispatch_gen_ = g;
        active_job_   = job;
        active_gen_   = g;
        active_start_ = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int r = 0; r < n_ranks_; ++r) {
                WorkerSlot &ws = *slots_[(size_t) r];
                {
                    std::lock_guard<std::mutex> elk(ws.err_mu);
                    ws.infra_err     = nullptr;
                    ws.infra_err_gen = 0u;
                }
                ws.job = job;
                ws.exec_state.store(kSlotPending, std::memory_order_release);
                ws.req_gen.store(g, std::memory_order_release);
            }
        }
        cv_.notify_all();
    }

    void wait() {
        if (!active_job_) {
            if (poisoned_.load(std::memory_order_acquire)) {
                throw std::runtime_error("TpRankWorkerPool: pool is quarantined after previous worker fault");
            }
            return;
        }
        if (!active()) return;
        std::shared_ptr<RankJob> job = active_job_;
        const uint64_t           g   = active_gen_;
        const uint64_t           wd_ms = watchdog_ms();
        const auto               deadline = maya::exec::tp_pool_safe_deadline(active_start_, wd_ms);
        struct SupDisarmGuard {
            TpRankWorkerPool & p;
            ~SupDisarmGuard() noexcept { p.disarm_supervisor(); }
        } sup_disarm{ *this };

        bool timed_out = (wd_ms > 0u && std::chrono::steady_clock::now() >= deadline) || supervisor_fired();
        if (!timed_out) {
            for (int r = 0; r < n_ranks_; ++r) {
                WorkerSlot &ws    = *slots_[(size_t) r];
                uint32_t    spins = 0u;
                while (ws.ack_gen.load(std::memory_order_acquire) != g) {
                    q4g_tp_cpu_pause();
                    if (wd_ms > 0u && ((++spins & 1023u) == 0u)) {
                        if (std::chrono::steady_clock::now() >= deadline || supervisor_fired()) {
                            timed_out = true;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                if (timed_out) break;
            }
        }
        if (timed_out) {
            // A01: Zero-allocation poison FIRST; cancel unstarted submitters; JOIN every rank worker
            // already in kSlotRunning BEFORE throwing (while supervisor keeps monitoring outside locks!).
            poisoned_.store(true, std::memory_order_release);
            quarantined_job_ = job;
            for (int r = 0; r < n_ranks_; ++r) {
                WorkerSlot &ws       = *slots_[(size_t) r];
                uint8_t     expected = kSlotPending;
                if (!ws.exec_state.compare_exchange_strong(expected, kSlotCancelled,
                                                           std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
                    if (expected == kSlotRunning) {
                        while (ws.ack_gen.load(std::memory_order_acquire) != g) {
                            std::this_thread::yield();
                        }
                    }
                }
            }
            throw std::runtime_error("TpRankWorkerPool: rank worker watchdog timeout; pool quarantined");
        }
        active_job_.reset();
        // R37: Collect any per-generation worker infrastructure exception BEFORE returning!
        std::exception_ptr infra_err;
        for (int r = 0; r < n_ranks_; ++r) {
            WorkerSlot &ws = *slots_[(size_t) r];
            ws.job.reset();
            std::lock_guard<std::mutex> elk(ws.err_mu);
            if (!infra_err && ws.infra_err_gen == g && ws.infra_err) {
                infra_err = ws.infra_err;
            }
            ws.infra_err     = nullptr;
            ws.infra_err_gen = 0u;
        }
        if (infra_err) {
            poisoned_.store(true, std::memory_order_release);
            std::rethrow_exception(infra_err);
        }
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> elk(job->err_mu);
            err = job->first_err;
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }

    template <typename Fn>
    void run(Fn && f) {
        begin(std::forward<Fn>(f));
        wait();
    }

    void shutdown() noexcept {
        stop_supervisor();
        ready_   = false;
        n_ranks_ = 0;
        if (threads_.empty() && slots_.empty()) {
            active_job_.reset();
            quarantined_job_.reset();
            poisoned_.store(false, std::memory_order_release);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto & t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
        slots_.clear();
        worker_count_.store(0u, std::memory_order_release);
        slot_count_.store(0u, std::memory_order_release);
        active_job_.reset();
        quarantined_job_.reset();
        stop_.store(false, std::memory_order_release);
        poisoned_.store(false, std::memory_order_release);
    }

private:
    static constexpr uint8_t kSlotIdle      = 0u;
    static constexpr uint8_t kSlotPending   = 1u;
    static constexpr uint8_t kSlotRunning   = 2u;
    static constexpr uint8_t kSlotCancelled = 3u;
    static constexpr uint8_t kSlotDone      = 4u;

    struct EscalationConfig {
        EscalationPolicy policy = EscalationPolicy::LogAndWait;
        EscalationHook   hook;
    };

    struct RankJob {
        std::function<void(int)> fn;
        std::exception_ptr       first_err;
        std::mutex               err_mu;
    };

#if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t>    req_gen{0u};
        std::atomic<uint64_t>    ack_gen{0u};
        std::atomic<uint8_t>     exec_state{kSlotIdle};
        std::shared_ptr<RankJob> job;
        std::mutex               err_mu;
        std::exception_ptr       infra_err;
        uint64_t                 infra_err_gen{0u};
    };
#if defined(_MSC_VER)
#    pragma warning(pop)
#endif
    static_assert(alignof(WorkerSlot) == 64, "WorkerSlot must remain 64-byte cache-line aligned");

    void arm_supervisor(uint64_t gen, uint64_t wd_ms) {
        {
            std::lock_guard<std::mutex> slk(sup_mu_);
            if (test_fail_sup_spawn_.exchange(false, std::memory_order_acq_rel)) {
                throw std::runtime_error("TpRankWorkerPool: injected supervisor spawn failure");
            }
            if (!sup_thread_.joinable()) {
                sup_stop_   = false;
                sup_thread_ = std::thread([this]() noexcept { supervisor_loop(); });
            }
            sup_active_   = true;
            sup_gen_      = gen;
            sup_wd_ms_    = wd_ms;
            sup_fired_    = false;
            sup_deadline_ = maya::exec::tp_pool_safe_deadline(std::chrono::steady_clock::now(), wd_ms);
        }
        sup_cv_.notify_one();
    }

    void disarm_supervisor() noexcept {
        {
            std::lock_guard<std::mutex> slk(sup_mu_);
            sup_active_ = false;
        }
        sup_cv_.notify_one();
    }

    bool supervisor_fired() const noexcept {
        std::lock_guard<std::mutex> slk(sup_mu_);
        return sup_fired_;
    }

    void stop_supervisor() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> slk(sup_mu_);
            sup_stop_   = true;
            sup_active_ = false;
            to_join     = std::move(sup_thread_);
        }
        sup_cv_.notify_all();
        if (to_join.joinable()) to_join.join();
    }

    void fire_escalation_unlocked(uint64_t gen, uint64_t wd_ms) noexcept {
        // A01: Single-fire per generation + noexcept shared_ptr copy (zero throwing std::function copy!).
        uint64_t prev = last_fired_gen_.load(std::memory_order_acquire);
        while (prev != gen) {
            if (last_fired_gen_.compare_exchange_weak(prev, gen, std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                break;
            }
        }
        if (prev == gen) return;
        escalation_count_.fetch_add(1u, std::memory_order_acq_rel);
        std::shared_ptr<const EscalationConfig> cfg;
        {
            std::lock_guard<std::mutex> clk(cfg_mu_);
            cfg = escalation_cfg_;
        }
        const EscalationPolicy pol = cfg ? cfg->policy : EscalationPolicy::LogAndWait;
        if (pol == EscalationPolicy::Terminate) {
            std::fprintf(stderr,
                         "TpRankWorkerPool: watchdog escalated (gen=%llu, timeout=%llu ms); terminating\n",
                         static_cast<unsigned long long>(gen), static_cast<unsigned long long>(wd_ms));
            std::fflush(stderr);
            std::abort();
        }
        if (pol == EscalationPolicy::InvokeHookAndWait && cfg && cfg->hook) {
            try {
                cfg->hook(gen, wd_ms);
            } catch (...) {
            }
            return;
        }
        std::fprintf(stderr,
                     "TpRankWorkerPool: watchdog escalated (gen=%llu, timeout=%llu ms); keeping storage pinned\n",
                     static_cast<unsigned long long>(gen), static_cast<unsigned long long>(wd_ms));
    }

    void supervisor_loop() noexcept {
        std::unique_lock<std::mutex> slk(sup_mu_);
        for (;;) {
            if (sup_stop_) return;
            if (!sup_active_ || sup_fired_) {
                sup_cv_.wait(slk, [this]() { return sup_stop_ || (sup_active_ && !sup_fired_); });
                continue;
            }
            const auto dl = sup_deadline_;
            if (dl == std::chrono::steady_clock::time_point::max()) {
                sup_cv_.wait(slk, [this]() { return sup_stop_ || !sup_active_ || sup_fired_; });
                continue;
            }
            if (sup_cv_.wait_until(slk, dl, [this]() { return sup_stop_ || !sup_active_ || sup_fired_; })) {
                continue;
            }
            if (sup_active_ && !sup_fired_ && std::chrono::steady_clock::now() >= sup_deadline_) {
                sup_fired_           = true;
                const uint64_t gen   = sup_gen_;
                const uint64_t wd_ms = sup_wd_ms_;
                slk.unlock();
                fire_escalation_unlocked(gen, wd_ms);
                slk.lock();
            }
        }
    }

    bool                                     ready_                = false;
    int                                      n_ranks_              = 0;
    uint64_t                                 dispatch_gen_         = 0u;
    uint64_t                                 active_gen_           = 0u;
    std::chrono::steady_clock::time_point    active_start_{};
    std::atomic<int64_t>                     watchdog_override_ms_{-1};
    int                                      test_fail_spawn_at_   = -1;
    int                                      test_fail_bind_at_    = -1;
    std::atomic<bool>                        test_fail_sup_spawn_{false};
    std::atomic<int>                         test_spin_iters_{20000};
    std::atomic<size_t>                      worker_count_{0u};
    std::atomic<size_t>                      slot_count_{0u};
    std::vector<std::unique_ptr<WorkerSlot>> slots_;
    std::vector<std::thread>                 threads_;
    std::shared_ptr<RankJob>                 active_job_;
    std::shared_ptr<RankJob>                 quarantined_job_;
    mutable std::mutex                       cfg_mu_;
    std::mutex                               mu_;
    std::condition_variable                  cv_;
    std::shared_ptr<const EscalationConfig>  escalation_cfg_{std::make_shared<const EscalationConfig>()};
    std::atomic<uint64_t>                    last_fired_gen_{0u};
    std::atomic<uint64_t>                    escalation_count_{0u};
    mutable std::mutex                       sup_mu_;
    std::condition_variable                  sup_cv_;
    std::thread                              sup_thread_;
    bool                                     sup_stop_             = false;
    bool                                     sup_active_           = false;
    bool                                     sup_fired_            = false;
    uint64_t                                 sup_gen_              = 0u;
    uint64_t                                 sup_wd_ms_            = 0u;
    std::chrono::steady_clock::time_point    sup_deadline_{};
    std::function<void(int)>                 test_pre_sleep_hook_;
    std::function<void(int)>                 test_wait_lock_hook_;
    std::function<void(int, uint64_t)>       test_pause_hook_;
    std::function<void(int, uint64_t)>       test_running_pause_hook_;
    std::atomic<bool>                        stop_{false};
    std::atomic<bool>                        poisoned_{false};
};

// B03 / A05 / R32 / R36 / R42: Pre-allocated intrusive quarantine nodes so cleanup inside noexcept never allocates,
// preserves exact original deallocators, and tracks ALL unretired internal/external/device-wide completion proofs!
struct TpQuarantinedResources {
    struct NumaHostAlloc {
        int    dev        = -1;
        void * ptr        = nullptr;
        bool   registered = false;
    };
    struct WatchEvent {
        int         dev            = -1;
        q4g_event_t ev             = nullptr;
        uintptr_t   src_stream_key = 0u;  // key only (never dereferenced) for deterministic EMU delay tests
    };
    std::vector<std::pair<int, void *>>           dev_ptrs;
    std::vector<void *>                           host_ptrs;
    std::vector<NumaHostAlloc>                    numa_host_ptrs;
    std::vector<std::pair<int, q4g_stream_t>>     streams;
    std::vector<std::pair<int, q4g_event_t>>      events;
    std::vector<std::pair<int, q4g_graph_exec_t>> graph_execs;
    std::vector<std::pair<int, q4g_stream_t>>     watch_streams;      // internal/probe streams checked before reclaim
    std::vector<WatchEvent>                       watch_events;       // R42: external-stream proof events
    std::vector<int>                              watch_devices_wide; // R42/R32: devices requiring device-wide proof
    bool                                          unrecoverable_hold = false;
    TpQuarantinedResources *                      next               = nullptr;
};

}  // namespace maya::tp::detail

namespace {

using namespace maya::tp::detail;

enum class TpProbeWaitStatus : uint8_t {
    Completed  = 0,
    TimedOut   = 1,
    FatalError = 2,
};

std::atomic<bool>        g_tp_test_fail_host_map_probe{false};
std::atomic<bool>        g_tp_test_fail_probe_setup_alloc{false};
std::atomic<int>         g_tp_test_fail_probe_wait_mode{0};
std::atomic<bool>        g_tp_test_fail_reclaim_free_once{false};
std::atomic<bool>        g_tp_test_fail_reclaim_stream_once{false};
std::atomic<bool>        g_tp_test_fail_probe_cas_arb{false};
std::atomic<bool>        g_tp_test_fail_probe_cas_start_timeout{false};
std::atomic<bool>        g_tp_test_fail_probe_live_vis{false};
std::atomic<bool>        g_tp_test_force_unsupported_atomic_link{false};
std::atomic<uint64_t>    g_tp_test_atomic_probe_launches{0u};
std::mutex               g_tp_delayed_ext_mu;
std::set<uintptr_t>      g_tp_delayed_ext_streams;
std::mutex               g_tp_quarantine_mu;
TpQuarantinedResources * g_tp_quarantine_head = nullptr;
std::atomic<uint64_t>    g_tp_quarantine_count{0};

bool q4g_tp_is_ext_stream_delayed(q4g_stream_t s) noexcept {
    if (s == nullptr) return false;
    try {
        std::lock_guard<std::mutex> lk(g_tp_delayed_ext_mu);
        return g_tp_delayed_ext_streams.find(reinterpret_cast<uintptr_t>(s)) != g_tp_delayed_ext_streams.end();
    } catch (...) {
        return true;
    }
}

bool q4g_tp_any_ext_stream_delayed() noexcept {
    try {
        std::lock_guard<std::mutex> lk(g_tp_delayed_ext_mu);
        return !g_tp_delayed_ext_streams.empty();
    } catch (...) {
        return true;
    }
}

void q4g_tp_set_ext_stream_delayed(q4g_stream_t s, bool hold) {
    if (s == nullptr) return;
    std::lock_guard<std::mutex> lk(g_tp_delayed_ext_mu);
    const uintptr_t k = reinterpret_cast<uintptr_t>(s);
    if (hold) {
        g_tp_delayed_ext_streams.insert(k);
    } else {
        g_tp_delayed_ext_streams.erase(k);
    }
}

// Resolve bounded P2P probe/canary timeout (ms) strictly so malformed strings never coerce to 0.
[[maybe_unused]] uint64_t q4g_tp_p2p_probe_timeout_ms() {
    return q4g_tp_parse_u64_strict(std::getenv("MAYA_TP_P2P_PROBE_TIMEOUT_MS"), 2000ull, /*allow_zero=*/false,
                                   60000ull);
}

void q4g_tp_quarantine_push_node(TpQuarantinedResources * node) noexcept {
    if (node == nullptr) return;
    std::lock_guard<std::mutex> lk(g_tp_quarantine_mu);
    node->next           = g_tp_quarantine_head;
    g_tp_quarantine_head = node;
    g_tp_quarantine_count.fetch_add(1u, std::memory_order_release);
}

// N09: Local RAII guards for native graph handles so std::bad_alloc never leaks handles.
struct TpGraphGuard {
    int         dev = -1;
    q4g_graph_t g   = nullptr;
    ~TpGraphGuard() noexcept {
        if (g != nullptr) {
            if (dev >= 0) (void) Q4G(SetDevice)(dev);
            (void) Q4G(GraphDestroy)(g);
            g = nullptr;
        }
    }
};

struct TpGraphExecGuard {
    int              dev = -1;
    q4g_graph_exec_t x   = nullptr;
    ~TpGraphExecGuard() noexcept {
        if (x != nullptr) {
            if (dev >= 0) (void) Q4G(SetDevice)(dev);
            (void) Q4G(GraphExecDestroy)(x);
            x = nullptr;
        }
    }
    q4g_graph_exec_t release() noexcept {
        q4g_graph_exec_t out = x;
        x                    = nullptr;
        return out;
    }
};

bool q4g_tp_is_peer_cap_error(q4g_error_t e) noexcept {
#if !defined(Q4_GPU_EMU)
    if (e == Q4G(ErrorPeerAccessUnsupported) || e == Q4G(ErrorNotSupported)) {
        return true;
    }
#endif
    if (e == Q4G(ErrorPeerAccessNotEnabled) || e == Q4G(ErrorPeerAccessAlreadyEnabled) ||
        e == Q4G(ErrorInvalidValue)) {
        return true;
    }
    return false;
}

// Live directed P2P capability probe (W2 / #1772 / N7 / B02 / B03 / B04 / N03 / R38):
// Oriented uniformly as (exec_dev, remote_dev): exec_dev executes:
//   1. Kernel read (remote -> exec)
//   2. Kernel write (exec -> remote)
//   3a. MemcpyPeerAsync push (exec -> remote on exec stream)
//   3b. MemcpyPeerAsync pull (remote -> exec on exec stream)
//   3c. MemcpyAsync(D2D) pull (remote -> exec on exec stream)
//   4. System-ordered release/acquire signal + 32-bit winner CAS + 64-bit 2PC CAS + host-mapped
//      payload-before-ready visibility (fail closed on missing host map or failed check!).
// Enforces a single bounded deadline with typed outcomes through cleanup and RAII-guarded quarantine node.
bool q4g_tp_probe_p2p_capabilities(int exec_dev, int remote_dev, q4g_peer_edge_caps & caps, bool * out_unretired = nullptr) {
    constexpr size_t kN        = 256u;
    constexpr size_t kPatBytes = kN * sizeof(uint16_t);
    constexpr size_t kF32Bytes = kN * sizeof(float);
    constexpr size_t kObsBytes = 4u * sizeof(uint64_t);
    constexpr size_t kHostRecB = 10u * sizeof(uint32_t);
    constexpr size_t kArbSlotB = (size_t) kProbeCasArbRounds * sizeof(uint64_t);
    constexpr size_t kArbWonB  = (size_t) kProbeCasArbRounds * sizeof(uint32_t);

    uint16_t *   h_pat        = nullptr;
    uint16_t *   h_pat_pull   = nullptr;
    uint16_t *   h_pat_d2d    = nullptr;
    float *      h_ref        = nullptr;
    float *      h_out        = nullptr;
    uint16_t *   h_wback      = nullptr;
    uint16_t *   h_copy_back  = nullptr;
    uint16_t *   h_pull_back  = nullptr;
    uint16_t *   h_d2d_back   = nullptr;
    uint64_t *   h_obs        = nullptr;
    uint32_t *   h_fault_chk  = nullptr;
    uint32_t *   d_fault_chk  = nullptr;
    uint32_t *   h_arb_won0   = nullptr;
    uint32_t *   h_arb_won1   = nullptr;
    uint64_t *   h_arb_obs0   = nullptr;
    uint64_t *   h_arb_obs1   = nullptr;
    uint64_t *   h_arb_final  = nullptr;
    uint32_t *   h_arb_ok0    = nullptr;
    uint32_t *   h_arb_ok1    = nullptr;

    uint16_t *   d_b_src      = nullptr;
    uint16_t *   d_b_wdst     = nullptr;
    uint16_t *   d_b_cpdst    = nullptr;
    uint16_t *   d_b_pullsrc  = nullptr;
    uint16_t *   d_b_d2dsrc   = nullptr;
    uint64_t *   d_b_sig      = nullptr;  // [0]=payload, [1]=flag
    uint32_t *   d_b_cas      = nullptr;  // [0]=system-scope 32-bit winner CAS word
    uint64_t *   d_b_cas64    = nullptr;  // [0]=system-scope 64-bit 2PC decision CAS word
    uint64_t *   d_b_obs      = nullptr;  // [0]=observed_ok, [1]=payload, [2]=cas32, [3]=cas64
    uint64_t *   d_b_arb      = nullptr;  // [kProbeCasArbRounds] competing two-device CAS slots
    uint32_t *   d_b_arb_go   = nullptr;  // [1] competing two-device atomic arrival counter
    uint32_t *   d_b_arb_won1 = nullptr;
    uint64_t *   d_b_arb_obs1 = nullptr;
    uint32_t *   d_b_arb_ok1  = nullptr;
    float *      d_a_in       = nullptr;
    float *      d_a_dst      = nullptr;
    uint16_t *   d_a_cpsrc    = nullptr;
    uint16_t *   d_a_pulldst  = nullptr;
    uint16_t *   d_a_d2ddst   = nullptr;
    uint32_t *   d_a_arb_won0 = nullptr;
    uint64_t *   d_a_arb_obs0 = nullptr;
    uint32_t *   d_a_arb_ok0  = nullptr;
    q4g_stream_t s_a          = nullptr;
    q4g_stream_t s_b          = nullptr;
    q4g_event_t  ev_a         = nullptr;
    q4g_event_t  ev_b         = nullptr;
    bool         timed_out    = false;
    bool         fatal_err    = false;
    bool         drained_ok   = true;

    // R38: Hold pre-allocated quarantine node in std::unique_ptr throughout setup; release ONLY on list push!
    std::unique_ptr<TpQuarantinedResources> qnode(new TpQuarantinedResources{});
    qnode->dev_ptrs.reserve(28u);
    qnode->host_ptrs.reserve(24u);
    qnode->streams.reserve(2u);
    qnode->events.reserve(2u);
    qnode->watch_streams.reserve(2u);
    qnode->watch_devices_wide.reserve(2u);
    if (g_tp_test_fail_probe_setup_alloc.exchange(false, std::memory_order_acq_rel)) {
        throw std::bad_alloc();
    }

    const int  fail_wait_mode = g_tp_test_fail_probe_wait_mode.load(std::memory_order_acquire);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(q4g_tp_p2p_probe_timeout_ms());
    auto wait_ev_until = [&](int dev, q4g_stream_t s, q4g_event_t ev) noexcept -> TpProbeWaitStatus {
        (void) s;
        if (fail_wait_mode == 1) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        if (fail_wait_mode == 2) {
            timed_out = true;
            return TpProbeWaitStatus::TimedOut;
        }
#if defined(Q4_GPU_EMU)
        (void) dev;
        (void) ev;
        (void) deadline;
        if (Q4G(StreamSynchronize)(s) != Q4G(Success)) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        return TpProbeWaitStatus::Completed;
#else
        if (Q4G(SetDevice)(dev) != Q4G(Success)) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        for (;;) {
            const q4g_error_t q = Q4G(EventQuery)(ev);
            if (q == Q4G(Success)) return TpProbeWaitStatus::Completed;
            if (q != Q4G(ErrorNotReady)) {
                fatal_err = true;
                return TpProbeWaitStatus::FatalError;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                return TpProbeWaitStatus::TimedOut;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
#endif
    };

    auto drain_bounded = [&](int dev, q4g_stream_t s, q4g_event_t ev) noexcept -> TpProbeWaitStatus {
        if (s == nullptr) return TpProbeWaitStatus::Completed;
        if (fail_wait_mode == 1) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        if (fail_wait_mode == 2) {
            timed_out = true;
            return TpProbeWaitStatus::TimedOut;
        }
#if defined(Q4_GPU_EMU)
        (void) ev;
        if (Q4G(SetDevice)(dev) != Q4G(Success)) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        if (Q4G(StreamSynchronize)(s) != Q4G(Success)) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        return TpProbeWaitStatus::Completed;
#else
        if (Q4G(SetDevice)(dev) != Q4G(Success)) {
            fatal_err = true;
            return TpProbeWaitStatus::FatalError;
        }
        if (ev != nullptr && Q4G(EventRecord)(ev, s) == Q4G(Success)) {
            return wait_ev_until(dev, s, ev);
        }
        for (;;) {
            const q4g_error_t sq = Q4G(StreamQuery)(s);
            if (sq == Q4G(Success)) return TpProbeWaitStatus::Completed;
            if (sq != Q4G(ErrorNotReady)) {
                fatal_err = true;
                return TpProbeWaitStatus::FatalError;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                return TpProbeWaitStatus::TimedOut;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
#endif
    };

    auto cleanup = [&]() noexcept {
        if (!timed_out && !fatal_err) {
            if (drain_bounded(exec_dev, s_a, ev_a) != TpProbeWaitStatus::Completed) drained_ok = false;
            if (drain_bounded(remote_dev, s_b, ev_b) != TpProbeWaitStatus::Completed) drained_ok = false;
        } else {
            drained_ok = false;
        }
        if (timed_out || fatal_err || !drained_ok) {
            if (out_unretired != nullptr) *out_unretired = true;
            if (qnode != nullptr) {
                if (d_a_dst)      qnode->dev_ptrs.push_back({ exec_dev, d_a_dst });
                if (d_a_in)       qnode->dev_ptrs.push_back({ exec_dev, d_a_in });
                if (d_a_cpsrc)    qnode->dev_ptrs.push_back({ exec_dev, d_a_cpsrc });
                if (d_a_pulldst)  qnode->dev_ptrs.push_back({ exec_dev, d_a_pulldst });
                if (d_a_d2ddst)   qnode->dev_ptrs.push_back({ exec_dev, d_a_d2ddst });
                if (d_a_arb_won0) qnode->dev_ptrs.push_back({ exec_dev, d_a_arb_won0 });
                if (d_a_arb_obs0) qnode->dev_ptrs.push_back({ exec_dev, d_a_arb_obs0 });
                if (d_a_arb_ok0)  qnode->dev_ptrs.push_back({ exec_dev, d_a_arb_ok0 });
                if (d_b_src)      qnode->dev_ptrs.push_back({ remote_dev, d_b_src });
                if (d_b_wdst)     qnode->dev_ptrs.push_back({ remote_dev, d_b_wdst });
                if (d_b_cpdst)    qnode->dev_ptrs.push_back({ remote_dev, d_b_cpdst });
                if (d_b_pullsrc)  qnode->dev_ptrs.push_back({ remote_dev, d_b_pullsrc });
                if (d_b_d2dsrc)   qnode->dev_ptrs.push_back({ remote_dev, d_b_d2dsrc });
                if (d_b_sig)      qnode->dev_ptrs.push_back({ remote_dev, d_b_sig });
                if (d_b_cas)      qnode->dev_ptrs.push_back({ remote_dev, d_b_cas });
                if (d_b_cas64)    qnode->dev_ptrs.push_back({ remote_dev, d_b_cas64 });
                if (d_b_obs)      qnode->dev_ptrs.push_back({ remote_dev, d_b_obs });
                if (d_b_arb)      qnode->dev_ptrs.push_back({ remote_dev, d_b_arb });
                if (d_b_arb_go)   qnode->dev_ptrs.push_back({ remote_dev, d_b_arb_go });
                if (d_b_arb_won1) qnode->dev_ptrs.push_back({ remote_dev, d_b_arb_won1 });
                if (d_b_arb_obs1) qnode->dev_ptrs.push_back({ remote_dev, d_b_arb_obs1 });
                if (d_b_arb_ok1)  qnode->dev_ptrs.push_back({ remote_dev, d_b_arb_ok1 });
                if (h_pat)        qnode->host_ptrs.push_back(h_pat);
                if (h_pat_pull)   qnode->host_ptrs.push_back(h_pat_pull);
                if (h_pat_d2d)    qnode->host_ptrs.push_back(h_pat_d2d);
                if (h_ref)        qnode->host_ptrs.push_back(h_ref);
                if (h_out)        qnode->host_ptrs.push_back(h_out);
                if (h_wback)      qnode->host_ptrs.push_back(h_wback);
                if (h_copy_back)  qnode->host_ptrs.push_back(h_copy_back);
                if (h_pull_back)  qnode->host_ptrs.push_back(h_pull_back);
                if (h_d2d_back)   qnode->host_ptrs.push_back(h_d2d_back);
                if (h_obs)        qnode->host_ptrs.push_back(h_obs);
                if (h_fault_chk)  qnode->host_ptrs.push_back(h_fault_chk);
                if (h_arb_won0)   qnode->host_ptrs.push_back(h_arb_won0);
                if (h_arb_won1)   qnode->host_ptrs.push_back(h_arb_won1);
                if (h_arb_obs0)   qnode->host_ptrs.push_back(h_arb_obs0);
                if (h_arb_obs1)   qnode->host_ptrs.push_back(h_arb_obs1);
                if (h_arb_final)  qnode->host_ptrs.push_back(h_arb_final);
                if (h_arb_ok0)    qnode->host_ptrs.push_back(h_arb_ok0);
                if (h_arb_ok1)    qnode->host_ptrs.push_back(h_arb_ok1);
                if (s_a)  { qnode->streams.push_back({ exec_dev, s_a }); qnode->watch_streams.push_back({ exec_dev, s_a }); }
                if (s_b)  { qnode->streams.push_back({ remote_dev, s_b }); qnode->watch_streams.push_back({ remote_dev, s_b }); }
                if (ev_a) qnode->events.push_back({ exec_dev, ev_a });
                if (ev_b) qnode->events.push_back({ remote_dev, ev_b });
                q4g_tp_quarantine_push_node(qnode.release());
            }
            (void) Q4G(GetLastError)();
            return;
        }
        // B03: Check EVERY normal probe cleanup free/destroy; retain any failed component in qnode!
        bool any_free_fail = false;
        auto checked_ev = [&](int dev, q4g_event_t & ev) noexcept {
            if (ev == nullptr) return;
            if (Q4G(SetDevice)(dev) == Q4G(Success) && Q4G(EventDestroy)(ev) == Q4G(Success)) {
                ev = nullptr;
            } else {
                any_free_fail = true;
                if (qnode != nullptr && qnode->events.size() < qnode->events.capacity()) {
                    qnode->events.push_back({ dev, ev });
                }
                ev = nullptr;
            }
        };
        auto checked_st = [&](int dev, q4g_stream_t & st) noexcept {
            if (st == nullptr) return;
            if (Q4G(SetDevice)(dev) == Q4G(Success) && Q4G(StreamDestroy)(st) == Q4G(Success)) {
                st = nullptr;
            } else {
                any_free_fail = true;
                if (qnode != nullptr && qnode->streams.size() < qnode->streams.capacity()) {
                    qnode->streams.push_back({ dev, st });
                }
                if (qnode != nullptr && qnode->watch_streams.size() < qnode->watch_streams.capacity()) {
                    qnode->watch_streams.push_back({ dev, st });
                }
                st = nullptr;
            }
        };
        auto checked_dev = [&](int dev, auto *& ptr) noexcept {
            if (ptr == nullptr) return;
            if (Q4G(SetDevice)(dev) == Q4G(Success) && Q4G(Free)(ptr) == Q4G(Success)) {
                ptr = nullptr;
            } else {
                any_free_fail = true;
                if (qnode != nullptr && qnode->dev_ptrs.size() < qnode->dev_ptrs.capacity()) {
                    qnode->dev_ptrs.push_back({ dev, static_cast<void *>(ptr) });
                }
                ptr = nullptr;
            }
        };
        auto checked_host = [&](auto *& ptr) noexcept {
            if (ptr == nullptr) return;
            if (q4g_free_host(ptr) == Q4G(Success)) {
                ptr = nullptr;
            } else {
                any_free_fail = true;
                if (qnode != nullptr && qnode->host_ptrs.size() < qnode->host_ptrs.capacity()) {
                    qnode->host_ptrs.push_back(static_cast<void *>(ptr));
                }
                ptr = nullptr;
            }
        };
        checked_ev(exec_dev, ev_a);
        checked_ev(remote_dev, ev_b);
        checked_st(exec_dev, s_a);
        checked_st(remote_dev, s_b);
        checked_dev(exec_dev, d_a_dst);
        checked_dev(exec_dev, d_a_in);
        checked_dev(exec_dev, d_a_cpsrc);
        checked_dev(exec_dev, d_a_pulldst);
        checked_dev(exec_dev, d_a_d2ddst);
        checked_dev(exec_dev, d_a_arb_won0);
        checked_dev(exec_dev, d_a_arb_obs0);
        checked_dev(exec_dev, d_a_arb_ok0);
        checked_dev(remote_dev, d_b_src);
        checked_dev(remote_dev, d_b_wdst);
        checked_dev(remote_dev, d_b_cpdst);
        checked_dev(remote_dev, d_b_pullsrc);
        checked_dev(remote_dev, d_b_d2dsrc);
        checked_dev(remote_dev, d_b_sig);
        checked_dev(remote_dev, d_b_cas);
        checked_dev(remote_dev, d_b_cas64);
        checked_dev(remote_dev, d_b_obs);
        checked_dev(remote_dev, d_b_arb);
        checked_dev(remote_dev, d_b_arb_go);
        checked_dev(remote_dev, d_b_arb_won1);
        checked_dev(remote_dev, d_b_arb_obs1);
        checked_dev(remote_dev, d_b_arb_ok1);
        checked_host(h_pat);
        checked_host(h_pat_pull);
        checked_host(h_pat_d2d);
        checked_host(h_ref);
        checked_host(h_out);
        checked_host(h_wback);
        checked_host(h_copy_back);
        checked_host(h_pull_back);
        checked_host(h_d2d_back);
        checked_host(h_obs);
        checked_host(h_fault_chk);
        checked_host(h_arb_won0);
        checked_host(h_arb_won1);
        checked_host(h_arb_obs0);
        checked_host(h_arb_obs1);
        checked_host(h_arb_final);
        checked_host(h_arb_ok0);
        checked_host(h_arb_ok1);
        if (any_free_fail && qnode != nullptr) {
            if (qnode->watch_devices_wide.size() < qnode->watch_devices_wide.capacity()) {
                qnode->watch_devices_wide.push_back(exec_dev);
            }
            if (qnode->watch_devices_wide.size() < qnode->watch_devices_wide.capacity()) {
                qnode->watch_devices_wide.push_back(remote_dev);
            }
            q4g_tp_quarantine_push_node(qnode.release());
        } else {
            qnode.reset();
        }
        (void) Q4G(GetLastError)();
    };

    try {
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_pat), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_pat_pull), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_pat_d2d), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_ref), kF32Bytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_out), kF32Bytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_wback), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_copy_back), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_pull_back), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_d2d_back), kPatBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_obs), kObsBytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_won0), kArbWonB));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_won1), kArbWonB));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_obs0), kArbSlotB));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_obs1), kArbSlotB));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_final), kArbSlotB));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_ok0), sizeof(uint32_t)));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_arb_ok1), sizeof(uint32_t)));
        std::memset(h_arb_won0, 0, kArbWonB);
        std::memset(h_arb_won1, 0, kArbWonB);
        std::memset(h_arb_obs0, 0, kArbSlotB);
        std::memset(h_arb_obs1, 0, kArbSlotB);
        std::memset(h_arb_final, 0, kArbSlotB);
        *h_arb_ok0 = 0u;
        *h_arb_ok1 = 0u;
        // B04: Check platform host-map capability AND native P2P atomic link capability independently!
        bool platform_map_cap_ok   = true;
        bool native_atomic_link_ok = true;
#if !defined(Q4_GPU_EMU)
        {
            q4g_device_prop_t pr{};
            if (Q4G(GetDeviceProperties)(&pr, exec_dev) != Q4G(Success) || pr.canMapHostMemory == 0) {
                (void) Q4G(GetLastError)();
                platform_map_cap_ok = false;
            }
        }
#    if defined(Q4_GPU_CUDA)
        {
            int native_atom = 0;
            if (cudaDeviceGetP2PAttribute(&native_atom, cudaDevP2PAttrNativeAtomicSupported, exec_dev, remote_dev) !=
                    cudaSuccess ||
                native_atom == 0) {
                (void) cudaGetLastError();
                native_atomic_link_ok = false;
            }
        }
#    elif defined(Q4_GPU_HIP)
        {
            int native_atom = 0;
            if (hipDeviceGetP2PAttribute(&native_atom, hipDevP2PAttrNativeAtomicSupported, exec_dev, remote_dev) !=
                    hipSuccess ||
                native_atom == 0) {
                (void) hipGetLastError();
                native_atomic_link_ok = false;
            }
        }
#    endif
#endif
        if (g_tp_test_force_unsupported_atomic_link.load(std::memory_order_acquire)) {
            native_atomic_link_ok = false;
        }
        if (platform_map_cap_ok && !g_tp_test_fail_host_map_probe.load(std::memory_order_acquire)) {
            void * hf_raw = nullptr;
            if (q4g_malloc_host_mapped(&hf_raw, kHostRecB) == Q4G(Success) && hf_raw != nullptr) {
                h_fault_chk = static_cast<uint32_t *>(hf_raw);
                std::memset(h_fault_chk, 0, kHostRecB);
                q4g_tp_host_store_rel_u32(&h_fault_chk[0], 0u);
                q4g_tp_host_store_rel_u32(&h_fault_chk[8], 0u);
                q4g_tp_host_store_rel_u32(&h_fault_chk[9], 0u);
                void * dp = nullptr;
                Q4G_CHECK(Q4G(SetDevice)(exec_dev));
                if (q4g_host_device_ptr(&dp, h_fault_chk) == Q4G(Success) && dp != nullptr) {
                    d_fault_chk = static_cast<uint32_t *>(dp);
                } else {
                    (void) Q4G(GetLastError)();
                }
            } else {
                (void) Q4G(GetLastError)();
            }
        }
        // N03: Distinct non-aliasing payloads for push, pull, and D2D-pull probes.
        for (size_t i = 0; i < kN; ++i) {
            const float v_push = 1.0f + 0.125f * (float) (i & 31u) + 0.03125f * (float) ((exec_dev + 1) & 7);
            const float v_pull = -2.25f - 0.125f * (float) ((i + 7u) & 31u) - 0.0625f * (float) ((remote_dev + 2) & 7);
            const float v_d2d  = 5.5f + 0.25f * (float) ((i + 13u) & 31u) + 0.03125f * (float) ((exec_dev + remote_dev + 3) & 7);
            h_pat[i]       = q4::fp32_to_bf16(v_push);
            h_pat_pull[i]  = q4::fp32_to_bf16(v_pull);
            h_pat_d2d[i]   = q4::fp32_to_bf16(v_d2d);
            h_ref[i]       = q4::bf16_to_fp32(h_pat[i]);
            h_out[i]       = 0.0f;
            h_wback[i]     = 0u;
            h_copy_back[i] = 0u;
            h_pull_back[i] = 0u;
            h_d2d_back[i]  = 0u;
        }
        for (int k = 0; k < 4; ++k) h_obs[k] = 0ull;

        Q4G_CHECK(Q4G(SetDevice)(remote_dev));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&s_b, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(EventCreateWithFlags)(&ev_b, Q4G(EventDisableTiming)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_src), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_wdst), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_cpdst), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_pullsrc), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_d2dsrc), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_sig), 2u * sizeof(uint64_t)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_cas), sizeof(uint32_t)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_cas64), sizeof(uint64_t)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_obs), kObsBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_arb), kArbSlotB));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_arb_go), sizeof(uint32_t)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_arb_won1), kArbWonB));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_arb_obs1), kArbSlotB));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_b_arb_ok1), sizeof(uint32_t)));
        Q4G_CHECK(Q4G(MemcpyAsync)(d_b_src, h_pat, kPatBytes, Q4G(MemcpyHostToDevice), s_b));
        Q4G_CHECK(Q4G(MemcpyAsync)(d_b_pullsrc, h_pat_pull, kPatBytes, Q4G(MemcpyHostToDevice), s_b));
        Q4G_CHECK(Q4G(MemcpyAsync)(d_b_d2dsrc, h_pat_d2d, kPatBytes, Q4G(MemcpyHostToDevice), s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_wdst, 0, kPatBytes, s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_cpdst, 0, kPatBytes, s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_sig, 0, 2u * sizeof(uint64_t), s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_cas, 0, sizeof(uint32_t), s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_cas64, 0, sizeof(uint64_t), s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_obs, 0, kObsBytes, s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_arb, 0, kArbSlotB, s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_arb_go, 0, sizeof(uint32_t), s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_arb_won1, 0, kArbWonB, s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_arb_obs1, 0, kArbSlotB, s_b));
        Q4G_CHECK(Q4G(MemsetAsync)(d_b_arb_ok1, 0, sizeof(uint32_t), s_b));
        Q4G_CHECK(Q4G(EventRecord)(ev_b, s_b));
        if (wait_ev_until(remote_dev, s_b, ev_b) != TpProbeWaitStatus::Completed) {
            cleanup();
            if (fatal_err) throw std::runtime_error("q4g_tp_probe_p2p_capabilities: fatal wait error on remote setup");
            return false;
        }

        Q4G_CHECK(Q4G(SetDevice)(exec_dev));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&s_a, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(EventCreateWithFlags)(&ev_a, Q4G(EventDisableTiming)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_dst), kF32Bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_in), kF32Bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_cpsrc), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_pulldst), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_d2ddst), kPatBytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_arb_won0), kArbWonB));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_arb_obs0), kArbSlotB));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_a_arb_ok0), sizeof(uint32_t)));
        Q4G_CHECK(Q4G(MemsetAsync)(d_a_dst, 0, kF32Bytes, s_a));
        Q4G_CHECK(Q4G(MemsetAsync)(d_a_pulldst, 0, kPatBytes, s_a));
        Q4G_CHECK(Q4G(MemsetAsync)(d_a_d2ddst, 0, kPatBytes, s_a));
        Q4G_CHECK(Q4G(MemsetAsync)(d_a_arb_won0, 0, kArbWonB, s_a));
        Q4G_CHECK(Q4G(MemsetAsync)(d_a_arb_obs0, 0, kArbSlotB, s_a));
        Q4G_CHECK(Q4G(MemsetAsync)(d_a_arb_ok0, 0, sizeof(uint32_t), s_a));
        Q4G_CHECK(Q4G(MemcpyAsync)(d_a_in, h_ref, kF32Bytes, Q4G(MemcpyHostToDevice), s_a));
        Q4G_CHECK(Q4G(MemcpyAsync)(d_a_cpsrc, h_pat, kPatBytes, Q4G(MemcpyHostToDevice), s_a));

        const auto t_start = std::chrono::steady_clock::now();

        // 1. Kernel read from remote_dev -> exec_dev
        const uint16_t * srcs[1] = { d_b_src };
        launch_reduce_bf16(s_a, d_a_dst, nullptr, srcs, 1, kN);
        Q4G_CHECK(Q4G(MemcpyAsync)(h_out, d_a_dst, kF32Bytes, Q4G(MemcpyDeviceToHost), s_a));

        // 2. Kernel write from exec_dev -> remote_dev
        uint16_t * wdsts[1] = { d_b_wdst };
        launch_pack_push_bf16(s_a, wdsts, d_a_in, 1, kN);

        // 3a. Independent MemcpyPeerAsync PUSH verification: exec_dev -> remote_dev on exec_dev stream (N03).
        bool copy_push_submit_ok = !q4g_peer_is_force_copy_fail(exec_dev, remote_dev);
        if (copy_push_submit_ok) {
            q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
            const q4g_error_t cp_e =
                Q4G(MemcpyPeerAsync)(d_b_cpdst, remote_dev, d_a_cpsrc, exec_dev, kPatBytes, s_a);
            if (cp_e != Q4G(Success)) {
                if (q4g_tp_is_peer_cap_error(cp_e)) {
                    (void) Q4G(GetLastError)();
                    copy_push_submit_ok = false;
                } else {
                    Q4G_CHECK(cp_e);
                }
            }
        }

        // 3b. Independent MemcpyPeerAsync PULL verification: remote_dev -> exec_dev on exec_dev stream (N03).
        bool copy_pull_submit_ok = !q4g_peer_is_force_pull_copy_fail(exec_dev, remote_dev);
        if (copy_pull_submit_ok) {
            q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
            const q4g_error_t pl_e =
                Q4G(MemcpyPeerAsync)(d_a_pulldst, exec_dev, d_b_pullsrc, remote_dev, kPatBytes, s_a);
            if (pl_e != Q4G(Success)) {
                if (q4g_tp_is_peer_cap_error(pl_e)) {
                    (void) Q4G(GetLastError)();
                    copy_pull_submit_ok = false;
                } else {
                    Q4G_CHECK(pl_e);
                }
            }
        }
        if (copy_pull_submit_ok) {
            Q4G_CHECK(Q4G(MemcpyAsync)(h_pull_back, d_a_pulldst, kPatBytes, Q4G(MemcpyDeviceToHost), s_a));
        }

        // 3c. Independent MemcpyAsync(D2D) PULL verification: remote_dev -> exec_dev on exec_dev stream (N03).
        bool copy_d2d_submit_ok = !q4g_peer_is_force_d2d_pull_fail(exec_dev, remote_dev);
        if (copy_d2d_submit_ok) {
            const q4g_error_t d2d_e =
                Q4G(MemcpyAsync)(d_a_d2ddst, d_b_d2dsrc, kPatBytes, Q4G(MemcpyDeviceToDevice), s_a);
            if (d2d_e != Q4G(Success)) {
                if (q4g_tp_is_peer_cap_error(d2d_e)) {
                    (void) Q4G(GetLastError)();
                    copy_d2d_submit_ok = false;
                } else {
                    Q4G_CHECK(d2d_e);
                }
            }
        }
        if (copy_d2d_submit_ok) {
            Q4G_CHECK(Q4G(MemcpyAsync)(h_d2d_back, d_a_d2ddst, kPatBytes, Q4G(MemcpyDeviceToHost), s_a));
        }

        // 4. System-ordered release/acquire signal + optional 32b/64b CAS (ONLY when native_atomic_link_ok!)
        // + LIVE host-polling visibility (B04: skip remote CAS completely when atomic link is unsupported/unknown!).
        constexpr uint64_t kMagic   = 0x13579bdf2468ace0ull;
        constexpr uint64_t kExpFlag = kMagic ^ 0x5a5a5a5a5a5a5a5aull;
        uint32_t * const probe_cas32 = native_atomic_link_ok ? d_b_cas : nullptr;
        uint64_t * const probe_cas64 = native_atomic_link_ok ? d_b_cas64 : nullptr;
        if (native_atomic_link_ok) {
            g_tp_test_atomic_probe_launches.fetch_add(1u, std::memory_order_relaxed);
        }
        q4a_tp_probe_signal sa{ d_b_sig, d_b_sig + 1, probe_cas32, probe_cas64, d_fault_chk, kMagic, 1ULL << 29 };
        Q4_LAUNCH((&q4g_tp_probe_signal_entry), dim3(1u), dim3(64u), 0, s_a, sa);
        Q4G_CHECK(Q4G(GetLastError)());
        Q4G_CHECK(Q4G(EventRecord)(ev_a, s_a));

        Q4G_CHECK(Q4G(SetDevice)(remote_dev));
        q4a_tp_probe_observe ob{ d_b_sig, d_b_sig + 1, probe_cas32, probe_cas64, d_b_obs, kExpFlag, 1ULL << 29 };
        Q4_LAUNCH((&q4g_tp_probe_observe_entry), dim3(1u), dim3(64u), 0, s_b, ob);
        Q4G_CHECK(Q4G(GetLastError)());
        Q4G_CHECK(Q4G(EventRecord)(ev_b, s_b));

        // B04: Poll mapped host memory BEFORE completion fence to verify live ready/payload visibility!
        bool live_host_vis_ok = false;
        if (d_fault_chk != nullptr && h_fault_chk != nullptr &&
            !g_tp_test_fail_probe_live_vis.load(std::memory_order_acquire)) {
#if !defined(Q4_GPU_EMU)
            while (std::chrono::steady_clock::now() < deadline) {
                if (q4g_tp_host_load_acq_u32(&h_fault_chk[0]) == 1u) {
                    live_host_vis_ok = true;
                    for (uint32_t k = 1u; k < (uint32_t) q4k_tp_fault_words; ++k) {
                        const uint32_t exp_w = kProbeHostMagicBase ^ (k * 0x01010101u) ^ (uint32_t) (kMagic & 0xffffu);
                        if (h_fault_chk[k] != exp_w) {
                            live_host_vis_ok = false;
                            break;
                        }
                    }
                    q4g_tp_host_store_rel_u32(&h_fault_chk[8], 1u);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
            if (!live_host_vis_ok) {
                q4g_tp_host_store_rel_u32(&h_fault_chk[8], 1u);  // unblock device ack wait so kernel drains cleanly
            }
#else
            if (q4g_tp_host_load_acq_u32(&h_fault_chk[0]) == 1u) {
                live_host_vis_ok = true;
                for (uint32_t k = 1u; k < (uint32_t) q4k_tp_fault_words; ++k) {
                    const uint32_t exp_w = kProbeHostMagicBase ^ (k * 0x01010101u) ^ (uint32_t) (kMagic & 0xffffu);
                    if (h_fault_chk[k] != exp_w) {
                        live_host_vis_ok = false;
                        break;
                    }
                }
                q4g_tp_host_store_rel_u32(&h_fault_chk[8], 1u);
            }
#endif
        }

        if (wait_ev_until(exec_dev, s_a, ev_a) != TpProbeWaitStatus::Completed ||
            wait_ev_until(remote_dev, s_b, ev_b) != TpProbeWaitStatus::Completed) {
            cleanup();
            if (fatal_err) throw std::runtime_error("q4g_tp_probe_p2p_capabilities: fatal wait error on probe exec");
            return false;
        }

        // 5. B04: Competing two-device 64-round system-scope 64-bit atomic CAS arbitration probe
        // with order-independent atomic arrival barrier and checked start result.
        // Skip ALL remote atomic add/swap kernels cleanly when native_atomic_link_ok is false/unknown,
        // preserving independent read/write/copy/host-visibility probe evidence!
        if (native_atomic_link_ok) {
            g_tp_test_atomic_probe_launches.fetch_add(1u, std::memory_order_relaxed);
            Q4G_CHECK(Q4G(SetDevice)(exec_dev));
            q4a_tp_probe_cas_arb arb0{ d_b_arb, d_b_arb_go, d_a_arb_won0, d_a_arb_obs0, d_a_arb_ok0, 0u, 1ULL << 29 };
            Q4_LAUNCH((&q4g_tp_probe_cas_arb_entry), dim3(1u), dim3(64u), 0, s_a, arb0);
            Q4G_CHECK(Q4G(GetLastError)());
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_won0, d_a_arb_won0, kArbWonB, Q4G(MemcpyDeviceToHost), s_a));
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_obs0, d_a_arb_obs0, kArbSlotB, Q4G(MemcpyDeviceToHost), s_a));
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_ok0, d_a_arb_ok0, sizeof(uint32_t), Q4G(MemcpyDeviceToHost), s_a));
            Q4G_CHECK(Q4G(EventRecord)(ev_a, s_a));

            Q4G_CHECK(Q4G(SetDevice)(remote_dev));
            q4a_tp_probe_cas_arb arb1{ d_b_arb, d_b_arb_go, d_b_arb_won1, d_b_arb_obs1, d_b_arb_ok1, 1u, 1ULL << 29 };
            Q4_LAUNCH((&q4g_tp_probe_cas_arb_entry), dim3(1u), dim3(64u), 0, s_b, arb1);
            Q4G_CHECK(Q4G(GetLastError)());
            Q4G_CHECK(Q4G(EventRecord)(ev_b, s_b));

            if (wait_ev_until(exec_dev, s_a, ev_a) != TpProbeWaitStatus::Completed ||
                wait_ev_until(remote_dev, s_b, ev_b) != TpProbeWaitStatus::Completed) {
                cleanup();
                if (fatal_err) {
                    throw std::runtime_error("q4g_tp_probe_p2p_capabilities: fatal wait error on CAS arbitration");
                }
                return false;
            }
        }
        const double elapsed_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count();

        Q4G_CHECK(Q4G(SetDevice)(remote_dev));
        Q4G_CHECK(Q4G(MemcpyAsync)(h_wback, d_b_wdst, kPatBytes, Q4G(MemcpyDeviceToHost), s_b));
        Q4G_CHECK(Q4G(MemcpyAsync)(h_copy_back, d_b_cpdst, kPatBytes, Q4G(MemcpyDeviceToHost), s_b));
        Q4G_CHECK(Q4G(MemcpyAsync)(h_obs, d_b_obs, kObsBytes, Q4G(MemcpyDeviceToHost), s_b));
        if (native_atomic_link_ok) {
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_won1, d_b_arb_won1, kArbWonB, Q4G(MemcpyDeviceToHost), s_b));
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_obs1, d_b_arb_obs1, kArbSlotB, Q4G(MemcpyDeviceToHost), s_b));
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_final, d_b_arb, kArbSlotB, Q4G(MemcpyDeviceToHost), s_b));
            Q4G_CHECK(Q4G(MemcpyAsync)(h_arb_ok1, d_b_arb_ok1, sizeof(uint32_t), Q4G(MemcpyDeviceToHost), s_b));
        }
        Q4G_CHECK(Q4G(EventRecord)(ev_b, s_b));
        if (wait_ev_until(remote_dev, s_b, ev_b) != TpProbeWaitStatus::Completed) {
            cleanup();
            if (fatal_err) throw std::runtime_error("q4g_tp_probe_p2p_capabilities: fatal wait error on probe readback");
            return false;
        }

        const bool cas_start_ok = native_atomic_link_ok && (*h_arb_ok0 == 1u) && (*h_arb_ok1 == 1u) &&
                                  !g_tp_test_fail_probe_cas_start_timeout.load(std::memory_order_acquire);
        bool cas_arb_ok = native_atomic_link_ok && cas_start_ok &&
                          !g_tp_test_fail_probe_cas_arb.load(std::memory_order_acquire);
        for (uint32_t r = 0u; r < kProbeCasArbRounds && cas_arb_ok; ++r) {
            const uint32_t w0      = h_arb_won0[r];
            const uint32_t w1      = h_arb_won1[r];
            const uint64_t exp_tag = ((uint64_t) (r + 1u) << 8) | (w0 == 1u ? 1ull : 2ull);
            if (((w0 ^ w1) != 1u) || (w0 > 1u) || (w1 > 1u) || h_arb_final[r] != exp_tag ||
                h_arb_obs0[r] != exp_tag || h_arb_obs1[r] != exp_tag) {
                cas_arb_ok = false;
            }
        }

        bool read_ok = true;
        for (size_t i = 0; i < kN; ++i) {
            if (h_out[i] != h_ref[i]) { read_ok = false; break; }
        }
        bool write_ok = true;
        for (size_t i = 0; i < kN; ++i) {
            if (h_wback[i] != h_pat[i]) { write_ok = false; break; }
        }
        bool copy_push_ok = copy_push_submit_ok;
        if (copy_push_ok) {
            for (size_t i = 0; i < kN; ++i) {
                if (h_copy_back[i] != h_pat[i]) { copy_push_ok = false; break; }
            }
        }
        bool copy_pull_ok = copy_pull_submit_ok;
        if (copy_pull_ok) {
            for (size_t i = 0; i < kN; ++i) {
                if (h_pull_back[i] != h_pat_pull[i]) { copy_pull_ok = false; break; }
            }
        }
        bool copy_d2d_ok = copy_d2d_submit_ok;
        if (copy_d2d_ok) {
            for (size_t i = 0; i < kN; ++i) {
                if (h_d2d_back[i] != h_pat_d2d[i]) { copy_d2d_ok = false; break; }
            }
        }
        // B04 + P6-HF1: Keep non-atomic ordered-store + host-visibility distinct from competing native-atomic CAS.
        const bool host_vis_ok = live_host_vis_ok && d_fault_chk != nullptr && h_fault_chk != nullptr &&
                                 q4g_tp_host_load_acq_u32(&h_fault_chk[9]) == 1u;
        const bool ordered_store_ok = (h_obs[0] == 1ull && h_obs[1] == kMagic && host_vis_ok);
        const bool sig_ok = (ordered_store_ok && h_obs[2] == 1ull &&
                             h_obs[3] == kProbeCas64Expected && cas_arb_ok);

        const bool forced_fail      = q4g_peer_is_force_edge_fail(exec_dev, remote_dev);
        const bool forced_copy_fail = q4g_peer_is_force_copy_fail(exec_dev, remote_dev);
        const bool forced_pull_fail = q4g_peer_is_force_pull_copy_fail(exec_dev, remote_dev);
        const bool forced_d2d_fail  = q4g_peer_is_force_d2d_pull_fail(exec_dev, remote_dev);
        caps.copy_pull_probed        = true;
        caps.kernel_read_ok          = !forced_fail && read_ok;
        caps.kernel_write_ok         = !forced_fail && write_ok;
        caps.host_vis_ok             = !forced_fail && host_vis_ok;
        caps.native_atomic_supported = native_atomic_link_ok;
        caps.ordered_store_ok        = !forced_fail && ordered_store_ok;
        caps.cas_arb_ok              = !forced_fail && cas_arb_ok;
        caps.ordered_sig_ok          = !forced_fail && sig_ok;
        caps.copy_push_ok            = !forced_fail && !forced_copy_fail && copy_push_ok;
        caps.copy_ok                 = caps.copy_push_ok;
        caps.copy_pull_ok            = !forced_fail && !forced_pull_fail && copy_pull_ok;
        caps.copy_d2d_pull_ok        = !forced_fail && !forced_d2d_fail && copy_d2d_ok;
        caps.latency_us              = (elapsed_us > 0.0) ? elapsed_us : 0.001;
        caps.bw_gbps                 = (elapsed_us > 0.0) ? (((double) kPatBytes * 5.0) / (elapsed_us * 1e3)) : 0.0;
    } catch (...) {
        caps.kernel_read_ok   = false;
        caps.kernel_write_ok  = false;
        caps.host_vis_ok      = false;
        caps.ordered_store_ok = false;
        caps.cas_arb_ok       = false;
        caps.ordered_sig_ok   = false;
        caps.copy_ok          = false;
        caps.copy_push_ok     = false;
        caps.copy_pull_ok     = false;
        caps.copy_d2d_pull_ok = false;
        cleanup();
        throw;
    }

    cleanup();
    // B03: Never return positive capability if cleanup failed to prove retirement!
    if (timed_out || fatal_err || !drained_ok) {
        caps.kernel_read_ok   = false;
        caps.kernel_write_ok  = false;
        caps.host_vis_ok      = false;
        caps.ordered_store_ok = false;
        caps.cas_arb_ok       = false;
        caps.ordered_sig_ok   = false;
        caps.copy_ok          = false;
        caps.copy_push_ok     = false;
        caps.copy_pull_ok     = false;
        caps.copy_d2d_pull_ok = false;
        if (fatal_err) {
            throw std::runtime_error("q4g_tp_probe_p2p_capabilities: fatal runtime error during cleanup drain");
        }
        return false;
    }
    return caps.kernel_read_ok && caps.kernel_write_ok && caps.host_vis_ok &&
           (caps.native_atomic_supported ? (caps.cas_arb_ok && caps.ordered_sig_ok) : caps.ordered_store_ok);
}

// Unified directed physical-pair peer probe keyed by (physical_id(exec_dev), physical_id(remote_dev), expected_gen).
// Respects immutable owner peer_disabled policy, shares q4g_peer_probe_mutex() with q4g_ctx.cu,
// validates one consistent epoch, never disables adopted or unretired mappings, and keeps push/pull/d2d/kernel
// capabilities cleanly distinct (B01 / B02 / B03 / N03).
bool q4g_tp_ensure_p2p_pair(int exec_dev, int remote_dev, bool peer_disabled, uint64_t expected_gen,
                            q4g_peer_edge_caps * out_caps = nullptr, bool * out_epoch_changed = nullptr) {
    if (out_epoch_changed) *out_epoch_changed = false;
    if (peer_disabled) {
        if (out_caps) *out_caps = q4g_peer_edge_caps{};
        return false;
    }
    auto kernel_ready = [](const q4g_peer_edge_caps & c) {
        if (!c.can_access_peer || !c.kernel_read_ok || !c.kernel_write_ok || !c.host_vis_ok) {
            return false;
        }
        return c.native_atomic_supported ? (c.cas_arb_ok && c.ordered_sig_ok) : c.ordered_store_ok;
    };
    q4g_peer_edge_caps cached{};
    if (q4g_peer_get_edge_for_gen(exec_dev, remote_dev, expected_gen, cached) &&
        cached.kernel_probed && cached.copy_probed && cached.copy_pull_probed) {
        if (out_caps) *out_caps = cached;
        return kernel_ready(cached);
    }
    std::lock_guard<std::mutex> lk(q4g_peer_probe_mutex());
    // B02: Hold shared peer admission lease across enable/probe/disable so invalidation coordinates cleanly!
    q4g_peer_admission_lease probe_lease = q4g_peer_acquire_admission_lease(expected_gen);
    if (!probe_lease.ok()) {
        if (out_epoch_changed) *out_epoch_changed = true;
        if (out_caps) *out_caps = q4g_peer_edge_caps{};
        return false;
    }
    if (q4g_peer_get_edge_for_gen(exec_dev, remote_dev, expected_gen, cached) &&
        cached.kernel_probed && cached.copy_probed && cached.copy_pull_probed) {
        if (out_caps) *out_caps = cached;
        return kernel_ready(cached);
    }

    q4g_peer_edge_caps caps{};
    caps.ctx_gen          = expected_gen;
    caps.probed           = true;
    caps.copy_probed      = true;
    caps.copy_pull_probed = true;
    caps.kernel_probed    = true;
    int can = 0;
    q4g_peer_note_diag(1, 0, 0, 0, 0, 0, 0);
    const q4g_error_t ce = Q4G(DeviceCanAccessPeer)(&can, exec_dev, remote_dev);
    if (ce != Q4G(Success)) {
        if (!q4g_tp_is_peer_cap_error(ce)) {
            Q4G_CHECK(ce);
        }
        (void) Q4G(GetLastError)();
        probe_lease.release();
        const bool merged = q4g_peer_merge_edge(exec_dev, remote_dev, caps, true, true);
        if (!merged && out_epoch_changed) *out_epoch_changed = true;
        if (out_caps) *out_caps = caps;
        return false;
    }
    bool ok        = false;
    bool unretired = false;
    if (can != 0) {
        caps.can_access_peer = true;
        Q4G_CHECK(Q4G(SetDevice)(exec_dev));
        q4g_peer_note_diag(0, 1, 0, 0, 0, 0, 0);
        const q4g_error_t ee           = Q4G(DeviceEnablePeerAccess)(remote_dev, 0);
        const bool        just_enabled = (ee == Q4G(Success));
        const bool        adopted      = (ee == Q4G(ErrorPeerAccessAlreadyEnabled)) ||
                                         q4g_peer_is_edge_adopted(exec_dev, remote_dev);
        if (ee == Q4G(Success) || ee == Q4G(ErrorPeerAccessAlreadyEnabled)) {
            if (ee != Q4G(Success)) (void) Q4G(GetLastError)();
            if (adopted) {
                caps.adopted = true;
                (void) q4g_peer_mark_edge_adopted_for_gen(exec_dev, remote_dev, expected_gen);
            }
            q4g_peer_note_diag(0, 0, 0, 1, 0, 0, 0);
            bool probe_ok = false;
            try {
                probe_ok = q4g_tp_probe_p2p_capabilities(exec_dev, remote_dev, caps, &unretired);
            } catch (...) {
                // B02 / B03: Never disable mapping after epoch change, adoption, or unretired probe!
                if (!unretired && just_enabled && !adopted && !q4g_peer_is_edge_adopted(exec_dev, remote_dev) &&
                    q4g_peer_context_generation() == expected_gen) {
                    (void) Q4G(SetDevice)(exec_dev);
                    q4g_peer_note_diag(0, 0, 1, 0, 0, 0, 0);
                    (void) Q4G(DeviceDisablePeerAccess)(remote_dev);
                    (void) Q4G(GetLastError)();
                }
                probe_lease.release();
                q4g_peer_note_diag(0, 0, 0, 0, 0, 0, 1);
                if (!unretired) {
                    (void) q4g_peer_merge_edge(exec_dev, remote_dev, caps, true, true);
                }
                throw;
            }
            if (unretired) {
                probe_lease.release();
                // B03: Unretired probe timeout/drain failure MUST NOT be cached as benign negative or fall back!
                q4g_peer_note_diag(0, 0, 0, 0, 0, 0, 1);
                q4g_record_first_fault("q4g_tp_ensure_p2p_pair:probe_unretired", -1,
                                       "directed P2P capability probe timed out or failed drain; probe quarantined");
                throw std::runtime_error(
                    "q4g_tp_ensure_p2p_pair: directed P2P capability probe did not retire; probe quarantined");
            }
            if (probe_ok) {
                ok = true;
                (void) q4g_peer_mark_edge_adopted_for_gen(exec_dev, remote_dev, expected_gen);
                caps.adopted = true;
            } else {
                // B02 / B03: Never disable adopted, epoch-changed, or copy-capable mappings.
                if (just_enabled && !adopted && !q4g_peer_is_edge_adopted(exec_dev, remote_dev) &&
                    !caps.copy_push_ok && !caps.copy_pull_ok && !caps.copy_d2d_pull_ok &&
                    q4g_peer_context_generation() == expected_gen) {
                    (void) Q4G(SetDevice)(exec_dev);
                    q4g_peer_note_diag(0, 0, 1, 0, 0, 0, 0);
                    (void) Q4G(DeviceDisablePeerAccess)(remote_dev);
                    (void) Q4G(GetLastError)();
                }
                q4g_peer_note_diag(0, 0, 0, 0, 0, 0, 1);
            }
        } else if (q4g_tp_is_peer_cap_error(ee)) {
            (void) Q4G(GetLastError)();
            q4g_peer_note_diag(0, 0, 0, 0, 0, 0, 1);
        } else {
            probe_lease.release();
            Q4G_CHECK(ee);
        }
    }
    probe_lease.release();
    const bool merged = q4g_peer_merge_edge(exec_dev, remote_dev, caps, true, true);
    if (!merged) {
        if (out_epoch_changed) *out_epoch_changed = true;
        if (out_caps) *out_caps = q4g_peer_edge_caps{};
        return false;
    }
    if (out_caps) *out_caps = caps;
    return ok;
}

std::atomic<uint64_t> g_tp_comm_next_instance_id{1};

}  // namespace

namespace maya::tp {

using namespace detail;

// B03 / R32 / R42: Checked reclamation requiring ALL internal/external/device-wide completion proofs,
// preserving exact original deallocators (including NUMA HostUnregister + free), and retaining on ANY free failure!
size_t q4g_tp_reclaim_quarantined_resources() {
    TpQuarantinedResources * list = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_tp_quarantine_mu);
        list                 = g_tp_quarantine_head;
        g_tp_quarantine_head = nullptr;
    }
    TpQuarantinedResources * keep      = nullptr;
    size_t                   reclaimed = 0u;
    while (list != nullptr) {
        TpQuarantinedResources * n = list;
        list                       = list->next;
        n->next                    = nullptr;
        bool ready = !n->unrecoverable_hold &&
                     (!n->watch_streams.empty() || !n->streams.empty() ||
                      !n->watch_events.empty() || !n->watch_devices_wide.empty());
        if (ready) {
            for (const auto & ws : n->watch_streams) {
                if (ws.second == nullptr) continue;
                if (q4g_tp_is_ext_stream_delayed(ws.second)) {
                    ready = false;
                    break;
                }
                if (Q4G(SetDevice)(ws.first) != Q4G(Success) || Q4G(StreamQuery)(ws.second) != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    ready = false;
                    break;
                }
            }
        }
        if (ready) {
            for (const auto & st : n->streams) {
                if (st.second == nullptr) continue;
                if (q4g_tp_is_ext_stream_delayed(st.second)) {
                    ready = false;
                    break;
                }
                if (Q4G(SetDevice)(st.first) != Q4G(Success) || Q4G(StreamQuery)(st.second) != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    ready = false;
                    break;
                }
            }
        }
        if (ready) {
            for (const auto & we : n->watch_events) {
                if (we.src_stream_key != 0u &&
                    q4g_tp_is_ext_stream_delayed(reinterpret_cast<q4g_stream_t>(we.src_stream_key))) {
                    ready = false;
                    break;
                }
                if (we.ev == nullptr) continue;
                if (Q4G(SetDevice)(we.dev) != Q4G(Success) || Q4G(EventQuery)(we.ev) != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    ready = false;
                    break;
                }
            }
        }
        if (ready && !n->watch_devices_wide.empty()) {
            if (q4g_tp_any_ext_stream_delayed()) {
                ready = false;
            } else {
                for (int dev : n->watch_devices_wide) {
                    if (dev < 0) {
                        ready = false;
                        break;
                    }
                    if (Q4G(SetDevice)(dev) != Q4G(Success) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
                        (void) Q4G(GetLastError)();
                        ready = false;
                        break;
                    }
                }
            }
        }
        if (!ready) {
            n->next = keep;
            keep    = n;
            continue;
        }
        bool all_ok = true;
        for (auto & gx : n->graph_execs) {
            if (gx.second != nullptr) {
                if (Q4G(SetDevice)(gx.first) == Q4G(Success) && Q4G(GraphExecDestroy)(gx.second) == Q4G(Success)) {
                    gx.second = nullptr;
                } else {
                    all_ok = false;
                }
            }
        }
        for (auto & ev : n->events) {
            if (ev.second != nullptr) {
                if (Q4G(SetDevice)(ev.first) == Q4G(Success) && Q4G(EventDestroy)(ev.second) == Q4G(Success)) {
                    ev.second = nullptr;
                } else {
                    all_ok = false;
                }
            }
        }
        for (auto & we : n->watch_events) {
            if (we.ev != nullptr) {
                if (Q4G(SetDevice)(we.dev) == Q4G(Success) && Q4G(EventDestroy)(we.ev) == Q4G(Success)) {
                    we.ev             = nullptr;
                    we.src_stream_key = 0u;
                } else {
                    all_ok = false;
                }
            }
        }
        for (auto & dp : n->dev_ptrs) {
            if (dp.second != nullptr) {
                if (g_tp_test_fail_reclaim_free_once.exchange(false, std::memory_order_acq_rel)) {
                    all_ok = false;
                } else if (Q4G(SetDevice)(dp.first) == Q4G(Success) && Q4G(Free)(dp.second) == Q4G(Success)) {
                    dp.second = nullptr;
                } else {
                    all_ok = false;
                }
            }
        }
        for (void *& hp : n->host_ptrs) {
            if (hp != nullptr) {
                if (g_tp_test_fail_reclaim_free_once.exchange(false, std::memory_order_acq_rel)) {
                    all_ok = false;
                } else if (q4g_free_host(hp) == Q4G(Success)) {
                    hp = nullptr;
                } else {
                    all_ok = false;
                }
            }
        }
        for (auto & nh : n->numa_host_ptrs) {
            if (nh.ptr != nullptr) {
                if (nh.registered) {
                    if (g_tp_test_fail_reclaim_free_once.exchange(false, std::memory_order_acq_rel)) {
                        all_ok = false;
                    } else if ((nh.dev < 0 || Q4G(SetDevice)(nh.dev) == Q4G(Success)) &&
                               Q4G(HostUnregister)(nh.ptr) == Q4G(Success)) {
                        nh.registered = false;
                        std::free(nh.ptr);
                        nh.ptr = nullptr;
                    } else {
                        all_ok = false;
                    }
                } else {
                    if (g_tp_test_fail_reclaim_free_once.exchange(false, std::memory_order_acq_rel)) {
                        all_ok = false;
                    } else if (q4g_free_host(nh.ptr) == Q4G(Success)) {
                        nh.ptr = nullptr;
                    } else {
                        all_ok = false;
                    }
                }
            }
        }
        // Destroy streams ONLY after all dependent buffers/events/graphs are freed (so watch checks stay valid on retry).
        // B03: Whenever a stream is destroyed, immediately clear matching watch_streams entries so partial-destroy
        // retries NEVER query a destroyed stream handle!
        if (all_ok) {
            size_t destroyed_st_idx = 0u;
            for (auto & st : n->streams) {
                if (st.second != nullptr) {
                    const bool inject_fail =
                        (destroyed_st_idx > 0u) &&
                        g_tp_test_fail_reclaim_stream_once.exchange(false, std::memory_order_acq_rel);
                    if (!inject_fail && Q4G(SetDevice)(st.first) == Q4G(Success) &&
                        Q4G(StreamDestroy)(st.second) == Q4G(Success)) {
                        const q4g_stream_t gone = st.second;
                        st.second               = nullptr;
                        for (auto & ws : n->watch_streams) {
                            if (ws.first == st.first && ws.second == gone) {
                                ws.second = nullptr;
                            }
                        }
                        ++destroyed_st_idx;
                    } else {
                        all_ok = false;
                    }
                }
            }
        }
        (void) Q4G(GetLastError)();
        if (!all_ok) {
            n->next = keep;
            keep    = n;
            continue;
        }
        delete n;
        ++reclaimed;
    }
    if (keep != nullptr) {
        std::lock_guard<std::mutex> lk(g_tp_quarantine_mu);
        TpQuarantinedResources * tail = keep;
        while (tail->next != nullptr) tail = tail->next;
        tail->next           = g_tp_quarantine_head;
        g_tp_quarantine_head = keep;
    }
    if (reclaimed > 0u) {
        g_tp_quarantine_count.fetch_sub((uint64_t) reclaimed, std::memory_order_release);
    }
    return reclaimed;
}

uint64_t q4g_tp_quarantined_resource_count() {
    return g_tp_quarantine_count.load(std::memory_order_acquire);
}

void q4g_tp_test_set_fail_host_map_probe(bool fail) {
    g_tp_test_fail_host_map_probe.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_fail_reclaim_free_once(bool fail) {
    g_tp_test_fail_reclaim_free_once.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_fail_reclaim_stream_once(bool fail) {
    g_tp_test_fail_reclaim_stream_once.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_fail_probe_cas_arbitration(bool fail) {
    g_tp_test_fail_probe_cas_arb.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_fail_probe_cas_start_timeout(bool fail) {
    g_tp_test_fail_probe_cas_start_timeout.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_fail_probe_live_visibility(bool fail) {
    g_tp_test_fail_probe_live_vis.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_force_unsupported_atomic_link(bool fail) {
    g_tp_test_force_unsupported_atomic_link.store(fail, std::memory_order_release);
}

uint64_t q4g_tp_test_atomic_probe_launch_count() {
    return g_tp_test_atomic_probe_launches.load(std::memory_order_relaxed);
}

#if defined(Q4_GPU_EMU)
TpB04ProbeReport q4g_tp_test_run_b04_probes_emu() {
    TpB04ProbeReport rep{};
    rep.passed_platform_cap = !g_tp_test_fail_host_map_probe.load(std::memory_order_acquire);
    // 1. Live polling visibility handshake (writer thread writes payload [1..7], release-stores ready [0]=1,
    //    waits for reader thread to observe ready & all 7 words BEFORE writer exits and release-store ack [8]=1).
    uint32_t host_rec[10] = {};
    constexpr uint64_t kMagic = 0x13579bdf2468ace0ull;
    std::atomic<bool> writer_done{false};
    std::thread writer([&]() {
        for (uint32_t k = 1u; k < (uint32_t) q4k_tp_fault_words; ++k) {
            host_rec[k] = kProbeHostMagicBase ^ (k * 0x01010101u) ^ (uint32_t) (kMagic & 0xffffu);
        }
        q4k_tp_threadfence_system();
        if (!g_tp_test_fail_probe_live_vis.load(std::memory_order_acquire)) {
            q4k_tp_st_rel_sys_u32(&host_rec[0], 1u);
        }
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (q4g_tp_host_load_acq_u32(&host_rec[8]) != 1u && std::chrono::steady_clock::now() < dl) {
            std::this_thread::yield();
        }
        if (q4g_tp_host_load_acq_u32(&host_rec[8]) == 1u) {
            q4k_tp_st_rel_sys_u32(&host_rec[9], 1u);
        }
        writer_done.store(true, std::memory_order_release);
    });
    bool live_vis = false;
    const auto vis_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (std::chrono::steady_clock::now() < vis_dl) {
        if (q4g_tp_host_load_acq_u32(&host_rec[0]) == 1u) {
            // Must observe payload BEFORE writer thread finishes!
            if (!writer_done.load(std::memory_order_acquire)) {
                live_vis = true;
                for (uint32_t k = 1u; k < (uint32_t) q4k_tp_fault_words; ++k) {
                    const uint32_t exp_w = kProbeHostMagicBase ^ (k * 0x01010101u) ^ (uint32_t) (kMagic & 0xffffu);
                    if (host_rec[k] != exp_w) {
                        live_vis = false;
                        break;
                    }
                }
            }
            q4g_tp_host_store_rel_u32(&host_rec[8], 1u);
            break;
        }
        std::this_thread::yield();
    }
    q4g_tp_host_store_rel_u32(&host_rec[8], 1u);
    writer.join();
    rep.passed_live_visibility = live_vis && rep.passed_platform_cap && (q4g_tp_host_load_acq_u32(&host_rec[9]) == 1u);

    // 2. B04: Competing 2-thread 64-round system-scope 64-bit atomic CAS arbitration probe using an
    // order-independent atomic arrival counter; fails cleanly on arrival timeout without running slots.
    uint64_t slots[kProbeCasArbRounds] = {};
    uint32_t shared_go                 = 0u;
    uint32_t won0[kProbeCasArbRounds]  = {};
    uint32_t won1[kProbeCasArbRounds]  = {};
    uint64_t obs0[kProbeCasArbRounds]  = {};
    uint64_t obs1[kProbeCasArbRounds]  = {};
    uint32_t ok0 = 0u, ok1 = 0u;
    const bool inject_start_to = g_tp_test_fail_probe_cas_start_timeout.load(std::memory_order_acquire);
    auto racer = [&](uint32_t side, uint32_t * won, uint64_t * obs, uint32_t * out_ok) {
        if (inject_start_to && side == 1u) {
            *out_ok = 0u;
            return;
        }
        (void) q4k_tp_atomic_add_sys_u32(&shared_go, 1u);
        bool barrier_ok = false;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(inject_start_to ? 30 : 500);
        while (std::chrono::steady_clock::now() < dl) {
            if (q4k_tp_ld_acq_u32(&shared_go) >= 2u) {
                barrier_ok = true;
                break;
            }
            std::this_thread::yield();
        }
        *out_ok = barrier_ok ? 1u : 0u;
        if (!barrier_ok) return;
        for (uint32_t r = 0u; r < kProbeCasArbRounds; ++r) {
            const uint64_t tag = ((uint64_t) (r + 1u) << 8) | (uint64_t) (side + 1u);
            const uint64_t old = q4k_tp_cas_sys_u64(&slots[r], 0ull, tag);
            won[r]             = (old == 0ull) ? 1u : 0u;
            obs[r]             = (old == 0ull) ? tag : old;
        }
    };
    std::thread t0(racer, 0u, won0, obs0, &ok0);
    std::thread t1(racer, 1u, won1, obs1, &ok1);
    t0.join();
    t1.join();
    bool arb_ok = (ok0 == 1u) && (ok1 == 1u) && !g_tp_test_fail_probe_cas_arb.load(std::memory_order_acquire);
    for (uint32_t r = 0u; r < kProbeCasArbRounds && arb_ok; ++r) {
        const uint32_t w0      = won0[r];
        const uint32_t w1      = won1[r];
        const uint64_t exp_tag = ((uint64_t) (r + 1u) << 8) | (w0 == 1u ? 1ull : 2ull);
        if (((w0 ^ w1) != 1u) || (w0 > 1u) || (w1 > 1u) || slots[r] != exp_tag ||
            obs0[r] != exp_tag || obs1[r] != exp_tag) {
            arb_ok = false;
        }
    }
    rep.cas_rounds             = kProbeCasArbRounds;
    rep.passed_cas_arbitration = arb_ok;
    return rep;
}
#endif

void q4g_tp_test_set_fail_probe_setup_alloc(bool fail) {
    g_tp_test_fail_probe_setup_alloc.store(fail, std::memory_order_release);
}

void q4g_tp_test_set_fail_probe_wait_mode(int mode) {
    g_tp_test_fail_probe_wait_mode.store(mode, std::memory_order_release);
}

uint64_t q4g_tp_resolve_worker_watchdog_ms(const char *ms_env, const char *s_env, uint64_t default_ms) {
    return maya::exec::tp_pool_resolve_watchdog_ms(ms_env, s_env, default_ms);
}

uint64_t q4g_tp_effective_worker_watchdog_ms() {
    return q4g_tp_worker_watchdog_ms();
}

void q4g_tp_allreduce_check() {
    q4g_check_kernel(&q4g_tp_pack_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_pack_bf16<256>");
    q4g_check_kernel(&q4g_tp_pack_push_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_pack_push_bf16<256>");
    q4g_check_kernel(&q4g_tp_reduce_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_reduce_bf16<256>");
    q4g_check_kernel(&q4g_tp_unpack_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_unpack_bf16<256>");
    q4g_check_kernel(&q4g_tp_allreduce_1k_entry<512>, 512, "q4g_tp_allreduce_1k<512>");
    q4g_check_kernel(&q4g_tp_allreduce_1k_fp32_entry<512>, 512, "q4g_tp_allreduce_1k_fp32<512>");
    q4g_check_kernel(&q4g_tp_allreduce_1k_fused_entry<512>, 512, "q4g_tp_allreduce_1k_fused<512>");
    q4g_check_kernel(&q4g_tp_allreduce_1k_fp32_fused_entry<512>, 512, "q4g_tp_allreduce_1k_fp32_fused<512>");
    q4g_check_kernel(&q4g_tp_pack_q8s512_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_pack_q8s512<256>");
    q4g_check_kernel(&q4g_tp_unpack_q8s512_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_unpack_q8s512<256>");
    q4g_check_kernel(&q4g_tp_rs_scatter_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_rs_scatter_bf16<256>");
    q4g_check_kernel(&q4g_tp_rs_reduce_ag_f32_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_rs_reduce_ag_f32<256>");
    q4g_check_kernel(&q4g_tp_push_sync_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_push_sync_bf16<256>");
    q4g_check_kernel(&q4g_tp_push_sync_hier_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_push_sync_hier_bf16<256>");
    q4g_check_kernel(&q4g_tp_push_barrier_bf16_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_push_barrier_bf16<256>");
    q4g_check_kernel(&q4g_tp_commit_stage_f32_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_commit_stage_f32<256>");
    q4g_check_kernel(&q4g_tp_commit_hc_f32_entry<q4k_tp_nt>, q4k_tp_nt, "q4g_tp_commit_hc_f32<256>");
    q4g_check_kernel(&q4g_tp_set_seq_entry, 64, "q4g_tp_set_seq");
    q4g_check_kernel(&q4g_tp_bump_seq_entry, 64, "q4g_tp_bump_seq");
    q4g_check_kernel(&q4g_tp_probe_signal_entry, 64, "q4g_tp_probe_signal<64>");
    q4g_check_kernel(&q4g_tp_probe_observe_entry, 64, "q4g_tp_probe_observe<64>");
    q4g_check_kernel(&q4g_tp_probe_cas_arb_entry, 64, "q4g_tp_probe_cas_arb<64>");
}

struct TpA2aCommunicator::Impl {
    static constexpr size_t kMaxTrackedStreams    = 32u;
    static constexpr size_t kMaxPendingRankOps    = 1024u;
    static constexpr size_t kMaxRetireCheckpoints = 64u;
    static constexpr size_t kMaxCapturedPlans     = 32u;

    enum class CanaryKind : int {
        GraphBarrier   = 0,
        DeviceSync     = 1,
        DeviceSyncHier = 2,
        Fast1k         = 3,
    };

    struct CanaryFaultInject {
        int  fail_side = 0;  // 0=none, 1=upload, 2=download
        int  fail_op   = 0;  // 0=none, 1=EventRecord, 2=EventQuery
        int  delay_ms  = 0;
        bool fail_alloc_before_transfer = false;
    };

    struct GraphSlot {
        q4g_graph_exec_t exec          = nullptr;
        size_t           n_elem        = 0;
        bool             live          = false;
        bool             uses_rs_banks = false;
        bool             has_residual  = false;
        AllReduceMode    mode_captured = AllReduceMode::P2pA2aDirect;
        uint64_t         captured_gen  = 0;
    };

    enum class RankOpKind : uint8_t {
        None         = 0,
        Regular      = 1,
        Hc           = 2,
        GraphBarrier = 3,
    };

    // A06 / B11 / N06 / R33: Complete per-rank operation metadata stored in pre-reserved fixed storage.
    struct RankOpRec {
        RankOpKind   kind                = RankOpKind::None;
        ExecutedAlgo algo                = ExecutedAlgo::None;
        uint64_t     logical_seq         = 0u;
        uint32_t     seq_off             = 0u;
        size_t       n_floats            = 0u;
        uint32_t     hc_E                = 0u;
        int32_t      hc_count            = 0;
        bool         hc_has_norm         = false;
        uint32_t     hc_eps_bits         = 0u;
        uint64_t     generation          = 0u;
        uint64_t     capture_instance_id = 0u;
        bool         is_capture          = false;
        bool         has_residual        = false;
        bool         is_hier             = false;
    };

    static uint32_t canonical_eps_bits(float eps) noexcept {
        if (eps == 0.0f) return 0u;
        uint32_t bits = 0u;
        std::memcpy(&bits, &eps, sizeof(bits));
        return bits;
    }

    static bool rank_op_recs_match(const RankOpRec & a, const RankOpRec & b) noexcept {
        return a.kind == b.kind && a.algo == b.algo && a.logical_seq == b.logical_seq &&
               a.seq_off == b.seq_off && a.n_floats == b.n_floats && a.hc_E == b.hc_E &&
               a.hc_count == b.hc_count && a.hc_has_norm == b.hc_has_norm &&
               a.hc_eps_bits == b.hc_eps_bits && a.generation == b.generation &&
               a.capture_instance_id == b.capture_instance_id && a.is_capture == b.is_capture &&
               a.has_residual == b.has_residual && a.is_hier == b.is_hier;
    }

    // R34 / R35: Fixed 1,024-slot ring buffer per rank with atomic pending_count for race-free diagnostics.
#if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
    struct alignas(64) RankAcct {
        RankOpRec           ops[kMaxPendingRankOps];
        size_t              head = 0u;
        size_t              tail = 0u;
        std::atomic<size_t> pending_count{0u};
        RankAcct() = default;
        RankAcct(RankAcct && o) noexcept
            : head(o.head), tail(o.tail), pending_count(o.pending_count.load(std::memory_order_relaxed)) {
            for (size_t i = 0u; i < kMaxPendingRankOps; ++i) ops[i] = o.ops[i];
        }
        RankAcct & operator=(RankAcct && o) noexcept {
            if (this != &o) {
                for (size_t i = 0u; i < kMaxPendingRankOps; ++i) ops[i] = o.ops[i];
                head = o.head;
                tail = o.tail;
                pending_count.store(o.pending_count.load(std::memory_order_relaxed), std::memory_order_relaxed);
            }
            return *this;
        }
    };
#if defined(_MSC_VER)
#    pragma warning(pop)
#endif
    static_assert(alignof(RankAcct) == 64, "RankAcct must remain 64-byte cache-line aligned");

    struct RetireCheckpoint {
        bool        armed                    = false;
        uint64_t    generation               = 0u;
        uint32_t    recorded_mask            = 0u;
        size_t      group_end_idx            = 0u;
        q4g_event_t ev[q4k_tp_max_ranks]     = {};
    };

    // R34: Immutable fast-1k checkpoint ring decoupled from 2-bank ping-pong fast_bank_done_ev handles.
    struct FastRetireCheckpoint {
        bool        armed                    = false;
        uint64_t    generation               = 0u;
        size_t      op_end_idx               = 0u;
        q4g_event_t ev[q4k_tp_max_ranks]     = {};
    };

    // A06 / B11: Executable binding state tracking provisional, complete, revoked, and destroyed handles.
    struct BoundExecEntry {
        enum class State : uint8_t {
            Provisional = 0u,
            Complete    = 1u,
            Revoked     = 2u,
            Destroyed   = 3u,
        };
        uint64_t exec_uid            = 0u;
        uint64_t capture_instance_id = 0u;
        uint64_t plan_id             = 0u;
        uint64_t alloc_gen           = 0u;
        int      rank                = -1;
        int      dev_id              = -1;
        State    state               = State::Provisional;
    };

    // A06 / N05 / B11 / R33 / R55: Pre-launch reservation emitted BEFORE native GraphLaunch and committed AFTER.
    struct AdmittedPlanLaunch {
        uint64_t cookie       = 0u;
        uint64_t plan_id      = 0u;
        uint64_t exec_uid     = 0u;
        uint64_t step_epoch   = 0u;
        uint64_t ds_epoch     = 0u;
        int      rank         = -1;
        int      dev_id       = -1;
        int64_t  prev_off     = -1;
        int64_t  new_off      = -1;
        bool     has_bar      = false;
        bool     has_dev_sync = false;
        bool     is_barrier   = false;
    };

    // R55: Shared per-offset barrier plan reservation across all ranks within one step epoch.
    struct StepBarrierSlotReservation {
        uint64_t  step_epoch           = 0u;
        uint32_t  seq_off              = 0u;
        uint64_t  plan_id              = 0u;  // 0 => reserved by live eager barrier submission
        RankOpRec op{};
        uint32_t  admitted_ranks_mask  = 0u;
        uint32_t  committed_ranks_mask = 0u;
    };

    // R55 / B11: Shared active device-sync captured plan group reservation across ranks.
    struct ActiveDeviceSyncPlanGroup {
        uint64_t scope_epoch          = 0u;
        uint64_t plan_id              = 0u;
        uint32_t admitted_ranks_mask  = 0u;
        uint32_t committed_ranks_mask = 0u;
    };

    // B11: Live executable-bound captured plan (never silently evicted while live, never split at 256 ops).
    struct CapturedPlan {
        bool                   valid                           = false;
        bool                   destroyed                       = false;
        bool                   has_bar_op                      = false;
        uint64_t               plan_id                         = 0u;
        uint64_t               capture_instance_id             = 0u;
        uint64_t               alloc_gen                       = 0u;
        uint32_t               stride                          = 0u;
        uint64_t               total_wire_bytes                = 0u;
        uint64_t               exec_id                         = 0u;
        uint64_t               rank_exec_ids[q4k_tp_max_ranks] = {};
        int                    rank_dev_ids[q4k_tp_max_ranks]  = {};
        uint32_t               bound_ranks_mask                = 0u;
        uint32_t               launched_ranks_mask             = 0u;
        uint64_t               launched_step_epoch             = 0u;
        bool                   launched_scope_is_bar           = false;
        std::vector<RankOpRec> ops;
    };

    struct PendingReplayLaunch {
        uint64_t token      = 0u;
        uint64_t plan_id    = 0u;
        uint64_t exec_id    = 0u;
        uint64_t step_epoch = 0u;  // B11: always non-zero (bar_step_epoch or dev_sync_replay_epoch)
        bool     is_barrier = false;
        bool     consumed   = false;
    };

    struct ActiveCapturePlan {
        bool                   active                            = false;
        uint64_t               capture_instance_id               = 0u;
        uint32_t               reserved_stride                   = 0u;
        int64_t                last_seq_off[q4k_tp_max_ranks]    = {};
        size_t                 rank_counts[q4k_tp_max_ranks]     = {};
        uint64_t               rank_exec_ids[q4k_tp_max_ranks]   = {};
        int                    rank_dev_ids[q4k_tp_max_ranks]    = {};
        q4g_stream_t           rank_cap_stream[q4k_tp_max_ranks] = {};
        uint64_t               rank_cap_uid[q4k_tp_max_ranks]    = {};
        int                    rank_cap_queue[q4k_tp_max_ranks]  = {};
        uint32_t               bound_ranks_mask                  = 0u;
        std::vector<RankOpRec> ops;
    };

    // R45 / R41: Communicator-owned single-use pending deferred credit record.
    struct PendingDeferredCredit {
        uint64_t     op_id                 = 0u;
        uint64_t     reset_epoch           = 0u;
        bool         is_replay             = false;
        bool         latched_aliased_refill = false;
        LastCallInfo last_call{};
    };

    struct LiveRankLaunchSpec {
        int           rank          = -1;
        q4g_stream_t  stream        = nullptr;
        const float * in_ptr        = nullptr;
        float *       out_ptr       = nullptr;
        const float * res_ptr       = nullptr;
        size_t        n_floats      = 0u;
        uint32_t      seq_off       = 0u;
        float *       hc_streams    = nullptr;
        const float * hc_post       = nullptr;
        const float * hc_norm_w     = nullptr;
        uint32_t      hc_E          = 0u;
        int32_t       hc_count      = 0;
        float         hc_eps        = 0.0f;
        uint64_t      capture_uid   = 0u;
        int           capture_queue = -1;
        RankOpRec     rec{};
    };

    // R36: Fixed error codes (zero std::string heap allocation inside noexcept wake/abort paths!).
    enum class PreflightErrCode : uint8_t {
        None            = 0u,
        Mismatch        = 1u,
        Aborted         = 2u,
        Timeout         = 3u,
        Fault           = 4u,
        PeerInvalidated = 5u,
        Quarantined     = 6u,
        InvalidArg      = 7u,
    };

    static const char * preflight_err_text(PreflightErrCode code) noexcept {
        switch (code) {
            case PreflightErrCode::Mismatch:
                return "TpA2aCommunicator: collective descriptor mismatch across ranks (preflight rejected with zero launches)";
            case PreflightErrCode::Aborted:
                return "TpA2aCommunicator: collective preflight aborted";
            case PreflightErrCode::Timeout:
                return "TpA2aCommunicator: preflight rendezvous timed out waiting for peer ranks; communicator quarantined";
            case PreflightErrCode::Fault:
                return "TpA2aCommunicator: preflight aborted due to communicator fault";
            case PreflightErrCode::PeerInvalidated:
                return "TpA2aCommunicator: preflight aborted due to peer context invalidation";
            case PreflightErrCode::Quarantined:
                return "TpA2aCommunicator: communicator is quarantined";
            case PreflightErrCode::InvalidArg:
                return "TpA2aCommunicator: peer rank rejected invalid collective arguments";
            case PreflightErrCode::None:
            default:
                return "TpA2aCommunicator: preflight rendezvous failed";
        }
    }

    struct PreflightRound {
        struct RoundResult {
            uint64_t         round_id           = 0u;
            uint64_t         approved_abort_seq = 0u;  // R43: exact abort_seq snapshot at approval
            bool             approved           = false;
            bool             invalid_arg        = false;
            PreflightErrCode err_code           = PreflightErrCode::None;
        };
        uint64_t    round_id                  = 1u;
        uint8_t     present[q4k_tp_max_ranks] = {};
        RankOpRec   recs[q4k_tp_max_ranks];
        int         arrived                   = 0;
        uint64_t    last_done_round           = 0u;
        RoundResult results[8];
    };

    struct PendingFastOp {
        size_t     n_floats     = 0u;
        uint64_t   wb           = 0u;
        uint64_t   generation   = 0u;
        WireFormat wire_fmt     = WireFormat::Bf16;
        bool       has_residual = false;
        int        bank         = 0;
        int        ev_set       = 0;
    };

    struct FastHostLayout {
        size_t buf_bytes       = 0u;
        size_t off_flag        = 0u;
        size_t flag_bytes      = 0u;
        size_t off_votes       = 0u;
        size_t votes_bytes     = 0u;
        size_t off_coord_dec   = 0u;
        size_t coord_dec_bytes = 0u;
        size_t off_acks        = 0u;
        size_t acks_bytes      = 0u;
        size_t off_peer_dec    = 0u;
        size_t peer_dec_bytes  = 0u;
        size_t total_bytes     = 0u;
    };

    static FastHostLayout compute_fast_host_layout(int n_ranks, bool include_2pc) noexcept {
        auto align64 = [](size_t v) noexcept -> size_t { return (v + 63u) & ~size_t(63u); };
        FastHostLayout l{};
        l.buf_bytes  = align64((size_t) n_ranks * kFast1kMaxFloats * sizeof(uint16_t));
        l.off_flag   = l.buf_bytes;
        l.flag_bytes = align64((size_t) q4k_tp_max_ranks * kFast1kFlagStrideU64 * sizeof(uint64_t));
        size_t cur   = l.off_flag + l.flag_bytes;
        if (include_2pc) {
            l.off_votes       = cur;
            l.votes_bytes     = align64((size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t));
            cur              += l.votes_bytes;
            l.off_coord_dec   = cur;
            l.coord_dec_bytes = align64((size_t) q4k_tp_2pc_slots * sizeof(uint64_t));
            cur              += l.coord_dec_bytes;
            l.off_acks        = cur;
            l.acks_bytes      = align64((size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t));
            cur              += l.acks_bytes;
            l.off_peer_dec    = cur;
            l.peer_dec_bytes  = align64((size_t) n_ranks * (size_t) q4k_tp_2pc_slots * sizeof(uint64_t));
            cur              += l.peer_dec_bytes;
        }
        l.total_bytes = cur;
        return l;
    }

    uint64_t                      instance_id      = 0;
    std::atomic<uint64_t>         alloc_gen{1u};
    std::atomic<uint64_t>         direct_alloc_gen{1u};
    std::atomic<uint64_t>         rs_alloc_gen{1u};
    uint64_t                      mesh_ctx_gen     = 0;
    uint64_t                      peer_inv_cb_id   = 0;
    bool                          peer_disabled    = false;
    bool                          in_bounded_canary = false;
    bool                          canary_unretired  = false;
    std::atomic<bool>             quarantined{false};
    std::atomic<bool>             fault_latched{false};
    std::atomic<bool>             needs_refill_latched{false};
    std::atomic<bool>             drain_unresolved{false};
    std::atomic<uint32_t>         drain_pending_count{0u};
    std::atomic<uint64_t>         abort_seq{0u};
    std::atomic<uint64_t>         gpu_launches{0u};
    std::atomic<uint8_t>          drain_unsafe_rank_flag[q4k_tp_max_ranks]{};
    // R43: Strict lock DAG: submit_mu -> fault_mu -> graphs_mu -> preflight_mu; rank_agree_mu is a pure leaf lock.
    mutable q4g_rw_mutex          submit_mu;
    mutable std::mutex            fault_mu;
    mutable std::mutex            graphs_mu;
    BarrierFaultInfo              latched_fault{};
    std::atomic<uint8_t>          rank_in_flight[q4k_tp_max_ranks]{};

    std::vector<int>              devices;
    size_t                        max_floats       = 0;
    AllReduceMode                 requested        = AllReduceMode::Auto;
    AllReduceMode                 active           = AllReduceMode::HostSummerBf16;
    bool                          full_p2p           = false;
    bool                          full_p2p_copy      = false;
    bool                          full_p2p_d2d_pull  = false;
    NvlinkGatewayTopology         nvgw_topo{};
    bool                          all_ordered_sig    = false;
    bool                          all_ordered_store  = false;
    bool                          use_non_atomic_2pc = false;
    // N03: Separate directed matrices [N * N] (exec_rank * N + remote_rank) by API and direction.
    std::vector<uint8_t>          p2p_matrix;
    std::vector<uint8_t>          p2p_sig_matrix;
    std::vector<uint8_t>          p2p_copy_matrix;       // MemcpyPeerAsync push: exec -> remote
    std::vector<uint8_t>          p2p_copy_pull_matrix;  // MemcpyPeerAsync pull: remote -> exec
    std::vector<uint8_t>          p2p_d2d_pull_matrix;   // MemcpyAsync(D2D) pull: remote -> exec

    std::vector<q4g_stream_t>     streams;
    std::vector<q4g_stream_t>     h2d_streams;
    std::vector<q4g_event_t>      ready_ev;
    std::vector<q4g_event_t>      ready_ev_alt;
    std::vector<q4g_event_t>      done_ev;
    std::vector<q4g_event_t>      eager_done_ev;
    std::vector<q4g_event_t>      push_done_ev;
    // A07: Ping-pong event sets per send bank so wait never clears pending before replacement events are recorded.
    std::vector<q4g_event_t>      send_bank_done_ev[2][2];
    int                           send_bank_active_set[2] = { 0, 0 };
    bool                          send_bank_pending[2]    = { false, false };
    uint64_t                      send_bank_waits         = 0u;
    // R31: Double-buffered fast-1k ping-pong completion events per bank.
    std::vector<q4g_event_t>      fast_bank_done_ev[2][2];
    q4g_stream_t                  fast_bank_done_stream[2][2][q4k_tp_max_ranks]     = {};
    bool                          has_fast_bank_done_stream[2][2][q4k_tp_max_ranks] = {};
    int                           fast_bank_active_set[2] = { 0, 0 };
    bool                          fast_bank_pending[2]    = { false, false };
    uint64_t                      fast_bank_waits         = 0u;
    uint64_t                      caller_stream_bridges   = 0u;
    std::atomic<uint64_t>         rank_stream_switches{0u};
    std::vector<q4g_event_t>      stripe_ev[8];
    std::vector<q4g_event_t>      rank_stream_handoff_ev;
    // B05 / N05: Explicit presence bit distinguishes default stream 0 (nullptr) from absent!
    q4g_stream_t                  last_rank_stream[q4k_tp_max_ranks]     = {};
    bool                          has_last_rank_stream[q4k_tp_max_ranks] = {};
    q4g_event_t                   fork_ev = nullptr;
    bool                          eager_reads_pending = false;
    size_t                        slot_stride = 0;
    int                           push_slot   = 0;

    std::vector<uint16_t *>       d_send_bf16;            // [N] on devices[r]
    std::vector<uint16_t *>       d_h2d_bf16;             // [N] on devices[r] (for full-duplex H2D)
    std::vector<float *>          d_unpack_stage;         // [N] R41: staged unpack output before aliased copy
    std::vector<std::vector<uint16_t *>> d_recv_bf16;     // [N][N] on devices[dst] (nullptr for dst==src)
    // R31 / A04: Double-buffered fast_1k input, output stage, flags, 16-slot votes, coord decisions, peer decisions.
    std::vector<uint16_t *>       d_fast_buf[2];              // [2][N] [N * kFast1kMaxFloats]
    std::vector<uint64_t *>       d_fast_flag[2];             // [2][N] [q4k_tp_max_ranks]
    std::vector<float *>          d_fast_stage[2];            // [2][N] [kFast1kMaxFloats]
    std::vector<uint64_t *>       d_fast_commit_votes[2];     // [2][0] [16 * q4k_tp_max_ranks]
    std::vector<uint64_t *>       d_fast_coord_decisions[2];  // [2][0] [16] authoritative CAS decision words
    std::vector<uint64_t *>       d_fast_commit_acks[2];      // [2][0] A04: [16 * q4k_tp_max_ranks] slot retirement acks
    std::vector<uint64_t *>       d_fast_commit_decisions[2]; // [2][N] [16]
    // Cross-NUMA zero-copy host-mapped fast-1k backing store (one mapped host alloc per bank, 64B sub-aligned).
    uint8_t *                     h_fast_host_mem[2]          = { nullptr, nullptr };
    FastHostLayout                fast_host_layout{};
    std::vector<uint16_t *>       d_fast_host_buf[2];         // [2][N] device-mapped view of shared buf
    std::vector<uint64_t *>       d_fast_host_flag[2];        // [2][N] device-mapped view of shared 64B-padded flags
    std::vector<uint64_t *>       d_fast_host_votes[2];       // [2][N] device-mapped view of shared 2PC votes
    std::vector<uint64_t *>       d_fast_host_coord_dec[2];   // [2][N] device-mapped view of shared 2PC coord decisions
    std::vector<uint64_t *>       d_fast_host_acks[2];        // [2][N] device-mapped view of shared 2PC acks
    std::vector<uint64_t *>       d_fast_host_peer_dec[2];    // [2][N] device-mapped view of shared 2PC peer decisions
    uint64_t                      fast_seq                = 0;
    bool                          fast_1k_enabled         = false;
    bool                          fast_1k_host_mapped     = false;
    bool                          fast_1k_host_mapped_2pc = false;
    std::vector<uint16_t *>       d_rs_recv[2];           // [2][N] double-buffered RS-AG recv on devices[r]
    uint32_t                      rs_chunk_cap = 0;       // per-rank chunk stride (multiple of 8)
    uint32_t                      rs_slot      = 0;
    std::vector<uint16_t *>       d_sync_recv[2];         // [2][N] double-buffered device-sync recv on devices[r]
    std::vector<uint64_t *>       d_sync_flags;           // [N] per-block monotonic peer flags on devices[r]
    std::vector<uint64_t *>       d_sync_seq;             // [N] unified per-rank logical seq on devices[r] (A06)
    std::vector<float *>          d_sync_stage;           // [N] staging output before 2PC commit (A04)
    std::vector<uint64_t *>       d_sync_commit_votes;    // [0] has [16 * q4k_tp_max_ranks] votes on rank 0
    std::vector<uint64_t *>       d_sync_coord_decisions; // [0] has [16] authoritative CAS decision words on rank 0
    std::vector<uint64_t *>       d_sync_commit_acks;     // [0] A04: [16 * q4k_tp_max_ranks] slot retirement acks
    std::vector<uint64_t *>       d_sync_commit_decisions;// [N] [16] follower decisions per rank
    bool                          device_sync_ready = false;
    bool                          is_multi_numa     = false;
    bool                          hier_enabled      = false;
    uint32_t                      hier_mask0        = 0u;
    uint32_t                      hier_mask1        = 0u;
    uint8_t                       hier_isl0[q4k_tp_max_ranks] = {};
    uint8_t                       hier_isl1[q4k_tp_max_ranks] = {};
    int32_t                       hier_cnt0         = 0;
    int32_t                       hier_cnt1         = 0;
    std::vector<int32_t>          hier_my_isl;
    std::vector<int>              rank_numa_node;
    std::vector<int>              rank_numa_slot;
    std::vector<TpPinnedHostBuf>  h_partials_buf;         // [N] NUMA-local pinned host
    std::vector<uint16_t *>       h_partials_ptrs;        // [N] raw pointers
    TpPinnedHostBuf               h_reduced_buf[2];       // [0]=NUMA node 0 (or default), [1]=NUMA node 1 (if 2-node)
    TpHostSummerPool              host_pool;
    TpRankWorkerPool              rank_pool;
    bool                          host_summer_alloc = false;

    // Unified host-mapped fault records & device-local HBM single-winner flags across barrier/device_sync/fast_1k.
    uint32_t *                    h_fault               = nullptr;  // [N * q4k_tp_fault_words]
    std::vector<uint32_t *>       d_fault;                          // [N] device-mapped pointers into h_fault
    std::vector<uint32_t *>       d_fault_winner;                   // [N] 1 u32 in device HBM per rank
    bool                          all_fault_ready       = false;
    uint64_t                      bar_timeout_ticks     = 0u;
    uint64_t                      sync_timeout_ticks    = 0u;
    uint64_t                      fast_1k_timeout_ticks = 0u;

    // Device-side P2P-push barrier AR state (whole-step CUDA Graph capture).
    bool                          bar_ready                    = false;
    size_t                        bar_max_floats               = 0;
    size_t                        bar_slot_stride              = 0;  // uint16 elements per slot
    uint32_t                      bar_host_seq                 = 0;
    uint32_t                      bar_step_stride              = 0;  // N05: active step stride validated on each rank call
    bool                          bar_step_open                = false;  // N05: rejects overlapping steps
    uint64_t                      bar_step_epoch               = 0u;     // B11: monotonic live barrier step epoch (non-zero when open)
    uint64_t                      bar_last_credited_step_epoch = 0u;     // B11: prevents duplicate replay credit
    uint64_t                      dev_sync_replay_epoch        = 1u;     // B11: dedicated non-zero device-sync scope epoch
    std::atomic<int64_t>          bar_rank_last_seq_off[q4k_tp_max_ranks]{};
    std::vector<uint16_t *>       d_bar_recv_bf16;          // [N]: [N_src][kBarSlots][bar_slot_stride]
    std::vector<uint32_t *>       d_bar_flags;              // [N]: [N_src][kBarSlots][kBarMaxBlocks][kBarFlagStride]
    std::vector<uint32_t *>       d_bar_seq;                // [N]: 1 u32
    std::vector<float *>          d_bar_stage;              // [N]: staging output before 2PC commit (A04)
    std::vector<uint64_t *>       d_bar_commit_votes;       // [0] [16 * q4k_tp_max_ranks]
    std::vector<uint64_t *>       d_bar_coord_decisions;    // [0] [16] authoritative CAS decision words
    std::vector<uint64_t *>       d_bar_commit_acks;        // [0] A04: [16 * q4k_tp_max_ranks] slot retirement acks
    std::vector<uint64_t *>       d_bar_commit_decisions;   // [N] [16]
    bool                          rs_recv_ready     = false;

    // R36 / R42: Pre-allocated & pre-reserved quarantine node + external-stream proof events for noexcept teardown.
    std::unique_ptr<TpQuarantinedResources> teardown_qnode;
    q4g_event_t                   ext_watch_ev[q4k_tp_max_ranks][kMaxTrackedStreams + 1u] = {};

    // A05: Bounded multi-stream tracker per rank (never overwrites an earlier external stream with the last one).
    mutable std::mutex            stream_track_mu;
    q4g_stream_t                  touched_streams[q4k_tp_max_ranks][kMaxTrackedStreams] = {};
    size_t                        touched_stream_count[q4k_tp_max_ranks]                = {};
    bool                          touched_default_stream[q4k_tp_max_ranks]              = {};
    bool                          touched_overflow[q4k_tp_max_ranks]                    = {};

    // Deterministic fault-injection & testing controls.
    int                           test_fail_stripe_idx            = -1;
    int                           test_fail_stripe_stage          = 0;
    bool                          test_fail_retire                = false;
    bool                          test_fail_sync_all              = false;
    bool                          test_fail_replay_bank_record    = false;
    bool                          test_fail_graph_reserve         = false;
    bool                          test_fail_retire_query_fatal    = false;
    bool                          test_fail_rank_ev_record        = false;
    std::atomic<bool>             test_pause_before_rank_ev_rec{false};
    std::atomic<bool>             rank_ev_pause_arrived{false};
    int                           test_delay_exclusive_abort_ms   = 0;
    bool                          test_fail_deferred_credit_reserve = false;
    bool                          test_fail_replay_admit_reserve    = false;
    bool                          test_fail_replay_commit           = false;
    bool                          test_fail_bind_alloc              = false;
    std::atomic<bool>             test_pause_before_retire_query{false};
    std::atomic<bool>             retire_query_pause_arrived{false};
    std::atomic<bool>             test_pause_rank0_after_preflight{false};
    std::atomic<bool>             rank0_after_preflight_arrived{false};
    bool                          test_fail_capture_query         = false;
    bool                          test_fail_stream_switch         = false;
    bool                          test_fail_canary_record_exc     = false;
    int                           test_force_host_sum_threads     = 0;
    std::mutex                    test_fault_barrier_mu;
    std::condition_variable       test_fault_barrier_cv;
    int                           test_fault_barrier_target       = 0;
    int                           test_fault_barrier_arrived      = 0;
    int                           test_fail_launch_rank           = -1;
    std::vector<int>              test_delay_rank_sync_ms;
    std::vector<int>              test_delay_ext_sync_ms;
    // R46: 0 => disabled (uses production thresholds: 98,304 multi-NUMA host summer / 65,536 striped DMA).
    size_t                        test_striped_min_floats         = 0u;
    bool                          test_hold_retire_not_ready      = false;
    bool                          test_emu_single_rank_launch     = false;
    Tp2pcHookFn                   test_2pc_pre_decide             = nullptr;
    Tp2pcHookFn                   test_2pc_post_vote              = nullptr;
    Tp2pcHookFn                   test_2pc_pre_copy               = nullptr;
    void *                        test_2pc_hook_ud                = nullptr;

    // A06 / B05 / B11 / R33 / R34 / R44 / R45: Preflight, staged groups, live capture plans, deferred credits, ring.
#if defined(Q4_GPU_EMU)
    mutable std::mutex            emu_rt_mu;
#endif
    std::mutex                    preflight_mu;
    std::condition_variable       preflight_cv;
    PreflightRound                preflight;
    uint64_t                      next_group_gen             = 1u;
    uint64_t                      active_group_gen           = 0u;
    bool                          active_group_is_capture    = false;
    bool                          active_group_emitted_work  = false;
    std::thread::id               active_group_owner_tid{};
    LiveRankLaunchSpec            staged_specs[q4k_tp_max_ranks];
    uint8_t                       staged_present[q4k_tp_max_ranks] = {};
    int                           staged_arrived                   = 0;
    uint64_t                      next_capture_instance_id         = 1u;
    uint64_t                      next_plan_id                     = 1u;
    uint64_t                      next_replay_launch_token         = 1u;
    uint64_t                      next_admit_cookie                = 1u;
    uint64_t                      last_aborted_cap_instance_id     = 0u;
    uint32_t                      last_aborted_cap_rank_mask       = 0u;
    uint64_t                      last_aborted_cap_uids[q4k_tp_max_ranks]    = {};
    int                           last_aborted_cap_queues[q4k_tp_max_ranks]  = { -1, -1, -1, -1, -1, -1, -1, -1 };
    q4g_stream_t                  last_aborted_cap_streams[q4k_tp_max_ranks] = {};
    ActiveCapturePlan             active_cap_plan;
    std::vector<CapturedPlan>     captured_plans;
    std::vector<BoundExecEntry>   bound_execs;
    std::vector<AdmittedPlanLaunch> admitted_plan_launches;
    std::vector<StepBarrierSlotReservation> step_barrier_reservations;
    ActiveDeviceSyncPlanGroup     active_dev_sync_plan_group{};
    std::vector<PendingReplayLaunch> pending_replay_launches;
    uint64_t                      last_frozen_bar_plan_stride = 0u;
    // R45: Communicator-owned pending deferred credits keyed by (owner_id, op_id, reset_epoch).
    uint64_t                      next_deferred_op_id         = 1u;
    uint64_t                      reset_epoch                 = 1u;
    std::vector<PendingDeferredCredit> pending_deferred_credits;

    mutable std::mutex            rank_agree_mu;
    std::vector<RankAcct>         rank_acct;
    RetireCheckpoint              retire_cps[kMaxRetireCheckpoints];
    size_t                        retire_cp_head       = 0u;
    size_t                        retire_cp_tail       = 0u;
    uint64_t                      retire_cp_gen_seq    = 1u;
    FastRetireCheckpoint          fast_retire_cps[kMaxRetireCheckpoints];
    size_t                        fast_retire_cp_head  = 0u;
    size_t                        fast_retire_cp_tail  = 0u;
    uint64_t                      fast_retire_cp_gen_seq = 1u;
    PendingFastOp                 pending_fast_ops[kMaxPendingRankOps];
    size_t                        pending_fast_head    = 0u;
    size_t                        pending_fast_tail    = 0u;
    uint64_t                      sync_host_logical_seq[q4k_tp_max_ranks] = {};

    std::vector<GraphSlot>        graphs;
    A2aStats                      stats{};
    LastCallInfo                  last_call{};

    // A05: Capture query helper honoring test_fail_capture_query inside abort guards.
    bool stream_is_capturing_checked(q4g_stream_t s) {
        if (test_fail_capture_query) {
            test_fail_capture_query = false;
            throw std::runtime_error("TpA2aCommunicator: injected StreamIsCapturing failure");
        }
        return q4g_tp_stream_is_capturing_checked(s);
    }

    // B11 / R55: Clear partial launch masks, uncommitted admissions, and per-step reservations on every boundary.
    void clear_all_plan_launch_masks_locked() noexcept {
        for (auto & p : captured_plans) {
            p.launched_ranks_mask   = 0u;
            p.launched_step_epoch   = 0u;
            p.launched_scope_is_bar = false;
        }
        admitted_plan_launches.clear();
        step_barrier_reservations.clear();
        active_dev_sync_plan_group = {};
    }

    // B11: Expire and erase all unclaimed completed replay launch tokens and advance device-sync scope epoch!
    void expire_replay_scope_locked() noexcept {
        clear_all_plan_launch_masks_locked();
        pending_replay_launches.clear();
        ++dev_sync_replay_epoch;
        if (dev_sync_replay_epoch == 0u) dev_sync_replay_epoch = 1u;
    }

    static bool capture_identity_matches(uint64_t recorded_uid, int recorded_queue, q4g_stream_t recorded_stream,
                                         uint64_t query_uid, int query_queue, q4g_stream_t query_stream) noexcept {
        if (recorded_uid != 0u) {
            if (query_uid != recorded_uid) return false;
            if (recorded_queue >= 0 && query_queue != recorded_queue) return false;
            return true;
        }
        if (query_uid != 0u && recorded_stream != query_stream) return false;
        if (recorded_queue >= 0 && query_queue >= 0 && recorded_queue != query_queue) return false;
        if (recorded_stream != nullptr && query_stream != nullptr && recorded_stream != query_stream) return false;
        return true;
    }

    // A06: Revoke ALL provisional bound executables for the active capture attempt and clear active_cap_plan.
    void revoke_active_capture_attempt_locked(int extra_fail_rank = -1, q4g_stream_t extra_stream = nullptr,
                                              uint64_t extra_uid = 0u, int extra_queue = -1) noexcept {
        const size_t n = devices.size();
        uint64_t cap_id = 0u;
        uint32_t mask   = 0u;
        uint64_t saved_uids[q4k_tp_max_ranks]    = {};
        int      saved_queues[q4k_tp_max_ranks]  = { -1, -1, -1, -1, -1, -1, -1, -1 };
        q4g_stream_t saved_streams[q4k_tp_max_ranks] = {};
        if (active_cap_plan.active) {
            cap_id = active_cap_plan.capture_instance_id;
            for (size_t r = 0u; r < n; ++r) {
                if (active_cap_plan.rank_counts[r] > 0u) {
                    mask            |= (1u << (unsigned) r);
                    saved_uids[r]    = active_cap_plan.rank_cap_uid[r];
                    saved_queues[r]  = active_cap_plan.rank_cap_queue[r];
                    saved_streams[r] = active_cap_plan.rank_cap_stream[r];
                }
            }
            active_cap_plan.active           = false;
            active_cap_plan.reserved_stride  = 0u;
            active_cap_plan.bound_ranks_mask = 0u;
            active_cap_plan.ops.clear();
            for (int r = 0; r < q4k_tp_max_ranks; ++r) {
                active_cap_plan.rank_counts[r]     = 0u;
                active_cap_plan.last_seq_off[r]    = -1;
                active_cap_plan.rank_exec_ids[r]   = 0u;
                active_cap_plan.rank_dev_ids[r]    = -1;
                active_cap_plan.rank_cap_stream[r] = nullptr;
                active_cap_plan.rank_cap_uid[r]    = 0u;
                active_cap_plan.rank_cap_queue[r]  = -1;
            }
        }
        if (extra_fail_rank >= 0 && extra_fail_rank < q4k_tp_max_ranks) {
            mask |= (1u << (unsigned) extra_fail_rank);
            if (extra_uid != 0u || extra_stream != nullptr || extra_queue >= 0) {
                saved_uids[extra_fail_rank]    = extra_uid;
                saved_queues[extra_fail_rank]  = extra_queue;
                saved_streams[extra_fail_rank] = extra_stream;
            }
        }
        if (cap_id != 0u || mask != 0u) {
            last_aborted_cap_instance_id = (cap_id != 0u) ? cap_id : (next_capture_instance_id++);
            last_aborted_cap_rank_mask   = mask;
            for (int r = 0; r < q4k_tp_max_ranks; ++r) {
                last_aborted_cap_uids[r]    = saved_uids[r];
                last_aborted_cap_queues[r]  = saved_queues[r];
                last_aborted_cap_streams[r] = saved_streams[r];
            }
        }
        for (auto & be : bound_execs) {
            if (be.state == BoundExecEntry::State::Provisional ||
                (cap_id != 0u && be.capture_instance_id == cap_id && be.state != BoundExecEntry::State::Destroyed)) {
                be.state = BoundExecEntry::State::Revoked;
            }
        }
    }

    // B02 / R43: Leaf invalidation callback registered with q4g_ctx; serializes abort_seq under fault_mu
    // and wakes waiting preflight ranks immediately!
    static void on_peer_invalidated(void * ud) noexcept {
        auto * self = static_cast<Impl *>(ud);
        if (self == nullptr) return;
        std::lock_guard<std::mutex> flk(self->fault_mu);
        self->wake_preflight_abort_under_fault_mu(PreflightErrCode::PeerInvalidated);
    }

    // R46: Single shared selection helper between prefers_comm_streams() and all_reduce_deferred_credit().
    bool should_use_multi_numa_host_summer(size_t n_floats) const noexcept {
        const size_t n     = devices.size();
        const size_t min_f = (test_striped_min_floats > 0u) ? test_striped_min_floats : 98304u;
        return active == AllReduceMode::P2pA2aDirect && n > 1u && n_floats >= min_f && is_multi_numa &&
               h_reduced_buf[0].ptr != nullptr && q4g_tp_large_dma_enabled((int) n);
    }

    bool should_use_p2p_rs_ag(size_t n_floats, bool has_residual) const noexcept {
        const size_t n = devices.size();
        return active == AllReduceMode::P2pA2aDirect && n > 1u && n_floats >= 16384u && !has_residual && full_p2p &&
               full_p2p_copy && rs_chunk_cap > 0u && q4g_tp_rs_ag_enabled();
    }

    void ensure_teardown_qnode_capacity(size_t min_graphs = 0u) {
        const size_t n = std::max<size_t>(1u, devices.size());
        if (!teardown_qnode) {
            teardown_qnode = std::make_unique<TpQuarantinedResources>();
        }
        const size_t gcap = std::max<size_t>(64u, std::max(graphs.size(), min_graphs) + 16u);
        teardown_qnode->dev_ptrs.reserve(n * (n + 56u));
        teardown_qnode->host_ptrs.reserve(n + 12u);
        teardown_qnode->numa_host_ptrs.reserve(n + 4u);
        teardown_qnode->streams.reserve(n * 2u + 4u);
        teardown_qnode->watch_streams.reserve(n * 2u + 4u);
        teardown_qnode->watch_events.reserve(n * (kMaxTrackedStreams + 2u) + 8u);
        teardown_qnode->watch_devices_wide.reserve(n + 2u);
        teardown_qnode->events.reserve(n * (kMaxRetireCheckpoints * 2u + kMaxTrackedStreams + 32u) + 16u);
        teardown_qnode->graph_execs.reserve(gcap);
    }

    void record_touched_stream(int r, q4g_stream_t s) {
        if (r < 0 || r >= q4k_tp_max_ranks) return;
        if ((size_t) r < streams.size() && s != nullptr && s == streams[(size_t) r]) return;
        std::lock_guard<std::mutex> lk(stream_track_mu);
        if (s == nullptr) {
            touched_default_stream[r] = true;
            return;
        }
        const size_t cnt = touched_stream_count[r];
        for (size_t i = 0u; i < cnt; ++i) {
            if (touched_streams[r][i] == s) return;
        }
        if (cnt < kMaxTrackedStreams) {
            touched_streams[r][cnt] = s;
            touched_stream_count[r] = cnt + 1u;
        } else {
            touched_overflow[r] = true;
        }
    }

    void clear_tracked_streams() noexcept {
        std::lock_guard<std::mutex> lk(stream_track_mu);
        for (int r = 0; r < q4k_tp_max_ranks; ++r) {
            touched_stream_count[r]   = 0u;
            touched_default_stream[r] = false;
            touched_overflow[r]       = false;
            last_rank_stream[r]       = nullptr;
            has_last_rank_stream[r]   = false;
        }
    }

    // B05: Retire completed external stream handles on successful flush (keeping capturing streams AND any stream
    // whose capture query fails - never drop an unproved stream handle!).
    void clear_completed_external_streams(const bool keep_capturing_only = true) noexcept {
        std::lock_guard<std::mutex> lk(stream_track_mu);
        for (int r = 0; r < q4k_tp_max_ranks; ++r) {
            if (!keep_capturing_only) {
                touched_stream_count[r]   = 0u;
                touched_default_stream[r] = false;
                touched_overflow[r]       = false;
                last_rank_stream[r]       = nullptr;
                has_last_rank_stream[r]   = false;
                continue;
            }
            size_t kept = 0u;
            for (size_t i = 0u; i < touched_stream_count[r]; ++i) {
                q4g_stream_t st = touched_streams[r][i];
                bool keep_it    = false;
                if (st != nullptr && (size_t) r < devices.size()) {
                    if (Q4G(SetDevice)(devices[(size_t) r]) != Q4G(Success)) {
                        keep_it = true;
                    } else {
                        Q4G(StreamCaptureStatus) cst = Q4G(StreamCaptureStatusNone);
                        const q4g_error_t qst = Q4G(StreamIsCapturing)(st, &cst);
                        if (qst != Q4G(Success) || cst != Q4G(StreamCaptureStatusNone)) {
                            keep_it = true;
                        }
                    }
                    (void) Q4G(GetLastError)();
                }
                if (keep_it) {
                    touched_streams[r][kept++] = st;
                }
            }
            touched_stream_count[r]   = kept;
            touched_default_stream[r] = false;
            touched_overflow[r]       = false;
            // B05: Clear last_rank_stream by EXACT stream identity when stream L retired even if
            // a distinct capturing stream C remains tracked!
            if (has_last_rank_stream[r]) {
                bool last_still_tracked = false;
                if (last_rank_stream[r] != nullptr) {
                    for (size_t i = 0u; i < kept; ++i) {
                        if (touched_streams[r][i] == last_rank_stream[r]) {
                            last_still_tracked = true;
                            break;
                        }
                    }
                }
                if (!last_still_tracked) {
                    last_rank_stream[r]     = nullptr;
                    has_last_rank_stream[r] = false;
                }
            }
        }
    }

    // B05 / N05: Order consecutive rank submissions when caller switches stream on the same rank,
    // publishing stream history ONLY AFTER fallible capture-check / EventRecord / StreamWaitEvent succeed!
    void order_rank_stream_switch(int rank, q4g_stream_t cur_s, bool is_cap) {
        if (rank < 0 || rank >= q4k_tp_max_ranks || (size_t) rank >= rank_stream_handoff_ev.size()) return;
        q4g_stream_t prev_s   = nullptr;
        bool         has_prev = false;
        {
            std::lock_guard<std::mutex> lk(stream_track_mu);
            prev_s   = last_rank_stream[rank];
            has_prev = has_last_rank_stream[rank];
        }
        if (!is_cap && has_prev && prev_s != cur_s && rank_stream_handoff_ev[(size_t) rank] != nullptr) {
            const bool prev_cap = q4g_tp_stream_is_capturing_checked(prev_s);
            if (!prev_cap) {
                if (test_fail_stream_switch) {
                    test_fail_stream_switch = false;
                    throw std::runtime_error("TpA2aCommunicator: injected stream-switch fence failure");
                }
                Q4G_CHECK(Q4G(EventRecord)(rank_stream_handoff_ev[(size_t) rank], prev_s));
                Q4G_CHECK(Q4G(StreamWaitEvent)(cur_s, rank_stream_handoff_ev[(size_t) rank], 0));
                rank_stream_switches.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if (!is_cap) {
            std::lock_guard<std::mutex> lk(stream_track_mu);
            last_rank_stream[rank]     = cur_s;
            has_last_rank_stream[rank] = true;
        }
    }

    // R36 / R43: Zero-allocation noexcept preflight wakeup. CALLER MUST HOLD fault_mu so EVERY abort_seq
    // writer serializes strictly through fault_mu -> preflight_mu!
    void wake_preflight_abort_under_fault_mu(PreflightErrCode code = PreflightErrCode::Aborted) noexcept {
        abort_seq.fetch_add(1u, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> plk(preflight_mu);
            if (preflight.arrived > 0) {
                const uint64_t rid        = preflight.round_id;
                auto &         rr         = preflight.results[rid & 7u];
                rr.round_id               = rid;
                rr.approved_abort_seq     = 0u;
                rr.approved               = false;
                rr.invalid_arg            = false;
                rr.err_code               = code;
                preflight.last_done_round = rid;
                std::memset(preflight.present, 0, sizeof(preflight.present));
                preflight.arrived = 0;
                ++preflight.round_id;
            }
        }
        preflight_cv.notify_all();
    }

    // A06 / R43: Give EVERY failed live attempt an identity even when no peer has arrived yet!
    // When quarantine_uncoordinated is true (uncoordinated live first invalid arrival), serialize quarantine
    // and abort_seq bump strictly under fault_mu -> preflight_mu!
    void abort_preflight_with_invalid_arg(PreflightErrCode code = PreflightErrCode::InvalidArg,
                                          bool quarantine_uncoordinated = false) noexcept {
        std::unique_lock<std::mutex> flk;
        if (quarantine_uncoordinated) {
            flk = std::unique_lock<std::mutex>(fault_mu);
            quarantined.store(true, std::memory_order_release);
            abort_seq.fetch_add(1u, std::memory_order_acq_rel);
        }
        {
            std::lock_guard<std::mutex> plk(preflight_mu);
            const uint64_t rid        = preflight.round_id;
            auto &         rr         = preflight.results[rid & 7u];
            rr.round_id               = rid;
            rr.approved_abort_seq     = 0u;
            rr.approved               = false;
            rr.invalid_arg            = true;
            rr.err_code               = code;
            preflight.last_done_round = rid;
            std::memset(preflight.present, 0, sizeof(preflight.present));
            preflight.arrived = 0;
            ++preflight.round_id;
        }
        if (flk.owns_lock()) flk.unlock();
        preflight_cv.notify_all();
    }

    // A06 / B02 / R36 / R43: Concurrent N-rank preflight rendezvous validating the COMPLETE group descriptor
    // across ALL ranks BEFORE ANY rank bumps a device sequence or launches a GPU kernel!
    // Stores approved_abort_seq in the round result so waiters never reload abort_seq unlocked after wake.
    uint64_t preflight_rendezvous(int rank, const RankOpRec & rec) {
        const int n = (int) devices.size();
        if (n <= 1) return abort_seq.load(std::memory_order_acquire);
        std::unique_lock<std::mutex> plk(preflight_mu);
        const uint64_t my_round = preflight.round_id;
        if (preflight.present[rank] != 0u) {
            throw std::runtime_error("TpA2aCommunicator: duplicate rank arrival in preflight rendezvous");
        }
        preflight.present[rank] = 1u;
        preflight.recs[rank]    = rec;
        ++preflight.arrived;
        if (preflight.arrived == n) {
            bool all_ok = true;
            PreflightErrCode code = PreflightErrCode::None;
            if (quarantined.load(std::memory_order_acquire) || fault_latched.load(std::memory_order_acquire)) {
                all_ok = false;
                code   = PreflightErrCode::Fault;
            } else if (active != AllReduceMode::HostSummerBf16 &&
                       q4g_peer_context_generation() != mesh_ctx_gen) {
                all_ok = false;
                code   = PreflightErrCode::PeerInvalidated;
            } else {
                for (int p = 1; p < n; ++p) {
                    if (!rank_op_recs_match(preflight.recs[0], preflight.recs[p])) {
                        all_ok = false;
                        code   = PreflightErrCode::Mismatch;
                        break;
                    }
                }
            }
            const uint64_t approved_abort_seq = abort_seq.load(std::memory_order_acquire);
            auto & rr                 = preflight.results[my_round & 7u];
            rr.round_id               = my_round;
            rr.approved_abort_seq     = all_ok ? approved_abort_seq : 0u;
            rr.approved               = all_ok;
            rr.invalid_arg            = (code == PreflightErrCode::Mismatch);
            rr.err_code               = code;
            preflight.last_done_round = my_round;
            std::memset(preflight.present, 0, sizeof(preflight.present));
            preflight.arrived = 0;
            ++preflight.round_id;
            const bool             ok_local   = rr.approved;
            const PreflightErrCode code_local = rr.err_code;
            plk.unlock();
            preflight_cv.notify_all();
            if (!ok_local) {
                if (code_local == PreflightErrCode::Mismatch) {
                    throw std::invalid_argument(preflight_err_text(code_local));
                }
                throw std::runtime_error(preflight_err_text(code_local));
            }
            return approved_abort_seq;
        }
        const auto wait_ms = std::chrono::milliseconds(std::max<uint64_t>(2000ull, q4g_tp_p2p_probe_timeout_ms()));
        const bool finished = preflight_cv.wait_for(plk, wait_ms, [&]() {
            return preflight.last_done_round >= my_round ||
                   quarantined.load(std::memory_order_acquire) ||
                   fault_latched.load(std::memory_order_acquire) ||
                   (active != AllReduceMode::HostSummerBf16 &&
                    q4g_peer_context_generation() != mesh_ctx_gen);
        });
        if (preflight.last_done_round >= my_round && preflight.results[my_round & 7u].round_id == my_round) {
            const auto & rr = preflight.results[my_round & 7u];
            if (rr.approved) {
                // R43: Return exact approved_abort_seq stored in RoundResult (NEVER reload unlocked!).
                return rr.approved_abort_seq;
            }
            const bool             is_inv = rr.invalid_arg;
            const PreflightErrCode code   = rr.err_code;
            plk.unlock();
            if (is_inv) throw std::invalid_argument(preflight_err_text(code));
            throw std::runtime_error(preflight_err_text(code));
        }
        // A06: Timed out or aborted while waiting for sibling ranks: fail the entire round AND latch
        // quarantine on timeout so a retried rank 0 can NEVER pair with a late rank 1 from this round!
        if (preflight.round_id == my_round) {
            const bool peer_inv = (active != AllReduceMode::HostSummerBf16 &&
                                   q4g_peer_context_generation() != mesh_ctx_gen);
            const PreflightErrCode code =
                peer_inv ? PreflightErrCode::PeerInvalidated
                         : (finished ? PreflightErrCode::Fault : PreflightErrCode::Timeout);
            if (!finished || peer_inv) {
                quarantined.store(true, std::memory_order_release);
            }
            auto & rr                 = preflight.results[my_round & 7u];
            rr.round_id               = my_round;
            rr.approved_abort_seq     = 0u;
            rr.approved               = false;
            rr.invalid_arg            = false;
            rr.err_code               = code;
            preflight.last_done_round = my_round;
            std::memset(preflight.present, 0, sizeof(preflight.present));
            preflight.arrived = 0;
            ++preflight.round_id;
            plk.unlock();
            preflight_cv.notify_all();
            throw std::runtime_error(preflight_err_text(code));
        }
        throw std::runtime_error(preflight_err_text(PreflightErrCode::Aborted));
    }

    // A05 / A06 / N05 / R41 / R43 / R45 / B11: Group-abort path (call under exclusive submit_mu): publishes
    // unresolved-drain state, closes admission under fault_mu, wakes preflight waiters, retires every stream,
    // revokes provisional capture handles, expires replay tokens/reservations/step state, and retains unsafe status.
    bool abort_group_locked(bool clear_stats_call = true, bool force_quarantine = true,
                            q4g_stream_t skip_capturing_stream = nullptr) noexcept {
        drain_unresolved.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> flk(fault_mu);
            if (force_quarantine) {
                quarantined.store(true, std::memory_order_release);
            }
            wake_preflight_abort_under_fault_mu();
        }
        const bool drained = retire_all_streams_best_effort(skip_capturing_stream);
        if (drained) {
            clear_completed_external_streams(/*keep_capturing_only=*/true);
        }
        if (force_quarantine || !drained || fault_latched.load(std::memory_order_acquire) ||
            quarantined.load(std::memory_order_acquire) || needs_refill_latched.load(std::memory_order_acquire)) {
            quarantined.store(true, std::memory_order_release);
            invalidate_all_graphs();
        }
        discard_rank_accounting_locked();
        {
            std::lock_guard<std::mutex> plk(preflight_mu);
            std::memset(staged_present, 0, sizeof(staged_present));
            staged_arrived            = 0;
            active_group_gen          = 0u;
            active_group_emitted_work = false;
            revoke_active_capture_attempt_locked();
            expire_replay_scope_locked();
            pending_deferred_credits.clear();
        }
        bar_step_open   = false;
        bar_step_stride = 0u;
        for (int r = 0; r < q4k_tp_max_ranks; ++r) {
            bar_rank_last_seq_off[r].store(-1, std::memory_order_release);
        }
        if (clear_stats_call) {
            std::lock_guard<std::mutex> alk(rank_agree_mu);
            stats.aborted_calls++;
            last_call = LastCallInfo{};
        }
        if (drained && drain_pending_count.load(std::memory_order_acquire) == 0u) {
            bool any_unsafe = false;
            for (size_t r = 0u; r < devices.size(); ++r) {
                if (drain_unsafe_rank_flag[r].load(std::memory_order_acquire) != 0u) {
                    any_unsafe = true;
                    break;
                }
            }
            if (!any_unsafe) {
                drain_unresolved.store(false, std::memory_order_release);
            }
        }
        return drained;
    }

    void invalidate_all_graphs() noexcept {
        std::lock_guard<std::mutex> glk(graphs_mu);
        for (auto & g : graphs) {
            if (g.exec != nullptr) {
                if (!devices.empty()) (void) Q4G(SetDevice)(devices[0]);
                (void) Q4G(GraphExecDestroy)(g.exec);
                g.exec = nullptr;
            }
            g.live = false;
        }
        (void) Q4G(GetLastError)();
    }

    // B07: Lazy RS bank allocation invalidates ONLY RS-dependent graphs; direct/copy graphs stay live.
    void invalidate_rs_graphs() noexcept {
        std::lock_guard<std::mutex> glk(graphs_mu);
        for (auto & g : graphs) {
            if (g.live && g.uses_rs_banks) {
                if (g.exec != nullptr) {
                    if (!devices.empty()) (void) Q4G(SetDevice)(devices[0]);
                    (void) Q4G(GraphExecDestroy)(g.exec);
                    g.exec = nullptr;
                }
                g.live = false;
            }
        }
        (void) Q4G(GetLastError)();
    }

    // B02 / R41: Validate live health AND acquire shared peer admission lease before peer submission.
    q4g_peer_admission_lease ensure_not_quarantined_and_lease(const char * where, bool need_peer_lease = true) {
        if (needs_refill_latched.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> alk(rank_agree_mu);
                last_call = LastCallInfo{};
            }
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                     ": aliased inputs require refill after partial final-publication failure; "
                                     "call clear_fault_and_reset() and refill inputs before retrying");
        }
        if (poll_live_fault(nullptr) || quarantined.load(std::memory_order_acquire) ||
            fault_latched.load(std::memory_order_acquire) || host_pool.is_poisoned() ||
            rank_pool.is_poisoned() || canary_unretired) {
            {
                std::lock_guard<std::mutex> alk(rank_agree_mu);
                last_call = LastCallInfo{};
            }
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                     ": communicator is quarantined after a fault or retirement failure; "
                                     "call clear_fault_and_reset() or recreate");
        }
        if (need_peer_lease && active != AllReduceMode::HostSummerBf16 && devices.size() > 1u) {
            auto lease = q4g_peer_acquire_admission_lease(mesh_ctx_gen);
            if (!lease.ok()) {
                quarantined.store(true, std::memory_order_release);
                invalidate_all_graphs();
                {
                    std::lock_guard<std::mutex> alk(rank_agree_mu);
                    last_call = LastCallInfo{};
                }
                throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                         ": peer context generation invalidated; recreate communicator");
            }
            return lease;
        }
        return q4g_peer_admission_lease{};
    }

    void clear_fault_buffers_checked() {
        const int n = (int) devices.size();
        if (h_fault != nullptr) {
            std::memset(h_fault, 0, (size_t) n * (size_t) q4k_tp_fault_words * sizeof(uint32_t));
            for (int r = 0; r < n; ++r) {
                q4g_tp_host_store_rel_u32(&h_fault[(size_t) r * (size_t) q4k_tp_fault_words], 0u);
            }
        }
        for (int r = 0; r < n; ++r) {
            if (r < (int) d_fault_winner.size() && d_fault_winner[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                if ((size_t) r < streams.size() && streams[(size_t) r] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(d_fault_winner[(size_t) r], 0, sizeof(uint32_t), streams[(size_t) r]));
                    Q4G_CHECK(Q4G(StreamSynchronize)(streams[(size_t) r]));
                } else {
                    Q4G_CHECK(Q4G(Memset)(d_fault_winner[(size_t) r], 0, sizeof(uint32_t)));
                }
                Q4G_CHECK(Q4G(DeviceSynchronize)());
            }
        }
    }

    void clear_fault_buffers() noexcept {
        try {
            clear_fault_buffers_checked();
        } catch (...) {
            (void) Q4G(GetLastError)();
        }
    }

    void discard_rank_accounting_locked() noexcept {
        std::lock_guard<std::mutex> alk(rank_agree_mu);
        for (auto & ra : rank_acct) {
            ra.head = 0u;
            ra.tail = 0u;
            ra.pending_count.store(0u, std::memory_order_release);
        }
        for (size_t i = 0u; i < kMaxRetireCheckpoints; ++i) {
            retire_cps[i].armed         = false;
            retire_cps[i].generation    = 0u;
            retire_cps[i].recorded_mask = 0u;
            retire_cps[i].group_end_idx = 0u;
            fast_retire_cps[i].armed      = false;
            fast_retire_cps[i].generation = 0u;
            fast_retire_cps[i].op_end_idx = 0u;
        }
        retire_cp_head      = 0u;
        retire_cp_tail      = 0u;
        ++retire_cp_gen_seq;
        fast_retire_cp_head = 0u;
        fast_retire_cp_tail = 0u;
        ++fast_retire_cp_gen_seq;
        pending_fast_head   = 0u;
        pending_fast_tail   = 0u;
    }

    uint64_t wire_bytes_for_rec(const RankOpRec & op) const noexcept {
        const size_t n = devices.size();
        const uint64_t vec_bytes = (uint64_t) op.n_floats * sizeof(uint16_t);
        return op.is_hier ? ((n > 1u) ? (uint64_t) (2u * n - 2u) * vec_bytes : 0ull)
                          : ((n > 1u) ? (uint64_t) n * (uint64_t) (n - 1u) * vec_bytes : 0ull);
    }

    void credit_single_rank_op_locked(const RankOpRec & op) noexcept {
        const size_t n = devices.size();
        if (op.is_capture) {
            stats.graph_captures += 1u;
            return;
        }
        const uint64_t wb = wire_bytes_for_rec(op);
        stats.rank_submissions    += (uint64_t) n;
        stats.logical_collectives += 1u;
        stats.calls               += 1u;
        stats.p2p_direct_calls    += 1u;
        stats.wire_bytes          += wb;
        stats.peer_wire_bytes     += wb;
        if (op.algo == ExecutedAlgo::P2pDeviceSync || op.algo == ExecutedAlgo::P2pDeviceSyncHier) {
            stats.device_sync_calls += 1u;
            if (op.is_hier) stats.device_sync_hier_calls += 1u;
        }
        LastCallInfo lc{};
        lc.algo                = op.algo;
        lc.wire_fmt            = WireFormat::Bf16;
        lc.wire_bytes          = wb;
        lc.peer_wire_bytes     = wb;
        lc.n_floats            = op.n_floats;
        lc.generation          = op.generation;
        lc.n_ranks             = (uint32_t) n;
        lc.used_host_path      = false;
        lc.has_residual        = op.has_residual;
        lc.hier_island_rounded = op.is_hier;
        last_call              = lc;
    }

    // R34 / R43 / A05: Non-blocking retirement of verified complete rank groups into bounded totals before reusing slots.
    // Snapshots checkpoint metadata under rank_agree_mu and performs ALL EventQuery & poll_live_fault calls OUTSIDE
    // rank_agree_mu so rank_agree_mu stays a pure leaf lock (zero rank_agree_mu -> fault_mu -> preflight_mu cycle!).
    // On ANY fatal checkpoint query error, publishes drain_unresolved (and drain_pending_count when called from
    // submit_rank_op_common) BEFORE setting quarantined and throwing so siblings never see a clear drain flag!
    void try_retire_completed_groups_locked(bool bump_pending_on_fatal = false) {
        const size_t n = devices.size();
        if (n == 0u || rank_acct.size() != n) return;
        if (test_hold_retire_not_ready || poll_live_fault(nullptr)) return;
        const uint32_t all_mask = (n >= 32u) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
        auto latch_fatal_retire_error = [&]() noexcept {
            drain_unresolved.store(true, std::memory_order_release);
            if (bump_pending_on_fatal) {
                drain_pending_count.fetch_add(1u, std::memory_order_acq_rel);
            }
            quarantined.store(true, std::memory_order_release);
        };
        for (;;) {
            size_t      snap_cp_head  = 0u;
            uint64_t    snap_gen      = 0u;
            size_t      snap_end_idx  = 0u;
            q4g_event_t snap_evs[q4k_tp_max_ranks] = {};
            bool        have_cp       = false;
            {
                std::lock_guard<std::mutex> alk(rank_agree_mu);
                while (retire_cp_head < retire_cp_tail) {
                    RetireCheckpoint & cp = retire_cps[retire_cp_head % kMaxRetireCheckpoints];
                    if (!cp.armed) {
                        ++retire_cp_head;
                        continue;
                    }
                    // R34: Refuse to query unless EVERY rank recorded this exact checkpoint generation!
                    if (cp.recorded_mask != all_mask) {
                        break;
                    }
                    snap_cp_head = retire_cp_head;
                    snap_gen     = cp.generation;
                    snap_end_idx = cp.group_end_idx;
                    for (size_t r = 0u; r < n; ++r) snap_evs[r] = cp.ev[r];
                    have_cp = true;
                    break;
                }
            }
            if (!have_cp) break;

            // Optional deterministic R43 test pause right after snapshot and BEFORE EventQuery / poll_live_fault!
            if (test_pause_before_retire_query.load(std::memory_order_acquire)) {
                retire_query_pause_arrived.store(true, std::memory_order_release);
                const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                while (test_pause_before_retire_query.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < dl) {
                    std::this_thread::yield();
                }
            }

            bool all_ready = true;
            for (size_t r = 0u; r < n; ++r) {
                if (snap_evs[r] == nullptr) continue;
                if (test_fail_retire_query_fatal) {
                    test_fail_retire_query_fatal = false;
                    latch_fatal_retire_error();
                    throw std::runtime_error("TpA2aCommunicator: fatal EventQuery error during rank retirement");
                }
                const q4g_error_t sd = Q4G(SetDevice)(devices[r]);
                if (sd != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    latch_fatal_retire_error();
                    throw std::runtime_error("TpA2aCommunicator: SetDevice failed during rank retirement");
                }
                const q4g_error_t q = Q4G(EventQuery)(snap_evs[r]);
                if (q == Q4G(ErrorNotReady)) {
                    if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) (void) Q4G(GetLastError)();
                    all_ready = false;
                    break;
                }
                if (q != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    latch_fatal_retire_error();
                    throw std::runtime_error("TpA2aCommunicator: fatal EventQuery error during rank retirement");
                }
            }
            if (!all_ready || poll_live_fault(nullptr)) break;

            std::lock_guard<std::mutex> alk(rank_agree_mu);
            if (fault_latched.load(std::memory_order_acquire) || quarantined.load(std::memory_order_acquire)) break;
            if (retire_cp_head != snap_cp_head || retire_cp_head >= retire_cp_tail) continue;
            RetireCheckpoint & cp = retire_cps[retire_cp_head % kMaxRetireCheckpoints];
            if (!cp.armed || cp.generation != snap_gen || cp.recorded_mask != all_mask) continue;

            size_t min_tail = rank_acct[0].tail;
            for (size_t r = 1u; r < n; ++r) min_tail = std::min(min_tail, rank_acct[r].tail);
            const size_t retire_to = std::min(snap_end_idx, min_tail);
            const size_t cur_head  = rank_acct[0].head;
            bool         matched   = true;
            for (size_t idx = cur_head; idx < retire_to && matched; ++idx) {
                const RankOpRec & a0 = rank_acct[0].ops[idx % kMaxPendingRankOps];
                for (size_t r = 1u; r < n; ++r) {
                    if (!rank_op_recs_match(a0, rank_acct[r].ops[idx % kMaxPendingRankOps])) {
                        matched = false;
                        break;
                    }
                }
            }
            if (!matched) break;
            for (size_t idx = cur_head; idx < retire_to; ++idx) {
                credit_single_rank_op_locked(rank_acct[0].ops[idx % kMaxPendingRankOps]);
            }
            for (size_t r = 0u; r < n; ++r) {
                rank_acct[r].head = retire_to;
                rank_acct[r].pending_count.store(rank_acct[r].tail - rank_acct[r].head, std::memory_order_release);
            }
            cp.armed         = false;
            cp.recorded_mask = 0u;
            ++retire_cp_head;
        }
    }

    // R34: Record checkpoint EventRecord BEFORE publishing ra.tail (with generation + recorded_mask so no peer
    // can EVER query an unrecorded/stale event handle for early credit!). Aborts/throws on fatal record errors.
    void record_rank_op_and_checkpoint(int rank, const RankOpRec & rec, q4g_stream_t s) {
        if (rank < 0 || rank >= (int) devices.size()) return;
        const size_t   n        = devices.size();
        const uint32_t all_mask = (n >= 32u) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
        size_t         next_tail = 0u;
        q4g_event_t    cp_ev     = nullptr;
        size_t         cp_idx    = 0u;
        bool           want_cp   = false;
        {
            std::lock_guard<std::mutex> alk(rank_agree_mu);
            next_tail = rank_acct[(size_t) rank].tail + 1u;
            if ((next_tail & 15u) == 0u) {
                cp_idx = (next_tail >> 4) - 1u;
                if (cp_idx >= retire_cp_head && (cp_idx - retire_cp_head) < kMaxRetireCheckpoints) {
                    cp_ev   = retire_cps[cp_idx % kMaxRetireCheckpoints].ev[rank];
                    want_cp = (cp_ev != nullptr);
                }
            }
        }
        if (want_cp) {
            // Optional deterministic R34 test pause BEFORE EventRecord with positive arrival signal!
            if (test_pause_before_rank_ev_rec.load(std::memory_order_acquire) && rank == (int) n - 1) {
                rank_ev_pause_arrived.store(true, std::memory_order_release);
                const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                while (test_pause_before_rank_ev_rec.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < dl) {
                    std::this_thread::yield();
                }
            }
            if (test_fail_rank_ev_record) {
                test_fail_rank_ev_record = false;
                drain_unresolved.store(true, std::memory_order_release);
                quarantined.store(true, std::memory_order_release);
                throw std::runtime_error("TpA2aCommunicator: injected rank checkpoint EventRecord failure");
            }
            try {
                Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) rank]));
                Q4G_CHECK(Q4G(EventRecord)(cp_ev, s));
            } catch (...) {
                drain_unresolved.store(true, std::memory_order_release);
                quarantined.store(true, std::memory_order_release);
                throw;
            }
        }
        std::lock_guard<std::mutex> alk(rank_agree_mu);
        auto & ra = rank_acct[(size_t) rank];
        ra.ops[ra.tail % kMaxPendingRankOps] = rec;
        ++ra.tail;
        ra.pending_count.store(ra.tail - ra.head, std::memory_order_release);
        if (want_cp && cp_idx >= retire_cp_head && (cp_idx - retire_cp_head) < kMaxRetireCheckpoints) {
            RetireCheckpoint & cp = retire_cps[cp_idx % kMaxRetireCheckpoints];
            const uint64_t expected_gen = (retire_cp_gen_seq << 32) | (uint64_t) cp_idx;
            if (cp.generation != expected_gen) {
                cp.generation    = expected_gen;
                cp.recorded_mask = 0u;
                cp.group_end_idx = next_tail;
                cp.armed         = false;
            }
            cp.recorded_mask |= (1u << (unsigned) rank);
            if (cp.recorded_mask == all_mask) {
                cp.armed = true;
                if (retire_cp_tail <= cp_idx) retire_cp_tail = cp_idx + 1u;
            }
        }
    }

    // R34 / R43: Non-blocking retirement of verified complete fast-1k ops using immutable fast_retire_cps checkpoints.
    // Snapshots metadata under rank_agree_mu and performs ALL EventQuery & poll_live_fault calls OUTSIDE rank_agree_mu!
    void try_retire_completed_fast_ops_locked() {
        const size_t n = devices.size();
        if (test_hold_retire_not_ready || poll_live_fault(nullptr)) return;
        for (;;) {
            size_t      snap_head = 0u;
            uint64_t    snap_gen  = 0u;
            size_t      snap_end  = 0u;
            q4g_event_t snap_evs[q4k_tp_max_ranks] = {};
            bool        have_cp   = false;
            {
                std::lock_guard<std::mutex> alk(rank_agree_mu);
                while (fast_retire_cp_head < fast_retire_cp_tail) {
                    auto & cp = fast_retire_cps[fast_retire_cp_head % kMaxRetireCheckpoints];
                    if (!cp.armed) {
                        ++fast_retire_cp_head;
                        continue;
                    }
                    snap_head = fast_retire_cp_head;
                    snap_gen  = cp.generation;
                    snap_end  = cp.op_end_idx;
                    for (size_t r = 0u; r < n; ++r) snap_evs[r] = cp.ev[r];
                    have_cp = true;
                    break;
                }
            }
            if (!have_cp) break;

            bool ready = true;
            for (size_t r = 0u; r < n; ++r) {
                if (snap_evs[r] == nullptr) continue;
                if (test_fail_retire_query_fatal) {
                    test_fail_retire_query_fatal = false;
                    drain_unresolved.store(true, std::memory_order_release);
                    quarantined.store(true, std::memory_order_release);
                    throw std::runtime_error("TpA2aCommunicator: fatal EventQuery error during fast_1k retirement");
                }
                const q4g_error_t sd = Q4G(SetDevice)(devices[r]);
                if (sd != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    drain_unresolved.store(true, std::memory_order_release);
                    quarantined.store(true, std::memory_order_release);
                    throw std::runtime_error("TpA2aCommunicator: SetDevice failed during fast_1k retirement");
                }
                const q4g_error_t q = Q4G(EventQuery)(snap_evs[r]);
                if (q == Q4G(ErrorNotReady)) {
                    if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) (void) Q4G(GetLastError)();
                    ready = false;
                    break;
                }
                if (q != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    drain_unresolved.store(true, std::memory_order_release);
                    quarantined.store(true, std::memory_order_release);
                    throw std::runtime_error("TpA2aCommunicator: fatal EventQuery error during fast_1k retirement");
                }
            }
            if (!ready || poll_live_fault(nullptr)) break;

            std::lock_guard<std::mutex> alk(rank_agree_mu);
            if (fault_latched.load(std::memory_order_acquire) || quarantined.load(std::memory_order_acquire)) break;
            if (fast_retire_cp_head != snap_head || fast_retire_cp_head >= fast_retire_cp_tail) continue;
            auto & cp = fast_retire_cps[fast_retire_cp_head % kMaxRetireCheckpoints];
            if (!cp.armed || cp.generation != snap_gen) continue;
            const size_t retire_to = std::min(snap_end, pending_fast_tail);
            while (pending_fast_head < retire_to) {
                const PendingFastOp & pf = pending_fast_ops[pending_fast_head % kMaxPendingRankOps];
                stats.calls++;
                stats.logical_collectives++;
                stats.rank_submissions += (uint64_t) n;
                stats.p2p_direct_calls++;
                stats.fast_1k_calls++;
                stats.wire_bytes      += pf.wb;
                stats.peer_wire_bytes += pf.wb;
                LastCallInfo lc{};
                lc.algo            = ExecutedAlgo::P2pFast1k;
                lc.wire_fmt        = pf.wire_fmt;
                lc.wire_bytes      = pf.wb;
                lc.peer_wire_bytes = pf.wb;
                lc.n_floats        = pf.n_floats;
                lc.generation      = pf.generation;
                lc.n_ranks         = (uint32_t) n;
                lc.used_host_path  = false;
                lc.has_residual    = pf.has_residual;
                last_call          = lc;
                ++pending_fast_head;
            }
            cp.armed = false;
            ++fast_retire_cp_head;
        }
    }

    // A06 / R33 / B11 / R43: Freeze a complete verified active capture plan into a live CapturedPlan,
    // requiring BOTH full descriptor agreement AND full rank binding mask (bound_ranks_mask == all_mask)
    // BEFORE promoting ANY BoundExecEntry from Provisional to Complete!
    uint64_t freeze_active_capture_plan_locked(bool require_complete, uint64_t bind_exec_id = 0u,
                                               bool drop_if_incomplete = false) {
        uint64_t out_pid            = 0u;
        size_t   captured_ops_count = 0u;
        {
            std::lock_guard<std::mutex> plk(preflight_mu);
            if (!active_cap_plan.active) return 0u;
            const size_t   n         = devices.size();
            const uint32_t all_mask  = (n >= 32u) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
            const size_t   expected  = active_cap_plan.ops.size();
            bool           all_match = (expected > 0u) && (active_cap_plan.bound_ranks_mask == all_mask);
            for (size_t r = 0u; r < n && all_match; ++r) {
                if (active_cap_plan.rank_counts[r] != expected || active_cap_plan.rank_exec_ids[r] == 0u) {
                    all_match = false;
                }
            }
            if (!all_match) {
                if (drop_if_incomplete || require_complete) {
                    revoke_active_capture_attempt_locked();
                }
                if (require_complete) {
                    quarantined.store(true, std::memory_order_release);
                    throw std::runtime_error("TpA2aCommunicator: incomplete or unbound capture plan across ranks");
                }
                return 0u;
            }
            CapturedPlan plan{};
            plan.valid                 = true;
            plan.destroyed             = false;
            plan.has_bar_op            = false;
            plan.plan_id               = next_plan_id++;
            plan.capture_instance_id   = active_cap_plan.capture_instance_id;
            plan.alloc_gen             = alloc_gen.load(std::memory_order_acquire);
            plan.exec_id               = bind_exec_id;
            plan.bound_ranks_mask      = active_cap_plan.bound_ranks_mask;
            plan.launched_ranks_mask   = 0u;
            plan.launched_step_epoch   = 0u;
            plan.launched_scope_is_bar = false;
            for (int r = 0; r < q4k_tp_max_ranks; ++r) {
                plan.rank_exec_ids[r] = active_cap_plan.rank_exec_ids[r];
                plan.rank_dev_ids[r]  = active_cap_plan.rank_dev_ids[r];
            }
            uint64_t max_off_plus1 = active_cap_plan.reserved_stride;
            uint64_t total_wb      = 0u;
            for (const auto & op : active_cap_plan.ops) {
                if (op.kind == RankOpKind::GraphBarrier) {
                    plan.has_bar_op     = true;
                    const uint64_t need = (uint64_t) op.seq_off + 1ull;
                    if (need > max_off_plus1) max_off_plus1 = need;
                }
                total_wb += wire_bytes_for_rec(op);
            }
            if (max_off_plus1 > 0x10000000ull) {
                revoke_active_capture_attempt_locked();
                throw std::invalid_argument("TpA2aCommunicator: captured barrier stride exceeds limit");
            }
            plan.stride                 = (uint32_t) max_off_plus1;
            plan.total_wire_bytes       = total_wb;
            plan.ops                    = std::move(active_cap_plan.ops);
            last_frozen_bar_plan_stride = plan.stride;
            out_pid                     = plan.plan_id;
            captured_ops_count          = expected;
            const uint64_t cap_id       = active_cap_plan.capture_instance_id;
            // Prune only already-destroyed plans so live plans are NEVER silently evicted!
            if (captured_plans.size() >= 64u) {
                captured_plans.erase(std::remove_if(captured_plans.begin(), captured_plans.end(),
                                                    [](const CapturedPlan & p) { return !p.valid || p.destroyed; }),
                                     captured_plans.end());
            }
            captured_plans.push_back(std::move(plan));
            // A06: Promote provisional executables of this capture attempt to Complete ONLY now that ALL N ranks bound!
            for (auto & be : bound_execs) {
                if (be.capture_instance_id == cap_id && be.state == BoundExecEntry::State::Provisional) {
                    be.plan_id = out_pid;
                    be.state   = BoundExecEntry::State::Complete;
                }
            }
            active_cap_plan.active           = false;
            active_cap_plan.reserved_stride  = 0u;
            active_cap_plan.bound_ranks_mask = 0u;
            active_cap_plan.ops.clear();
            for (int r = 0; r < q4k_tp_max_ranks; ++r) {
                active_cap_plan.rank_counts[r]     = 0u;
                active_cap_plan.last_seq_off[r]    = -1;
                active_cap_plan.rank_exec_ids[r]   = 0u;
                active_cap_plan.rank_dev_ids[r]    = -1;
                active_cap_plan.rank_cap_stream[r] = nullptr;
                active_cap_plan.rank_cap_uid[r]    = 0u;
                active_cap_plan.rank_cap_queue[r]  = -1;
            }
        }
        if (captured_ops_count > 0u) {
            std::lock_guard<std::mutex> alk(rank_agree_mu);
            stats.graph_captures += (uint64_t) captured_ops_count;
        }
        return out_pid;
    }

    // R34: Reset BOTH pending indices AND fast checkpoint head/tail/entries + generation on successful flush/sync!
    void credit_pending_fast_ops_locked() {
        const size_t n = devices.size();
        std::lock_guard<std::mutex> alk(rank_agree_mu);
        while (pending_fast_head < pending_fast_tail) {
            const auto & pf = pending_fast_ops[pending_fast_head % kMaxPendingRankOps];
            stats.calls++;
            stats.logical_collectives++;
            stats.rank_submissions += (uint64_t) n;
            stats.p2p_direct_calls++;
            stats.fast_1k_calls++;
            stats.wire_bytes      += pf.wb;
            stats.peer_wire_bytes += pf.wb;
            LastCallInfo lc{};
            lc.algo            = ExecutedAlgo::P2pFast1k;
            lc.wire_fmt        = pf.wire_fmt;
            lc.wire_bytes      = pf.wb;
            lc.peer_wire_bytes = pf.wb;
            lc.n_floats        = pf.n_floats;
            lc.generation      = pf.generation;
            lc.n_ranks         = (uint32_t) n;
            lc.used_host_path  = false;
            lc.has_residual    = pf.has_residual;
            last_call          = lc;
            ++pending_fast_head;
        }
        pending_fast_head   = 0u;
        pending_fast_tail   = 0u;
        for (size_t i = 0u; i < kMaxRetireCheckpoints; ++i) {
            fast_retire_cps[i].armed      = false;
            fast_retire_cps[i].generation = 0u;
            fast_retire_cps[i].op_end_idx = 0u;
        }
        fast_retire_cp_head = 0u;
        fast_retire_cp_tail = 0u;
        ++fast_retire_cp_gen_seq;
    }

    // Consumes matched rank accounting records when all n ranks match.
    // If require_valid is true (flush_rank_accounting), throws & quarantines on incomplete/mismatched sets.
    // R34: Resets checkpoint indices, masks, and advances retire_cp_gen_seq together on reset!
    void commit_rank_accounting_locked(bool require_valid) {
        const size_t n = devices.size();
        if (n == 0u || rank_acct.size() != n) return;
        std::lock_guard<std::mutex> alk(rank_agree_mu);
        const size_t base_head    = rank_acct[0].head;
        const size_t expected_cnt = rank_acct[0].tail - base_head;
        bool any_ops = (expected_cnt > 0u);
        for (size_t r = 1u; r < n; ++r) {
            if (rank_acct[r].tail > rank_acct[r].head) any_ops = true;
        }
        if (!any_ops) {
            // Still ensure checkpoint ring is cleanly reset when accounting is already drained!
            if (retire_cp_head > 0u || retire_cp_tail > 0u || base_head > 0u) {
                for (size_t r = 0u; r < n; ++r) {
                    rank_acct[r].head = 0u;
                    rank_acct[r].tail = 0u;
                    rank_acct[r].pending_count.store(0u, std::memory_order_release);
                }
                for (size_t i = 0u; i < kMaxRetireCheckpoints; ++i) {
                    retire_cps[i].armed         = false;
                    retire_cps[i].generation    = 0u;
                    retire_cps[i].recorded_mask = 0u;
                    retire_cps[i].group_end_idx = 0u;
                }
                retire_cp_head = retire_cp_tail = 0u;
                ++retire_cp_gen_seq;
            }
            return;
        }

        bool valid_group = (expected_cnt > 0u);
        for (size_t r = 1u; r < n && valid_group; ++r) {
            if (rank_acct[r].head != base_head || (rank_acct[r].tail - rank_acct[r].head) != expected_cnt) {
                valid_group = false;
                break;
            }
            for (size_t k = 0u; k < expected_cnt; ++k) {
                const size_t idx = (base_head + k) % kMaxPendingRankOps;
                if (!rank_op_recs_match(rank_acct[0].ops[idx], rank_acct[r].ops[idx])) {
                    valid_group = false;
                    break;
                }
            }
        }
        if (!valid_group) {
            if (!require_valid) return;
            quarantined.store(true, std::memory_order_release);
            invalidate_all_graphs();
            for (auto & ra : rank_acct) {
                ra.head = 0u;
                ra.tail = 0u;
                ra.pending_count.store(0u, std::memory_order_release);
            }
            for (size_t i = 0u; i < kMaxRetireCheckpoints; ++i) {
                retire_cps[i].armed         = false;
                retire_cps[i].generation    = 0u;
                retire_cps[i].recorded_mask = 0u;
                retire_cps[i].group_end_idx = 0u;
            }
            retire_cp_head = retire_cp_tail = 0u;
            ++retire_cp_gen_seq;
            stats.aborted_calls++;
            last_call = LastCallInfo{};
            throw std::runtime_error("TpA2aCommunicator::flush_rank_accounting: incomplete or mismatched "
                                     "rank contributor set; communicator quarantined until clear_fault_and_reset()");
        }
        for (size_t k = 0u; k < expected_cnt; ++k) {
            const size_t idx = (base_head + k) % kMaxPendingRankOps;
            credit_single_rank_op_locked(rank_acct[0].ops[idx]);
        }
        for (size_t r = 0u; r < n; ++r) {
            rank_acct[r].head = 0u;
            rank_acct[r].tail = 0u;
            rank_acct[r].pending_count.store(0u, std::memory_order_release);
        }
        for (size_t i = 0u; i < kMaxRetireCheckpoints; ++i) {
            retire_cps[i].armed         = false;
            retire_cps[i].generation    = 0u;
            retire_cps[i].recorded_mask = 0u;
            retire_cps[i].group_end_idx = 0u;
        }
        retire_cp_head = retire_cp_tail = 0u;
        ++retire_cp_gen_seq;
    }

    // A05 / R43: Fault check assuming fault_mu is ALREADY held (shares single ordering point with emission!).
    bool poll_live_fault_locked(BarrierFaultInfo * out) {
        if (fault_latched.load(std::memory_order_acquire)) {
            if (out) *out = latched_fault;
            return true;
        }
        if (h_fault == nullptr) return false;
        const int n = (int) devices.size();
        const volatile uint32_t * hf = h_fault;
        int found_idx = -1;
        for (int r = 0; r < n; ++r) {
            const size_t base = (size_t) r * (size_t) q4k_tp_fault_words;
            if (q4g_tp_host_load_acq_u32(&h_fault[base]) != 0u) {
#if !defined(__SANITIZE_THREAD__)
                std::atomic_thread_fence(std::memory_order_acquire);
#endif
                if (found_idx < 0 || hf[base + 7u] == q4k_tp_fault_timeout) {
                    found_idx = r;
                    if (hf[base + 7u] == q4k_tp_fault_timeout) break;
                }
            }
        }
        if (found_idx >= 0) {
            const size_t base = (size_t) found_idx * (size_t) q4k_tp_fault_words;
            BarrierFaultInfo fi{};
            fi.faulted = true;
            fi.seq     = hf[base + 1u];
            fi.rank    = hf[base + 2u];
            fi.peer    = hf[base + 3u];
            fi.block   = hf[base + 4u];
            fi.seq_hi  = hf[base + 5u];
            fi.algo_id = hf[base + 6u];
            fi.status  = hf[base + 7u];
            // A05: Publish drain_unresolved BEFORE waking peers or closing admission!
            drain_unresolved.store(true, std::memory_order_release);
            latched_fault = fi;
            fault_latched.store(true, std::memory_order_release);
            quarantined.store(true, std::memory_order_release);
            invalidate_all_graphs();
            wake_preflight_abort_under_fault_mu(PreflightErrCode::Fault);
            if (out) *out = fi;
            return true;
        }
        return false;
    }

    // R43: Serialise first fault observation, latched_fault publication, dependent graph destruction,
    // admission closure, and preflight waiter wakeup under fault_mu!
    bool poll_live_fault(BarrierFaultInfo * out) {
        if (test_fault_barrier_target > 1) {
            std::unique_lock<std::mutex> blk(test_fault_barrier_mu);
            if (test_fault_barrier_target > 1) {
                ++test_fault_barrier_arrived;
                if (test_fault_barrier_arrived >= test_fault_barrier_target) {
                    test_fault_barrier_target  = 0;
                    test_fault_barrier_arrived = 0;
                    blk.unlock();
                    test_fault_barrier_cv.notify_all();
                } else {
                    test_fault_barrier_cv.wait_for(blk, std::chrono::milliseconds(500),
                                                   [&]() { return test_fault_barrier_target == 0; });
                }
            }
        }
        std::lock_guard<std::mutex> flk(fault_mu);
        return poll_live_fault_locked(out);
    }

    bool retire_all_streams_best_effort(q4g_stream_t skip_capturing_stream = nullptr) noexcept {
        // B03: Inside a bounded canary, NEVER issue unbounded blocking StreamSynchronize/DeviceSynchronize!
        if (in_bounded_canary) {
            const int n = (int) devices.size();
            for (int r = 0; r < n; ++r) drain_unsafe_rank_flag[r].store(1u, std::memory_order_release);
            quarantined.store(true, std::memory_order_release);
            invalidate_all_graphs();
            return false;
        }
        bool ok = !test_fail_retire;
        const int n = (int) devices.size();
        for (int r = 0; r < n; ++r) {
            bool rank_ok = !test_fail_retire;
            if (Q4G(SetDevice)(devices[(size_t) r]) != Q4G(Success)) {
                rank_ok = false;
                ok      = false;
                drain_unsafe_rank_flag[r].store(1u, std::memory_order_release);
                continue;
            }
            auto sync_stream_checked = [&](q4g_stream_t st) noexcept {
                if (skip_capturing_stream != nullptr) {
                    Q4G(StreamCaptureStatus) cst = Q4G(StreamCaptureStatusNone);
                    if (Q4G(StreamIsCapturing)(st, &cst) != Q4G(Success)) {
                        rank_ok = false;
                        return;
                    }
                    if (cst != Q4G(StreamCaptureStatusNone)) {
                        return;
                    }
                }
                if (Q4G(StreamSynchronize)(st) != Q4G(Success)) {
                    rank_ok = false;
                }
            };
            if (r < (int) streams.size() && streams[(size_t) r] != nullptr) {
                sync_stream_checked(streams[(size_t) r]);
            }
            if (r < (int) h2d_streams.size() && h2d_streams[(size_t) r] != nullptr) {
                sync_stream_checked(h2d_streams[(size_t) r]);
            }
            q4g_stream_t snap[kMaxTrackedStreams] = {};
            size_t       cnt                      = 0u;
            bool         had_def                  = false;
            bool         had_ovf                  = false;
            {
                std::lock_guard<std::mutex> lk(stream_track_mu);
                cnt     = touched_stream_count[r];
                had_def = touched_default_stream[r];
                had_ovf = touched_overflow[r];
                for (size_t i = 0u; i < cnt; ++i) snap[i] = touched_streams[r][i];
            }
            if (had_ovf) {
                if (Q4G(DeviceSynchronize)() != Q4G(Success)) rank_ok = false;
            } else {
                for (size_t i = 0u; i < cnt; ++i) {
                    if (snap[i] == nullptr) continue;
                    sync_stream_checked(snap[i]);
                }
                if (had_def) sync_stream_checked(nullptr);
            }
            if (!rank_ok) {
                ok = false;
                drain_unsafe_rank_flag[r].store(1u, std::memory_order_release);
            }
        }
        (void) Q4G(GetLastError)();
        eager_reads_pending = false;
        if (!ok || host_pool.is_poisoned() || rank_pool.is_poisoned()) {
            // A05: Latch unsafe endpoints on ALL ranks whenever group retirement fails!
            for (int r = 0; r < n; ++r) {
                drain_unsafe_rank_flag[r].store(1u, std::memory_order_release);
            }
            quarantined.store(true, std::memory_order_release);
            invalidate_all_graphs();
            return false;
        }
        send_bank_pending[0] = false;
        send_bank_pending[1] = false;
        fast_bank_pending[0] = false;
        fast_bank_pending[1] = false;
        clear_fast_bank_stream_tracking();
        return true;
    }

    void clear_fast_bank_stream_tracking() noexcept {
        for (int b = 0; b < 2; ++b) {
            for (int s = 0; s < 2; ++s) {
                for (int r = 0; r < q4k_tp_max_ranks; ++r) {
                    fast_bank_done_stream[b][s][r]     = nullptr;
                    has_fast_bank_done_stream[b][s][r] = false;
                }
            }
        }
    }

    void reset_fast_host_ctrl_on_host() noexcept {
        if (!fast_1k_host_mapped) return;
        for (int sl = 0; sl < 2; ++sl) {
            if (h_fast_host_mem[sl] != nullptr && fast_host_layout.total_bytes > fast_host_layout.off_flag) {
                std::memset(h_fast_host_mem[sl] + fast_host_layout.off_flag, 0,
                            fast_host_layout.total_bytes - fast_host_layout.off_flag);
            }
        }
#if !defined(__SANITIZE_THREAD__)
        std::atomic_thread_fence(std::memory_order_release);
#endif
    }

    // A07 / R50: Wait for prior readers on send bank `bank` WITHOUT clearing send_bank_pending early (n >= 1!).
    void wait_send_bank_if_needed(int bank, const q4g_stream_t * st, bool record_fork_join) {
        if (record_fork_join || bank < 0 || bank > 1 || !send_bank_pending[bank]) return;
        const int n = (int) devices.size();
        if (n < 1) return;
        const int cur = send_bank_active_set[bank];
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
            for (int p = 0; p < n; ++p) {
                if (send_bank_done_ev[bank][cur][(size_t) p] != nullptr) {
                    Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], send_bank_done_ev[bank][cur][(size_t) p], 0));
                }
            }
        }
        ++send_bank_waits;
    }

    void record_send_bank_done(int bank, const q4g_stream_t * st, bool record_fork_join) {
        if (record_fork_join || bank < 0 || bank > 1) return;
        const int n = (int) devices.size();
        if (n < 1) return;
        const int next = send_bank_active_set[bank] ^ 1;
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
            if (test_fail_replay_bank_record && r == n - 1) {
                test_fail_replay_bank_record = false;
                throw std::runtime_error("TpA2aCommunicator: injected send-bank EventRecord failure");
            }
            if (send_bank_done_ev[bank][next][(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(EventRecord)(send_bank_done_ev[bank][next][(size_t) r], st[r]));
            }
        }
        send_bank_active_set[bank] = next;
        send_bank_pending[bank]    = true;
    }

    void ensure_host_summer_buffers(int n0, int n1, int primary) {
        if (host_summer_alloc) return;
        const int    n          = (int) devices.size();
        const size_t bf16_bytes = slot_stride * sizeof(uint16_t);
        const size_t f32_bytes  = max_floats * sizeof(float);
        for (int r = 0; r < n; ++r) {
            h_partials_buf[(size_t) r]  = q4g_tp_alloc_numa_pinned(bf16_bytes, rank_numa_node[(size_t) r]);
            h_partials_ptrs[(size_t) r] = h_partials_buf[(size_t) r].ptr;
            Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&h2d_streams[(size_t) r], Q4G(StreamNonBlocking)));
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_h2d_bf16[(size_t) r]), bf16_bytes));
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&d_unpack_stage[(size_t) r]), f32_bytes));
            for (int st = 0; st < 8; ++st) {
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&stripe_ev[st][(size_t) r], Q4G(EventDisableTiming)));
            }
        }
        host_pool.set_numa_nodes(n0, n1, primary);
        h_reduced_buf[0]  = q4g_tp_alloc_numa_pinned(bf16_bytes, primary);
        host_summer_alloc = true;
        ensure_teardown_qnode_capacity();
    }

    // R36: Zero-allocation noexcept teardown using pre-allocated & pre-reserved `teardown_qnode`.
    void release_all() noexcept {
        rank_pool.shutdown();
        host_pool.shutdown();
        const int n        = (int) devices.size();
        const bool drained = retire_all_streams_best_effort();
        if (!drained) {
            // A05 / R36: Drain failed during teardown; transfer ALL handles into pre-allocated teardown_qnode
            // with ZERO heap allocations!
            TpQuarantinedResources * qn = teardown_qnode.get();
            auto push_dev = [&](int dev, auto *& ptr) noexcept {
                if (ptr != nullptr) {
                    if (qn != nullptr && qn->dev_ptrs.size() < qn->dev_ptrs.capacity()) {
                        qn->dev_ptrs.push_back({ dev, static_cast<void *>(ptr) });
                    }
                    ptr = nullptr;
                }
            };
            auto push_ev = [&](int dev, q4g_event_t & ev) noexcept {
                if (ev != nullptr) {
                    if (qn != nullptr && qn->events.size() < qn->events.capacity()) {
                        qn->events.push_back({ dev, ev });
                    }
                    ev = nullptr;
                }
            };
            auto push_st = [&](int dev, q4g_stream_t & st) noexcept {
                if (st != nullptr) {
                    if (qn != nullptr && qn->streams.size() < qn->streams.capacity()) {
                        qn->streams.push_back({ dev, st });
                    }
                    if (qn != nullptr && qn->watch_streams.size() < qn->watch_streams.capacity()) {
                        qn->watch_streams.push_back({ dev, st });
                    }
                    st = nullptr;
                }
            };
            auto push_host = [&](void * hp) noexcept {
                if (hp != nullptr && qn != nullptr && qn->host_ptrs.size() < qn->host_ptrs.capacity()) {
                    qn->host_ptrs.push_back(hp);
                }
            };
            auto push_numa_host = [&](int dev, TpPinnedHostBuf & hb) noexcept {
                if (hb.ptr != nullptr && qn != nullptr) {
                    if (qn->numa_host_ptrs.size() < qn->numa_host_ptrs.capacity()) {
                        qn->numa_host_ptrs.push_back(
                            TpQuarantinedResources::NumaHostAlloc{ dev, hb.ptr, hb.registered });
                    }
                    hb.ptr        = nullptr;
                    hb.registered = false;
                }
            };
            // R42: Attach ALL unretired external/caller streams (via owned proof events) and default/overflow
            // device-wide completion proofs so reclamation NEVER frees buffers solely because internal streams are idle!
            for (int r = 0; r < n; ++r) {
                const int dev = devices[(size_t) r];
                q4g_stream_t snap[kMaxTrackedStreams] = {};
                size_t       cnt                      = 0u;
                bool         had_def                  = false;
                bool         had_ovf                  = false;
                {
                    std::lock_guard<std::mutex> slk(stream_track_mu);
                    cnt     = touched_stream_count[r];
                    had_def = touched_default_stream[r];
                    had_ovf = touched_overflow[r];
                    for (size_t i = 0u; i < cnt; ++i) snap[i] = touched_streams[r][i];
                }
                bool need_dev_wide = had_ovf || canary_unretired;
                auto record_ext_proof = [&](q4g_stream_t ext_s, size_t ev_slot) noexcept {
                    q4g_event_t & ev = ext_watch_ev[r][ev_slot];
                    if (ev != nullptr && Q4G(SetDevice)(dev) == Q4G(Success) &&
                        Q4G(EventRecord)(ev, ext_s) == Q4G(Success)) {
                        if (qn != nullptr && qn->watch_events.size() < qn->watch_events.capacity()) {
                            qn->watch_events.push_back(TpQuarantinedResources::WatchEvent{
                                dev, ev, reinterpret_cast<uintptr_t>(ext_s) });
                            ev = nullptr;
                        } else {
                            need_dev_wide = true;
                        }
                    } else {
                        (void) Q4G(GetLastError)();
                        need_dev_wide = true;
                    }
                };
                if (!had_ovf) {
                    for (size_t i = 0u; i < cnt; ++i) {
                        if (snap[i] != nullptr) record_ext_proof(snap[i], i);
                    }
                    if (had_def) {
                        record_ext_proof(nullptr, kMaxTrackedStreams);
                    }
                }
                if (need_dev_wide && qn != nullptr) {
                    if (qn->watch_devices_wide.size() < qn->watch_devices_wide.capacity()) {
                        qn->watch_devices_wide.push_back(dev);
                    } else {
                        qn->unrecoverable_hold = true;
                    }
                }
                // Quarantine any remaining unused ext_watch_ev handles cleanly.
                for (size_t i = 0u; i <= kMaxTrackedStreams; ++i) {
                    push_ev(dev, ext_watch_ev[r][i]);
                }
            }
            {
                std::lock_guard<std::mutex> glk(graphs_mu);
                for (auto & g : graphs) {
                    if (g.exec != nullptr && !devices.empty()) {
                        if (qn != nullptr && qn->graph_execs.size() < qn->graph_execs.capacity()) {
                            qn->graph_execs.push_back({ devices[0], g.exec });
                        }
                        g.exec = nullptr;
                        g.live = false;
                    }
                }
            }
            if (fork_ev != nullptr && !devices.empty()) {
                push_ev(devices[0], fork_ev);
            }
            for (size_t ci = 0u; ci < kMaxRetireCheckpoints; ++ci) {
                for (int r = 0; r < n; ++r) {
                    push_ev(devices[(size_t) r], retire_cps[ci].ev[r]);
                    push_ev(devices[(size_t) r], fast_retire_cps[ci].ev[r]);
                }
                retire_cps[ci].armed      = false;
                fast_retire_cps[ci].armed = false;
            }
            for (int r = 0; r < n; ++r) {
                const int dev = devices[(size_t) r];
                if (r < (int) ready_ev.size()) push_ev(dev, ready_ev[(size_t) r]);
                if (r < (int) ready_ev_alt.size()) push_ev(dev, ready_ev_alt[(size_t) r]);
                if (r < (int) done_ev.size()) push_ev(dev, done_ev[(size_t) r]);
                if (r < (int) eager_done_ev.size()) push_ev(dev, eager_done_ev[(size_t) r]);
                if (r < (int) push_done_ev.size()) push_ev(dev, push_done_ev[(size_t) r]);
                if (r < (int) rank_stream_handoff_ev.size()) push_ev(dev, rank_stream_handoff_ev[(size_t) r]);
                for (int b = 0; b < 2; ++b) {
                    for (int s = 0; s < 2; ++s) {
                        if (r < (int) send_bank_done_ev[b][s].size()) push_ev(dev, send_bank_done_ev[b][s][(size_t) r]);
                        if (r < (int) fast_bank_done_ev[b][s].size()) push_ev(dev, fast_bank_done_ev[b][s][(size_t) r]);
                    }
                }
                for (int st = 0; st < 8; ++st) {
                    if (r < (int) stripe_ev[st].size()) push_ev(dev, stripe_ev[st][(size_t) r]);
                }
                if (r < (int) streams.size()) push_st(dev, streams[(size_t) r]);
                if (r < (int) h2d_streams.size()) push_st(dev, h2d_streams[(size_t) r]);
                if (r < (int) d_send_bf16.size()) push_dev(dev, d_send_bf16[(size_t) r]);
                if (r < (int) d_h2d_bf16.size()) push_dev(dev, d_h2d_bf16[(size_t) r]);
                if (r < (int) d_unpack_stage.size()) push_dev(dev, d_unpack_stage[(size_t) r]);
                if (r < (int) d_recv_bf16.size()) {
                    for (auto *& p : d_recv_bf16[(size_t) r]) push_dev(dev, p);
                }
                for (int sl = 0; sl < 2; ++sl) {
                    if (r < (int) d_fast_buf[sl].size()) push_dev(dev, d_fast_buf[sl][(size_t) r]);
                    if (r < (int) d_fast_flag[sl].size()) push_dev(dev, d_fast_flag[sl][(size_t) r]);
                    if (r < (int) d_fast_stage[sl].size()) push_dev(dev, d_fast_stage[sl][(size_t) r]);
                    if (r < (int) d_fast_commit_votes[sl].size()) push_dev(dev, d_fast_commit_votes[sl][(size_t) r]);
                    if (r < (int) d_fast_coord_decisions[sl].size()) push_dev(dev, d_fast_coord_decisions[sl][(size_t) r]);
                    if (r < (int) d_fast_commit_acks[sl].size()) push_dev(dev, d_fast_commit_acks[sl][(size_t) r]);
                    if (r < (int) d_fast_commit_decisions[sl].size()) push_dev(dev, d_fast_commit_decisions[sl][(size_t) r]);
                    if (r < (int) d_rs_recv[sl].size()) push_dev(dev, d_rs_recv[sl][(size_t) r]);
                    if (r < (int) d_sync_recv[sl].size()) push_dev(dev, d_sync_recv[sl][(size_t) r]);
                }
                if (r < (int) d_sync_flags.size()) push_dev(dev, d_sync_flags[(size_t) r]);
                if (r < (int) d_sync_seq.size()) push_dev(dev, d_sync_seq[(size_t) r]);
                if (r < (int) d_sync_stage.size()) push_dev(dev, d_sync_stage[(size_t) r]);
                if (r < (int) d_sync_commit_votes.size()) push_dev(dev, d_sync_commit_votes[(size_t) r]);
                if (r < (int) d_sync_coord_decisions.size()) push_dev(dev, d_sync_coord_decisions[(size_t) r]);
                if (r < (int) d_sync_commit_acks.size()) push_dev(dev, d_sync_commit_acks[(size_t) r]);
                if (r < (int) d_sync_commit_decisions.size()) push_dev(dev, d_sync_commit_decisions[(size_t) r]);
                if (r < (int) d_bar_recv_bf16.size()) push_dev(dev, d_bar_recv_bf16[(size_t) r]);
                if (r < (int) d_bar_flags.size()) push_dev(dev, d_bar_flags[(size_t) r]);
                if (r < (int) d_bar_seq.size()) push_dev(dev, d_bar_seq[(size_t) r]);
                if (r < (int) d_bar_stage.size()) push_dev(dev, d_bar_stage[(size_t) r]);
                if (r < (int) d_bar_commit_votes.size()) push_dev(dev, d_bar_commit_votes[(size_t) r]);
                if (r < (int) d_bar_coord_decisions.size()) push_dev(dev, d_bar_coord_decisions[(size_t) r]);
                if (r < (int) d_bar_commit_acks.size()) push_dev(dev, d_bar_commit_acks[(size_t) r]);
                if (r < (int) d_bar_commit_decisions.size()) push_dev(dev, d_bar_commit_decisions[(size_t) r]);
                if (r < (int) d_fault_winner.size()) push_dev(dev, d_fault_winner[(size_t) r]);
                if (r < (int) d_fault.size()) d_fault[(size_t) r] = nullptr;
            }
            if (h_fault != nullptr) {
                push_host(h_fault);
                h_fault = nullptr;
            }
            for (int sl = 0; sl < 2; ++sl) {
                if (h_fast_host_mem[sl] != nullptr) {
                    push_host(h_fast_host_mem[sl]);
                    h_fast_host_mem[sl] = nullptr;
                }
                std::fill(d_fast_host_buf[sl].begin(), d_fast_host_buf[sl].end(), nullptr);
                std::fill(d_fast_host_flag[sl].begin(), d_fast_host_flag[sl].end(), nullptr);
                std::fill(d_fast_host_votes[sl].begin(), d_fast_host_votes[sl].end(), nullptr);
                std::fill(d_fast_host_coord_dec[sl].begin(), d_fast_host_coord_dec[sl].end(), nullptr);
                std::fill(d_fast_host_acks[sl].begin(), d_fast_host_acks[sl].end(), nullptr);
                std::fill(d_fast_host_peer_dec[sl].begin(), d_fast_host_peer_dec[sl].end(), nullptr);
            }
            const int d0 = devices.empty() ? -1 : devices[0];
            for (size_t r = 0; r < h_partials_buf.size(); ++r) {
                push_numa_host((r < devices.size()) ? devices[r] : d0, h_partials_buf[r]);
            }
            h_partials_ptrs.clear();
            for (int idx = 0; idx < 2; ++idx) {
                push_numa_host(d0, h_reduced_buf[idx]);
            }
            if (teardown_qnode != nullptr) {
                q4g_tp_quarantine_push_node(teardown_qnode.release());
            }
            fast_1k_enabled         = false;
            fast_1k_host_mapped     = false;
            fast_1k_host_mapped_2pc = false;
            clear_fast_bank_stream_tracking();
            device_sync_ready = false;
            all_fault_ready   = false;
            rs_recv_ready     = false;
            bar_ready         = false;
            host_summer_alloc = false;
            (void) Q4G(GetLastError)();
            return;
        }
        teardown_qnode.reset();
        {
            std::lock_guard<std::mutex> glk(graphs_mu);
            for (auto & g : graphs) {
                if (g.exec != nullptr) {
                    if (!devices.empty()) (void) Q4G(SetDevice)(devices[0]);
                    (void) Q4G(GraphExecDestroy)(g.exec);
                    g.exec = nullptr;
                    g.live = false;
                }
            }
        }
        if (fork_ev != nullptr) {
            if (!devices.empty()) (void) Q4G(SetDevice)(devices[0]);
            (void) Q4G(EventDestroy)(fork_ev);
            fork_ev = nullptr;
        }
        for (size_t ci = 0u; ci < kMaxRetireCheckpoints; ++ci) {
            for (int r = 0; r < n; ++r) {
                if (retire_cps[ci].ev[r] != nullptr) {
                    (void) Q4G(SetDevice)(devices[(size_t) r]);
                    (void) Q4G(EventDestroy)(retire_cps[ci].ev[r]);
                    retire_cps[ci].ev[r] = nullptr;
                }
                if (fast_retire_cps[ci].ev[r] != nullptr) {
                    (void) Q4G(SetDevice)(devices[(size_t) r]);
                    (void) Q4G(EventDestroy)(fast_retire_cps[ci].ev[r]);
                    fast_retire_cps[ci].ev[r] = nullptr;
                }
            }
            retire_cps[ci].armed      = false;
            fast_retire_cps[ci].armed = false;
        }
        for (int r = 0; r < n; ++r) {
            (void) Q4G(SetDevice)(devices[(size_t) r]);
            for (size_t i = 0u; i <= kMaxTrackedStreams; ++i) {
                if (ext_watch_ev[r][i] != nullptr) {
                    (void) Q4G(EventDestroy)(ext_watch_ev[r][i]);
                    ext_watch_ev[r][i] = nullptr;
                }
            }
            auto destroy_ev = [&](std::vector<q4g_event_t> & v) noexcept {
                if (r < (int) v.size() && v[(size_t) r] != nullptr) {
                    (void) Q4G(EventDestroy)(v[(size_t) r]);
                    v[(size_t) r] = nullptr;
                }
            };
            destroy_ev(ready_ev);
            destroy_ev(ready_ev_alt);
            destroy_ev(done_ev);
            destroy_ev(eager_done_ev);
            destroy_ev(push_done_ev);
            destroy_ev(rank_stream_handoff_ev);
            for (int bank = 0; bank < 2; ++bank) {
                for (int set = 0; set < 2; ++set) {
                    destroy_ev(send_bank_done_ev[bank][set]);
                    destroy_ev(fast_bank_done_ev[bank][set]);
                }
            }
            for (int st = 0; st < 8; ++st) {
                destroy_ev(stripe_ev[st]);
            }
            if (r < (int) streams.size() && streams[r] != nullptr) {
                (void) Q4G(StreamDestroy)(streams[r]);
                streams[r] = nullptr;
            }
            if (r < (int) h2d_streams.size() && h2d_streams[r] != nullptr) {
                (void) Q4G(StreamDestroy)(h2d_streams[r]);
                h2d_streams[r] = nullptr;
            }
            auto free_vec = [&](auto & vec) noexcept {
                if (r < (int) vec.size() && vec[(size_t) r] != nullptr) {
                    (void) Q4G(Free)(vec[(size_t) r]);
                    vec[(size_t) r] = nullptr;
                }
            };
            free_vec(d_send_bf16);
            free_vec(d_h2d_bf16);
            free_vec(d_unpack_stage);
            if (r < (int) d_recv_bf16.size()) {
                for (auto *& p : d_recv_bf16[r]) {
                    if (p != nullptr) {
                        (void) Q4G(Free)(p);
                        p = nullptr;
                    }
                }
            }
            for (int sl = 0; sl < 2; ++sl) {
                free_vec(d_fast_buf[sl]);
                free_vec(d_fast_flag[sl]);
                free_vec(d_fast_stage[sl]);
                free_vec(d_fast_commit_votes[sl]);
                free_vec(d_fast_coord_decisions[sl]);
                free_vec(d_fast_commit_acks[sl]);
                free_vec(d_fast_commit_decisions[sl]);
                free_vec(d_rs_recv[sl]);
                free_vec(d_sync_recv[sl]);
            }
            free_vec(d_sync_flags);
            free_vec(d_sync_seq);
            free_vec(d_sync_stage);
            free_vec(d_sync_commit_votes);
            free_vec(d_sync_coord_decisions);
            free_vec(d_sync_commit_acks);
            free_vec(d_sync_commit_decisions);
            free_vec(d_bar_recv_bf16);
            free_vec(d_bar_flags);
            free_vec(d_bar_seq);
            free_vec(d_bar_stage);
            free_vec(d_bar_commit_votes);
            free_vec(d_bar_coord_decisions);
            free_vec(d_bar_commit_acks);
            free_vec(d_bar_commit_decisions);
            free_vec(d_fault_winner);
            if (r < (int) d_fault.size()) {
                d_fault[(size_t) r] = nullptr;
            }
        }
        fast_1k_enabled         = false;
        fast_1k_host_mapped     = false;
        fast_1k_host_mapped_2pc = false;
        for (int sl = 0; sl < 2; ++sl) {
            if (h_fast_host_mem[sl] != nullptr) {
                (void) q4g_free_host(h_fast_host_mem[sl]);
                h_fast_host_mem[sl] = nullptr;
            }
            std::fill(d_fast_host_buf[sl].begin(), d_fast_host_buf[sl].end(), nullptr);
            std::fill(d_fast_host_flag[sl].begin(), d_fast_host_flag[sl].end(), nullptr);
            std::fill(d_fast_host_votes[sl].begin(), d_fast_host_votes[sl].end(), nullptr);
            std::fill(d_fast_host_coord_dec[sl].begin(), d_fast_host_coord_dec[sl].end(), nullptr);
            std::fill(d_fast_host_acks[sl].begin(), d_fast_host_acks[sl].end(), nullptr);
            std::fill(d_fast_host_peer_dec[sl].begin(), d_fast_host_peer_dec[sl].end(), nullptr);
        }
        device_sync_ready    = false;
        all_fault_ready      = false;
        if (h_fault != nullptr) {
            (void) q4g_free_host(h_fault);
            h_fault = nullptr;
        }
        rs_recv_ready        = false;
        bar_ready            = false;
        host_summer_alloc    = false;
        send_bank_pending[0] = false;
        send_bank_pending[1] = false;
        fast_bank_pending[0] = false;
        fast_bank_pending[1] = false;
        clear_fast_bank_stream_tracking();
        for (auto & hb : h_partials_buf) {
            q4g_tp_free_numa_pinned(hb);
        }
        h_partials_ptrs.clear();
        q4g_tp_free_numa_pinned(h_reduced_buf[0]);
        q4g_tp_free_numa_pinned(h_reduced_buf[1]);
        (void) Q4G(GetLastError)();
    }

    static bool tp_ptr_ranges_overlap(const void * a, const void * b, size_t bytes) noexcept {
        if (a == nullptr || b == nullptr || bytes == 0u) return false;
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
        const uintptr_t a1 = (a0 <= UINTPTR_MAX - bytes) ? (a0 + bytes) : UINTPTR_MAX;
        const uintptr_t b1 = (b0 <= UINTPTR_MAX - bytes) ? (b0 + bytes) : UINTPTR_MAX;
        return a0 < b1 && b0 < a1;
    }

    void validate_args(const std::vector<const float *> &rank_in,
                       const std::vector<float *> &rank_out,
                       size_t n_floats,
                       const std::vector<const float *> &rank_residual) {
        const size_t n = devices.size();
        if (rank_in.size() != n || rank_out.size() != n) {
            { std::lock_guard<std::mutex> alk(rank_agree_mu); last_call = LastCallInfo{}; }
            throw std::invalid_argument("TpA2aCommunicator: rank_in/rank_out size mismatch");
        }
        if (!rank_residual.empty() && rank_residual.size() != n) {
            { std::lock_guard<std::mutex> alk(rank_agree_mu); last_call = LastCallInfo{}; }
            throw std::invalid_argument("TpA2aCommunicator: rank_residual size mismatch");
        }
        if (n_floats > max_floats) {
            { std::lock_guard<std::mutex> alk(rank_agree_mu); last_call = LastCallInfo{}; }
            throw std::invalid_argument("TpA2aCommunicator: n_floats exceeds pre-allocated max_floats");
        }
        if (n_floats > 0u) {
            const size_t f32_bytes = n_floats * sizeof(float);
            for (size_t r = 0; r < n; ++r) {
                if (rank_in[r] == nullptr || rank_out[r] == nullptr) {
                    { std::lock_guard<std::mutex> alk(rank_agree_mu); last_call = LastCallInfo{}; }
                    throw std::invalid_argument("TpA2aCommunicator: null rank_in or rank_out pointer");
                }
                if (!rank_residual.empty() && rank_residual[r] != nullptr &&
                    rank_out[r] != rank_residual[r] &&
                    tp_ptr_ranges_overlap(rank_out[r], rank_residual[r], f32_bytes)) {
                    { std::lock_guard<std::mutex> alk(rank_agree_mu); last_call = LastCallInfo{}; }
                    throw std::invalid_argument("TpA2aCommunicator: shifted partial overlap between rank_out and rank_residual");
                }
            }
        }
    }

    void maybe_fail_launch_rank(int r) {
        if (test_fail_launch_rank == r) {
            test_fail_launch_rank = -1;
            throw std::runtime_error("TpA2aCommunicator: injected launch failure on rank " + std::to_string(r));
        }
    }

    // A04 / N05 / R33: Emit a single validated live rank launch (used by concurrent rendezvous, staged groups,
    // capture emission, and canaries).
    void emit_rank_launch_unchecked(const LiveRankLaunchSpec & sp, bool is_cap) {
#if defined(Q4_GPU_EMU)
        std::lock_guard<std::mutex> emu_lk(emu_rt_mu);
#endif
        const int n = (int) devices.size();
        const int r = sp.rank;
        Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
        order_rank_stream_switch(r, sp.stream, is_cap);
        maybe_fail_launch_rank(r);
        gpu_launches.fetch_add(1u, std::memory_order_relaxed);

        if (sp.rec.kind == RankOpKind::GraphBarrier) {
            q4a_tp_push_barrier_bf16 a{};
            a.src             = sp.in_ptr;
            a.dst             = sp.out_ptr;
            a.stage_dst       = d_bar_stage[(size_t) r];
            a.residual        = sp.res_ptr;
            a.d_seq           = d_bar_seq[(size_t) r];
            a.d_fault         = d_fault[(size_t) r];
            a.d_fault_winner  = d_fault_winner[(size_t) r];
            a.timeout_ticks   = bar_timeout_ticks;
            a.seq_off         = sp.seq_off;
            a.slot_stride_u16 = (uint32_t) bar_slot_stride;
            a.n               = (uint32_t) sp.n_floats;
            a.my_rank         = r;
            a.n_ranks         = n;
            const size_t rank_recv_span = (size_t) q4k_tp_bar_slots * bar_slot_stride;
            const size_t rank_flag_span = (size_t) q4k_tp_bar_slots * (size_t) q4k_tp_bar_max_blocks *
                                          (size_t) q4k_tp_bar_flag_stride;
            for (int p = 0; p < n; ++p) {
                a.peer_recv[p] = d_bar_recv_bf16[(size_t) p] + (size_t) r * rank_recv_span;
                a.my_recv[p]   = d_bar_recv_bf16[(size_t) r] + (size_t) p * rank_recv_span;
                a.peer_flag[p] = d_bar_flags[(size_t) p] + (size_t) r * rank_flag_span;
                a.my_flag[p]   = d_bar_flags[(size_t) r] + (size_t) p * rank_flag_span;
            }
            uint32_t gx = 1u;
            const bool can_1cta_bar =
#if !defined(Q4_GPU_EMU)
                (sp.n_floats <= 16384u && (sp.n_floats & 7u) == 0u);
#else
                (sp.n_floats <= 4096u && (sp.n_floats & 7u) == 0u);
#endif
            if (!can_1cta_bar) {
                const uint32_t n_q = ((uint32_t) sp.n_floats + 3u) >> 2;
                gx = (n_q + (uint32_t) q4k_tp_nt - 1u) / (uint32_t) q4k_tp_nt;
                if (gx < 1u) gx = 1u;
                if (gx > (uint32_t) q4k_tp_bar_max_blocks) gx = (uint32_t) q4k_tp_bar_max_blocks;
            }
            q4a_tp_2pc_header bar_hdr{};
            bar_hdr.d_seq_u32       = d_bar_seq[(size_t) r];
            bar_hdr.seq_off         = sp.seq_off;
            bar_hdr.coord_votes     = d_bar_commit_votes[0];
            bar_hdr.coord_decisions = d_bar_coord_decisions[0];
            bar_hdr.coord_acks      = d_bar_commit_acks[0];
            bar_hdr.d_fault         = d_fault[(size_t) r];
            bar_hdr.d_fault_winner  = d_fault_winner[(size_t) r];
            bar_hdr.timeout_ticks   = bar_timeout_ticks;
            bar_hdr.algo_id         = q4k_tp_algo_barrier;
            bar_hdr.non_atomic_2pc  = use_non_atomic_2pc ? 1u : 0u;
            bar_hdr.my_rank         = r;
            bar_hdr.n_ranks         = n;
#if defined(Q4_GPU_EMU)
            bar_hdr.emu_pre_decide_hook = test_2pc_pre_decide;
            bar_hdr.emu_post_vote_hook  = test_2pc_post_vote;
            bar_hdr.emu_pre_copy_hook   = test_2pc_pre_copy;
            bar_hdr.emu_hook_ud         = test_2pc_hook_ud;
#endif
            for (int p = 0; p < n; ++p) {
                bar_hdr.peer_decisions[p] = d_bar_commit_decisions[(size_t) p];
            }
#if !defined(Q4_GPU_EMU)
            if (gx == 1u && sp.n_floats <= 16384u && (sp.n_floats & 7u) == 0u) {
                if (sp.n_floats <= 4096u) {
                    a.stage_dst = nullptr;
                }
                a.inline_2pc     = bar_hdr;
                a.use_inline_2pc = 1u;
                Q4_LAUNCH((&q4g_tp_push_barrier_bf16_entry<q4k_tp_nt>), dim3(1u, 1u, 1u), dim3((unsigned) q4k_tp_nt),
                          q4k_tp_bar_lds_bytes, sp.stream, a);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
#endif
            Q4_LAUNCH((&q4g_tp_push_barrier_bf16_entry<q4k_tp_nt>), dim3(gx, 1u, 1u), dim3((unsigned) q4k_tp_nt),
                      q4k_tp_bar_lds_bytes, sp.stream, a);
            Q4G_CHECK(Q4G(GetLastError)());

            q4a_tp_commit_stage_f32 ca{};
            ca.hdr       = bar_hdr;
            ca.dst       = sp.out_ptr;
            ca.stage_src = a.stage_dst;
            ca.n         = (uint32_t) sp.n_floats;
            launch_commit_stage_f32(sp.stream, ca);
            return;
        }

        const bool use_hier = sp.rec.is_hier;
        q4a_tp_push_sync_bf16 a{};
        a.src            = sp.in_ptr;
        a.dst            = sp.out_ptr;
        a.stage_dst      = d_sync_stage[(size_t) r];
        a.residual       = sp.res_ptr;
        a.local_seq      = d_sync_seq[(size_t) r];
        a.n              = (uint32_t) sp.n_floats;
        a.recv_stride    = q4k_tp_sync_max_floats;
        a.n_ranks        = n;
        a.my_rank        = r;
        a.d_fault        = d_fault[(size_t) r];
        a.d_fault_winner = d_fault_winner[(size_t) r];
        a.timeout_ticks  = sync_timeout_ticks;
        if (sp.rec.kind == RankOpKind::Hc) {
            a.hc_streams = sp.hc_streams;
            a.hc_post    = sp.hc_post;
            a.hc_norm_w  = sp.hc_norm_w;
            a.hc_E       = sp.hc_E;
            a.hc_count   = sp.hc_count;
            a.hc_eps     = sp.hc_eps;
        }
        for (int p = 0; p < n; ++p) {
            a.peer_recv0[p] = d_sync_recv[0][(size_t) p];
            a.peer_recv1[p] = d_sync_recv[1][(size_t) p];
            a.peer_flags[p] = d_sync_flags[(size_t) p];
        }
        if (use_hier) {
            a.hier_mask0  = hier_mask0;
            a.hier_mask1  = hier_mask1;
            a.hier_cnt0   = hier_cnt0;
            a.hier_cnt1   = hier_cnt1;
            a.hier_my_isl = hier_my_isl[(size_t) r];
            uint64_t p0 = 0ull, p1 = 0ull;
            for (int p = 0; p < q4k_tp_max_ranks; ++p) {
                p0 |= (uint64_t) hier_isl0[p] << (unsigned) (p * 8);
                p1 |= (uint64_t) hier_isl1[p] << (unsigned) (p * 8);
            }
            a.hier_isl0_packed = p0;
            a.hier_isl1_packed = p1;
        }
        q4a_tp_2pc_header sync_hdr{};
        sync_hdr.d_seq_u64       = d_sync_seq[(size_t) r];
        sync_hdr.coord_votes     = d_sync_commit_votes[0];
        sync_hdr.coord_decisions = d_sync_coord_decisions[0];
        sync_hdr.coord_acks      = d_sync_commit_acks[0];
        sync_hdr.d_fault         = d_fault[(size_t) r];
        sync_hdr.d_fault_winner  = d_fault_winner[(size_t) r];
        sync_hdr.timeout_ticks   = sync_timeout_ticks;
        sync_hdr.algo_id         = use_hier ? q4k_tp_algo_hier_sync : q4k_tp_algo_device_sync;
        sync_hdr.non_atomic_2pc  = use_non_atomic_2pc ? 1u : 0u;
        sync_hdr.my_rank         = r;
        sync_hdr.n_ranks         = n;
#if defined(Q4_GPU_EMU)
        sync_hdr.emu_pre_decide_hook = test_2pc_pre_decide;
        sync_hdr.emu_post_vote_hook  = test_2pc_post_vote;
        sync_hdr.emu_pre_copy_hook   = test_2pc_pre_copy;
        sync_hdr.emu_hook_ud         = test_2pc_hook_ud;
#endif
        for (int p = 0; p < n; ++p) {
            sync_hdr.peer_decisions[p] = d_sync_commit_decisions[(size_t) p];
        }
#if !defined(Q4_GPU_EMU)
        bool inline_sync_2pc =
            !use_hier && sp.n_floats > 0u && sp.n_floats <= 4096u && ((sp.n_floats & 7u) == 0u) &&
            (((uintptr_t) sp.in_ptr & 15u) == 0u);
        if (inline_sync_2pc) {
            if (sp.rec.kind == RankOpKind::Hc) {
                inline_sync_2pc = (sp.res_ptr == nullptr) && (sp.n_floats == (size_t) sp.hc_E) &&
                                  (sp.hc_E > 0u && sp.hc_E <= 4096u && ((sp.hc_E & 7u) == 0u)) &&
                                  (sp.hc_count > 0 && sp.hc_streams != nullptr && sp.hc_post != nullptr) &&
                                  (((uintptr_t) sp.hc_streams & 15u) == 0u) &&
                                  (sp.hc_norm_w == nullptr || (((uintptr_t) sp.hc_norm_w & 15u) == 0u)) &&
                                  (sp.out_ptr == nullptr || (((uintptr_t) sp.out_ptr & 15u) == 0u));
            } else {
                inline_sync_2pc = (sp.out_ptr != nullptr && (((uintptr_t) sp.out_ptr & 15u) == 0u)) &&
                                  (sp.res_ptr == nullptr || (((uintptr_t) sp.res_ptr & 15u) == 0u));
            }
        }
        if (inline_sync_2pc) {
            a.stage_dst      = nullptr;
            a.inline_2pc     = sync_hdr;
            a.use_inline_2pc = 1u;
            launch_push_sync_bf16(sp.stream, a);
            return;
        }
#endif
        launch_push_sync_bf16(sp.stream, a);

        if (sp.rec.kind == RankOpKind::Hc) {
            q4a_tp_commit_hc_f32 ch{};
            ch.hdr        = sync_hdr;
            ch.stage_src  = a.stage_dst;
            ch.dst        = (sp.out_ptr != sp.hc_streams) ? sp.out_ptr : nullptr;
            ch.hc_streams = sp.hc_streams;
            ch.hc_post    = sp.hc_post;
            ch.hc_norm_w  = sp.hc_norm_w;
            ch.hc_tokens  = (uint32_t) (sp.n_floats / sp.hc_E);
            ch.hc_E       = sp.hc_E;
            ch.hc_count   = sp.hc_count;
            ch.hc_eps     = sp.hc_eps;
            launch_commit_hc_f32(sp.stream, ch);
        } else {
            q4a_tp_commit_stage_f32 ca{};
            ca.hdr       = sync_hdr;
            ca.dst       = sp.out_ptr;
            ca.stage_src = a.stage_dst;
            ca.n         = (uint32_t) sp.n_floats;
            launch_commit_stage_f32(sp.stream, ca);
        }
    }

    // R32 / B03 / R38: Unified bounded non-blocking canary runner marking each stream outstanding BEFORE
    // EVERY async op (upload, kernel launch, AND download) and clearing ONLY on checked completion!
    bool run_bounded_canary(CanaryKind kind, TpA2aCommunicator & owner) {
        return run_bounded_canary(kind, owner, CanaryFaultInject{});
    }
    bool run_bounded_canary(CanaryKind kind, TpA2aCommunicator & owner, const CanaryFaultInject & inj) {
        const int n = (int) devices.size();
        if (n < 2 || n > q4k_tp_max_ranks) return true;
        const size_t kTestN = (kind == CanaryKind::GraphBarrier) ? 1024u : 512u;
        const uint32_t kPasses = (kind == CanaryKind::GraphBarrier) ? 8u : 1u;
        const size_t kBytes = kTestN * sizeof(float);

        // R32 / R38: Own canary quarantine node in std::unique_ptr with capacity for ALL dependent storage!
        std::unique_ptr<TpQuarantinedResources> cqnode(new TpQuarantinedResources{});
        cqnode->dev_ptrs.reserve((size_t) n * 32u + 32u);
        cqnode->host_ptrs.reserve(8u);
        cqnode->streams.reserve((size_t) n);
        cqnode->events.reserve((size_t) n * 4u);
        cqnode->watch_streams.reserve((size_t) n);
        cqnode->watch_devices_wide.reserve((size_t) n);
        if (inj.fail_alloc_before_transfer) {
            throw std::bad_alloc();
        }
        struct CanaryScopeGuard {
            bool & flag;
            ~CanaryScopeGuard() noexcept { flag = false; }
        } canary_scope{ in_bounded_canary };
        in_bounded_canary = true;

        std::vector<float *> td((size_t) n, nullptr);
        float * h_in  = nullptr;
        float * h_out = nullptr;
        std::vector<float> expected(kTestN, 0.0f);
        uint32_t stream_outstanding_mask = 0u;
        bool test_ok          = true;
        bool timed_out        = false;
        bool fatal_err        = false;
        bool caught_exception = false;

        const uint64_t saved_bar_to  = bar_timeout_ticks;
        const uint64_t saved_sync_to = sync_timeout_ticks;
        const uint64_t saved_f1k_to  = fast_1k_timeout_ticks;
        if (bar_timeout_ticks == 0u)     bar_timeout_ticks     = (1ULL << 30);
        if (sync_timeout_ticks == 0u)    sync_timeout_ticks    = (1ULL << 30);
        if (fast_1k_timeout_ticks == 0u) fast_1k_timeout_ticks = (1ULL << 30);

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(q4g_tp_p2p_probe_timeout_ms());

        auto wait_rank_ev_bounded = [&](int r, bool inject_query_err) noexcept -> TpProbeWaitStatus {
            if (inject_query_err) {
                fatal_err = true;
                return TpProbeWaitStatus::FatalError;
            }
            if (Q4G(SetDevice)(devices[(size_t) r]) != Q4G(Success)) {
                fatal_err = true;
                return TpProbeWaitStatus::FatalError;
            }
#if defined(Q4_GPU_EMU)
            if (inj.delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(inj.delay_ms));
            }
            if (Q4G(EventQuery)(done_ev[(size_t) r]) != Q4G(Success)) {
                fatal_err = true;
                return TpProbeWaitStatus::FatalError;
            }
            return TpProbeWaitStatus::Completed;
#else
            for (;;) {
                const q4g_error_t q = Q4G(EventQuery)(done_ev[(size_t) r]);
                if (q == Q4G(Success)) return TpProbeWaitStatus::Completed;
                if (q != Q4G(ErrorNotReady)) {
                    fatal_err = true;
                    return TpProbeWaitStatus::FatalError;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    timed_out = true;
                    return TpProbeWaitStatus::TimedOut;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
#endif
        };

        auto retire_outstanding_bounded = [&]() noexcept {
            for (int r = 0; r < n; ++r) {
                const uint32_t rbit = (1u << (unsigned) r);
                if ((stream_outstanding_mask & rbit) == 0u) continue;
                if (timed_out || fatal_err) continue;
                if (Q4G(SetDevice)(devices[(size_t) r]) != Q4G(Success)) continue;
                if (Q4G(EventRecord)(done_ev[(size_t) r], streams[(size_t) r]) == Q4G(Success)) {
                    if (wait_rank_ev_bounded(r, false) == TpProbeWaitStatus::Completed) {
                        stream_outstanding_mask &= ~rbit;
                    }
                } else {
                    for (;;) {
                        const q4g_error_t sq = Q4G(StreamQuery)(streams[(size_t) r]);
                        if (sq == Q4G(Success)) {
                            stream_outstanding_mask &= ~rbit;
                            break;
                        }
                        if (sq != Q4G(ErrorNotReady)) {
                            fatal_err = true;
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) {
                            timed_out = true;
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
            }
            (void) Q4G(GetLastError)();
        };

        try {
            Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_in), kBytes));
            Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&h_out), kBytes));
            for (size_t i = 0; i < kTestN; ++i) {
                float s = 0.0f;
                for (int r = 0; r < n; ++r) {
                    const float v = (float) (r + 1) * 0.125f + (float) ((i % 17u) + 1u) * 0.03125f;
                    s += q4::bf16_to_fp32(q4::fp32_to_bf16(v));
                }
                for (uint32_t pass = 1u; pass < kPasses; ++pass) {
                    s = (float) n * q4::bf16_to_fp32(q4::fp32_to_bf16(s));
                }
                expected[i] = s;
            }
            // R32: Mark stream outstanding BEFORE the VERY FIRST upload MemcpyAsync!
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&td[(size_t) r]), kBytes));
                for (size_t i = 0; i < kTestN; ++i) {
                    h_in[i] = (float) (r + 1) * 0.125f + (float) ((i % 17u) + 1u) * 0.03125f;
                }
                const uint32_t rbit = (1u << (unsigned) r);
                stream_outstanding_mask |= rbit;
                Q4G_CHECK(Q4G(MemcpyAsync)(td[(size_t) r], h_in, kBytes, Q4G(MemcpyHostToDevice), streams[(size_t) r]));
                if (inj.fail_side == 1 && inj.fail_op == 1 && r == 0) {
                    fatal_err = true;
                    throw std::runtime_error("TpA2aCommunicator: injected canary upload EventRecord failure");
                }
                Q4G_CHECK(Q4G(EventRecord)(done_ev[(size_t) r], streams[(size_t) r]));
                const bool inj_q = (inj.fail_side == 1 && inj.fail_op == 2 && r == 0);
                if (wait_rank_ev_bounded(r, inj_q) != TpProbeWaitStatus::Completed) {
                    test_ok = false;
                    break;
                }
                stream_outstanding_mask &= ~rbit;
            }

            if (test_ok) {
                std::vector<void *> sv((size_t) n);
                for (int r = 0; r < n; ++r) {
                    sv[(size_t) r] = streams[(size_t) r];
                    stream_outstanding_mask |= (1u << (unsigned) r);
                }
                if (kind == CanaryKind::GraphBarrier) {
                    owner.graph_barrier_begin_step(sv, kPasses);
                    const uint64_t ggen = owner.begin_rank_group(false);
                    for (uint32_t pass = 0u; pass < kPasses; ++pass) {
#if defined(Q4_GPU_EMU)
                        const uint32_t pseq = (uint32_t) (bar_host_seq - kPasses + pass);
                        const uint32_t slot = pseq & (uint32_t) (q4k_tp_bar_slots - 1);
                        const size_t rank_recv_span = (size_t) q4k_tp_bar_slots * bar_slot_stride;
                        for (int sr = 0; sr < n; ++sr) {
                            for (int dr = 0; dr < n; ++dr) {
                                uint16_t * dst_bf = d_bar_recv_bf16[(size_t) dr] + (size_t) sr * rank_recv_span +
                                                    (size_t) slot * bar_slot_stride;
                                for (size_t i = 0; i < kTestN; ++i) dst_bf[i] = q4::fp32_to_bf16(td[(size_t) sr][i]);
                            }
                        }
                        owner.test_preseed_bar_flags_emu(pseq);
                        owner.test_preseed_bar_commit_emu((uint64_t) pseq, true, true);
#endif
                        for (int r = 0; r < n; ++r) {
                            owner.graph_barrier_all_reduce_rank(r, sv[(size_t) r], td[(size_t) r], td[(size_t) r],
                                                                kTestN, pass, nullptr, ggen);
                        }
                    }
                    owner.end_rank_group(ggen);
                } else if (kind == CanaryKind::Fast1k) {
                    std::vector<const float *> ctd((size_t) n);
                    for (int r = 0; r < n; ++r) ctd[(size_t) r] = td[(size_t) r];
#if defined(Q4_GPU_EMU)
                    const uint64_t fseq = fast_seq + 1u;
                    const int      slot = (int) (fseq & 1u);
                    const size_t   csl  = (size_t) (fseq & (q4k_tp_2pc_slots - 1u));
                    if (fast_1k_host_mapped && h_fast_host_mem[slot] != nullptr) {
                        uint16_t * hbuf  = reinterpret_cast<uint16_t *>(h_fast_host_mem[slot]);
                        uint64_t * hflag = reinterpret_cast<uint64_t *>(h_fast_host_mem[slot] + fast_host_layout.off_flag);
                        for (int sr = 0; sr < n; ++sr) {
                            uint16_t * dst_bf = hbuf + (size_t) sr * kFast1kMaxFloats;
                            for (size_t i = 0; i < kTestN; ++i) dst_bf[i] = q4::fp32_to_bf16(td[(size_t) sr][i]);
                            hflag[(size_t) sr * kFast1kFlagStrideU64] = fseq;
                        }
                    } else {
                        for (int sr = 0; sr < n; ++sr) {
                            for (int dr = 0; dr < n; ++dr) {
                                uint16_t * dst_bf = d_fast_buf[slot][(size_t) dr] + (size_t) sr * kFast1kMaxFloats;
                                for (size_t i = 0; i < kTestN; ++i) dst_bf[i] = q4::fp32_to_bf16(td[(size_t) sr][i]);
                            }
                            for (int p = 0; p < n; ++p) d_fast_flag[slot][(size_t) sr][p] = fseq;
                        }
                    }
                    if (fast_1k_host_mapped_2pc && h_fast_host_mem[slot] != nullptr) {
                        uint64_t * hvotes = reinterpret_cast<uint64_t *>(h_fast_host_mem[slot] + fast_host_layout.off_votes);
                        uint64_t * hcoord = reinterpret_cast<uint64_t *>(h_fast_host_mem[slot] + fast_host_layout.off_coord_dec);
                        uint64_t * hacks  = reinterpret_cast<uint64_t *>(h_fast_host_mem[slot] + fast_host_layout.off_acks);
                        uint64_t * hpeer  = reinterpret_cast<uint64_t *>(h_fast_host_mem[slot] + fast_host_layout.off_peer_dec);
                        for (int sr = 0; sr < n; ++sr) {
                            hpeer[(size_t) sr * (size_t) q4k_tp_2pc_slots + csl] = q4k_tp_2pc_commit_token(fseq);
                            hvotes[csl * (size_t) q4k_tp_max_ranks + (size_t) sr] = q4k_tp_2pc_ok_vote(fseq);
                            hacks[csl * (size_t) q4k_tp_max_ranks + (size_t) sr]  = fseq;
                        }
                        hcoord[csl] = q4k_tp_2pc_commit_token(fseq);
                    } else {
                        for (int sr = 0; sr < n; ++sr) {
                            d_fast_commit_decisions[slot][(size_t) sr][csl] = q4k_tp_2pc_commit_token(fseq);
                            d_fast_commit_votes[slot][0][csl * (size_t) q4k_tp_max_ranks + (size_t) sr] =
                                q4k_tp_2pc_ok_vote(fseq);
                            d_fast_commit_acks[slot][0][csl * (size_t) q4k_tp_max_ranks + (size_t) sr] = fseq;
                        }
                        d_fast_coord_decisions[slot][0][csl] = q4k_tp_2pc_commit_token(fseq);
                    }
#endif
                    if (!owner.try_all_reduce_fast_1k(sv.data(), ctd.data(), td.data(), kTestN, nullptr)) {
                        test_ok = false;
                    }
                } else {
                    const bool saved_hier = hier_enabled;
                    if (kind == CanaryKind::DeviceSync) hier_enabled = false;
                    const uint64_t ggen = owner.begin_rank_group(false);
#if defined(Q4_GPU_EMU)
                    const uint64_t sgen  = sync_host_logical_seq[0] + 1u;
                    const uint32_t sslot = (uint32_t) (sgen & 1u);
                    if (kind == CanaryKind::DeviceSyncHier && hier_enabled && hier_cnt0 > 0 && hier_cnt1 > 0) {
                        const int ld0 = (int) hier_isl0[0];
                        const int ld1 = (int) hier_isl1[0];
                        std::vector<uint16_t> isl0_bf(kTestN), isl1_bf(kTestN), tot_bf(kTestN);
                        for (size_t i = 0; i < kTestN; ++i) {
                            float s0 = 0.0f, s1 = 0.0f;
                            for (int r = 0; r < n; ++r) {
                                const float bv = q4::bf16_to_fp32(q4::fp32_to_bf16(td[(size_t) r][i]));
                                if (((hier_mask0 >> (unsigned) r) & 1u) != 0u) s0 += bv;
                                else s1 += bv;
                            }
                            isl0_bf[i] = q4::fp32_to_bf16(s0);
                            isl1_bf[i] = q4::fp32_to_bf16(s1);
                            tot_bf[i]  = q4::fp32_to_bf16(q4::bf16_to_fp32(isl0_bf[i]) + q4::bf16_to_fp32(isl1_bf[i]));
                        }
                        for (int sr = 0; sr < n; ++sr) {
                            for (int dr = 0; dr < n; ++dr) {
                                uint16_t * dst_bf = d_sync_recv[sslot][(size_t) dr] +
                                                    (size_t) sr * (size_t) q4k_tp_sync_max_floats;
                                for (size_t i = 0; i < kTestN; ++i) dst_bf[i] = q4::fp32_to_bf16(td[(size_t) sr][i]);
                            }
                        }
                        // Preseed cross-island leader slots & non-leader broadcast slot 0 for synchronous CPU-EMU.
                        uint16_t * ld0_from_ld1 = d_sync_recv[sslot][(size_t) ld0] +
                                                  (size_t) ld1 * (size_t) q4k_tp_sync_max_floats;
                        uint16_t * ld1_from_ld0 = d_sync_recv[sslot][(size_t) ld1] +
                                                  (size_t) ld0 * (size_t) q4k_tp_sync_max_floats;
                        for (size_t i = 0; i < kTestN; ++i) {
                            ld0_from_ld1[i] = isl1_bf[i];
                            ld1_from_ld0[i] = isl0_bf[i];
                        }
                        for (int r = 0; r < n; ++r) {
                            if (r == ld0 || r == ld1) continue;
                            uint16_t * leaf_bcast = d_sync_recv[sslot][(size_t) r];
                            for (size_t i = 0; i < kTestN; ++i) leaf_bcast[i] = tot_bf[i];
                        }
                    } else {
                        for (int sr = 0; sr < n; ++sr) {
                            for (int dr = 0; dr < n; ++dr) {
                                uint16_t * dst_bf = d_sync_recv[sslot][(size_t) dr] +
                                                    (size_t) sr * (size_t) q4k_tp_sync_max_floats;
                                for (size_t i = 0; i < kTestN; ++i) dst_bf[i] = q4::fp32_to_bf16(td[(size_t) sr][i]);
                            }
                        }
                    }
                    owner.test_preseed_sync_flags_emu(sgen + 1000u);
                    owner.test_preseed_sync_commit_emu(sgen, true, true);
#endif
                    for (int r = 0; r < n; ++r) {
                        owner.all_reduce_rank_on_stream(r, sv[(size_t) r], td[(size_t) r], td[(size_t) r], kTestN,
                                                        nullptr, ggen);
                    }
                    owner.end_rank_group(ggen);
                    hier_enabled = saved_hier;
                }
                if (test_ok) {
                    if (test_fail_canary_record_exc) {
                        test_fail_canary_record_exc = false;
                        throw std::runtime_error("TpA2aCommunicator: injected canary post-launch EventRecord exception");
                    }
                    for (int r = 0; r < n; ++r) {
                        Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                        Q4G_CHECK(Q4G(EventRecord)(done_ev[(size_t) r], streams[(size_t) r]));
                    }
                    for (int r = 0; r < n; ++r) {
                        if (wait_rank_ev_bounded(r, false) != TpProbeWaitStatus::Completed) {
                            test_ok = false;
                            break;
                        }
                        stream_outstanding_mask &= ~(1u << (unsigned) r);
                    }
                }
            }
            if (test_ok && poll_live_fault(nullptr)) test_ok = false;
            // R32: Mark stream outstanding BEFORE EVERY final download MemcpyAsync!
            if (test_ok) {
                for (int r = 0; r < n && test_ok; ++r) {
                    Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                    const uint32_t rbit = (1u << (unsigned) r);
                    stream_outstanding_mask |= rbit;
                    Q4G_CHECK(Q4G(MemcpyAsync)(h_out, td[(size_t) r], kBytes, Q4G(MemcpyDeviceToHost), streams[(size_t) r]));
                    if (inj.fail_side == 2 && inj.fail_op == 1 && r == 0) {
                        fatal_err = true;
                        throw std::runtime_error("TpA2aCommunicator: injected canary download EventRecord failure");
                    }
                    Q4G_CHECK(Q4G(EventRecord)(done_ev[(size_t) r], streams[(size_t) r]));
                    const bool inj_q = (inj.fail_side == 2 && inj.fail_op == 2 && r == 0);
                    if (wait_rank_ev_bounded(r, inj_q) != TpProbeWaitStatus::Completed) {
                        test_ok = false;
                        break;
                    }
                    stream_outstanding_mask &= ~rbit;
                    if (inj.fail_side == 3 && r == 0) {
                        h_out[0] = -9999.0f;  // B03 test: completed-but-failed canary mismatch
                    }
                    for (size_t i = 0; i < kTestN; ++i) {
                        const float tol = std::max(1e-3f, std::fabs(expected[i]) * 0.05f);
                        if (!std::isfinite(h_out[i]) || std::fabs(h_out[i] - expected[i]) > tol) {
                            test_ok = false;
                            break;
                        }
                    }
                }
            }
        } catch (...) {
            test_ok          = false;
            caught_exception = true;
            retire_outstanding_bounded();
        }

        retire_outstanding_bounded();
        {
            std::lock_guard<std::mutex> plk(preflight_mu);
            std::memset(staged_present, 0, sizeof(staged_present));
            staged_arrived            = 0;
            active_group_gen          = 0u;
            active_group_emitted_work = false;
        }
        bar_timeout_ticks     = saved_bar_to;
        sync_timeout_ticks    = saved_sync_to;
        fast_1k_timeout_ticks = saved_f1k_to;
        bar_step_open         = false;
        bar_step_stride       = 0u;
        discard_rank_accounting_locked();

        auto quarantine_all_canary_deps = [&]() noexcept {
            // R32 / R38: Proof of retirement failed -> quarantine ALL communicator-owned dependent storage
            // (stages, flags, votes, decisions, acks, fault memory, streams, events, td, h_in, h_out)
            // together in one shared retirement record blocking reset and destructor free until device-wide proof!
            canary_unretired = true;
            quarantined.store(true, std::memory_order_release);
            auto qpush_dev = [&](int dev, auto *& ptr) noexcept {
                if (ptr != nullptr && cqnode != nullptr) {
                    if (cqnode->dev_ptrs.size() < cqnode->dev_ptrs.capacity()) {
                        cqnode->dev_ptrs.push_back({ dev, static_cast<void *>(ptr) });
                    }
                    ptr = nullptr;
                }
            };
            auto qpush_ev = [&](int dev, q4g_event_t & ev) noexcept {
                if (ev != nullptr && cqnode != nullptr) {
                    if (cqnode->events.size() < cqnode->events.capacity()) {
                        cqnode->events.push_back({ dev, ev });
                    }
                    ev = nullptr;
                }
            };
            for (int r = 0; r < n; ++r) {
                const int dev = devices[(size_t) r];
                drain_unsafe_rank_flag[r].store(1u, std::memory_order_release);
                if (cqnode != nullptr && cqnode->watch_devices_wide.size() < cqnode->watch_devices_wide.capacity()) {
                    cqnode->watch_devices_wide.push_back(dev);
                }
                qpush_dev(dev, td[(size_t) r]);
                if (r < (int) streams.size() && streams[(size_t) r] != nullptr) {
                    if (cqnode != nullptr && cqnode->streams.size() < cqnode->streams.capacity()) {
                        cqnode->streams.push_back({ dev, streams[(size_t) r] });
                    }
                    if (cqnode != nullptr && cqnode->watch_streams.size() < cqnode->watch_streams.capacity()) {
                        cqnode->watch_streams.push_back({ dev, streams[(size_t) r] });
                    }
                    streams[(size_t) r] = nullptr;
                }
                if (r < (int) done_ev.size()) qpush_ev(dev, done_ev[(size_t) r]);
                for (int sl = 0; sl < 2; ++sl) {
                    if (r < (int) d_fast_buf[sl].size()) qpush_dev(dev, d_fast_buf[sl][(size_t) r]);
                    if (r < (int) d_fast_flag[sl].size()) qpush_dev(dev, d_fast_flag[sl][(size_t) r]);
                    if (r < (int) d_fast_stage[sl].size()) qpush_dev(dev, d_fast_stage[sl][(size_t) r]);
                    if (r < (int) d_fast_commit_votes[sl].size()) qpush_dev(dev, d_fast_commit_votes[sl][(size_t) r]);
                    if (r < (int) d_fast_coord_decisions[sl].size()) qpush_dev(dev, d_fast_coord_decisions[sl][(size_t) r]);
                    if (r < (int) d_fast_commit_acks[sl].size()) qpush_dev(dev, d_fast_commit_acks[sl][(size_t) r]);
                    if (r < (int) d_fast_commit_decisions[sl].size()) qpush_dev(dev, d_fast_commit_decisions[sl][(size_t) r]);
                    if (r < (int) d_sync_recv[sl].size()) qpush_dev(dev, d_sync_recv[sl][(size_t) r]);
                }
                if (r < (int) d_sync_flags.size()) qpush_dev(dev, d_sync_flags[(size_t) r]);
                if (r < (int) d_sync_seq.size()) qpush_dev(dev, d_sync_seq[(size_t) r]);
                if (r < (int) d_sync_stage.size()) qpush_dev(dev, d_sync_stage[(size_t) r]);
                if (r < (int) d_sync_commit_votes.size()) qpush_dev(dev, d_sync_commit_votes[(size_t) r]);
                if (r < (int) d_sync_coord_decisions.size()) qpush_dev(dev, d_sync_coord_decisions[(size_t) r]);
                if (r < (int) d_sync_commit_acks.size()) qpush_dev(dev, d_sync_commit_acks[(size_t) r]);
                if (r < (int) d_sync_commit_decisions.size()) qpush_dev(dev, d_sync_commit_decisions[(size_t) r]);
                if (r < (int) d_bar_recv_bf16.size()) qpush_dev(dev, d_bar_recv_bf16[(size_t) r]);
                if (r < (int) d_bar_flags.size()) qpush_dev(dev, d_bar_flags[(size_t) r]);
                if (r < (int) d_bar_seq.size()) qpush_dev(dev, d_bar_seq[(size_t) r]);
                if (r < (int) d_bar_stage.size()) qpush_dev(dev, d_bar_stage[(size_t) r]);
                if (r < (int) d_bar_commit_votes.size()) qpush_dev(dev, d_bar_commit_votes[(size_t) r]);
                if (r < (int) d_bar_coord_decisions.size()) qpush_dev(dev, d_bar_coord_decisions[(size_t) r]);
                if (r < (int) d_bar_commit_acks.size()) qpush_dev(dev, d_bar_commit_acks[(size_t) r]);
                if (r < (int) d_bar_commit_decisions.size()) qpush_dev(dev, d_bar_commit_decisions[(size_t) r]);
                if (r < (int) d_fault_winner.size()) qpush_dev(dev, d_fault_winner[(size_t) r]);
                if (r < (int) d_fault.size()) d_fault[(size_t) r] = nullptr;
            }
            if (h_fault != nullptr && cqnode != nullptr) {
                if (cqnode->host_ptrs.size() < cqnode->host_ptrs.capacity()) cqnode->host_ptrs.push_back(h_fault);
                h_fault = nullptr;
            }
            for (int sl = 0; sl < 2; ++sl) {
                if (h_fast_host_mem[sl] != nullptr && cqnode != nullptr) {
                    if (cqnode->host_ptrs.size() < cqnode->host_ptrs.capacity()) {
                        cqnode->host_ptrs.push_back(h_fast_host_mem[sl]);
                    }
                    h_fast_host_mem[sl] = nullptr;
                }
                std::fill(d_fast_host_buf[sl].begin(), d_fast_host_buf[sl].end(), nullptr);
                std::fill(d_fast_host_flag[sl].begin(), d_fast_host_flag[sl].end(), nullptr);
                std::fill(d_fast_host_votes[sl].begin(), d_fast_host_votes[sl].end(), nullptr);
                std::fill(d_fast_host_coord_dec[sl].begin(), d_fast_host_coord_dec[sl].end(), nullptr);
                std::fill(d_fast_host_acks[sl].begin(), d_fast_host_acks[sl].end(), nullptr);
                std::fill(d_fast_host_peer_dec[sl].begin(), d_fast_host_peer_dec[sl].end(), nullptr);
            }
            if (h_in != nullptr && cqnode != nullptr) {
                if (cqnode->host_ptrs.size() < cqnode->host_ptrs.capacity()) cqnode->host_ptrs.push_back(h_in);
                h_in = nullptr;
            }
            if (h_out != nullptr && cqnode != nullptr) {
                if (cqnode->host_ptrs.size() < cqnode->host_ptrs.capacity()) cqnode->host_ptrs.push_back(h_out);
                h_out = nullptr;
            }
            if (cqnode != nullptr) {
                q4g_tp_quarantine_push_node(cqnode.release());
            }
            bar_ready               = false;
            device_sync_ready       = false;
            fast_1k_enabled         = false;
            fast_1k_host_mapped     = false;
            fast_1k_host_mapped_2pc = false;
            hier_enabled            = false;
            all_fault_ready         = false;
            clear_fast_bank_stream_tracking();
        };

        const bool any_outstanding = (stream_outstanding_mask != 0u);
        if (timed_out || fatal_err || any_outstanding) {
            quarantine_all_canary_deps();
            return false;
        }

        // B03: Check EVERY canary temp free; retain failed handles in cqnode instead of discarding failures!
        bool canary_free_ok = true;
        for (int r = 0; r < n; ++r) {
            if (td[(size_t) r]) {
                if (Q4G(SetDevice)(devices[(size_t) r]) == Q4G(Success) && Q4G(Free)(td[(size_t) r]) == Q4G(Success)) {
                    td[(size_t) r] = nullptr;
                } else {
                    canary_free_ok = false;
                }
            }
        }
        if (h_in) {
            if (q4g_free_host(h_in) == Q4G(Success)) h_in = nullptr;
            else canary_free_ok = false;
        }
        if (h_out) {
            if (q4g_free_host(h_out) == Q4G(Success)) h_out = nullptr;
            else canary_free_ok = false;
        }
        if (!canary_free_ok) {
            quarantine_all_canary_deps();
            return false;
        }
        if (!test_ok) {
            if (kind == CanaryKind::GraphBarrier)   bar_ready         = false;
            if (kind == CanaryKind::DeviceSync)     { device_sync_ready = false; hier_enabled = false; }
            if (kind == CanaryKind::DeviceSyncHier) hier_enabled      = false;
            if (kind == CanaryKind::Fast1k)         fast_1k_enabled   = false;
            // B03: NEVER clear fault/quarantine after a caught runtime/record exception!
            if (caught_exception) {
                quarantined.store(true, std::memory_order_release);
                for (int r = 0; r < n; ++r) drain_unsafe_rank_flag[r].store(1u, std::memory_order_release);
                cqnode.reset();
                return false;
            }
            // B03: Route completed-but-failed canaries through BOUNDED cleanup (NEVER unbounded blocking
            // clear_fault_buffers()!). If bounded fault-word reset fails, quarantine all canary dependencies!
            bool bounded_fail_reset_ok = true;
            try {
                if (h_fault != nullptr) {
                    std::memset(h_fault, 0, (size_t) n * (size_t) q4k_tp_fault_words * sizeof(uint32_t));
                    for (int r = 0; r < n; ++r) {
                        q4g_tp_host_store_rel_u32(&h_fault[(size_t) r * (size_t) q4k_tp_fault_words], 0u);
                    }
                }
                for (int r = 0; r < n; ++r) {
                    if (r < (int) d_fault_winner.size() && d_fault_winner[(size_t) r] != nullptr) {
                        Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                        Q4G_CHECK(Q4G(MemsetAsync)(d_fault_winner[(size_t) r], 0, sizeof(uint32_t), streams[(size_t) r]));
                        Q4G_CHECK(Q4G(EventRecord)(done_ev[(size_t) r], streams[(size_t) r]));
                        const bool inj_clean_fail = (inj.fail_side == 3 && inj.fail_op == 1 && r == 0);
                        if (wait_rank_ev_bounded(r, inj_clean_fail) != TpProbeWaitStatus::Completed) {
                            bounded_fail_reset_ok = false;
                            break;
                        }
                    }
                }
            } catch (...) {
                bounded_fail_reset_ok = false;
            }
            if (!bounded_fail_reset_ok || timed_out || fatal_err) {
                quarantine_all_canary_deps();
                return false;
            }
            cqnode.reset();
            {
                std::lock_guard<std::mutex> flk(fault_mu);
                fault_latched.store(false, std::memory_order_release);
                latched_fault = BarrierFaultInfo{};
            }
            drain_unresolved.store(false, std::memory_order_release);
            quarantined.store(false, std::memory_order_release);
            return false;
        }
        // B03: Reset sequences/flags cleanly with BOUNDED event waits (no blocking StreamSynchronize/DeviceSynchronize!).
        const size_t sync_flags_bytes = (size_t) q4k_tp_sync_max_blocks * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t sync_seq_bytes   = (size_t) q4k_tp_sync_max_blocks * sizeof(uint64_t);
        const size_t votes_bytes      = (size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t decs_bytes       = (size_t) q4k_tp_2pc_slots * sizeof(uint64_t);
        const size_t bar_flag_bytes   = (size_t) n * (size_t) q4k_tp_bar_slots * (size_t) q4k_tp_bar_max_blocks *
                                        (size_t) q4k_tp_bar_flag_stride * sizeof(uint32_t);
        const size_t fast_flag_bytes  = (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        bool reset_ok = true;
        try {
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                q4g_stream_t rs = streams[(size_t) r];
                if (kind == CanaryKind::GraphBarrier && (size_t) r < d_bar_flags.size() && d_bar_flags[(size_t) r]) {
                    Q4G_CHECK(Q4G(MemsetAsync)(d_bar_flags[(size_t) r], 0, bar_flag_bytes, rs));
                    Q4G_CHECK(Q4G(MemsetAsync)(d_bar_seq[(size_t) r], 0, sizeof(uint32_t), rs));
                    Q4G_CHECK(Q4G(MemsetAsync)(d_bar_commit_decisions[(size_t) r], 0, decs_bytes, rs));
                    if (r == 0) {
                        Q4G_CHECK(Q4G(MemsetAsync)(d_bar_commit_votes[0], 0, votes_bytes, rs));
                        Q4G_CHECK(Q4G(MemsetAsync)(d_bar_coord_decisions[0], 0, decs_bytes, rs));
                        Q4G_CHECK(Q4G(MemsetAsync)(d_bar_commit_acks[0], 0, votes_bytes, rs));
                    }
                } else if ((kind == CanaryKind::DeviceSync || kind == CanaryKind::DeviceSyncHier) &&
                           (size_t) r < d_sync_flags.size() && d_sync_flags[(size_t) r]) {
                    Q4G_CHECK(Q4G(MemsetAsync)(d_sync_flags[(size_t) r], 0, sync_flags_bytes, rs));
                    Q4G_CHECK(Q4G(MemsetAsync)(d_sync_seq[(size_t) r], 0, sync_seq_bytes, rs));
                    Q4G_CHECK(Q4G(MemsetAsync)(d_sync_commit_decisions[(size_t) r], 0, decs_bytes, rs));
                    if (r == 0) {
                        Q4G_CHECK(Q4G(MemsetAsync)(d_sync_commit_votes[0], 0, votes_bytes, rs));
                        Q4G_CHECK(Q4G(MemsetAsync)(d_sync_coord_decisions[0], 0, decs_bytes, rs));
                        Q4G_CHECK(Q4G(MemsetAsync)(d_sync_commit_acks[0], 0, votes_bytes, rs));
                    }
                } else if (kind == CanaryKind::Fast1k) {
                    for (int sl = 0; sl < 2; ++sl) {
                        if ((size_t) r < d_fast_flag[sl].size() && d_fast_flag[sl][(size_t) r]) {
                            Q4G_CHECK(Q4G(MemsetAsync)(d_fast_flag[sl][(size_t) r], 0, fast_flag_bytes, rs));
                        }
                        if ((size_t) r < d_fast_commit_decisions[sl].size() && d_fast_commit_decisions[sl][(size_t) r]) {
                            Q4G_CHECK(Q4G(MemsetAsync)(d_fast_commit_decisions[sl][(size_t) r], 0, decs_bytes, rs));
                        }
                        if (r == 0 && !d_fast_commit_votes[sl].empty() && d_fast_commit_votes[sl][0]) {
                            Q4G_CHECK(Q4G(MemsetAsync)(d_fast_commit_votes[sl][0], 0, votes_bytes, rs));
                        }
                        if (r == 0 && !d_fast_coord_decisions[sl].empty() && d_fast_coord_decisions[sl][0]) {
                            Q4G_CHECK(Q4G(MemsetAsync)(d_fast_coord_decisions[sl][0], 0, decs_bytes, rs));
                        }
                        if (r == 0 && !d_fast_commit_acks[sl].empty() && d_fast_commit_acks[sl][0]) {
                            Q4G_CHECK(Q4G(MemsetAsync)(d_fast_commit_acks[sl][0], 0, votes_bytes, rs));
                        }
                    }
                }
                if (r < (int) d_fault_winner.size() && d_fault_winner[(size_t) r] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(d_fault_winner[(size_t) r], 0, sizeof(uint32_t), rs));
                }
                Q4G_CHECK(Q4G(EventRecord)(done_ev[(size_t) r], rs));
                if (wait_rank_ev_bounded(r, false) != TpProbeWaitStatus::Completed) {
                    reset_ok = false;
                    break;
                }
            }
        } catch (...) {
            reset_ok = false;
        }
        if (!reset_ok || timed_out || fatal_err) {
            quarantine_all_canary_deps();
            return false;
        }
        cqnode.reset();
        if (h_fault != nullptr) {
            std::memset(h_fault, 0, (size_t) n * (size_t) q4k_tp_fault_words * sizeof(uint32_t));
            for (int r = 0; r < n; ++r) {
                q4g_tp_host_store_rel_u32(&h_fault[(size_t) r * (size_t) q4k_tp_fault_words], 0u);
            }
        }
        if (kind == CanaryKind::GraphBarrier) {
            bar_host_seq                 = 1u;
            bar_step_stride              = 0u;
            bar_step_epoch               = 0u;
            bar_last_credited_step_epoch = 0u;
            for (int r = 0; r < n; ++r) bar_rank_last_seq_off[r].store(-1, std::memory_order_relaxed);
        } else if (kind == CanaryKind::Fast1k) {
            reset_fast_host_ctrl_on_host();
            fast_seq             = 0u;
            fast_bank_pending[0] = false;
            fast_bank_pending[1] = false;
            clear_fast_bank_stream_tracking();
        } else {
            for (int r = 0; r < n; ++r) sync_host_logical_seq[r] = 0u;
        }
        clear_tracked_streams();
        return true;
    }

    void enqueue_p2p_direct(const std::vector<const float *> &rank_in,
                            const std::vector<float *> &rank_out,
                            size_t n_floats,
                            const std::vector<const float *> &rank_residual,
                            bool record_fork_join,
                            const q4g_stream_t *use_streams = nullptr) {
        const int n = (int) devices.size();
        const q4g_stream_t *st = use_streams ? use_streams : streams.data();
        if (!record_fork_join) {
            for (int r = 0; r < n; ++r) record_touched_stream(r, st[r]);
        }
        if (record_fork_join && n > 1) {
            Q4G_CHECK(Q4G(SetDevice)(devices[0]));
            Q4G_CHECK(Q4G(EventRecord)(fork_ev, st[0]));
            for (int r = 1; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], fork_ev, 0));
            }
        }

        if (n == 1) {
            // R50: Double-buffer and bank-fence d_send_bf16[0] even on 1-rank communicators so
            // unordered caller streams can NEVER overwrite each other's shared scratch!
            const int    sl  = record_fork_join ? 0 : push_slot;
            if (!record_fork_join) push_slot ^= 1;
            const size_t off = (size_t) sl * slot_stride;
            wait_send_bank_if_needed(sl, st, record_fork_join);
            Q4G_CHECK(Q4G(SetDevice)(devices[0]));
            maybe_fail_launch_rank(0);
            launch_pack_bf16(st[0], d_send_bf16[0] + off, rank_in[0], n_floats);
            const uint16_t *src0[1] = {d_send_bf16[0] + off};
            const float *res = rank_residual.empty() ? nullptr : rank_residual[0];
            launch_reduce_bf16(st[0], rank_out[0], res, src0, 1, n_floats);
            record_send_bank_done(sl, st, record_fork_join);
            return;
        }

        const int sl = record_fork_join ? 0 : push_slot;
        if (!record_fork_join) push_slot ^= 1;
        const size_t off = (size_t) sl * slot_stride;
        auto &ev_vec = (sl == 0) ? ready_ev : ready_ev_alt;

        // A07: Ensure any prior remote readers of send bank `sl` (Direct/RS/Copy/Host) finished before overwriting.
        wait_send_bank_if_needed(sl, st, record_fork_join);

        // N03: Gate DMA D2D pull path strictly on full_p2p_d2d_pull (independent MemcpyAsync D2D pull probe!).
        const bool use_dma_large = (!record_fork_join && full_p2p && full_p2p_d2d_pull && n_floats > 16384u);
        if (use_dma_large) {
            const size_t bf16_bytes = n_floats * sizeof(uint16_t);
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                maybe_fail_launch_rank(r);
                launch_pack_bf16(st[r], d_send_bf16[r] + off, rank_in[r], n_floats);
                Q4G_CHECK(Q4G(EventRecord)(ev_vec[r], st[r]));
            }
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                for (int step = 1; step < n; ++step) {
                    const int p = (r + step) % n;
                    Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], ev_vec[p], 0));
                    Q4G_CHECK(Q4G(MemcpyAsync)(d_recv_bf16[r][p] + off, d_send_bf16[p] + off,
                                               bf16_bytes, Q4G(MemcpyDeviceToDevice), st[r]));
                }
                const uint16_t *local_srcs[q4k_tp_max_ranks] = {};
                for (int p = 0; p < n; ++p) {
                    local_srcs[p] = (p == r) ? (d_send_bf16[r] + off) : (d_recv_bf16[r][p] + off);
                }
                const float *res = rank_residual.empty() ? nullptr : rank_residual[r];
                launch_reduce_bf16(st[r], rank_out[r], res, local_srcs, n, n_floats);
            }
            record_send_bank_done(sl, st, record_fork_join);
            return;
        }

        // Phase 1: Pack FP32 -> BF16 and push directly into local + peer HBM2 receive slots.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            maybe_fail_launch_rank(r);
            uint16_t *dst_ptrs[q4k_tp_max_ranks] = {};
            for (int p = 0; p < n; ++p) {
                dst_ptrs[p] = (p == r) ? (d_send_bf16[r] + off) : (d_recv_bf16[p][r] + off);
            }
            launch_pack_push_bf16(st[r], dst_ptrs, rank_in[r], n, n_floats);
            Q4G_CHECK(Q4G(EventRecord)(ev_vec[r], st[r]));
        }

        // Phase 2: Wait on peers push events and reduce 100% from local HBM2 in fixed 0..N-1 order.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            for (int p = 0; p < n; ++p) {
                if (p != r) {
                    Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], ev_vec[p], 0));
                }
            }
            const uint16_t *local_srcs[q4k_tp_max_ranks] = {};
            for (int p = 0; p < n; ++p) {
                local_srcs[p] = (p == r) ? (d_send_bf16[r] + off) : (d_recv_bf16[r][p] + off);
            }
            const float *res = rank_residual.empty() ? nullptr : rank_residual[r];
            launch_reduce_bf16(st[r], rank_out[r], res, local_srcs, n, n_floats);
            if (record_fork_join && r > 0) {
                Q4G_CHECK(Q4G(EventRecord)(done_ev[r], st[r]));
            }
        }
        record_send_bank_done(sl, st, record_fork_join);

        if (record_fork_join) {
            Q4G_CHECK(Q4G(SetDevice)(devices[0]));
            for (int r = 1; r < n; ++r) {
                Q4G_CHECK(Q4G(StreamWaitEvent)(st[0], done_ev[r], 0));
            }
        }
    }

    // Fast vectorized P2P-push Reduce-Scatter + AllGather for large prefill buffers (zero non-posted P2P reads).
    void enqueue_p2p_rs_ag(const std::vector<const float *> &rank_in,
                           const std::vector<float *> &rank_out,
                           size_t n_floats) {
        const int n = (int) devices.size();
        if (!rs_recv_ready && rs_chunk_cap > 0u) {
            const size_t rs_bytes = (size_t) n * (size_t) rs_chunk_cap * sizeof(uint16_t);
            std::vector<uint16_t *> tmp0((size_t) n, nullptr);
            std::vector<uint16_t *> tmp1((size_t) n, nullptr);
            struct RsAllocGuard {
                const std::vector<int> &devs;
                std::vector<uint16_t *> &b0;
                std::vector<uint16_t *> &b1;
                bool armed = true;
                ~RsAllocGuard() noexcept {
                    if (!armed) return;
                    for (size_t r = 0; r < devs.size(); ++r) {
                        (void) Q4G(SetDevice)(devs[r]);
                        if (b0[r] != nullptr) { (void) Q4G(Free)(b0[r]); b0[r] = nullptr; }
                        if (b1[r] != nullptr) { (void) Q4G(Free)(b1[r]); b1[r] = nullptr; }
                    }
                    (void) Q4G(GetLastError)();
                }
            } guard{ devices, tmp0, tmp1, true };
            int fail_idx = -1;
            if (const char *fe = std::getenv("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX"); fe && fe[0]) {
                fail_idx = std::atoi(fe);
            }
            int alloc_step = 0;
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                if (fail_idx == alloc_step++) {
                    throw std::runtime_error("TpA2aCommunicator: injected d_rs_recv[0] allocation failure");
                }
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&tmp0[(size_t) r]), rs_bytes));
                if (fail_idx == alloc_step++) {
                    throw std::runtime_error("TpA2aCommunicator: injected d_rs_recv[1] allocation failure");
                }
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&tmp1[(size_t) r]), rs_bytes));
            }
            d_rs_recv[0]  = std::move(tmp0);
            d_rs_recv[1]  = std::move(tmp1);
            rs_recv_ready = true;
            // B07 / R44: Increment atomic rs_alloc_gen & alloc_gen and invalidate ONLY RS-dependent graphs;
            // independent direct/copy captured graphs remain live!
            rs_alloc_gen.fetch_add(1u, std::memory_order_acq_rel);
            alloc_gen.fetch_add(1u, std::memory_order_acq_rel);
            invalidate_rs_graphs();
            ensure_teardown_qnode_capacity();
            guard.armed = false;
        }
        if (!rs_recv_ready) {
            throw std::runtime_error("TpA2aCommunicator: d_rs_recv banks not ready");
        }
        // A07: RS/AG writes into bank 0 (d_send_bf16[r]); wait for any prior remote readers of bank 0 first!
        wait_send_bank_if_needed(0, streams.data(), false);

        // Widen reduce-scatter chunk ceiling division to size_t (subtraction-based, zero 32-bit overflow!).
        const size_t   nf_sz       = n_floats;
        const size_t   per_rank    = (nf_sz > 0u) ? ((nf_sz - 1u) / (size_t) n + 1u) : 0u;
        const size_t   chunk_sz    = (per_rank + 7u) & ~size_t(7u);
        if (chunk_sz == 0u || chunk_sz > (size_t) rs_chunk_cap || chunk_sz > (size_t) UINT32_MAX) {
            throw std::runtime_error("TpA2aCommunicator: reduce-scatter chunk size exceeds capacity");
        }
        const uint32_t chunk_elems = (uint32_t) chunk_sz;
        const uint32_t sl          = rs_slot & 1u;
        rs_slot ^= 1u;

        // Phase 1: Every rank packs its FP32 partial to local BF16 at full HBM2 bandwidth,
        // then pushes each peer's chunk via Copy Engine DMA.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            maybe_fail_launch_rank(r);
            launch_pack_bf16(streams[r], d_send_bf16[r], rank_in[r], nf_sz);
            for (int k = 0; k < n; ++k) {
                const int    p       = (r + k) % n;
                const size_t p_start = (size_t) p * chunk_sz;
                if (p_start >= nf_sz) continue;
                const size_t p_len   = ((nf_sz - p_start) < chunk_sz) ? (nf_sz - p_start) : chunk_sz;
                const size_t p_bytes = p_len * sizeof(uint16_t);
                uint16_t *     dst_p = d_rs_recv[sl][p] + (size_t) r * (size_t) rs_chunk_cap;
                const uint16_t *src_p = d_send_bf16[r] + p_start;
                if (p == r) {
                    Q4G_CHECK(Q4G(MemcpyAsync)(dst_p, src_p, p_bytes, Q4G(MemcpyDeviceToDevice), streams[r]));
                } else {
                    q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
                    Q4G_CHECK(Q4G(MemcpyPeerAsync)(dst_p, devices[p], src_p, devices[r], p_bytes, streams[r]));
                }
            }
            Q4G_CHECK(Q4G(EventRecord)(ready_ev[r], streams[r]));
        }
        record_send_bank_done(0, streams.data(), false);

        // Phase 2: Every rank waits on all peers' scatter events, reduces its owned chunk in exact 0..N-1 order,
        // and pushes FP32 float4 results into every peer's rank_out[p] slice.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            for (int p = 0; p < n; ++p) {
                if (p != r) {
                    Q4G_CHECK(Q4G(StreamWaitEvent)(streams[r], ready_ev[p], 0));
                }
            }
            const size_t   c_start = (size_t) r * chunk_sz;
            const uint32_t c_len   = (c_start < nf_sz)
                                         ? (uint32_t) (((nf_sz - c_start) < chunk_sz) ? (nf_sz - c_start) : chunk_sz)
                                         : 0u;
            (void) chunk_elems;
            if (c_len > 0u) {
                q4a_tp_rs_reduce_ag_f32 rag{};
                rag.local_recv   = d_rs_recv[sl][r];
                rag.chunk_len    = c_len;
                rag.chunk_stride = rs_chunk_cap;
                rag.n_ranks      = n;
                rag.my_rank      = r;
                for (int p = 0; p < n; ++p) {
                    rag.out_peers[p] = (p == r) ? (rank_out[r] + c_start) : nullptr;
                }
                launch_rs_reduce_ag_f32(streams[r], rag);
                const size_t c_bytes = (size_t) c_len * sizeof(float);
                for (int k = 1; k < n; ++k) {
                    const int p = (r + k) % n;
                    q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
                    Q4G_CHECK(Q4G(MemcpyPeerAsync)(rank_out[p] + c_start, devices[p],
                                                   rank_out[r] + c_start, devices[r],
                                                   c_bytes, streams[r]));
                }
            }
            Q4G_CHECK(Q4G(EventRecord)(done_ev[r], streams[r]));
        }

        // Phase 3: Ensure every rank's stream waits for all peers' broadcast writes into its rank_out[r].
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            for (int p = 0; p < n; ++p) {
                if (p != r) {
                    Q4G_CHECK(Q4G(StreamWaitEvent)(streams[r], done_ev[p], 0));
                }
            }
        }
        eager_reads_pending = false;
    }

    void enqueue_p2p_copy(const std::vector<const float *> &rank_in,
                          const std::vector<float *> &rank_out,
                          size_t n_floats,
                          const std::vector<const float *> &rank_residual,
                          bool record_fork_join,
                          const q4g_stream_t *use_streams = nullptr) {
        const int n = (int) devices.size();
        const q4g_stream_t *st = use_streams ? use_streams : streams.data();
        const size_t bf16_bytes = n_floats * sizeof(uint16_t);
        if (!record_fork_join) {
            for (int r = 0; r < n; ++r) record_touched_stream(r, st[r]);
        }
        if (record_fork_join && n > 1) {
            Q4G_CHECK(Q4G(SetDevice)(devices[0]));
            Q4G_CHECK(Q4G(EventRecord)(fork_ev, st[0]));
            for (int r = 1; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], fork_ev, 0));
            }
        }

        // A07: Wait for any prior readers of send bank 0 across Direct/RS/Copy/Host before overwriting d_send_bf16[r].
        wait_send_bank_if_needed(0, st, record_fork_join);

        // Phase 1: Pack FP32 -> BF16 on every rank.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            maybe_fail_launch_rank(r);
            if (!record_fork_join && eager_reads_pending && n > 1) {
                for (int p = 0; p < n; ++p) {
                    if (p != r) {
                        Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], eager_done_ev[p], 0));
                    }
                }
            }
            launch_pack_bf16(st[r], d_send_bf16[r], rank_in[r], n_floats);
            if (n > 1) {
                Q4G_CHECK(Q4G(EventRecord)(ready_ev[r], st[r]));
            }
        }

        // Phase 2a: Push on source stream ONLY for pairs positively verified in p2p_copy_matrix[src * n + dst] (N03).
        for (int src = 0; src < n; ++src) {
            bool pushed = false;
            for (int dst = 0; dst < n; ++dst) {
                if (dst == src) continue;
                if (p2p_copy_matrix[(size_t) src * (size_t) n + (size_t) dst] != 0u) {
                    if (!pushed) {
                        Q4G_CHECK(Q4G(SetDevice)(devices[src]));
                        pushed = true;
                    }
                    if (record_fork_join) {
                        Q4G_CHECK(Q4G(MemcpyAsync)(d_recv_bf16[dst][src], d_send_bf16[src], bf16_bytes,
                                                   Q4G(MemcpyDeviceToDevice), st[src]));
                    } else {
                        q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
                        Q4G_CHECK(Q4G(MemcpyPeerAsync)(d_recv_bf16[dst][src], devices[dst],
                                                       d_send_bf16[src], devices[src],
                                                       bf16_bytes, st[src]));
                    }
                }
            }
            if (pushed) {
                Q4G_CHECK(Q4G(EventRecord)(push_done_ev[src], st[src]));
            }
        }

        // Phase 2b: Pull on dst stream ONLY for pairs not pushed above AND positively verified in
        // p2p_copy_pull_matrix[dst * n + src] (N03: NEVER authorize A->B on B using push B->A!).
        for (int dst = 0; dst < n; ++dst) {
            Q4G_CHECK(Q4G(SetDevice)(devices[dst]));
            for (int src = 0; src < n; ++src) {
                if (src == dst) continue;
                if (p2p_copy_matrix[(size_t) src * (size_t) n + (size_t) dst] != 0u) {
                    Q4G_CHECK(Q4G(StreamWaitEvent)(st[dst], push_done_ev[src], 0));
                } else if (p2p_copy_pull_matrix[(size_t) dst * (size_t) n + (size_t) src] != 0u) {
                    Q4G_CHECK(Q4G(StreamWaitEvent)(st[dst], ready_ev[src], 0));
                    if (record_fork_join) {
                        Q4G_CHECK(Q4G(MemcpyAsync)(d_recv_bf16[dst][src], d_send_bf16[src], bf16_bytes,
                                                   Q4G(MemcpyDeviceToDevice), st[dst]));
                    } else {
                        q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
                        Q4G_CHECK(Q4G(MemcpyPeerAsync)(d_recv_bf16[dst][src], devices[dst],
                                                       d_send_bf16[src], devices[src],
                                                       bf16_bytes, st[dst]));
                    }
                } else {
                    throw std::runtime_error("TpA2aCommunicator::enqueue_p2p_copy: directed pair (" +
                                             std::to_string(src) + " -> " + std::to_string(dst) +
                                             ") lacks verified push or pull copy capability");
                }
            }
        }

        // Phase 3: Local symmetric BF16 reduce in fixed 0..N-1 order.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            const uint16_t *local_srcs[q4k_tp_max_ranks] = {};
            for (int p = 0; p < n; ++p) {
                local_srcs[p] = (p == r) ? d_send_bf16[r] : d_recv_bf16[r][p];
            }
            const float *res = rank_residual.empty() ? nullptr : rank_residual[r];
            launch_reduce_bf16(st[r], rank_out[r], res, local_srcs, n, n_floats);
            if (record_fork_join && r > 0) {
                Q4G_CHECK(Q4G(EventRecord)(done_ev[r], st[r]));
            } else if (!record_fork_join && n > 1) {
                Q4G_CHECK(Q4G(EventRecord)(eager_done_ev[r], st[r]));
            }
        }
        record_send_bank_done(0, st, record_fork_join);

        if (record_fork_join && n > 1) {
            Q4G_CHECK(Q4G(SetDevice)(devices[0]));
            for (int r = 1; r < n; ++r) {
                Q4G_CHECK(Q4G(StreamWaitEvent)(st[0], done_ev[r], 0));
            }
        } else if (!record_fork_join && n > 1) {
            eager_reads_pending = true;
        }
    }

    LastCallInfo run_host_summer_bf16(const std::vector<const float *> &rank_in,
                                      const std::vector<float *> &rank_out,
                                      size_t n_floats,
                                      const std::vector<const float *> &rank_residual,
                                      bool * out_latched_aliased_refill = nullptr) {
        if (out_latched_aliased_refill != nullptr) *out_latched_aliased_refill = false;
        const int    n          = (int) devices.size();
        const size_t bf16_bytes = n_floats * sizeof(uint16_t);
        uint16_t * const h_red0 = h_reduced_buf[0].ptr;
        uint16_t * const h_red1 = h_reduced_buf[1].ptr;
        auto h_red_for_rank = [&](int r) -> uint16_t * {
            return (h_red1 != nullptr && r < (int) rank_numa_slot.size() && rank_numa_slot[(size_t) r] == 1) ? h_red1
                                                                                                              : h_red0;
        };
        auto maybe_inject_stripe = [&](int st, int stage) {
            if (test_fail_stripe_stage == stage && test_fail_stripe_idx == st) {
                throw std::runtime_error("TpA2aCommunicator: injected stripe failure at stripe=" +
                                         std::to_string(st) + " stage=" + std::to_string(stage));
            }
        };

        // A07: Host summer packs into bank 0 (d_send_bf16[r]); wait for any prior remote readers of bank 0 first!
        wait_send_bank_if_needed(0, streams.data(), false);

        bool h2d_inflight = false;
        struct FailureRetirementGuard {
            Impl & impl;
            bool & inflight;
            bool   armed = true;
            ~FailureRetirementGuard() noexcept {
                if (!armed) return;
                // A01: Always wait if rank_pool has an active job (even if inflight wasn't updated yet!).
                if (inflight || impl.rank_pool.has_active_job()) {
                    inflight = false;
                    try {
                        impl.rank_pool.wait();
                    } catch (...) {
                    }
                }
                (void) impl.retire_all_streams_best_effort();
            }
        } retire_guard{ *this, h2d_inflight, true };

        // R41: Check full byte-range overlap [in, in+bytes) and [residual, residual+bytes) against
        // [out, out+bytes) instead of pointer equality so shifted partial overlaps also latch refill!
        const size_t overlap_bytes = n_floats * sizeof(float);
        bool any_aliased = false;
        for (int r = 0; r < n; ++r) {
            if (tp_ptr_ranges_overlap(rank_out[(size_t) r], rank_in[(size_t) r], overlap_bytes) ||
                (!rank_residual.empty() && rank_residual[(size_t) r] != nullptr &&
                 tp_ptr_ranges_overlap(rank_out[(size_t) r], rank_residual[(size_t) r], overlap_bytes))) {
                any_aliased = true;
                break;
            }
        }
        const size_t stripe_min = (test_striped_min_floats > 0u) ? test_striped_min_floats : 65536u;

#if !defined(Q4_GPU_EMU) || (Q4_EMU_WARP >= 32)
        // H42c2b / R41 / R46: Compact Q8_0 544B-superblock multi-stripe full-duplex pipelining with staged unpack,
        // empty-final-stripe safety, and explicit needs_refill latch BEFORE aliased final publication!
        if (n_floats >= stripe_min && (n_floats & 511u) == 0u && q4g_tp_large_q8_enabled(n) &&
            !h2d_streams.empty() && h2d_streams[0] != nullptr && !d_h2d_bf16.empty() && d_h2d_bf16[0] != nullptr &&
            !d_unpack_stage.empty() && d_unpack_stage[0] != nullptr) {
            if (n > 1 && !rank_pool.active_for(n)) {
                rank_pool.init(devices, rank_numa_node);
            }
            const int kStripes = []() {
                const char * e = std::getenv("MAYA_TP_Q8_STRIPES");
                if (e && *e) {
                    const uint64_t v = q4g_tp_parse_u64_strict(e, 4ull, false, 8ull);
                    if (v >= 1ull && v <= 8ull) return (int) v;
                }
                return 4;
            }();
            const size_t total_sb = n_floats >> 9;

            struct Q8DispatchState {
                int            n                              = 0;
                int            kStripes                       = 4;
                size_t         n_floats                       = 0;
                size_t         sb_off[8]                      = {};
                size_t         sb_len[8]                      = {};
                int            fail_stripe_idx                = -1;
                int            fail_stripe_stage              = 0;
                uint16_t *     d_send[q4k_tp_max_ranks]       = {};
                uint16_t *     d_h2d[q4k_tp_max_ranks]        = {};
                float *        d_stage[q4k_tp_max_ranks]      = {};
                uint16_t *     h_part[q4k_tp_max_ranks]       = {};
                uint16_t *     h_red[q4k_tp_max_ranks]        = {};
                q4g_stream_t   s_d2h[q4k_tp_max_ranks]        = {};
                q4g_stream_t   s_h2d[q4k_tp_max_ranks]        = {};
                q4g_event_t    ev_done[q4k_tp_max_ranks]      = {};
                q4g_event_t    ev_stripe[8][q4k_tp_max_ranks] = {};
                const float *  in_ptr[q4k_tp_max_ranks]       = {};
                float *        out_ptr[q4k_tp_max_ranks]      = {};
                const float *  res_ptr[q4k_tp_max_ranks]      = {};
            };
            auto q8st               = std::make_shared<Q8DispatchState>();
            q8st->n                 = n;
            q8st->kStripes          = kStripes;
            q8st->n_floats          = n_floats;
            q8st->fail_stripe_idx   = test_fail_stripe_idx;
            q8st->fail_stripe_stage = test_fail_stripe_stage;
            const size_t base_sb    = (total_sb + (size_t) kStripes - 1u) / (size_t) kStripes;
            int last_nonempty       = -1;
            for (int st = 0; st < kStripes; ++st) {
                const size_t lo  = std::min(total_sb, (size_t) st * base_sb);
                const size_t hi  = (st + 1 == kStripes) ? total_sb : std::min(total_sb, lo + base_sb);
                q8st->sb_off[st] = lo;
                q8st->sb_len[st] = hi - lo;
                if (q8st->sb_len[st] > 0u) last_nonempty = st;
            }
            const uint8_t * h_p_u8[q4k_tp_max_ranks] = {};
            for (int r = 0; r < n; ++r) {
                q8st->d_send[r]  = d_send_bf16[(size_t) r];
                q8st->d_h2d[r]   = d_h2d_bf16[(size_t) r];
                q8st->d_stage[r] = d_unpack_stage[(size_t) r];
                q8st->h_part[r]  = h_partials_ptrs[(size_t) r];
                q8st->h_red[r]   = h_red_for_rank(r);
                q8st->s_d2h[r]   = streams[(size_t) r];
                q8st->s_h2d[r]   = h2d_streams[(size_t) r];
                q8st->ev_done[r] = done_ev[(size_t) r];
                for (int st = 0; st < kStripes; ++st) {
                    q8st->ev_stripe[st][r] = stripe_ev[st][(size_t) r];
                }
                q8st->in_ptr[r]  = rank_in[(size_t) r];
                q8st->out_ptr[r] = rank_out[(size_t) r];
                q8st->res_ptr[r] = rank_residual.empty() ? nullptr : rank_residual[(size_t) r];
                h_p_u8[r]        = reinterpret_cast<const uint8_t *>(h_partials_ptrs[(size_t) r]);
            }
            uint8_t * const h_r0_u8 = reinterpret_cast<uint8_t *>(h_red0);
            uint8_t * const h_r1_u8 = reinterpret_cast<uint8_t *>(h_red1);

            auto pack_fn = [q8st](int r) {
#if defined(Q4_GPU_EMU)
                std::lock_guard<std::mutex> emu_lk(q4g_tp_emu_rt_mu());
#endif
                uint8_t * const d_s = reinterpret_cast<uint8_t *>(q8st->d_send[r]);
                uint8_t * const h_p = reinterpret_cast<uint8_t *>(q8st->h_part[r]);
                launch_pack_q8s512(q8st->s_d2h[r], d_s, q8st->in_ptr[r], q8st->n_floats);
                for (int st = 0; st < q8st->kStripes; ++st) {
                    if (q8st->sb_len[st] > 0u) {
                        const size_t boff = q8st->sb_off[st] * (size_t) q4k_tp_q8s512_bytes;
                        const size_t blen = q8st->sb_len[st] * (size_t) q4k_tp_q8s512_bytes;
                        Q4G_CHECK(Q4G(MemcpyAsync)(h_p + boff, d_s + boff, blen, Q4G(MemcpyDeviceToHost),
                                                   q8st->s_d2h[r]));
                    }
                    Q4G_CHECK(Q4G(EventRecord)(q8st->ev_stripe[st][r], q8st->s_d2h[r]));
                }
            };
            if (n > 1 && rank_pool.active_for(n)) {
                rank_pool.run(pack_fn);
            } else {
                for (int r = 0; r < n; ++r) {
                    Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                    pack_fn(r);
                }
            }

            const bool use_async_h2d = (n > 1 && rank_pool.active_for(n));
            for (int st = 0; st < kStripes; ++st) {
                for (int r = n - 1; r >= 0; --r) {
#if defined(Q4_GPU_EMU)
                    std::lock_guard<std::mutex> emu_lk(q4g_tp_emu_rt_mu());
#endif
                    Q4G_CHECK(Q4G(EventSynchronize)(stripe_ev[st][(size_t) r]));
                }
                maybe_inject_stripe(st, 1);
                if (q8st->sb_len[st] == 0u) continue;
                host_pool.run_q8s512_range(h_p_u8, h_r0_u8, h_r1_u8, n, q8st->sb_off[st], q8st->sb_len[st],
                                           test_force_host_sum_threads);
                if (h2d_inflight) {
                    rank_pool.wait();
                    h2d_inflight = false;
                }
                const size_t boff = q8st->sb_off[st] * (size_t) q4k_tp_q8s512_bytes;
                const size_t blen = q8st->sb_len[st] * (size_t) q4k_tp_q8s512_bytes;
                // R46: Trigger unpack on the LAST NON-EMPTY stripe so empty trailing stripes never skip unpack!
                const bool   last = (st == last_nonempty);
                auto h2d_fn = [q8st, st, boff, blen, last](int r) {
#if defined(Q4_GPU_EMU)
                    std::lock_guard<std::mutex> emu_lk(q4g_tp_emu_rt_mu());
#endif
                    uint8_t * const d_h = reinterpret_cast<uint8_t *>(q8st->d_h2d[r]);
                    const uint8_t * h_s = reinterpret_cast<const uint8_t *>(q8st->h_red[r]);
                    Q4G_CHECK(Q4G(MemcpyAsync)(d_h + boff, h_s + boff, blen, Q4G(MemcpyHostToDevice), q8st->s_h2d[r]));
                    if (r == 0 && q8st->fail_stripe_stage == 2 && q8st->fail_stripe_idx == st) {
                        throw std::runtime_error("TpA2aCommunicator: injected stripe failure at stripe=" +
                                                 std::to_string(st) + " stage=2");
                    }
                    if (last) {
                        // R41: Unpack into per-rank d_unpack_stage[r] FIRST (caller aliased buffers stay intact!).
                        launch_unpack_q8s512(q8st->s_h2d[r], q8st->d_stage[r],
                                             reinterpret_cast<const uint8_t *>(q8st->d_h2d[r]), q8st->res_ptr[r],
                                             q8st->n_floats);
                        if (r == 0 && q8st->fail_stripe_stage == 3 && q8st->fail_stripe_idx == st) {
                            throw std::runtime_error("TpA2aCommunicator: injected stripe failure at stripe=" +
                                                     std::to_string(st) + " stage=3");
                        }
                    }
                };
                if (use_async_h2d) {
                    rank_pool.begin(h2d_fn);
                    if (last) {
                        rank_pool.wait();
                    } else {
                        h2d_inflight = true;
                    }
                } else {
                    for (int r = 0; r < n; ++r) {
                        Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                        h2d_fn(r);
                    }
                }
            }
            if (h2d_inflight) {
                h2d_inflight = false;
                rank_pool.wait();
            }
            // R41: Latch needs_refill BEFORE the first final publication copy onto aliased rank_out[r]
            // and HOLD it through ALL return-stream handoffs until commit_deferred_credit_locked succeeds!
            if (any_aliased) {
                needs_refill_latched.store(true, std::memory_order_release);
                if (out_latched_aliased_refill != nullptr) *out_latched_aliased_refill = true;
            }
            const size_t f32_bytes = n_floats * sizeof(float);
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[(size_t) r]));
                if (r == (n > 1 ? 1 : 0) && test_fail_stripe_stage == 4) {
                    throw std::runtime_error("TpA2aCommunicator: injected final publication copy failure (stage=4)");
                }
                Q4G_CHECK(Q4G(MemcpyAsync)(rank_out[(size_t) r], d_unpack_stage[(size_t) r], f32_bytes,
                                           Q4G(MemcpyDeviceToDevice), h2d_streams[(size_t) r]));
                if (r == 0 && test_fail_stripe_stage == 5) {
                    throw std::runtime_error("TpA2aCommunicator: injected final publication EventRecord failure (stage=5)");
                }
                Q4G_CHECK(Q4G(EventRecord)(done_ev[(size_t) r], h2d_streams[(size_t) r]));
                if (r == 0 && test_fail_stripe_stage == 6) {
                    throw std::runtime_error("TpA2aCommunicator: injected final publication StreamWaitEvent failure (stage=6)");
                }
                Q4G_CHECK(Q4G(StreamWaitEvent)(streams[(size_t) r], done_ev[(size_t) r], 0));
            }
            retire_guard.armed = false;
            const uint64_t wb  = 2ull * (uint64_t) n * (uint64_t) total_sb * (uint64_t) q4k_tp_q8s512_bytes;
            LastCallInfo   lc{};
            lc.algo              = ExecutedAlgo::HostSummerQ8S512;
            lc.wire_fmt          = WireFormat::Q8S512;
            lc.wire_bytes        = wb;
            lc.host_bf16_rounded = false;
            lc.host_wire_bytes   = wb;
            lc.peer_wire_bytes   = 0;
            lc.n_floats          = n_floats;
            lc.generation        = alloc_gen.load(std::memory_order_acquire);
            lc.n_ranks           = (uint32_t) n;
            lc.used_host_path    = true;
            lc.has_residual      = !rank_residual.empty();
            lc.striped_dma       = true;
            return lc;
        }
#endif
        // Multi-stripe full-duplex pipelining (D2H(s+1) || CPU(s) || H2D(s)) over NUMA-local pinned host buffers.
        // R41: Stage unpacked BF16 output in d_unpack_stage[r] before publishing to rank_out[r] and latch
        // needs_refill BEFORE the first final publication copy onto aliased outputs!
        if (n_floats >= stripe_min && !h2d_streams.empty() && h2d_streams[0] != nullptr &&
            !d_h2d_bf16.empty() && d_h2d_bf16[0] != nullptr && !d_unpack_stage.empty() && d_unpack_stage[0] != nullptr) {
            const int    kStripes   = 4;
            size_t       s_off[8]   = {};
            size_t       s_len[8]   = {};
            const size_t base_chunk = ((n_floats + (size_t) kStripes - 1u) / (size_t) kStripes + 15u) & ~size_t(15u);
            for (int st = 0; st < kStripes; ++st) {
                const size_t lo = std::min(n_floats, (size_t) st * base_chunk);
                const size_t hi = (st + 1 == kStripes) ? n_floats : std::min(n_floats, lo + base_chunk);
                s_off[st]       = lo;
                s_len[st]       = hi - lo;
            }

            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                launch_pack_bf16(streams[r], d_send_bf16[r], rank_in[r], n_floats);
                for (int st = 0; st < kStripes; ++st) {
                    if (s_len[st] > 0u) {
                        Q4G_CHECK(Q4G(MemcpyAsync)(h_partials_ptrs[r] + s_off[st], d_send_bf16[r] + s_off[st],
                                                   s_len[st] * sizeof(uint16_t), Q4G(MemcpyDeviceToHost), streams[r]));
                    }
                    Q4G_CHECK(Q4G(EventRecord)(stripe_ev[st][r], streams[r]));
                }
            }

            for (int st = 0; st < kStripes; ++st) {
                for (int r = 0; r < n; ++r) {
                    Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                    Q4G_CHECK(Q4G(EventSynchronize)(stripe_ev[st][r]));
                }
                maybe_inject_stripe(st, 1);
                if (s_len[st] == 0u) continue;
                host_pool.run_range(h_partials_ptrs.data(), h_red0, h_red1, n, s_off[st], s_len[st],
                                    test_force_host_sum_threads);
                for (int r = 0; r < n; ++r) {
                    Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                    Q4G_CHECK(Q4G(MemcpyAsync)(d_h2d_bf16[r] + s_off[st], h_red_for_rank(r) + s_off[st],
                                               s_len[st] * sizeof(uint16_t), Q4G(MemcpyHostToDevice), h2d_streams[r]));
                }
                maybe_inject_stripe(st, 2);
            }

            // R41: Unpack into d_unpack_stage[r] across ALL ranks first; latch needs_refill BEFORE final copy
            // and HOLD it through ALL return-stream handoffs until commit_deferred_credit_locked succeeds!
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                const float *res = rank_residual.empty() ? nullptr : rank_residual[r];
                launch_unpack_bf16(h2d_streams[r], d_unpack_stage[(size_t) r], d_h2d_bf16[r], res, n_floats);
                if (r == 0) maybe_inject_stripe(kStripes - 1, 3);
            }
            if (any_aliased) {
                needs_refill_latched.store(true, std::memory_order_release);
                if (out_latched_aliased_refill != nullptr) *out_latched_aliased_refill = true;
            }
            const size_t f32_bytes = n_floats * sizeof(float);
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(devices[r]));
                if (r == (n > 1 ? 1 : 0) && test_fail_stripe_stage == 4) {
                    throw std::runtime_error("TpA2aCommunicator: injected final publication copy failure (stage=4)");
                }
                Q4G_CHECK(Q4G(MemcpyAsync)(rank_out[(size_t) r], d_unpack_stage[(size_t) r], f32_bytes,
                                           Q4G(MemcpyDeviceToDevice), h2d_streams[r]));
                if (r == 0 && test_fail_stripe_stage == 5) {
                    throw std::runtime_error("TpA2aCommunicator: injected final publication EventRecord failure (stage=5)");
                }
                Q4G_CHECK(Q4G(EventRecord)(done_ev[r], h2d_streams[r]));
                if (r == 0 && test_fail_stripe_stage == 6) {
                    throw std::runtime_error("TpA2aCommunicator: injected final publication StreamWaitEvent failure (stage=6)");
                }
                Q4G_CHECK(Q4G(StreamWaitEvent)(streams[r], done_ev[r], 0));
            }
            retire_guard.armed = false;
            const uint64_t wb  = 2ull * (uint64_t) n * (uint64_t) bf16_bytes;
            LastCallInfo   lc{};
            lc.algo              = ExecutedAlgo::HostSummerBf16;
            lc.wire_fmt          = WireFormat::Bf16;
            lc.wire_bytes        = wb;
            lc.host_bf16_rounded = true;
            lc.host_wire_bytes   = wb;
            lc.peer_wire_bytes   = 0;
            lc.n_floats          = n_floats;
            lc.generation        = alloc_gen.load(std::memory_order_acquire);
            lc.n_ranks           = (uint32_t) n;
            lc.used_host_path    = true;
            lc.has_residual      = !rank_residual.empty();
            lc.striped_dma       = true;
            return lc;
        }

        // Phase 1: Pack FP32 -> BF16 on each GPU and D2H copy to NUMA-local pinned host partial buffers.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            launch_pack_bf16(streams[r], d_send_bf16[r], rank_in[r], n_floats);
            Q4G_CHECK(Q4G(MemcpyAsync)(h_partials_ptrs[r], d_send_bf16[r], bf16_bytes,
                                       Q4G(MemcpyDeviceToHost), streams[r]));
        }
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            Q4G_CHECK(Q4G(StreamSynchronize)(streams[r]));
        }

        // Phase 2: Deterministic fixed-order host FP32 sum over BF16 partials -> per-NUMA BF16 broadcast buffer(s).
        host_pool.run_range(h_partials_ptrs.data(), h_red0, h_red1, n, 0u, n_floats, test_force_host_sum_threads);

        // Phase 3: H2D broadcast BF16 sum from local NUMA RAM and unpack (+ optional residual add) on every GPU.
        // R41: Latch needs_refill BEFORE the first final publication onto aliased rank_out[r] on the
        // unstriped path too, and HOLD it through all return-stream handoffs until deferred commit succeeds!
        if (any_aliased) {
            needs_refill_latched.store(true, std::memory_order_release);
            if (out_latched_aliased_refill != nullptr) *out_latched_aliased_refill = true;
        }
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(devices[r]));
            if (r == (n > 1 ? 1 : 0) && test_fail_stripe_stage == 7) {
                throw std::runtime_error(
                    "TpA2aCommunicator: injected unstriped final publication failure (stage=7)");
            }
            Q4G_CHECK(Q4G(MemcpyAsync)(d_send_bf16[r], h_red_for_rank(r), bf16_bytes,
                                       Q4G(MemcpyHostToDevice), streams[r]));
            const float *res = rank_residual.empty() ? nullptr : rank_residual[r];
            launch_unpack_bf16(streams[r], rank_out[r], d_send_bf16[r], res, n_floats);
        }
        retire_guard.armed = false;
        const uint64_t wb  = 2ull * (uint64_t) n * (uint64_t) bf16_bytes;
        LastCallInfo   lc{};
        lc.algo              = ExecutedAlgo::HostSummerBf16;
        lc.wire_fmt          = WireFormat::Bf16;
        lc.wire_bytes        = wb;
        lc.host_bf16_rounded = true;
        lc.host_wire_bytes   = wb;
        lc.peer_wire_bytes   = 0;
        lc.n_floats          = n_floats;
        lc.generation        = alloc_gen.load(std::memory_order_acquire);
        lc.n_ranks           = (uint32_t) n;
        lc.used_host_path    = true;
        lc.has_residual      = !rank_residual.empty();
        lc.striped_dma       = false;
        return lc;
    }
};

TpA2aCommunicator::TpA2aCommunicator(std::vector<int> device_ids,
                                     size_t max_floats,
                                     AllReduceMode mode,
                                     bool high_priority_streams,
                                     bool peer_disabled_override)
    : impl_(std::make_unique<Impl>()) {
    if (device_ids.empty() || device_ids.size() > (size_t) q4k_tp_max_ranks) {
        throw std::invalid_argument("TpA2aCommunicator: device count must be in [1, 8]");
    }
    if (max_floats == 0u || max_floats > (size_t) UINT32_MAX) {
        throw std::invalid_argument("TpA2aCommunicator: max_floats must be in [1, UINT32_MAX]");
    }
    for (size_t i = 0; i < device_ids.size(); ++i) {
        if (device_ids[i] < 0) {
            throw std::invalid_argument("TpA2aCommunicator: negative device ordinal");
        }
        for (size_t j = i + 1; j < device_ids.size(); ++j) {
            if (device_ids[i] == device_ids[j]) {
                throw std::invalid_argument("TpA2aCommunicator: duplicate device ordinal");
            }
        }
    }

    impl_->instance_id = g_tp_comm_next_instance_id.fetch_add(1u, std::memory_order_relaxed);
    impl_->alloc_gen.store(1u, std::memory_order_relaxed);
    impl_->direct_alloc_gen.store(1u, std::memory_order_relaxed);
    impl_->rs_alloc_gen.store(1u, std::memory_order_relaxed);
    impl_->peer_disabled    = peer_disabled_override || q4g_peer_disabled_by_env();
    impl_->mesh_ctx_gen     = q4g_peer_context_generation();
    impl_->devices          = std::move(device_ids);
    impl_->max_floats       = max_floats;
    impl_->requested        = mode;

    const int n = (int) impl_->devices.size();
    impl_->p2p_matrix.assign((size_t) n * (size_t) n, 0u);
    impl_->p2p_sig_matrix.assign((size_t) n * (size_t) n, 0u);
    impl_->p2p_copy_matrix.assign((size_t) n * (size_t) n, 0u);
    impl_->p2p_copy_pull_matrix.assign((size_t) n * (size_t) n, 0u);
    impl_->p2p_d2d_pull_matrix.assign((size_t) n * (size_t) n, 0u);
    impl_->streams.assign((size_t) n, nullptr);
    impl_->h2d_streams.assign((size_t) n, nullptr);
    impl_->ready_ev.assign((size_t) n, nullptr);
    impl_->ready_ev_alt.assign((size_t) n, nullptr);
    impl_->slot_stride = (max_floats + 3u) & ~3ull;
    impl_->done_ev.assign((size_t) n, nullptr);
    impl_->eager_done_ev.assign((size_t) n, nullptr);
    impl_->push_done_ev.assign((size_t) n, nullptr);
    impl_->rank_stream_handoff_ev.assign((size_t) n, nullptr);
    for (int b = 0; b < 2; ++b) {
        for (int s = 0; s < 2; ++s) {
            impl_->send_bank_done_ev[b][s].assign((size_t) n, nullptr);
            impl_->fast_bank_done_ev[b][s].assign((size_t) n, nullptr);
        }
    }
    for (int st = 0; st < 8; ++st) {
        impl_->stripe_ev[st].assign((size_t) n, nullptr);
    }
    impl_->d_send_bf16.assign((size_t) n, nullptr);
    impl_->d_h2d_bf16.assign((size_t) n, nullptr);
    impl_->d_unpack_stage.assign((size_t) n, nullptr);
    impl_->d_recv_bf16.assign((size_t) n, std::vector<uint16_t *>((size_t) n, nullptr));
    for (int sl = 0; sl < 2; ++sl) {
        impl_->d_fast_buf[sl].assign((size_t) n, nullptr);
        impl_->d_fast_flag[sl].assign((size_t) n, nullptr);
        impl_->d_fast_stage[sl].assign((size_t) n, nullptr);
        impl_->d_fast_commit_votes[sl].assign((size_t) n, nullptr);
        impl_->d_fast_coord_decisions[sl].assign((size_t) n, nullptr);
        impl_->d_fast_commit_acks[sl].assign((size_t) n, nullptr);
        impl_->d_fast_commit_decisions[sl].assign((size_t) n, nullptr);
        impl_->d_fast_host_buf[sl].assign((size_t) n, nullptr);
        impl_->d_fast_host_flag[sl].assign((size_t) n, nullptr);
        impl_->d_fast_host_votes[sl].assign((size_t) n, nullptr);
        impl_->d_fast_host_coord_dec[sl].assign((size_t) n, nullptr);
        impl_->d_fast_host_acks[sl].assign((size_t) n, nullptr);
        impl_->d_fast_host_peer_dec[sl].assign((size_t) n, nullptr);
        impl_->d_rs_recv[sl].assign((size_t) n, nullptr);
        impl_->d_sync_recv[sl].assign((size_t) n, nullptr);
    }
    impl_->d_sync_flags.assign((size_t) n, nullptr);
    impl_->d_sync_seq.assign((size_t) n, nullptr);
    impl_->d_sync_stage.assign((size_t) n, nullptr);
    impl_->d_sync_commit_votes.assign((size_t) n, nullptr);
    impl_->d_sync_coord_decisions.assign((size_t) n, nullptr);
    impl_->d_sync_commit_acks.assign((size_t) n, nullptr);
    impl_->d_sync_commit_decisions.assign((size_t) n, nullptr);
    impl_->d_bar_stage.assign((size_t) n, nullptr);
    impl_->d_bar_commit_votes.assign((size_t) n, nullptr);
    impl_->d_bar_coord_decisions.assign((size_t) n, nullptr);
    impl_->d_bar_commit_acks.assign((size_t) n, nullptr);
    impl_->d_bar_commit_decisions.assign((size_t) n, nullptr);
    impl_->rank_numa_node.assign((size_t) n, -1);
    impl_->rank_numa_slot.assign((size_t) n, 0);
    impl_->h_partials_buf.resize((size_t) n);
    impl_->h_partials_ptrs.assign((size_t) n, nullptr);
    impl_->rank_acct.resize((size_t) n);
    impl_->d_fault.assign((size_t) n, nullptr);
    impl_->d_fault_winner.assign((size_t) n, nullptr);
    impl_->test_delay_rank_sync_ms.assign((size_t) n, 0);
    impl_->test_delay_ext_sync_ms.assign((size_t) n, 0);
    for (int r = 0; r < q4k_tp_max_ranks; ++r) {
        impl_->rank_in_flight[r].store(0u, std::memory_order_relaxed);
        impl_->bar_rank_last_seq_off[r].store(-1, std::memory_order_relaxed);
        impl_->drain_unsafe_rank_flag[r].store(0u, std::memory_order_relaxed);
        impl_->has_last_rank_stream[r] = false;
        impl_->last_rank_stream[r]     = nullptr;
    }

    // A01 / B03: Strict unsigned timeout-tick parsing with explicit upper cap (1ULL << 40).
    constexpr uint64_t kMaxTimeoutTicks = (1ULL << 40);
    impl_->bar_timeout_ticks =
        q4g_tp_parse_u64_strict(std::getenv("MAYA_TP_BARRIER_TIMEOUT_TICKS"), 0ull, /*allow_zero=*/false,
                                kMaxTimeoutTicks);
    impl_->sync_timeout_ticks =
        q4g_tp_parse_u64_strict(std::getenv("MAYA_TP_SYNC_TIMEOUT_TICKS"), impl_->bar_timeout_ticks,
                                /*allow_zero=*/false, kMaxTimeoutTicks);
    impl_->fast_1k_timeout_ticks =
        q4g_tp_parse_u64_strict(std::getenv("MAYA_TP_FAST_1K_TIMEOUT_TICKS"), impl_->bar_timeout_ticks,
                                /*allow_zero=*/false, kMaxTimeoutTicks);

    try {
        // R36: Pre-allocate teardown quarantine node before creating GPU resources.
        impl_->ensure_teardown_qnode_capacity();
        // B02: Register leaf invalidation callback so peer context invalidation wakes waiting preflight ranks.
        impl_->peer_inv_cb_id = q4g_peer_register_invalidation_cb(&Impl::on_peer_invalidated, impl_.get());

        // 1. B01 / B02 / N03: Discover separate directed kernel, signal, push-copy, pull-copy, and D2D-pull matrices
        //    against ONE consistent peer context epoch.
        const bool skip_mesh_discovery = impl_->peer_disabled || (mode == AllReduceMode::HostSummerBf16);
        impl_->full_p2p           = (n == 1) || !skip_mesh_discovery;
        impl_->full_p2p_copy      = (n == 1) || !skip_mesh_discovery;
        impl_->full_p2p_d2d_pull  = (n == 1) || !skip_mesh_discovery;
        impl_->all_ordered_sig    = (n == 1) || !skip_mesh_discovery;
        impl_->all_ordered_store  = (n == 1) || !skip_mesh_discovery;
        impl_->use_non_atomic_2pc = false;
        for (int i = 0; i < n; ++i) {
            impl_->p2p_matrix[(size_t) i * (size_t) n + (size_t) i]           = 1u;
            impl_->p2p_sig_matrix[(size_t) i * (size_t) n + (size_t) i]       = 1u;
            impl_->p2p_copy_matrix[(size_t) i * (size_t) n + (size_t) i]      = 1u;
            impl_->p2p_copy_pull_matrix[(size_t) i * (size_t) n + (size_t) i] = 1u;
            impl_->p2p_d2d_pull_matrix[(size_t) i * (size_t) n + (size_t) i]  = 1u;
        }
        if (!skip_mesh_discovery && n > 1) {
            bool consistent = false;
            for (int attempt = 0; attempt < 3 && !consistent; ++attempt) {
                const uint64_t scan_gen     = q4g_peer_context_generation();
                bool           epoch_bumped = false;
                bool           fp2p = true, fcopy = true, fd2dpull = true, fsig = true, fstore = true;
                std::fill(impl_->p2p_matrix.begin(), impl_->p2p_matrix.end(), 0u);
                std::fill(impl_->p2p_sig_matrix.begin(), impl_->p2p_sig_matrix.end(), 0u);
                std::fill(impl_->p2p_copy_matrix.begin(), impl_->p2p_copy_matrix.end(), 0u);
                std::fill(impl_->p2p_copy_pull_matrix.begin(), impl_->p2p_copy_pull_matrix.end(), 0u);
                std::fill(impl_->p2p_d2d_pull_matrix.begin(), impl_->p2p_d2d_pull_matrix.end(), 0u);
                for (int i = 0; i < n; ++i) {
                    impl_->p2p_matrix[(size_t) i * (size_t) n + (size_t) i]           = 1u;
                    impl_->p2p_sig_matrix[(size_t) i * (size_t) n + (size_t) i]       = 1u;
                    impl_->p2p_copy_matrix[(size_t) i * (size_t) n + (size_t) i]      = 1u;
                    impl_->p2p_copy_pull_matrix[(size_t) i * (size_t) n + (size_t) i] = 1u;
                    impl_->p2p_d2d_pull_matrix[(size_t) i * (size_t) n + (size_t) i]  = 1u;
                }
                for (int i = 0; i < n && !epoch_bumped; ++i) {
                    Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) i]));
                    for (int j = 0; j < n && !epoch_bumped; ++j) {
                        if (i == j) continue;
                        q4g_peer_edge_caps ec{};
                        bool               changed = false;
                        const bool k_ok = q4g_tp_ensure_p2p_pair(impl_->devices[(size_t) i], impl_->devices[(size_t) j],
                                                                 impl_->peer_disabled, scan_gen, &ec, &changed);
                        if (changed || q4g_peer_context_generation() != scan_gen) {
                            epoch_bumped = true;
                            break;
                        }
                        if (k_ok) {
                            impl_->p2p_matrix[(size_t) i * (size_t) n + (size_t) j] = 1u;
                        } else {
                            fp2p = false;
                        }
                        if (ec.can_access_peer && ec.host_vis_ok && ec.cas_arb_ok && ec.ordered_sig_ok) {
                            impl_->p2p_sig_matrix[(size_t) i * (size_t) n + (size_t) j] = 1u;
                        } else {
                            fsig = false;
                        }
                        if (!(ec.can_access_peer && ec.host_vis_ok && ec.ordered_store_ok)) {
                            fstore = false;
                        }
                        if (ec.can_access_peer && ec.copy_push_ok) {
                            impl_->p2p_copy_matrix[(size_t) i * (size_t) n + (size_t) j] = 1u;
                        } else {
                            fcopy = false;
                        }
                        if (ec.can_access_peer && ec.copy_pull_ok) {
                            impl_->p2p_copy_pull_matrix[(size_t) i * (size_t) n + (size_t) j] = 1u;
                        }
                        if (ec.can_access_peer && ec.copy_d2d_pull_ok) {
                            impl_->p2p_d2d_pull_matrix[(size_t) i * (size_t) n + (size_t) j] = 1u;
                        } else {
                            fd2dpull = false;
                        }
                    }
                }
                if (!epoch_bumped && q4g_peer_context_generation() == scan_gen) {
                    impl_->mesh_ctx_gen       = scan_gen;
                    impl_->full_p2p           = fp2p;
                    impl_->full_p2p_copy      = fcopy;
                    impl_->full_p2p_d2d_pull  = fd2dpull;
                    impl_->all_ordered_sig    = fsig && fp2p;
                    impl_->all_ordered_store  = fstore && fp2p;
                    impl_->use_non_atomic_2pc = impl_->all_ordered_store && !impl_->all_ordered_sig;
                    consistent                = true;
                }
            }
            if (!consistent) {
                std::fill(impl_->p2p_matrix.begin(), impl_->p2p_matrix.end(), 0u);
                std::fill(impl_->p2p_sig_matrix.begin(), impl_->p2p_sig_matrix.end(), 0u);
                std::fill(impl_->p2p_copy_matrix.begin(), impl_->p2p_copy_matrix.end(), 0u);
                std::fill(impl_->p2p_copy_pull_matrix.begin(), impl_->p2p_copy_pull_matrix.end(), 0u);
                std::fill(impl_->p2p_d2d_pull_matrix.begin(), impl_->p2p_d2d_pull_matrix.end(), 0u);
                impl_->full_p2p           = false;
                impl_->full_p2p_copy      = false;
                impl_->full_p2p_d2d_pull  = false;
                impl_->all_ordered_sig    = false;
                impl_->all_ordered_store  = false;
                impl_->use_non_atomic_2pc = false;
                impl_->mesh_ctx_gen       = q4g_peer_context_generation();
            }
        } else if (n > 1) {
            impl_->full_p2p           = false;
            impl_->full_p2p_copy      = false;
            impl_->full_p2p_d2d_pull  = false;
            impl_->all_ordered_sig    = false;
            impl_->all_ordered_store  = false;
            impl_->use_non_atomic_2pc = false;
        }

        // N03: Check whether every directed transfer (src -> dst) has either a positively verified push on src
        // OR a positively verified pull on dst (NEVER authorize pull A->B on B using push B->A on B!).
        bool copy_mode_viable = (n == 1);
        if (n > 1 && !impl_->peer_disabled) {
            copy_mode_viable = true;
            for (int dst = 0; dst < n && copy_mode_viable; ++dst) {
                for (int src = 0; src < n; ++src) {
                    if (src == dst) continue;
                    const bool push_ok = impl_->p2p_copy_matrix[(size_t) src * (size_t) n + (size_t) dst] != 0u;
                    const bool pull_ok = impl_->p2p_copy_pull_matrix[(size_t) dst * (size_t) n + (size_t) src] != 0u;
                    if (!push_ok && !pull_ok) {
                        copy_mode_viable = false;
                        break;
                    }
                }
            }
        }

        // Detect asymmetric 4-GPU 0-PCIe NVLink Gateway topology when full_p2p is false.
        if (n == 4 && !impl_->full_p2p && !impl_->peer_disabled && tp_nvgw_env_enabled()) {
            impl_->nvgw_topo = tp_detect_nvgw_4gpu(n, impl_->p2p_matrix.data(), nullptr);
        } else {
            impl_->nvgw_topo = {};
        }

        // 2. Choose active execution mode (B01 / N03).
        if (impl_->peer_disabled && n > 1) {
            impl_->active = AllReduceMode::HostSummerBf16;
        } else if (mode == AllReduceMode::Auto) {
            impl_->active = (n == 1 || impl_->full_p2p) ? AllReduceMode::P2pA2aDirect : AllReduceMode::HostSummerBf16;
        } else if (mode == AllReduceMode::P2pA2aDirect) {
            impl_->active = (n == 1 || impl_->full_p2p) ? AllReduceMode::P2pA2aDirect : AllReduceMode::HostSummerBf16;
        } else if (mode == AllReduceMode::P2pA2aCopy) {
            impl_->active = copy_mode_viable ? AllReduceMode::P2pA2aCopy : AllReduceMode::HostSummerBf16;
        } else {
            impl_->active = mode;
        }

        // 3. A04: Allocate unified host-mapped fault records & device-local HBM single-winner flags FIRST
        // so EVERY device spin-wait path (device_sync, fast_1k, graph_barrier) can gate strictly on all_fault_ready.
        {
            const size_t fault_tot_b = (size_t) n * (size_t) q4k_tp_fault_words * sizeof(uint32_t);
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[0]));
            void * hf_raw = nullptr;
            if (q4g_malloc_host_mapped(&hf_raw, fault_tot_b) == Q4G(Success) && hf_raw != nullptr) {
                impl_->h_fault = static_cast<uint32_t *>(hf_raw);
                std::memset(impl_->h_fault, 0, fault_tot_b);
                bool fault_ok = true;
                for (int r = 0; r < n && fault_ok; ++r) {
                    void * dp = nullptr;
                    if (Q4G(SetDevice)(impl_->devices[(size_t) r]) != Q4G(Success) ||
                        q4g_host_device_ptr(&dp, impl_->h_fault + (size_t) r * (size_t) q4k_tp_fault_words) !=
                            Q4G(Success) ||
                        dp == nullptr ||
                        Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fault_winner[(size_t) r]), sizeof(uint32_t)) !=
                            Q4G(Success)) {
                        (void) Q4G(GetLastError)();
                        fault_ok = false;
                        break;
                    }
                    impl_->d_fault[(size_t) r] = static_cast<uint32_t *>(dp);
                    Q4G_CHECK(Q4G(Memset)(impl_->d_fault_winner[(size_t) r], 0, sizeof(uint32_t)));
                    Q4G_CHECK(Q4G(DeviceSynchronize)());
                }
                if (!fault_ok) {
                    for (int r = 0; r < n; ++r) {
                        if (impl_->d_fault_winner[(size_t) r] != nullptr) {
                            (void) Q4G(SetDevice)(impl_->devices[(size_t) r]);
                            (void) Q4G(Free)(impl_->d_fault_winner[(size_t) r]);
                            impl_->d_fault_winner[(size_t) r] = nullptr;
                        }
                        impl_->d_fault[(size_t) r] = nullptr;
                    }
                    (void) q4g_free_host(impl_->h_fault);
                    impl_->h_fault = nullptr;
                } else {
                    impl_->all_fault_ready = true;
                }
            } else {
                (void) Q4G(GetLastError)();
            }
        }

        // B04 + P6-HF1: Verify system-scope coherent spin-wait capability on every participating device
        // (supports both native-atomic links and Access=1, NativeAtomic=0 links using single-writer 2PC).
        bool all_spin_hw_ok = impl_->all_fault_ready && (impl_->all_ordered_sig || impl_->all_ordered_store);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (all_spin_hw_ok) {
            for (int r = 0; r < n; ++r) {
                const q4g_device_info di = q4g_query_device(impl_->devices[(size_t) r]);
                if (di.cc < 70) {
                    all_spin_hw_ok = false;
                    break;
                }
            }
        }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#    if !defined(__HIP_MEMORY_SCOPE_SYSTEM)
        // B04: Exclude HIP toolchains lacking peer/system-scope atomic CAS & load/store guarantees.
        all_spin_hw_ok = false;
#    endif
#endif
        (void) all_spin_hw_ok;

        // 4. Create non-blocking per-rank streams, timing-disabled events, and pre-allocated staging buffers.
        // R50: Double-buffer d_send_bf16 on P2pA2aDirect for n >= 1 (including 1-rank unordered stream reductions!).
        const size_t bf16_bytes      = impl_->slot_stride * sizeof(uint16_t);
        const bool   double_buf_push = (impl_->active == AllReduceMode::P2pA2aDirect);
        const size_t send_bytes      = double_buf_push ? (2u * bf16_bytes) : bf16_bytes;
        // Widen reduce-scatter chunk ceiling division to size_t (zero 32-bit overflow!).
        const size_t rs_per_rank     = (n > 1) ? (((max_floats - 1u) / (size_t) n) + 1u) : 0u;
        const size_t rs_chunk_sz     = (n > 1) ? ((rs_per_rank + 7u) & ~size_t(7u)) : 0u;
        impl_->rs_chunk_cap          = (rs_chunk_sz <= (size_t) UINT32_MAX) ? (uint32_t) rs_chunk_sz : 0u;
        const bool alloc_p2p_fast    = (impl_->active == AllReduceMode::P2pA2aDirect && impl_->full_p2p && n > 1);
        (void) alloc_p2p_fast;
#if !defined(Q4_GPU_EMU)
        const bool want_dev_sync = alloc_p2p_fast && all_spin_hw_ok && q4g_tp_device_sync_enabled();
#else
        const bool want_dev_sync = false;
#endif
        const size_t sync_recv_bytes  = (size_t) n * (size_t) q4k_tp_sync_max_floats * sizeof(uint16_t);
        const size_t sync_flags_bytes = (size_t) q4k_tp_sync_max_blocks * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t sync_seq_bytes   = (size_t) q4k_tp_sync_max_blocks * sizeof(uint64_t);
        const size_t sync_stage_bytes = (size_t) q4k_tp_sync_max_floats * sizeof(float);
        const size_t votes_bytes      = (size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t decs_bytes       = (size_t) q4k_tp_2pc_slots * sizeof(uint64_t);
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[r]));
#if !defined(Q4_GPU_EMU)
            if (high_priority_streams) {
                int lo = 0, hi = 0;
                if (Q4G(DeviceGetStreamPriorityRange)(&lo, &hi) == Q4G(Success) && hi != lo) {
                    Q4G_CHECK(Q4G(StreamCreateWithPriority)(&impl_->streams[r], Q4G(StreamNonBlocking), hi));
                } else {
                    (void) Q4G(GetLastError)();
                    Q4G_CHECK(Q4G(StreamCreateWithFlags)(&impl_->streams[r], Q4G(StreamNonBlocking)));
                }
            } else
#else
            (void) high_priority_streams;
#endif
            {
                Q4G_CHECK(Q4G(StreamCreateWithFlags)(&impl_->streams[r], Q4G(StreamNonBlocking)));
            }
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->ready_ev[r], Q4G(EventDisableTiming)));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->ready_ev_alt[r], Q4G(EventDisableTiming)));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->done_ev[r], Q4G(EventDisableTiming)));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->eager_done_ev[r], Q4G(EventDisableTiming)));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->push_done_ev[r], Q4G(EventDisableTiming)));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->rank_stream_handoff_ev[r], Q4G(EventDisableTiming)));
            for (int b = 0; b < 2; ++b) {
                for (int s = 0; s < 2; ++s) {
                    Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->send_bank_done_ev[b][s][r], Q4G(EventDisableTiming)));
                    Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->fast_bank_done_ev[b][s][r], Q4G(EventDisableTiming)));
                }
            }
            for (size_t ci = 0u; ci < Impl::kMaxRetireCheckpoints; ++ci) {
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->retire_cps[ci].ev[r], Q4G(EventDisableTiming)));
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->fast_retire_cps[ci].ev[r], Q4G(EventDisableTiming)));
            }
            for (size_t ei = 0u; ei <= Impl::kMaxTrackedStreams; ++ei) {
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->ext_watch_ev[r][ei], Q4G(EventDisableTiming)));
            }
            if (r == 0) {
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&impl_->fork_ev, Q4G(EventDisableTiming)));
            }
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_send_bf16[r]), send_bytes));

            if (want_dev_sync) {
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_recv[0][r]), sync_recv_bytes));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_recv[1][r]), sync_recv_bytes));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_flags[r]), sync_flags_bytes));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_seq[r]), sync_seq_bytes));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_stage[r]), sync_stage_bytes));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_commit_decisions[r]), decs_bytes));
                if (r == 0) {
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_commit_votes[0]), votes_bytes));
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_coord_decisions[0]), decs_bytes));
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_commit_acks[0]), votes_bytes));
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_commit_votes[0], 0, votes_bytes, impl_->streams[0]));
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_coord_decisions[0], 0, decs_bytes, impl_->streams[0]));
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_commit_acks[0], 0, votes_bytes, impl_->streams[0]));
                }
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_flags[r], 0, sync_flags_bytes, impl_->streams[r]));
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_seq[r], 0, sync_seq_bytes, impl_->streams[r]));
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_commit_decisions[r], 0, decs_bytes, impl_->streams[r]));
                Q4G_CHECK(Q4G(StreamSynchronize)(impl_->streams[r]));
            }

            if ((impl_->active == AllReduceMode::P2pA2aCopy || double_buf_push) && n > 1) {
                const size_t recv_bytes = double_buf_push ? (2u * bf16_bytes) : bf16_bytes;
                for (int p = 0; p < n; ++p) {
                    if (p == r) continue;
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_recv_bf16[r][p]), recv_bytes));
                }
            }
        }
        impl_->device_sync_ready = want_dev_sync;

        // Detect PCIe NUMA island topology for cross-NUMA optimizations.
        std::vector<int> uniq_numa;
        if (n > 1) {
            for (int r = 0; r < n; ++r) {
                const int nd = q4g_tp_device_numa_node(impl_->devices[(size_t) r]);
                impl_->rank_numa_node[(size_t) r] = nd;
                if (nd >= 0 && std::find(uniq_numa.begin(), uniq_numa.end(), nd) == uniq_numa.end()) {
                    uniq_numa.push_back(nd);
                }
            }
            impl_->is_multi_numa = (uniq_numa.size() >= 2u);
            if (uniq_numa.size() >= 2u) {
                for (int r = 0; r < n; ++r) {
                    impl_->rank_numa_slot[(size_t) r] = (impl_->rank_numa_node[(size_t) r] == uniq_numa[1]) ? 1 : 0;
                }
            }
            if (want_dev_sync && uniq_numa.size() == 2u && n >= 4) {
                uint32_t mask0 = 0u, mask1 = 0u;
                int32_t  cnt0 = 0, cnt1 = 0;
                bool     all_mapped = true;
                impl_->hier_my_isl.assign((size_t) n, -1);
                for (int r = 0; r < n; ++r) {
                    const int nd = impl_->rank_numa_node[(size_t) r];
                    if (nd == uniq_numa[0]) {
                        mask0 |= (1u << (uint32_t) r);
                        impl_->hier_isl0[cnt0++] = (uint8_t) r;
                        impl_->hier_my_isl[(size_t) r] = 0;
                    } else if (nd == uniq_numa[1]) {
                        mask1 |= (1u << (uint32_t) r);
                        impl_->hier_isl1[cnt1++] = (uint8_t) r;
                        impl_->hier_my_isl[(size_t) r] = 1;
                    } else {
                        all_mapped = false;
                        break;
                    }
                }
                if (all_mapped && cnt0 > 0 && cnt1 > 0 && (cnt0 + cnt1) == n) {
                    impl_->hier_enabled = true;
                    impl_->hier_mask0   = mask0;
                    impl_->hier_mask1   = mask1;
                    impl_->hier_cnt0    = cnt0;
                    impl_->hier_cnt1    = cnt1;
                } else {
                    impl_->hier_my_isl.assign((size_t) n, -1);
                }
            }
        }

        const bool want_host_summer =
            (impl_->active == AllReduceMode::HostSummerBf16) ||
            (impl_->active == AllReduceMode::P2pA2aDirect && n > 1 && impl_->is_multi_numa &&
             max_floats >= 65536u && q4g_tp_large_dma_enabled((int) n));
        if (want_host_summer) {
            const int n0 = uniq_numa.empty() ? -1 : uniq_numa[0];
            const int n1 = (uniq_numa.size() >= 2u) ? uniq_numa[1] : -1;
            int cnt_n0 = 0, cnt_n1 = 0;
            for (int r = 0; r < n; ++r) {
                if (impl_->rank_numa_node[(size_t) r] == n0) ++cnt_n0;
                else if (n1 >= 0 && impl_->rank_numa_node[(size_t) r] == n1) ++cnt_n1;
            }
            const int primary = (n1 >= 0 && cnt_n1 > cnt_n0) ? n1 : n0;
            impl_->ensure_host_summer_buffers(n0, n1, primary);
        }

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        const bool want_1k = q4g_tp_parse_bool_env("MAYA_TP_1K_P2P", true);
        if (want_1k && n > 1 && impl_->full_p2p && all_spin_hw_ok && impl_->active == AllReduceMode::P2pA2aDirect) {
            const size_t fast_slot_b = (size_t) n * kFast1kMaxFloats * sizeof(uint16_t);
            const size_t flag_b      = (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
            const size_t stage_b     = kFast1kMaxFloats * sizeof(float);

            bool host_map_supported = impl_->all_fault_ready;
            if (host_map_supported) {
                for (int r = 0; r < n; ++r) {
                    q4g_device_prop_t pr{};
                    if (Q4G(GetDeviceProperties)(&pr, impl_->devices[(size_t) r]) != Q4G(Success) ||
                        pr.canMapHostMemory == 0) {
                        (void) Q4G(GetLastError)();
                        host_map_supported = false;
                        break;
                    }
                }
            }
            const int  hm_mode = q4g_tp_fast_hostmap_mode();
            bool       use_host_map =
                host_map_supported && ((hm_mode == 1) || (hm_mode == 2 && impl_->is_multi_numa && n >= 5));
            bool all_host_native_atomic_ok = false;
#    if defined(Q4_GPU_CUDA)
            if (use_host_map && !impl_->use_non_atomic_2pc) {
                all_host_native_atomic_ok = true;
                for (int r = 0; r < n; ++r) {
                    int host_atom = 0;
                    if (cudaDeviceGetAttribute(&host_atom, cudaDevAttrHostNativeAtomicSupported,
                                               impl_->devices[(size_t) r]) != cudaSuccess ||
                        host_atom == 0) {
                        (void) cudaGetLastError();
                        all_host_native_atomic_ok = false;
                        break;
                    }
                }
            }
#    endif
            bool use_host_map_2pc = use_host_map && (impl_->use_non_atomic_2pc || all_host_native_atomic_ok);

            if (use_host_map) {
                const Impl::FastHostLayout layout = Impl::compute_fast_host_layout(n, use_host_map_2pc);
                bool hm_ok = true;
                for (int sl = 0; sl < 2 && hm_ok; ++sl) {
                    void * hm_raw = nullptr;
                    if (Q4G(SetDevice)(impl_->devices[0]) != Q4G(Success) ||
                        q4g_malloc_host_mapped(&hm_raw, layout.total_bytes) != Q4G(Success) || hm_raw == nullptr) {
                        (void) Q4G(GetLastError)();
                        hm_ok = false;
                        break;
                    }
                    impl_->h_fast_host_mem[sl] = static_cast<uint8_t *>(hm_raw);
                    std::memset(impl_->h_fast_host_mem[sl], 0, layout.total_bytes);
                    for (int r = 0; r < n && hm_ok; ++r) {
                        void * dp_base = nullptr;
                        if (Q4G(SetDevice)(impl_->devices[(size_t) r]) != Q4G(Success) ||
                            q4g_host_device_ptr(&dp_base, impl_->h_fast_host_mem[sl]) != Q4G(Success) ||
                            dp_base == nullptr) {
                            (void) Q4G(GetLastError)();
                            hm_ok = false;
                            break;
                        }
                        uint8_t * base = static_cast<uint8_t *>(dp_base);
                        impl_->d_fast_host_buf[sl][(size_t) r]  = reinterpret_cast<uint16_t *>(base);
                        impl_->d_fast_host_flag[sl][(size_t) r] = reinterpret_cast<uint64_t *>(base + layout.off_flag);
                        if (use_host_map_2pc) {
                            impl_->d_fast_host_votes[sl][(size_t) r] =
                                reinterpret_cast<uint64_t *>(base + layout.off_votes);
                            impl_->d_fast_host_coord_dec[sl][(size_t) r] =
                                reinterpret_cast<uint64_t *>(base + layout.off_coord_dec);
                            impl_->d_fast_host_acks[sl][(size_t) r] =
                                reinterpret_cast<uint64_t *>(base + layout.off_acks);
                            impl_->d_fast_host_peer_dec[sl][(size_t) r] =
                                reinterpret_cast<uint64_t *>(base + layout.off_peer_dec);
                        }
                    }
                }
                if (hm_ok) {
                    impl_->fast_host_layout        = layout;
                    impl_->fast_1k_host_mapped     = true;
                    impl_->fast_1k_host_mapped_2pc = use_host_map_2pc;
                } else {
                    for (int sl = 0; sl < 2; ++sl) {
                        if (impl_->h_fast_host_mem[sl] != nullptr) {
                            (void) q4g_free_host(impl_->h_fast_host_mem[sl]);
                            impl_->h_fast_host_mem[sl] = nullptr;
                        }
                        std::fill(impl_->d_fast_host_buf[sl].begin(), impl_->d_fast_host_buf[sl].end(), nullptr);
                        std::fill(impl_->d_fast_host_flag[sl].begin(), impl_->d_fast_host_flag[sl].end(), nullptr);
                        std::fill(impl_->d_fast_host_votes[sl].begin(), impl_->d_fast_host_votes[sl].end(), nullptr);
                        std::fill(impl_->d_fast_host_coord_dec[sl].begin(), impl_->d_fast_host_coord_dec[sl].end(), nullptr);
                        std::fill(impl_->d_fast_host_acks[sl].begin(), impl_->d_fast_host_acks[sl].end(), nullptr);
                        std::fill(impl_->d_fast_host_peer_dec[sl].begin(), impl_->d_fast_host_peer_dec[sl].end(), nullptr);
                    }
                    use_host_map     = false;
                    use_host_map_2pc = false;
                }
            }

            for (int sl = 0; sl < 2; ++sl) {
                for (int r = 0; r < n; ++r) {
                    Q4G_CHECK(Q4G(SetDevice)(impl_->devices[r]));
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_stage[sl][r]), stage_b));
                    if (!use_host_map) {
                        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_buf[sl][r]), fast_slot_b));
                        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_flag[sl][r]), flag_b));
                        Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_flag[sl][r], 0, flag_b, impl_->streams[r]));
                    }
                    if (!use_host_map_2pc) {
                        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_commit_decisions[sl][r]), decs_bytes));
                        if (r == 0) {
                            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_commit_votes[sl][0]), votes_bytes));
                            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_coord_decisions[sl][0]), decs_bytes));
                            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_commit_acks[sl][0]), votes_bytes));
                            Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_commit_votes[sl][0], 0, votes_bytes, impl_->streams[0]));
                            Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_coord_decisions[sl][0], 0, decs_bytes, impl_->streams[0]));
                            Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_commit_acks[sl][0], 0, votes_bytes, impl_->streams[0]));
                        }
                        Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_commit_decisions[sl][r], 0, decs_bytes, impl_->streams[r]));
                    }
                    if (!use_host_map || !use_host_map_2pc) {
                        Q4G_CHECK(Q4G(StreamSynchronize)(impl_->streams[r]));
                    }
                }
            }
            impl_->fast_1k_enabled = true;
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool allow_bar = q4g_tp_parse_bool_env("MAYA_TP_GRAPH_AR", true);
            if (allow_bar && impl_->active == AllReduceMode::P2pA2aDirect && impl_->full_p2p && n >= 2 &&
                all_spin_hw_ok) {
                const size_t bmax = std::min<size_t>(std::max<size_t>(impl_->max_floats, 4096u), 32768u);
                const size_t bstr = (bmax + 7u) & ~7ull;
                const size_t recv_tot_b = (size_t) n * (size_t) q4k_tp_bar_slots * bstr * sizeof(uint16_t);
                const size_t flag_tot_b = (size_t) n * (size_t) q4k_tp_bar_slots * (size_t) q4k_tp_bar_max_blocks *
                                          (size_t) q4k_tp_bar_flag_stride * sizeof(uint32_t);
                const size_t stage_b    = bstr * sizeof(float);
                impl_->d_bar_recv_bf16.assign((size_t) n, nullptr);
                impl_->d_bar_flags.assign((size_t) n, nullptr);
                impl_->d_bar_seq.assign((size_t) n, nullptr);
                impl_->d_bar_stage.assign((size_t) n, nullptr);
                impl_->d_bar_commit_votes.assign((size_t) n, nullptr);
                impl_->d_bar_coord_decisions.assign((size_t) n, nullptr);
                impl_->d_bar_commit_acks.assign((size_t) n, nullptr);
                impl_->d_bar_commit_decisions.assign((size_t) n, nullptr);
                bool ok = true;
                for (int r = 0; r < n && ok; ++r) {
                    if (Q4G(SetDevice)(impl_->devices[r]) != Q4G(Success) ||
                        Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_recv_bf16[r]), recv_tot_b) != Q4G(Success) ||
                        Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_flags[r]), flag_tot_b) != Q4G(Success) ||
                        Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_seq[r]), sizeof(uint32_t)) != Q4G(Success) ||
                        Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_stage[r]), stage_b) != Q4G(Success) ||
                        Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_commit_decisions[r]), decs_bytes) !=
                            Q4G(Success) ||
                        (r == 0 && (Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_commit_votes[0]), votes_bytes) !=
                                        Q4G(Success) ||
                                    Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_coord_decisions[0]), decs_bytes) !=
                                        Q4G(Success) ||
                                    Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_commit_acks[0]), votes_bytes) !=
                                        Q4G(Success)))) {
                        (void) Q4G(GetLastError)();
                        ok = false;
                        break;
                    }
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_recv_bf16[r], 0, recv_tot_b, impl_->streams[r]));
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_flags[r], 0, flag_tot_b, impl_->streams[r]));
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_seq[r], 0, sizeof(uint32_t), impl_->streams[r]));
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_commit_decisions[r], 0, decs_bytes, impl_->streams[r]));
                    if (r == 0) {
                        Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_commit_votes[0], 0, votes_bytes, impl_->streams[0]));
                        Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_coord_decisions[0], 0, decs_bytes, impl_->streams[0]));
                        Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_commit_acks[0], 0, votes_bytes, impl_->streams[0]));
                    }
                    Q4G_CHECK(Q4G(StreamSynchronize)(impl_->streams[r]));
                }
                if (ok) {
                    impl_->bar_max_floats  = bmax;
                    impl_->bar_slot_stride = bstr;
                    impl_->bar_host_seq    = 1u;
                    impl_->bar_ready       = true;
                }
            }
        }
#endif
        impl_->ensure_teardown_qnode_capacity();

#if !defined(Q4_GPU_EMU)
        // B03 / R32 / R38: Run bounded non-blocking qualification for EVERY admitted fast/hierarchical path!
        if (impl_->bar_ready && !impl_->quarantined.load(std::memory_order_acquire) && n >= 2) {
            (void) impl_->run_bounded_canary(Impl::CanaryKind::GraphBarrier, *this);
        }
        if (impl_->device_sync_ready && !impl_->quarantined.load(std::memory_order_acquire) && n >= 2) {
            (void) impl_->run_bounded_canary(Impl::CanaryKind::DeviceSync, *this);
        }
        if (impl_->hier_enabled && impl_->device_sync_ready &&
            !impl_->quarantined.load(std::memory_order_acquire) && n >= 4) {
            (void) impl_->run_bounded_canary(Impl::CanaryKind::DeviceSyncHier, *this);
        }
        if (impl_->fast_1k_enabled && !impl_->quarantined.load(std::memory_order_acquire) && n >= 2) {
            (void) impl_->run_bounded_canary(Impl::CanaryKind::Fast1k, *this);
        }
#endif
    } catch (...) {
        if (impl_->peer_inv_cb_id != 0u) {
            q4g_peer_unregister_invalidation_cb(impl_->peer_inv_cb_id);
            impl_->peer_inv_cb_id = 0u;
        }
        impl_->release_all();
        throw;
    }
}

TpA2aCommunicator::~TpA2aCommunicator() {
    if (impl_) {
        if (impl_->peer_inv_cb_id != 0u) {
            q4g_peer_unregister_invalidation_cb(impl_->peer_inv_cb_id);
            impl_->peer_inv_cb_id = 0u;
        }
        impl_->release_all();
    }
}

namespace {

// R45 / A05 / R41: Internal locked helpers so standard all_reduce / all_reduce_on_streams / replay_captured perform
// submit + commit atomically under ONE submit_mu lock, pre-reserving deferred credit storage BEFORE GPU launch,
// and holding needs_refill_latched until commit_deferred_credit_locked proves all handoffs succeeded!
template <class ImplT>
void pre_reserve_deferred_credit_locked(ImplT & impl) {
    if (impl.test_fail_deferred_credit_reserve) {
        impl.test_fail_deferred_credit_reserve = false;
        throw std::bad_alloc();
    }
    impl.pending_deferred_credits.reserve(impl.pending_deferred_credits.size() + 1u);
}

template <class ImplT>
DeferredCreditToken register_deferred_credit_locked(ImplT & impl, bool is_replay, uint64_t gen,
                                                    const LastCallInfo & lc, bool latched_aliased_refill = false) {
    typename ImplT::PendingDeferredCredit rec{};
    rec.op_id                  = impl.next_deferred_op_id++;
    rec.reset_epoch            = impl.reset_epoch;
    rec.is_replay              = is_replay;
    rec.latched_aliased_refill = latched_aliased_refill;
    rec.last_call              = lc;
    impl.pending_deferred_credits.push_back(rec);

    DeferredCreditToken tok{};
    tok.valid       = true;
    tok.is_replay   = is_replay;
    tok.owner_id    = impl.instance_id;
    tok.op_id       = rec.op_id;
    tok.reset_epoch = rec.reset_epoch;
    tok.generation  = gen;
    tok.last_call   = lc;
    return tok;
}

template <class ImplT>
void commit_deferred_credit_locked(ImplT & impl, const DeferredCreditToken & tok) {
    if (!tok.valid) return;
    if (tok.owner_id != impl.instance_id || tok.reset_epoch != impl.reset_epoch || tok.op_id == 0u) {
        throw std::invalid_argument(
            "TpA2aCommunicator::commit_deferred_credit: cross-owner, stale, or post-reset deferred credit token");
    }
    auto it = std::find_if(impl.pending_deferred_credits.begin(), impl.pending_deferred_credits.end(),
                           [&](const typename ImplT::PendingDeferredCredit & p) {
                               return p.op_id == tok.op_id && p.reset_epoch == impl.reset_epoch;
                           });
    if (it == impl.pending_deferred_credits.end()) {
        throw std::invalid_argument(
            "TpA2aCommunicator::commit_deferred_credit: duplicate, already-aborted, or unknown deferred credit token");
    }
    const typename ImplT::PendingDeferredCredit rec = *it;
    impl.pending_deferred_credits.erase(it);
    if (impl.poll_live_fault(nullptr) || impl.quarantined.load(std::memory_order_acquire) ||
        impl.fault_latched.load(std::memory_order_acquire)) {
        throw std::runtime_error("TpA2aCommunicator::commit_deferred_credit: communicator is quarantined");
    }
    {
        std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
        const LastCallInfo &        lc = rec.last_call;
        if (rec.is_replay) {
            impl.stats.graph_replays++;
            impl.stats.graph_launches++;
        }
        if (lc.algo == ExecutedAlgo::HostSummerBf16 || lc.algo == ExecutedAlgo::HostSummerQ8S512) {
            impl.stats.host_summer_calls++;
            impl.stats.host_wire_bytes += lc.host_wire_bytes;
        } else if (lc.algo == ExecutedAlgo::P2pRsAg) {
            impl.stats.p2p_direct_calls++;
            impl.stats.rs_ag_calls++;
            impl.stats.peer_wire_bytes += lc.peer_wire_bytes;
        } else if (lc.algo == ExecutedAlgo::P2pDirect) {
            impl.stats.p2p_direct_calls++;
            impl.stats.peer_wire_bytes += lc.peer_wire_bytes;
        } else if (lc.algo == ExecutedAlgo::P2pCopy) {
            impl.stats.p2p_copy_calls++;
            impl.stats.peer_wire_bytes += lc.peer_wire_bytes;
        }
        impl.stats.calls++;
        impl.stats.logical_collectives++;
        impl.stats.rank_submissions += (uint64_t) lc.n_ranks;
        impl.stats.wire_bytes       += lc.wire_bytes;
        impl.last_call               = lc;
    }
    // R41: Release aliased-input refill latch ONLY after final publication + ALL return-stream handoffs commit!
    if (rec.latched_aliased_refill) {
        bool other_latched = false;
        for (const auto & p : impl.pending_deferred_credits) {
            if (p.latched_aliased_refill) {
                other_latched = true;
                break;
            }
        }
        if (!other_latched) {
            impl.needs_refill_latched.store(false, std::memory_order_release);
        }
    }
}

template <class ImplT>
DeferredCreditToken all_reduce_submit_locked(ImplT & impl,
                                             const std::vector<const float *> & rank_in,
                                             const std::vector<float *> & rank_out,
                                             size_t n_floats,
                                             const std::vector<const float *> & rank_residual) {
    if (impl.active_group_gen != 0u) {
        throw std::runtime_error("TpA2aCommunicator::all_reduce: cannot interpose while rank group lease is active");
    }
    auto peer_lease = impl.ensure_not_quarantined_and_lease("all_reduce");
    impl.validate_args(rank_in, rank_out, n_floats, rank_residual);
    if (n_floats == 0u) return DeferredCreditToken{};

    // A05 / R41: Pre-reserve pending deferred credit capacity BEFORE any GPU work launches!
    pre_reserve_deferred_credit_locked(impl);

    const uint64_t n          = (uint64_t) impl.devices.size();
    const uint64_t bf16_bytes = (uint64_t) n_floats * sizeof(uint16_t);
    LastCallInfo   lc{};
    bool           latched_aliased_refill = false;

    try {
        if (impl.active == AllReduceMode::P2pA2aDirect) {
            // R46: Share the exact same format-selection helper with prefers_comm_streams().
            if (impl.should_use_multi_numa_host_summer(n_floats)) {
                lc = impl.run_host_summer_bf16(rank_in, rank_out, n_floats, rank_residual, &latched_aliased_refill);
            } else if (impl.should_use_p2p_rs_ag(n_floats, !rank_residual.empty())) {
                impl.enqueue_p2p_rs_ag(rank_in, rank_out, n_floats);
                const uint64_t wb = 3u * (n - 1u) * bf16_bytes;
                lc.algo            = ExecutedAlgo::P2pRsAg;
                lc.wire_fmt        = WireFormat::Bf16;
                lc.wire_bytes      = wb;
                lc.peer_wire_bytes = wb;
                lc.n_floats        = n_floats;
                lc.generation      = impl.alloc_gen.load(std::memory_order_acquire);
                lc.n_ranks         = (uint32_t) n;
                lc.used_host_path  = false;
                lc.has_residual    = false;
            } else {
                impl.enqueue_p2p_direct(rank_in, rank_out, n_floats, rank_residual, false);
                const uint64_t wb = (n > 1u) ? (n * (n - 1u) * bf16_bytes) : 0u;
                lc.algo            = ExecutedAlgo::P2pDirect;
                lc.wire_fmt        = WireFormat::Bf16;
                lc.wire_bytes      = wb;
                lc.peer_wire_bytes = wb;
                lc.n_floats        = n_floats;
                lc.generation      = impl.alloc_gen.load(std::memory_order_acquire);
                lc.n_ranks         = (uint32_t) n;
                lc.used_host_path  = false;
                lc.has_residual    = !rank_residual.empty();
            }
        } else if (impl.active == AllReduceMode::P2pA2aCopy) {
            impl.enqueue_p2p_copy(rank_in, rank_out, n_floats, rank_residual, false);
            const uint64_t wb = (n > 1u) ? (n * (n - 1u) * bf16_bytes) : 0u;
            lc.algo            = ExecutedAlgo::P2pCopy;
            lc.wire_fmt        = WireFormat::Bf16;
            lc.wire_bytes      = wb;
            lc.peer_wire_bytes = wb;
            lc.n_floats        = n_floats;
            lc.generation      = impl.alloc_gen.load(std::memory_order_acquire);
            lc.n_ranks         = (uint32_t) n;
            lc.used_host_path  = false;
            lc.has_residual    = !rank_residual.empty();
        } else {
            lc = impl.run_host_summer_bf16(rank_in, rank_out, n_floats, rank_residual, &latched_aliased_refill);
        }
        return register_deferred_credit_locked(impl, false, impl.alloc_gen.load(std::memory_order_acquire), lc,
                                               latched_aliased_refill);
    } catch (...) {
        // A05: Stop admission, retire every stream, latch unsafe endpoints BEFORE propagating failure!
        // Keep communicator retryable when all streams cleanly retire with zero faults/poison/needs_refill.
        peer_lease.release();
        (void) impl.abort_group_locked(/*clear_stats_call=*/true, /*force_quarantine=*/false);
        throw;
    }
}

template <class ImplT>
DeferredCreditToken all_reduce_on_streams_submit_locked(ImplT & impl,
                                                        const std::vector<void *> & rank_streams,
                                                        const std::vector<const float *> & rank_in,
                                                        const std::vector<float *> & rank_out,
                                                        size_t n_floats,
                                                        const std::vector<const float *> & rank_residual) {
    if (impl.active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::all_reduce_on_streams: cannot interpose while rank group lease is active");
    }
    auto peer_lease = impl.ensure_not_quarantined_and_lease("all_reduce_on_streams");
    impl.validate_args(rank_in, rank_out, n_floats, rank_residual);
    const size_t n = impl.devices.size();
    if (rank_streams.size() != n) {
        { std::lock_guard<std::mutex> alk(impl.rank_agree_mu); impl.last_call = LastCallInfo{}; }
        throw std::invalid_argument("TpA2aCommunicator::all_reduce_on_streams: rank_streams size mismatch");
    }
    if (n_floats == 0u) return DeferredCreditToken{};

    // A05 / R41: Pre-reserve pending deferred credit capacity BEFORE any GPU work launches!
    pre_reserve_deferred_credit_locked(impl);

    std::vector<q4g_stream_t> st(n);
    for (size_t r = 0; r < n; ++r) {
        st[r] = reinterpret_cast<q4g_stream_t>(rank_streams[r]);
        impl.record_touched_stream((int) r, st[r]);
    }
    if (impl.active == AllReduceMode::HostSummerBf16) {
        LastCallInfo lc{};
        bool         latched_aliased_refill = false;
        try {
            for (size_t r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(impl.devices[r]));
                if (impl.stream_is_capturing_checked(st[r])) {
                    { std::lock_guard<std::mutex> alk(impl.rank_agree_mu); impl.last_call = LastCallInfo{}; }
                    throw std::runtime_error("TpA2aCommunicator::all_reduce_on_streams: HostSummerBf16 cannot execute "
                                             "while caller stream is capturing");
                }
            }
            for (size_t r = 0; r < n; ++r) {
                if (st[r] != impl.streams[r]) {
                    Q4G_CHECK(Q4G(SetDevice)(impl.devices[r]));
                    Q4G_CHECK(Q4G(EventRecord)(impl.ready_ev[r], st[r]));
                    Q4G_CHECK(Q4G(StreamWaitEvent)(impl.streams[r], impl.ready_ev[r], 0));
                }
            }
            lc = impl.run_host_summer_bf16(rank_in, rank_out, n_floats, rank_residual, &latched_aliased_refill);
            for (size_t r = 0; r < n; ++r) {
                if (st[r] != impl.streams[r]) {
                    Q4G_CHECK(Q4G(SetDevice)(impl.devices[r]));
                    if (r == 0u && impl.test_fail_stripe_stage == 8) {
                        throw std::runtime_error(
                            "TpA2aCommunicator::all_reduce_on_streams: injected return-stream handoff failure (stage=8)");
                    }
                    Q4G_CHECK(Q4G(EventRecord)(impl.done_ev[r], impl.streams[r]));
                    Q4G_CHECK(Q4G(StreamWaitEvent)(st[r], impl.done_ev[r], 0));
                }
            }
            impl.caller_stream_bridges++;
            return register_deferred_credit_locked(impl, false, impl.alloc_gen.load(std::memory_order_acquire), lc,
                                                   latched_aliased_refill);
        } catch (...) {
            peer_lease.release();
            (void) impl.abort_group_locked(true);
            throw;
        }
    }

    const uint64_t bf16_bytes = (uint64_t) n_floats * sizeof(uint16_t);
    const uint64_t wb         = (n > 1u) ? ((uint64_t) n * ((uint64_t) n - 1u) * bf16_bytes) : 0u;
    LastCallInfo   lc{};
    try {
        if (impl.active == AllReduceMode::P2pA2aDirect) {
            impl.enqueue_p2p_direct(rank_in, rank_out, n_floats, rank_residual, false, st.data());
            lc.algo = ExecutedAlgo::P2pDirect;
        } else {
            impl.enqueue_p2p_copy(rank_in, rank_out, n_floats, rank_residual, false, st.data());
            lc.algo = ExecutedAlgo::P2pCopy;
        }
        lc.wire_fmt        = WireFormat::Bf16;
        lc.wire_bytes      = wb;
        lc.peer_wire_bytes = wb;
        lc.n_floats        = n_floats;
        lc.generation      = impl.alloc_gen.load(std::memory_order_acquire);
        lc.n_ranks         = (uint32_t) n;
        lc.used_host_path  = false;
        lc.has_residual    = !rank_residual.empty();
        return register_deferred_credit_locked(impl, false, impl.alloc_gen.load(std::memory_order_acquire), lc, false);
    } catch (...) {
        peer_lease.release();
        (void) impl.abort_group_locked(true);
        throw;
    }
}

template <class ImplT>
DeferredCreditToken replay_captured_submit_locked(ImplT & impl, int graph_id) {
    if (impl.active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::replay_captured: cannot interpose while rank group lease is active");
    }
    auto peer_lease = impl.ensure_not_quarantined_and_lease("replay_captured");
    q4g_graph_exec_t exec    = nullptr;
    size_t           n_elem  = 0u;
    uint64_t         cap_gen = 0u;
    bool             has_res = false;
    AllReduceMode    cap_m   = AllReduceMode::P2pA2aDirect;
    {
        std::lock_guard<std::mutex> glk(impl.graphs_mu);
        if (graph_id < 0 || graph_id >= (int) impl.graphs.size() || !impl.graphs[(size_t) graph_id].live) {
            { std::lock_guard<std::mutex> alk(impl.rank_agree_mu); impl.last_call = LastCallInfo{}; }
            throw std::invalid_argument("TpA2aCommunicator::replay_captured: invalid graph handle");
        }
        const auto & slot = impl.graphs[(size_t) graph_id];
        exec              = slot.exec;
        n_elem            = slot.n_elem;
        cap_gen           = slot.captured_gen;
        has_res           = slot.has_residual;
        cap_m             = slot.mode_captured;
    }
    // A05: Pre-reserve pending deferred credit capacity BEFORE GraphLaunch!
    pre_reserve_deferred_credit_locked(impl);

    try {
        impl.wait_send_bank_if_needed(0, impl.streams.data(), false);
        Q4G_CHECK(Q4G(SetDevice)(impl.devices[0]));
        Q4G_CHECK(Q4G(GraphLaunch)(exec, impl.streams[0]));
        impl.record_send_bank_done(0, impl.streams.data(), false);

        const uint64_t n          = (uint64_t) impl.devices.size();
        const uint64_t bf16_bytes = (uint64_t) n_elem * sizeof(uint16_t);
        const uint64_t wb         = (n > 1u) ? (n * (n - 1u) * bf16_bytes) : 0u;
        LastCallInfo   lc{};
        lc.wire_fmt        = WireFormat::Bf16;
        lc.wire_bytes      = wb;
        lc.peer_wire_bytes = wb;
        lc.n_floats        = n_elem;
        lc.generation      = cap_gen;
        lc.n_ranks         = (uint32_t) n;
        lc.used_host_path  = false;
        lc.has_residual    = has_res;
        if (cap_m == AllReduceMode::P2pA2aDirect) {
            lc.algo = ExecutedAlgo::P2pDirect;
        } else if (cap_m == AllReduceMode::P2pA2aCopy) {
            lc.algo = ExecutedAlgo::P2pCopy;
        }
        return register_deferred_credit_locked(impl, true, cap_gen, lc, false);
    } catch (...) {
        peer_lease.release();
        (void) impl.abort_group_locked(true);
        throw;
    }
}

}  // namespace

DeferredCreditToken TpA2aCommunicator::all_reduce_deferred_credit(const std::vector<const float *> &rank_in,
                                                                  const std::vector<float *> &rank_out,
                                                                  size_t n_floats,
                                                                  const std::vector<const float *> &rank_residual) {
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    return all_reduce_submit_locked(*impl_, rank_in, rank_out, n_floats, rank_residual);
}

DeferredCreditToken TpA2aCommunicator::all_reduce_on_streams_deferred_credit(
    const std::vector<void *> &rank_streams,
    const std::vector<const float *> &rank_in,
    const std::vector<float *> &rank_out,
    size_t n_floats,
    const std::vector<const float *> &rank_residual) {
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    return all_reduce_on_streams_submit_locked(*impl_, rank_streams, rank_in, rank_out, n_floats, rank_residual);
}

void TpA2aCommunicator::commit_deferred_credit(const DeferredCreditToken &tok) {
    if (!impl_ || !tok.valid) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    commit_deferred_credit_locked(*impl_, tok);
}

void TpA2aCommunicator::abort_deferred_credit(const DeferredCreditToken &tok, bool *out_drained) {
    if (!impl_) {
        if (out_drained) *out_drained = true;
        return;
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    // R45: Validate owner_id, reset_epoch, and unique pending op_id BEFORE touching communicator state!
    // Reject invalid, cross-owner, duplicate, or post-reset tokens without aborting unrelated ops.
    if (!tok.valid || tok.owner_id != impl_->instance_id || tok.reset_epoch != impl_->reset_epoch || tok.op_id == 0u) {
        if (out_drained) *out_drained = false;
        throw std::invalid_argument(
            "TpA2aCommunicator::abort_deferred_credit: invalid, cross-owner, or post-reset deferred credit token");
    }
    auto it = std::find_if(impl_->pending_deferred_credits.begin(), impl_->pending_deferred_credits.end(),
                           [&](const Impl::PendingDeferredCredit & p) {
                               return p.op_id == tok.op_id && p.reset_epoch == impl_->reset_epoch;
                           });
    if (it == impl_->pending_deferred_credits.end()) {
        if (out_drained) *out_drained = false;
        throw std::invalid_argument(
            "TpA2aCommunicator::abort_deferred_credit: duplicate, already-committed, or unknown deferred credit token");
    }
    impl_->pending_deferred_credits.erase(it);
    const bool drained = impl_->abort_group_locked(true);
    if (out_drained) *out_drained = drained;
}

void TpA2aCommunicator::all_reduce(const std::vector<const float *> &rank_in,
                                   const std::vector<float *> &rank_out,
                                   size_t n_floats,
                                   const std::vector<const float *> &rank_residual) {
    // R45: Single lock covers submit + commit atomically (no concurrent reset_stats gap!).
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const DeferredCreditToken tok = all_reduce_submit_locked(*impl_, rank_in, rank_out, n_floats, rank_residual);
    commit_deferred_credit_locked(*impl_, tok);
}

template <class ImplT>
bool try_all_reduce_fast_1k_impl(ImplT & impl,
                                 void *const * rank_streams,
                                 const float *const * rank_in,
                                 float *const * rank_out,
                                 size_t n_floats,
                                 const float *const * rank_residual,
                                 bool fp32_wire,
                                 const char * where) {
    std::unique_lock<q4g_rw_mutex> slk(impl.submit_mu);
    if (impl.active_group_gen != 0u) return false;
    // R43: Propagate observed faults / quarantine immediately on fast path before any more enqueues!
    BarrierFaultInfo fi{};
    if (impl.poll_live_fault(&fi) || impl.quarantined.load(std::memory_order_acquire) ||
        impl.fault_latched.load(std::memory_order_acquire) ||
        impl.needs_refill_latched.load(std::memory_order_acquire) || impl.canary_unretired) {
        throw std::runtime_error(std::string("TpA2aCommunicator::") + where + ": communicator is faulted or quarantined");
    }
    const size_t max_fast_floats = fp32_wire ? kFast1kFp32MaxFloats : kFast1kMaxFloats;
    if (!impl.all_fault_ready || !impl.fast_1k_enabled || !rank_streams || !rank_in || !rank_out ||
        n_floats == 0u || n_floats > max_fast_floats || n_floats > impl.max_floats) {
        return false;
    }
    const int n = (int) impl.devices.size();
    // R39: Validate EVERY rank's input and output pointer on the host BEFORE changing sequence or launching ANY rank!
    for (int r = 0; r < n; ++r) {
        if (rank_in[r] == nullptr || rank_out[r] == nullptr) {
            {
                std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
                impl.last_call = LastCallInfo{};
            }
            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where + ": null rank_in or rank_out pointer");
        }
    }
    // R31: Reject capture on fast path until replay allocates a fresh generation (NEVER credit a skipped capturing stream!).
    // On CUDA, non-default streams carry their own context so cudaStreamIsCapturing requires no SetDevice.
    for (int r = 0; r < n; ++r) {
        q4g_stream_t cs = static_cast<q4g_stream_t>(rank_streams[r]);
#if !defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
        Q4G_CHECK(Q4G(SetDevice)(impl.devices[(size_t) r]));
#else
        if (reinterpret_cast<uintptr_t>(cs) <= 2u) {
            Q4G_CHECK(Q4G(SetDevice)(impl.devices[(size_t) r]));
        }
#endif
        if (q4g_tp_stream_is_capturing_checked(cs)) {
            return false;
        }
    }
    // R34: Amortize EventQuery retirement polling across every 4 calls (or near ring capacity) whenever an
    // immutable checkpoint is armed, eliminating redundant per-call SetDevice/EventQuery overhead while
    // preserving immediate retirement on sync_all() and flush_rank_accounting().
    bool   need_retire_poll = false;
    size_t pending_cnt      = 0u;
    {
        std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
        pending_cnt = impl.pending_fast_tail - impl.pending_fast_head;
        if (impl.fast_retire_cp_head < impl.fast_retire_cp_tail) {
            const bool near_cap = (pending_cnt >= ImplT::kMaxPendingRankOps - 32u);
            const bool periodic = ((impl.fast_seq & 3u) == 0u);
            need_retire_poll    = near_cap || periodic || impl.test_fail_retire_query_fatal;
        }
    }
    if (need_retire_poll) {
        try {
            impl.try_retire_completed_fast_ops_locked();
        } catch (...) {
            (void) impl.abort_group_locked(true);
            throw;
        }
        // R43: Re-check fault immediately after retirement poll so a newly observed fault blocks further enqueues!
        if (impl.poll_live_fault(&fi) || impl.quarantined.load(std::memory_order_acquire) ||
            impl.fault_latched.load(std::memory_order_acquire)) {
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where + ": fault observed prior to enqueue");
        }
        {
            std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
            pending_cnt = impl.pending_fast_tail - impl.pending_fast_head;
        }
    }
    if (pending_cnt >= ImplT::kMaxPendingRankOps) {
        throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                 ": pending accounting capacity exceeded; call sync_all()");
    }
    // B02: Acquire live peer admission lease before peer submission.
    q4g_peer_admission_lease peer_lease;
    if (impl.devices.size() > 1u) {
        peer_lease = q4g_peer_acquire_admission_lease(impl.mesh_ctx_gen);
        if (!peer_lease.ok()) {
            impl.quarantined.store(true, std::memory_order_release);
            impl.invalidate_all_graphs();
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                     ": peer context generation invalidated");
        }
    }
    const uint64_t next_seq       = impl.fast_seq + 1u;
    const int      bank           = (int) (next_seq & 1u);
    const bool     need_bank_wait = (n > 1) && impl.fast_bank_pending[bank];
    const int      cur_ev_set     = impl.fast_bank_active_set[bank];
    const int      next_ev_set    = cur_ev_set ^ 1;

    // Pre-fetch optional every-16th immutable retirement checkpoint event handles so recording folds
    // directly into the single per-rank SetDevice loop below with zero extra SetDevice passes.
    size_t      tail_after = 0u;
    size_t      cp_idx     = 0u;
    bool        want_cp    = false;
    q4g_event_t cp_evs[q4k_tp_max_ranks] = {};
    {
        std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
        tail_after = impl.pending_fast_tail + 1u;
        if ((tail_after & 15u) == 0u) {
            cp_idx = (tail_after >> 4) - 1u;
            if (cp_idx >= impl.fast_retire_cp_head &&
                (cp_idx - impl.fast_retire_cp_head) < ImplT::kMaxRetireCheckpoints) {
                for (int r = 0; r < n; ++r) {
                    cp_evs[r] = impl.fast_retire_cps[cp_idx % ImplT::kMaxRetireCheckpoints].ev[r];
                }
                want_cp = true;
            }
        }
    }

    for (int r = 0; r < n; ++r) {
        impl.record_touched_stream(r, static_cast<q4g_stream_t>(rank_streams[r]));
    }
    impl.fast_seq = next_seq;
#if defined(Q4_GPU_EMU)
    const bool has_2pc_test_hooks =
        (impl.test_2pc_pre_decide != nullptr) || (impl.test_2pc_post_vote != nullptr) ||
        (impl.test_2pc_pre_copy != nullptr);
    // In synchronous CPU-EMU, rank 0 executes before ranks 1..n-1 launch; mirror peer wire buffers,
    // arrival flags, and 2PC tokens for bank `bank` so all ranks run reduce & 2PC commit cleanly.
    if (n > 1) {
        const size_t csl = (size_t) (next_seq & (q4k_tp_2pc_slots - 1u));
        if (impl.fast_1k_host_mapped && impl.h_fast_host_mem[bank] != nullptr) {
            uint16_t * hbuf  = reinterpret_cast<uint16_t *>(impl.h_fast_host_mem[bank]);
            uint64_t * hflag = reinterpret_cast<uint64_t *>(impl.h_fast_host_mem[bank] + impl.fast_host_layout.off_flag);
            for (int sr = 0; sr < n; ++sr) {
                uint16_t * dst_raw = hbuf + (size_t) sr * kFast1kMaxFloats;
                if (fp32_wire) {
                    std::memcpy(dst_raw, rank_in[sr], n_floats * sizeof(float));
                } else {
                    for (size_t i = 0; i < n_floats; ++i) dst_raw[i] = q4::fp32_to_bf16(rank_in[sr][i]);
                }
                hflag[(size_t) sr * kFast1kFlagStrideU64] = next_seq;
            }
        } else {
            for (int sr = 0; sr < n; ++sr) {
                for (int dr = 0; dr < n; ++dr) {
                    uint16_t * dst_raw = impl.d_fast_buf[bank][(size_t) dr] + (size_t) sr * kFast1kMaxFloats;
                    if (fp32_wire) {
                        std::memcpy(dst_raw, rank_in[sr], n_floats * sizeof(float));
                    } else {
                        for (size_t i = 0; i < n_floats; ++i) dst_raw[i] = q4::fp32_to_bf16(rank_in[sr][i]);
                    }
                }
                for (int p = 0; p < n; ++p) impl.d_fast_flag[bank][(size_t) sr][p] = next_seq;
            }
        }
        if (impl.fast_1k_host_mapped_2pc && impl.h_fast_host_mem[bank] != nullptr) {
            uint64_t * hvotes =
                reinterpret_cast<uint64_t *>(impl.h_fast_host_mem[bank] + impl.fast_host_layout.off_votes);
            uint64_t * hcoord =
                reinterpret_cast<uint64_t *>(impl.h_fast_host_mem[bank] + impl.fast_host_layout.off_coord_dec);
            uint64_t * hacks =
                reinterpret_cast<uint64_t *>(impl.h_fast_host_mem[bank] + impl.fast_host_layout.off_acks);
            uint64_t * hpeer =
                reinterpret_cast<uint64_t *>(impl.h_fast_host_mem[bank] + impl.fast_host_layout.off_peer_dec);
            for (int sr = 0; sr < n; ++sr) {
                hpeer[(size_t) sr * (size_t) q4k_tp_2pc_slots + csl] = q4k_tp_2pc_commit_token(next_seq);
                hvotes[csl * (size_t) q4k_tp_max_ranks + (size_t) sr] = q4k_tp_2pc_ok_vote(next_seq);
                hacks[csl * (size_t) q4k_tp_max_ranks + (size_t) sr]  = next_seq;
            }
            hcoord[csl] = q4k_tp_2pc_commit_token(next_seq);
        } else {
            for (int sr = 0; sr < n; ++sr) {
                impl.d_fast_commit_decisions[bank][(size_t) sr][csl] = q4k_tp_2pc_commit_token(next_seq);
                impl.d_fast_commit_votes[bank][0][csl * (size_t) q4k_tp_max_ranks + (size_t) sr] =
                    q4k_tp_2pc_ok_vote(next_seq);
                if (!impl.d_fast_commit_acks[bank].empty() && impl.d_fast_commit_acks[bank][0] != nullptr) {
                    impl.d_fast_commit_acks[bank][0][csl * (size_t) q4k_tp_max_ranks + (size_t) sr] = next_seq;
                }
            }
            impl.d_fast_coord_decisions[bank][0][csl] = q4k_tp_2pc_commit_token(next_seq);
        }
    }
#endif
    void (*k_fused)(const q4a_tp_allreduce_1k_fused) =
        fp32_wire ? &q4g_tp_allreduce_1k_fp32_fused_entry<512> : &q4g_tp_allreduce_1k_fused_entry<512>;

    try {
        // Single per-rank SetDevice loop: bank wait (reading cur_ev_set) -> stream-switch order ->
        // fused 1-kernel reduce+2PC launch -> bank done EventRecord (writing next_ev_set) ->
        // optional every-16th retirement checkpoint EventRecord.
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl.devices[(size_t) r]));
            q4g_stream_t cs = static_cast<q4g_stream_t>(rank_streams[r]);

            // R31: Wait for prior consumers of bank `bank` BEFORE reusing stage/flag/vote/decision storage!
            if (need_bank_wait) {
                for (int p = 0; p < n; ++p) {
                    if (p == r && impl.has_fast_bank_done_stream[bank][cur_ev_set][r] &&
                        impl.fast_bank_done_stream[bank][cur_ev_set][r] == cs) {
                        continue;
                    }
                    if (impl.fast_bank_done_ev[bank][cur_ev_set][(size_t) p] != nullptr) {
                        Q4G_CHECK(Q4G(StreamWaitEvent)(cs, impl.fast_bank_done_ev[bank][cur_ev_set][(size_t) p], 0));
                    }
                }
            }

            impl.order_rank_stream_switch(r, cs, false);
            impl.maybe_fail_launch_rank(r);
            impl.gpu_launches.fetch_add(1u, std::memory_order_relaxed);

            // A04 / R31: Phase 1 writes to bank-isolated d_fast_stage[bank][r]; inline 2PC commit publishes
            // to rank_out[r] ONLY on authoritative atomic COMMIT!
            q4a_tp_allreduce_1k_fused af{};
            af.base.d_in           = rank_in[r];
            af.base.d_res          = rank_residual ? rank_residual[r] : nullptr;
            af.base.d_out          = impl.d_fast_stage[bank][(size_t) r];
            af.base.d_fault        = impl.d_fault[(size_t) r];
            af.base.d_fault_winner = impl.d_fault_winner[(size_t) r];
            af.base.timeout_ticks  = impl.fast_1k_timeout_ticks;
            af.base.seq            = next_seq;
            af.base.n              = (uint32_t) n_floats;
            af.base.my_rank        = r;
            af.base.n_ranks        = n;
            if (impl.fast_1k_host_mapped) {
                af.base.single_write_shared = 1u;
                af.base.local_flag_stride   = (uint32_t) kFast1kFlagStrideU64;
                af.base.local_flag          = impl.d_fast_host_flag[bank][(size_t) r];
                af.base.peer_flag[0]        = impl.d_fast_host_flag[bank][(size_t) r] + (size_t) r * kFast1kFlagStrideU64;
                af.base.peer_buf[0]         = impl.d_fast_host_buf[bank][(size_t) r] + (size_t) r * kFast1kMaxFloats;
                for (int p = 0; p < n; ++p) {
                    af.base.local_buf[p] = impl.d_fast_host_buf[bank][(size_t) r] + (size_t) p * kFast1kMaxFloats;
                }
            } else {
                af.base.single_write_shared = 0u;
                af.base.local_flag_stride   = 1u;
                af.base.local_flag          = impl.d_fast_flag[bank][(size_t) r];
                for (int p = 0; p < n; ++p) {
                    af.base.peer_buf[p]  = impl.d_fast_buf[bank][(size_t) p] + (size_t) r * kFast1kMaxFloats;
                    af.base.local_buf[p] = impl.d_fast_buf[bank][(size_t) r] + (size_t) p * kFast1kMaxFloats;
                    af.base.peer_flag[p] = impl.d_fast_flag[bank][(size_t) p] + r;
                }
            }

            af.commit_hdr.explicit_gen   = next_seq;
            af.commit_hdr.d_fault        = impl.d_fault[(size_t) r];
            af.commit_hdr.d_fault_winner = impl.d_fault_winner[(size_t) r];
            af.commit_hdr.timeout_ticks  = impl.fast_1k_timeout_ticks;
            af.commit_hdr.algo_id        = q4k_tp_algo_fast_1k;
            af.commit_hdr.non_atomic_2pc = impl.use_non_atomic_2pc ? 1u : 0u;
            af.commit_hdr.my_rank        = r;
            af.commit_hdr.n_ranks        = n;
            if (impl.fast_1k_host_mapped_2pc) {
                af.commit_hdr.coord_votes     = impl.d_fast_host_votes[bank][(size_t) r];
                af.commit_hdr.coord_decisions = impl.d_fast_host_coord_dec[bank][(size_t) r];
                af.commit_hdr.coord_acks      = impl.d_fast_host_acks[bank][(size_t) r];
                for (int p = 0; p < n; ++p) {
                    af.commit_hdr.peer_decisions[p] =
                        impl.d_fast_host_peer_dec[bank][(size_t) r] + (size_t) p * (size_t) q4k_tp_2pc_slots;
                }
            } else {
                af.commit_hdr.coord_votes     = impl.d_fast_commit_votes[bank][0];
                af.commit_hdr.coord_decisions = impl.d_fast_coord_decisions[bank][0];
                af.commit_hdr.coord_acks      = impl.d_fast_commit_acks[bank][0];
                for (int p = 0; p < n; ++p) {
                    af.commit_hdr.peer_decisions[p] = impl.d_fast_commit_decisions[bank][(size_t) p];
                }
            }
            af.d_final_dst = rank_out[r];

#if defined(Q4_GPU_EMU)
            if (has_2pc_test_hooks) {
                void (*k_split)(const q4a_tp_allreduce_1k) =
                    fp32_wire ? &q4g_tp_allreduce_1k_fp32_entry<512> : &q4g_tp_allreduce_1k_entry<512>;
                Q4_LAUNCH(k_split, dim3(1u, 1u, 1u), dim3(512u), q4k_tp_sync_lds_bytes, cs, af.base);
                Q4G_CHECK(Q4G(GetLastError)());
                q4a_tp_commit_stage_f32 ca{};
                ca.hdr                     = af.commit_hdr;
                ca.hdr.emu_pre_decide_hook = impl.test_2pc_pre_decide;
                ca.hdr.emu_post_vote_hook  = impl.test_2pc_post_vote;
                ca.hdr.emu_pre_copy_hook   = impl.test_2pc_pre_copy;
                ca.hdr.emu_hook_ud         = impl.test_2pc_hook_ud;
                ca.dst                     = rank_out[r];
                ca.stage_src               = impl.d_fast_stage[bank][(size_t) r];
                ca.n                       = (uint32_t) n_floats;
                launch_commit_stage_f32(cs, ca);
            } else {
                Q4_LAUNCH(k_fused, dim3(1u, 1u, 1u), dim3(512u), q4k_tp_sync_lds_bytes, cs, af);
                Q4G_CHECK(Q4G(GetLastError)());
            }
#else
            Q4_LAUNCH(k_fused, dim3(1u, 1u, 1u), dim3(512u), q4k_tp_sync_lds_bytes, cs, af);
            Q4G_CHECK(Q4G(GetLastError)());
#endif

            if (impl.fast_bank_done_ev[bank][next_ev_set][(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(EventRecord)(impl.fast_bank_done_ev[bank][next_ev_set][(size_t) r], cs));
                impl.fast_bank_done_stream[bank][next_ev_set][r]     = cs;
                impl.has_fast_bank_done_stream[bank][next_ev_set][r] = true;
            }
            if (want_cp && cp_evs[r] != nullptr) {
                Q4G_CHECK(Q4G(EventRecord)(cp_evs[r], cs));
            }
        }
        if (need_bank_wait) ++impl.fast_bank_waits;
        impl.fast_bank_active_set[bank] = next_ev_set;
        impl.fast_bank_pending[bank]    = true;
    } catch (...) {
        peer_lease.release();
        (void) impl.abort_group_locked(true);
        throw;
    }

    const uint64_t wb = fp32_wire
                            ? ((uint64_t) n * (uint64_t) n_floats * sizeof(float))
                            : ((uint64_t) n * (uint64_t) (n - 1) * (uint64_t) n_floats * sizeof(uint16_t));
    typename ImplT::PendingFastOp pf{};
    pf.n_floats     = n_floats;
    pf.wb           = wb;
    pf.generation   = impl.alloc_gen.load(std::memory_order_acquire);
    pf.wire_fmt     = fp32_wire ? WireFormat::Fp32 : WireFormat::Bf16;
    pf.has_residual = (rank_residual != nullptr);
    pf.bank         = bank;
    pf.ev_set       = next_ev_set;
    {
        std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
        impl.pending_fast_ops[impl.pending_fast_tail % ImplT::kMaxPendingRankOps] = pf;
        ++impl.pending_fast_tail;
        // R34: Publish immutable checkpoint only after every rank's EventRecord succeeded!
        if (want_cp && cp_idx >= impl.fast_retire_cp_head &&
            (cp_idx - impl.fast_retire_cp_head) < ImplT::kMaxRetireCheckpoints) {
            auto & cp     = impl.fast_retire_cps[cp_idx % ImplT::kMaxRetireCheckpoints];
            cp.generation = (impl.fast_retire_cp_gen_seq << 32) | (uint64_t) cp_idx;
            cp.op_end_idx = tail_after;
            cp.armed      = true;
            if (impl.fast_retire_cp_tail <= cp_idx) impl.fast_retire_cp_tail = cp_idx + 1u;
        }
    }
    return true;
}

bool TpA2aCommunicator::try_all_reduce_fast_1k(void *const *rank_streams,
                                               const float *const *rank_in,
                                               float *const *rank_out,
                                               size_t n_floats,
                                               const float *const *rank_residual) {
    if (!impl_) return false;
    return try_all_reduce_fast_1k_impl(*impl_, rank_streams, rank_in, rank_out, n_floats, rank_residual,
                                       /*fp32_wire=*/false, "try_all_reduce_fast_1k");
}

bool TpA2aCommunicator::try_all_reduce_fast_1k_fp32(void *const *rank_streams,
                                                    const float *const *rank_in,
                                                    float *const *rank_out,
                                                    size_t n_floats,
                                                    const float *const *rank_residual) {
    if (!impl_) return false;
    return try_all_reduce_fast_1k_impl(*impl_, rank_streams, rank_in, rank_out, n_floats, rank_residual,
                                       /*fp32_wire=*/true, "try_all_reduce_fast_1k_fp32");
}

bool TpA2aCommunicator::prefers_comm_streams(size_t n_floats, bool has_residual) const {
    if (!impl_) return true;
    q4g_shared_lock slk(impl_->submit_mu);
    if (impl_->active == AllReduceMode::HostSummerBf16) return true;
    if (impl_->should_use_multi_numa_host_summer(n_floats)) return true;
    if (impl_->should_use_p2p_rs_ag(n_floats, has_residual)) return true;
    return false;
}

void TpA2aCommunicator::all_reduce_on_streams(const std::vector<void *> &rank_streams,
                                              const std::vector<const float *> &rank_in,
                                              const std::vector<float *> &rank_out,
                                              size_t n_floats,
                                              const std::vector<const float *> &rank_residual) {
    // R45: Single lock covers submit + commit atomically.
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const DeferredCreditToken tok =
        all_reduce_on_streams_submit_locked(*impl_, rank_streams, rank_in, rank_out, n_floats, rank_residual);
    commit_deferred_credit_locked(*impl_, tok);
}

bool TpA2aCommunicator::supports_graph_barrier() const {
    if (!impl_) return false;
    q4g_shared_lock slk(impl_->submit_mu);
    return impl_->bar_ready && impl_->all_fault_ready && !impl_->quarantined.load(std::memory_order_acquire) &&
           !impl_->fault_latched.load(std::memory_order_acquire) && !impl_->canary_unretired;
}

size_t TpA2aCommunicator::graph_barrier_max_floats() const {
    if (!impl_) return 0u;
    q4g_shared_lock slk(impl_->submit_mu);
    return impl_->bar_ready ? impl_->bar_max_floats : 0u;
}

void TpA2aCommunicator::begin_capture_plan(uint32_t seq_stride) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::begin_capture_plan: null communicator");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    auto peer_lease = impl_->ensure_not_quarantined_and_lease("begin_capture_plan", false);
    if (seq_stride > 0x10000000u) {
        throw std::invalid_argument("TpA2aCommunicator::begin_capture_plan: seq_stride out of range");
    }
    if (impl_->active_cap_plan.active) {
        (void) impl_->freeze_active_capture_plan_locked(/*require_complete=*/true);
    }
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    impl_->last_aborted_cap_instance_id        = 0u;
    impl_->last_aborted_cap_rank_mask          = 0u;
    impl_->active_cap_plan.active              = true;
    impl_->active_cap_plan.capture_instance_id = impl_->next_capture_instance_id++;
    impl_->active_cap_plan.reserved_stride     = seq_stride;
    impl_->active_cap_plan.bound_ranks_mask    = 0u;
    impl_->active_cap_plan.ops.clear();
    for (int r = 0; r < q4k_tp_max_ranks; ++r) {
        impl_->active_cap_plan.rank_counts[r]     = 0u;
        impl_->active_cap_plan.last_seq_off[r]    = -1;
        impl_->active_cap_plan.rank_exec_ids[r]   = 0u;
        impl_->active_cap_plan.rank_dev_ids[r]    = -1;
        impl_->active_cap_plan.rank_cap_stream[r] = nullptr;
        impl_->active_cap_plan.rank_cap_uid[r]    = 0u;
        impl_->active_cap_plan.rank_cap_queue[r]  = -1;
        impl_->last_aborted_cap_uids[r]           = 0u;
        impl_->last_aborted_cap_queues[r]         = -1;
        impl_->last_aborted_cap_streams[r]        = nullptr;
    }
}

void TpA2aCommunicator::abort_capture_plan() {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    impl_->revoke_active_capture_attempt_locked();
}

void TpA2aCommunicator::abort_incomplete_capture_plan() {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    if (!impl_->active_cap_plan.active) return;
    const size_t   n        = impl_->devices.size();
    const uint32_t all_mask = (n >= 32u) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
    const size_t   expected = impl_->active_cap_plan.ops.size();
    bool           complete = (expected > 0u) && (impl_->active_cap_plan.bound_ranks_mask == all_mask);
    for (size_t r = 0u; r < n && complete; ++r) {
        if (impl_->active_cap_plan.rank_counts[r] != expected || impl_->active_cap_plan.rank_exec_ids[r] == 0u) {
            complete = false;
        }
    }
    if (!complete) {
        impl_->revoke_active_capture_attempt_locked();
    }
}

// A06 / B11 / R56: Bind a globally unique graph executable (rank, dev_id, exec_uid) to the active capture attempt,
// matching the exact capture identity (capture_uid, capture_queue, capture_stream) so an unrelated queue's
// graph_end can NEVER steal this rank's pending binding! Pre-reserves bound_execs & captured_plans BEFORE mutating
// active_cap_plan so any allocation failure leaves state cleanly untouched.
CaptureExecBindStatus TpA2aCommunicator::bind_captured_plan_exec(int rank, int dev_id, uint64_t exec_uid,
                                                                 uint64_t * out_plan_id,
                                                                 void * capture_stream,
                                                                 uint64_t capture_uid,
                                                                 int capture_queue) {
    if (out_plan_id) *out_plan_id = 0u;
    if (!impl_ || exec_uid == 0u) return CaptureExecBindStatus::NotParticipating;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const size_t n = impl_->devices.size();
    if (rank < 0 || (size_t) rank >= n || dev_id != impl_->devices[(size_t) rank]) {
        return CaptureExecBindStatus::NotParticipating;
    }
    const uint32_t     all_mask      = (n >= 32u) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
    const uint32_t     rbit          = (1u << (unsigned) rank);
    const q4g_stream_t q_stream      = reinterpret_cast<q4g_stream_t>(capture_stream);
    bool               should_freeze = false;
    CaptureExecBindStatus status     = CaptureExecBindStatus::NotParticipating;
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        const bool active_match =
            impl_->active_cap_plan.active && impl_->active_cap_plan.rank_counts[rank] > 0u &&
            impl_->active_cap_plan.rank_exec_ids[rank] == 0u &&
            Impl::capture_identity_matches(impl_->active_cap_plan.rank_cap_uid[rank],
                                           impl_->active_cap_plan.rank_cap_queue[rank],
                                           impl_->active_cap_plan.rank_cap_stream[rank],
                                           capture_uid, capture_queue, q_stream);
        const bool aborted_match =
            !active_match && impl_->last_aborted_cap_instance_id != 0u &&
            (impl_->last_aborted_cap_rank_mask & rbit) != 0u &&
            Impl::capture_identity_matches(impl_->last_aborted_cap_uids[rank],
                                           impl_->last_aborted_cap_queues[rank],
                                           impl_->last_aborted_cap_streams[rank],
                                           capture_uid, capture_queue, q_stream);
        if (active_match || aborted_match) {
            if (impl_->test_fail_bind_alloc) {
                impl_->test_fail_bind_alloc = false;
                throw std::bad_alloc();
            }
            // R56: Pre-reserve ALL vectors BEFORE mutating active_cap_plan or last_aborted_cap_rank_mask!
            impl_->bound_execs.reserve(impl_->bound_execs.size() + 1u);
            if (active_match) {
                impl_->captured_plans.reserve(impl_->captured_plans.size() + 1u);
            }
        }
        if (active_match) {
            impl_->active_cap_plan.rank_exec_ids[rank] = exec_uid;
            impl_->active_cap_plan.rank_dev_ids[rank]  = dev_id;
            impl_->active_cap_plan.bound_ranks_mask   |= rbit;

            Impl::BoundExecEntry be{};
            be.exec_uid            = exec_uid;
            be.capture_instance_id = impl_->active_cap_plan.capture_instance_id;
            be.plan_id             = 0u;
            be.alloc_gen           = impl_->alloc_gen.load(std::memory_order_acquire);
            be.rank                = rank;
            be.dev_id              = dev_id;
            be.state               = Impl::BoundExecEntry::State::Provisional;
            impl_->bound_execs.push_back(be);

            const size_t expected = impl_->active_cap_plan.ops.size();
            bool complete = (expected > 0u) && (impl_->active_cap_plan.bound_ranks_mask == all_mask);
            for (size_t r = 0u; r < n && complete; ++r) {
                if (impl_->active_cap_plan.rank_counts[r] != expected || impl_->active_cap_plan.rank_exec_ids[r] == 0u) {
                    complete = false;
                }
            }
            should_freeze = complete;
            status        = complete ? CaptureExecBindStatus::BoundComplete : CaptureExecBindStatus::BoundProvisional;
        } else if (aborted_match) {
            // A06: Rank finished graph_end AFTER its serial capture attempt was aborted/mismatched -> bind as Revoked!
            impl_->last_aborted_cap_rank_mask   &= ~rbit;
            impl_->last_aborted_cap_uids[rank]    = 0u;
            impl_->last_aborted_cap_queues[rank]  = -1;
            impl_->last_aborted_cap_streams[rank] = nullptr;
            Impl::BoundExecEntry be{};
            be.exec_uid            = exec_uid;
            be.capture_instance_id = impl_->last_aborted_cap_instance_id;
            be.plan_id             = 0u;
            be.alloc_gen           = impl_->alloc_gen.load(std::memory_order_acquire);
            be.rank                = rank;
            be.dev_id              = dev_id;
            be.state               = Impl::BoundExecEntry::State::Revoked;
            impl_->bound_execs.push_back(be);
            status = CaptureExecBindStatus::Revoked;
        }
    }
    if (should_freeze) {
        const uint64_t pid = impl_->freeze_active_capture_plan_locked(/*require_complete=*/false, 0u,
                                                                      /*drop_if_incomplete=*/false);
        if (out_plan_id) *out_plan_id = pid;
        if (pid == 0u) {
            return CaptureExecBindStatus::Revoked;
        }
    }
    return status;
}

// B11: Key destruction strictly by (dev_id, global exec_uid) so freeing an unrelated graph on another device
// can NEVER invalidate a live captured plan! Erases matching replay launches (never leaves tombstones).
void TpA2aCommunicator::notify_captured_plan_destroyed(int dev_id, uint64_t exec_uid) {
    if (!impl_ || exec_uid == 0u) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    const size_t n = impl_->devices.size();
    bool revoked_active = false;
    for (auto it = impl_->bound_execs.begin(); it != impl_->bound_execs.end();) {
        if (it->exec_uid == exec_uid && (dev_id < 0 || it->dev_id == dev_id)) {
            if (it->state == Impl::BoundExecEntry::State::Provisional) {
                revoked_active = true;
            }
            it = impl_->bound_execs.erase(it);
        } else {
            ++it;
        }
    }
    if (revoked_active) {
        impl_->revoke_active_capture_attempt_locked();
    }
    for (auto & p : impl_->captured_plans) {
        if (!p.valid || p.destroyed) continue;
        bool match = false;
        for (size_t r = 0u; r < n && !match; ++r) {
            if (p.rank_exec_ids[r] == exec_uid && (dev_id < 0 || p.rank_dev_ids[r] == dev_id)) {
                match = true;
            }
        }
        if (match) {
            p.destroyed             = true;
            p.launched_ranks_mask   = 0u;
            p.launched_step_epoch   = 0u;
            p.launched_scope_is_bar = false;
            for (auto & be : impl_->bound_execs) {
                if (be.plan_id == p.plan_id && be.state == Impl::BoundExecEntry::State::Complete) {
                    be.state = Impl::BoundExecEntry::State::Revoked;
                }
            }
            impl_->pending_replay_launches.erase(
                std::remove_if(impl_->pending_replay_launches.begin(), impl_->pending_replay_launches.end(),
                               [&](const Impl::PendingReplayLaunch & rl) {
                                   return rl.plan_id == p.plan_id || rl.exec_id == exec_uid;
                               }),
                impl_->pending_replay_launches.end());
            impl_->admitted_plan_launches.erase(
                std::remove_if(impl_->admitted_plan_launches.begin(), impl_->admitted_plan_launches.end(),
                               [&](const Impl::AdmittedPlanLaunch & al) {
                                   return al.plan_id == p.plan_id || al.exec_uid == exec_uid;
                               }),
                impl_->admitted_plan_launches.end());
            impl_->step_barrier_reservations.erase(
                std::remove_if(impl_->step_barrier_reservations.begin(), impl_->step_barrier_reservations.end(),
                               [&](const Impl::StepBarrierSlotReservation & sr) {
                                   return sr.plan_id == p.plan_id;
                               }),
                impl_->step_barrier_reservations.end());
            if (impl_->active_dev_sync_plan_group.plan_id == p.plan_id) {
                impl_->active_dev_sync_plan_group = {};
            }
        }
    }
}

// A06 / N05 / B11 / R33 / R55 / A05: Pre-launch admission gate invoked BEFORE native GraphLaunch submits ANY work!
//   - Verifies Complete binding, (owner, rank, dev_id, exec_uid, plan_id, alloc_gen), communicator health.
//   - R55: Reserves a SINGLE (plan_id, descriptor_sequence) per shared barrier offset (and active DeviceSync plan)
//     across ranks BEFORE launch; rejects any conflicting plan/offset on another rank before launch and cancels
//     the incomplete group!
//   - N05: When launch_stream is provided, rejects active capture, orders launch_stream after any prior setter/rank
//     stream via order_rank_stream_switch(), and registers launch_stream via record_touched_stream() BEFORE launch!
//   - A05: Pre-reserves admitted_plan_launches, step_barrier_reservations, AND pending_replay_launches BEFORE
//     mutating any state or returning a cookie so commit_admitted_plan_launch NEVER fails on allocation!
//   - B11: Assigns a strictly non-zero scope epoch (bar_step_epoch for barrier plans; dev_sync_replay_epoch for
//     stride-0 device-sync plans).
uint64_t TpA2aCommunicator::admit_captured_plan_launch_for_rank(int rank, int dev_id, uint64_t exec_uid,
                                                                void * launch_stream, bool has_launch_stream) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::admit_captured_plan_launch_for_rank: null communicator");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::admit_captured_plan_launch_for_rank: cannot launch while rank group lease is active");
    }
    auto peer_lease = impl_->ensure_not_quarantined_and_lease("admit_captured_plan_launch_for_rank", true);
    const size_t n  = impl_->devices.size();
    if (rank < 0 || (size_t) rank >= n || dev_id != impl_->devices[(size_t) rank] || exec_uid == 0u) {
        throw std::invalid_argument(
            "TpA2aCommunicator::admit_captured_plan_launch_for_rank: invalid rank, device, or exec_uid");
    }
    const uint32_t rbit    = (1u << (unsigned) rank);
    const uint64_t cur_gen = impl_->alloc_gen.load(std::memory_order_acquire);

    uint64_t matched_plan_id = 0u;
    bool     has_bar_op      = false;
    bool     has_dev_sync_op = false;
    bool     is_bar_plan     = false;
    int64_t  prev_off        = -1;
    int64_t  max_off         = -1;
    uint64_t op_epoch        = 0u;
    uint64_t ds_epoch        = 0u;
    bool     r55_conflict    = false;
    const char * r55_reason  = nullptr;

    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        const Impl::BoundExecEntry * matched_be = nullptr;
        for (const auto & be : impl_->bound_execs) {
            if (be.exec_uid == exec_uid && be.dev_id == dev_id && be.rank == rank) {
                matched_be = &be;
                break;
            }
        }
        if (matched_be == nullptr || matched_be->state != Impl::BoundExecEntry::State::Complete ||
            matched_be->alloc_gen != cur_gen || matched_be->plan_id == 0u) {
            throw std::runtime_error(
                "TpA2aCommunicator::admit_captured_plan_launch_for_rank: executable is provisional, revoked, "
                "stale, or unbound to a completed capture attempt");
        }
        Impl::CapturedPlan * matched_plan = nullptr;
        for (auto & p : impl_->captured_plans) {
            if (p.plan_id == matched_be->plan_id) {
                matched_plan = &p;
                break;
            }
        }
        if (matched_plan == nullptr || !matched_plan->valid || matched_plan->destroyed ||
            matched_plan->alloc_gen != cur_gen || matched_plan->rank_exec_ids[rank] != exec_uid ||
            matched_plan->rank_dev_ids[rank] != dev_id) {
            throw std::runtime_error(
                "TpA2aCommunicator::admit_captured_plan_launch_for_rank: bound captured plan is invalid or destroyed");
        }
        matched_plan_id = matched_plan->plan_id;

        int64_t min_off      = INT64_MAX;
        size_t  bar_op_count = 0u;
        for (const auto & op : matched_plan->ops) {
            if (op.kind == Impl::RankOpKind::GraphBarrier) {
                has_bar_op       = true;
                ++bar_op_count;
                const int64_t so = static_cast<int64_t>(op.seq_off);
                if (so < min_off) min_off = so;
                if (so > max_off) max_off = so;
            } else {
                has_dev_sync_op = true;
            }
        }
        if (impl_->dev_sync_replay_epoch == 0u) impl_->dev_sync_replay_epoch = 1u;
        ds_epoch    = impl_->dev_sync_replay_epoch;
        is_bar_plan = (matched_plan->stride > 0u || has_bar_op);
        if (is_bar_plan) {
            // N05 + R33: Verify open step AND this SPECIFIC selected plan's full stride/offset range BEFORE launch!
            if (!impl_->bar_step_open || impl_->bar_step_stride == 0u || impl_->bar_step_epoch == 0u) {
                throw std::runtime_error(
                    "TpA2aCommunicator::admit_captured_plan_launch_for_rank: barrier step is not open");
            }
            if (matched_plan->stride > impl_->bar_step_stride ||
                (has_bar_op && max_off >= static_cast<int64_t>(impl_->bar_step_stride))) {
                throw std::invalid_argument(
                    "TpA2aCommunicator::admit_captured_plan_launch_for_rank: selected plan stride/offset exceeds active step stride");
            }
            prev_off = impl_->bar_rank_last_seq_off[rank].load(std::memory_order_acquire);
            if (has_bar_op && min_off <= prev_off) {
                throw std::runtime_error(
                    "TpA2aCommunicator::admit_captured_plan_launch_for_rank: duplicate replay or conflicting offset reuse in active step");
            }
            op_epoch = impl_->bar_step_epoch;
        } else {
            // B11: Dedicated strictly non-zero DeviceSync completion scope epoch!
            op_epoch = ds_epoch;
        }

        if (matched_plan->launched_step_epoch != op_epoch || matched_plan->launched_scope_is_bar != is_bar_plan) {
            matched_plan->launched_ranks_mask   = 0u;
            matched_plan->launched_step_epoch   = op_epoch;
            matched_plan->launched_scope_is_bar = is_bar_plan;
        }
        if ((matched_plan->launched_ranks_mask & rbit) != 0u) {
            throw std::runtime_error(
                "TpA2aCommunicator::admit_captured_plan_launch_for_rank: duplicate rank replay launch within active scope epoch");
        }
        for (const auto & al : impl_->admitted_plan_launches) {
            if (al.plan_id == matched_plan->plan_id && al.rank == rank) {
                throw std::runtime_error(
                    "TpA2aCommunicator::admit_captured_plan_launch_for_rank: overlapping uncommitted replay launch on rank");
            }
        }

        // R55: Check shared per-offset barrier plan reservations across ALL ranks BEFORE allowing launch!
        if (has_bar_op) {
            for (const auto & op : matched_plan->ops) {
                if (op.kind != Impl::RankOpKind::GraphBarrier) continue;
                for (const auto & sr : impl_->step_barrier_reservations) {
                    if (sr.step_epoch == op_epoch && sr.seq_off == op.seq_off) {
                        if (sr.plan_id != matched_plan->plan_id || !Impl::rank_op_recs_match(sr.op, op)) {
                            // Another rank (or eager submission) already reserved this barrier offset with a
                            // DIFFERENT plan or descriptor sequence! Reject before launch & cancel incomplete group!
                            r55_conflict = true;
                            r55_reason   = "TpA2aCommunicator::admit_captured_plan_launch_for_rank: conflicting "
                                           "plan/descriptor sequence on shared barrier offset across ranks; "
                                           "incomplete group cancelled";
                            break;
                        }
                        if ((sr.admitted_ranks_mask & rbit) != 0u) {
                            throw std::runtime_error(
                                "TpA2aCommunicator::admit_captured_plan_launch_for_rank: rank already admitted at barrier offset");
                        }
                    }
                }
                if (r55_conflict) break;
            }
        }
        // R55: DeviceSync ops (including inside mixed plans) share d_sync_seq across ranks; reject ANY conflicting
        // plan on ANY rank while an active DeviceSync plan group is incomplete!
        if (!r55_conflict && (has_dev_sync_op || !has_bar_op)) {
            const auto & dsg = impl_->active_dev_sync_plan_group;
            if (dsg.plan_id != 0u && dsg.scope_epoch == ds_epoch && dsg.plan_id != matched_plan->plan_id &&
                (dsg.admitted_ranks_mask != 0u || dsg.committed_ranks_mask != 0u)) {
                r55_conflict = true;
                r55_reason   = "TpA2aCommunicator::admit_captured_plan_launch_for_rank: conflicting "
                               "device-sync plan across ranks in active scope; incomplete group cancelled";
            }
        }

        if (!r55_conflict) {
            // A05: Pre-reserve ALL storage (admission + shared reservations + completed replay tokens)
            // BEFORE performing stream ordering or mutating ANY state!
            if (impl_->test_fail_replay_admit_reserve) {
                impl_->test_fail_replay_admit_reserve = false;
                throw std::bad_alloc();
            }
            impl_->admitted_plan_launches.reserve(impl_->admitted_plan_launches.size() + 1u);
            if (bar_op_count > 0u) {
                impl_->step_barrier_reservations.reserve(impl_->step_barrier_reservations.size() + bar_op_count);
            }
            impl_->pending_replay_launches.reserve(
                impl_->pending_replay_launches.size() + impl_->admitted_plan_launches.size() + 1u);
        }
    }

    if (r55_conflict) {
        peer_lease.release();
        (void) impl_->abort_group_locked(true);
        throw std::runtime_error(r55_reason);
    }

    // N05 / R54: Order & register the actual launch stream BEFORE native GraphLaunch runs so replay can NEVER
    // race the compute-queue sequence setter or miss communicator waits on sync_all()/flush_rank_accounting()!
    if (has_launch_stream) {
        q4g_stream_t ls = reinterpret_cast<q4g_stream_t>(launch_stream);
        bool         ls_capturing = false;
        try {
#if defined(Q4_GPU_EMU)
            std::lock_guard<std::mutex> emu_lk(impl_->emu_rt_mu);
#endif
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) rank]));
            ls_capturing = impl_->stream_is_capturing_checked(ls);
        } catch (...) {
            peer_lease.release();
            (void) impl_->abort_group_locked(true);
            throw;
        }
        if (ls_capturing) {
            throw std::runtime_error(
                "TpA2aCommunicator::admit_captured_plan_launch_for_rank: nested TP graph launch into active capture rejected");
        }
        impl_->record_touched_stream(rank, ls);
        try {
#if defined(Q4_GPU_EMU)
            std::lock_guard<std::mutex> emu_lk(impl_->emu_rt_mu);
#endif
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) rank]));
            impl_->order_rank_stream_switch(rank, ls, /*is_cap=*/false);
        } catch (...) {
            peer_lease.release();
            (void) impl_->abort_group_locked(true);
            throw;
        }
    }

    // All fallible checks, stream handoffs, and vector pre-reservations succeeded -> commit admission noexcept!
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    Impl::CapturedPlan * matched_plan = nullptr;
    for (auto & p : impl_->captured_plans) {
        if (p.plan_id == matched_plan_id) {
            matched_plan = &p;
            break;
        }
    }
    if (matched_plan == nullptr || !matched_plan->valid || matched_plan->destroyed) {
        throw std::runtime_error("TpA2aCommunicator::admit_captured_plan_launch_for_rank: plan invalidated");
    }
    if (has_bar_op) {
        impl_->bar_rank_last_seq_off[rank].store(max_off, std::memory_order_release);
        for (const auto & op : matched_plan->ops) {
            if (op.kind != Impl::RankOpKind::GraphBarrier) continue;
            Impl::StepBarrierSlotReservation * found = nullptr;
            for (auto & sr : impl_->step_barrier_reservations) {
                if (sr.step_epoch == op_epoch && sr.seq_off == op.seq_off) {
                    found = &sr;
                    break;
                }
            }
            if (found != nullptr) {
                found->admitted_ranks_mask |= rbit;
            } else {
                Impl::StepBarrierSlotReservation sr{};
                sr.step_epoch          = op_epoch;
                sr.seq_off             = op.seq_off;
                sr.plan_id             = matched_plan->plan_id;
                sr.op                  = op;
                sr.admitted_ranks_mask = rbit;
                impl_->step_barrier_reservations.push_back(sr);
            }
        }
    }
    if (has_dev_sync_op || !has_bar_op) {
        auto & dsg = impl_->active_dev_sync_plan_group;
        if (dsg.plan_id != matched_plan->plan_id || dsg.scope_epoch != ds_epoch) {
            dsg.scope_epoch          = ds_epoch;
            dsg.plan_id              = matched_plan->plan_id;
            dsg.admitted_ranks_mask  = rbit;
            dsg.committed_ranks_mask = 0u;
        } else {
            dsg.admitted_ranks_mask |= rbit;
        }
    }
    Impl::AdmittedPlanLaunch al{};
    al.cookie       = impl_->next_admit_cookie++;
    al.plan_id      = matched_plan->plan_id;
    al.exec_uid     = exec_uid;
    al.step_epoch   = op_epoch;
    al.ds_epoch     = ds_epoch;
    al.rank         = rank;
    al.dev_id       = dev_id;
    al.prev_off     = prev_off;
    al.new_off      = max_off;
    al.has_bar      = has_bar_op;
    al.has_dev_sync = (has_dev_sync_op || !has_bar_op);
    al.is_barrier   = is_bar_plan;
    impl_->admitted_plan_launches.push_back(al);
    return al.cookie;
}

// R53: Roll back an unlaunched pre-launch admission BEFORE native GraphLaunch if a sibling communicator
// in a multi-communicator graph fails pre-launch validation.
void TpA2aCommunicator::cancel_admitted_plan_launch_before_exec(uint64_t admit_cookie) {
    if (!impl_ || admit_cookie == 0u) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    auto it = std::find_if(impl_->admitted_plan_launches.begin(), impl_->admitted_plan_launches.end(),
                           [&](const Impl::AdmittedPlanLaunch & a) { return a.cookie == admit_cookie; });
    if (it == impl_->admitted_plan_launches.end()) return;
    const Impl::AdmittedPlanLaunch al = *it;
    impl_->admitted_plan_launches.erase(it);
    const uint32_t rbit = (al.rank >= 0 && al.rank < q4k_tp_max_ranks) ? (1u << (unsigned) al.rank) : 0u;
    if (al.has_bar && al.rank >= 0 && al.rank < q4k_tp_max_ranks) {
        if (impl_->bar_rank_last_seq_off[al.rank].load(std::memory_order_acquire) == al.new_off) {
            impl_->bar_rank_last_seq_off[al.rank].store(al.prev_off, std::memory_order_release);
        }
        for (auto sit = impl_->step_barrier_reservations.begin(); sit != impl_->step_barrier_reservations.end();) {
            if (sit->step_epoch == al.step_epoch && sit->plan_id == al.plan_id) {
                sit->admitted_ranks_mask &= ~rbit;
                if (sit->admitted_ranks_mask == 0u && sit->committed_ranks_mask == 0u) {
                    sit = impl_->step_barrier_reservations.erase(sit);
                    continue;
                }
            }
            ++sit;
        }
    }
    if (al.has_dev_sync) {
        auto & dsg = impl_->active_dev_sync_plan_group;
        if (dsg.plan_id == al.plan_id && dsg.scope_epoch == al.ds_epoch) {
            dsg.admitted_ranks_mask &= ~rbit;
            if (dsg.admitted_ranks_mask == 0u && dsg.committed_ranks_mask == 0u) {
                dsg = {};
            }
        }
    }
}

// B11 / A05 / R55: Commit a verified pre-admitted native GraphLaunch; pending_replay_launches capacity was
// pre-reserved in admit_captured_plan_launch_for_rank() so pushing the completed token cannot throw std::bad_alloc.
// If commit fails for ANY reason after native launch, triggers full abort_group_locked() so streams drain or
// endpoints are retained unsafe!
uint64_t TpA2aCommunicator::commit_admitted_plan_launch(uint64_t admit_cookie) {
    if (!impl_ || admit_cookie == 0u) {
        throw std::invalid_argument("TpA2aCommunicator::commit_admitted_plan_launch: invalid admit_cookie");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const size_t   n        = impl_->devices.size();
    const uint32_t all_mask = (n >= 32u) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
    const uint64_t cur_gen  = impl_->alloc_gen.load(std::memory_order_acquire);
    bool           need_abort = false;
    const char *   err_msg    = nullptr;
    uint64_t       out_token  = 0u;
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        auto it = std::find_if(impl_->admitted_plan_launches.begin(), impl_->admitted_plan_launches.end(),
                               [&](const Impl::AdmittedPlanLaunch & a) { return a.cookie == admit_cookie; });
        if (it == impl_->admitted_plan_launches.end()) {
            throw std::invalid_argument("TpA2aCommunicator::commit_admitted_plan_launch: unknown or aborted admit_cookie");
        }
        if (impl_->test_fail_replay_commit) {
            impl_->test_fail_replay_commit = false;
            need_abort = true;
            err_msg    = "TpA2aCommunicator::commit_admitted_plan_launch: injected post-launch commit failure";
        } else if (impl_->quarantined.load(std::memory_order_acquire) ||
                   impl_->fault_latched.load(std::memory_order_acquire)) {
            need_abort = true;
            err_msg    = "TpA2aCommunicator::commit_admitted_plan_launch: communicator is quarantined";
        } else {
            const Impl::AdmittedPlanLaunch al = *it;
            Impl::CapturedPlan * plan = nullptr;
            for (auto & p : impl_->captured_plans) {
                if (p.plan_id == al.plan_id) {
                    plan = &p;
                    break;
                }
            }
            const bool epoch_ok = al.is_barrier
                                      ? (impl_->bar_step_open && al.step_epoch != 0u && al.step_epoch == impl_->bar_step_epoch)
                                      : (al.step_epoch != 0u && al.step_epoch == impl_->dev_sync_replay_epoch);
            if (plan == nullptr || !plan->valid || plan->destroyed || plan->alloc_gen != cur_gen || !epoch_ok) {
                need_abort = true;
                err_msg    = "TpA2aCommunicator::commit_admitted_plan_launch: plan or scope epoch no longer valid";
            } else {
                // Capacity was pre-reserved at admit; guard defensively anyway before mutating state!
                if (impl_->pending_replay_launches.size() == impl_->pending_replay_launches.capacity()) {
                    try {
                        impl_->pending_replay_launches.reserve(impl_->pending_replay_launches.size() + 1u);
                    } catch (...) {
                        need_abort = true;
                        err_msg    = "TpA2aCommunicator::commit_admitted_plan_launch: replay token storage reserve failed";
                    }
                }
                if (!need_abort) {
                    impl_->admitted_plan_launches.erase(it);
                    const uint32_t rbit = (1u << (unsigned) al.rank);
                    if (al.has_bar) {
                        for (auto & sr : impl_->step_barrier_reservations) {
                            if (sr.step_epoch == al.step_epoch && sr.plan_id == al.plan_id) {
                                sr.committed_ranks_mask |= rbit;
                            }
                        }
                    }
                    if (al.has_dev_sync) {
                        auto & dsg = impl_->active_dev_sync_plan_group;
                        if (dsg.plan_id == al.plan_id && dsg.scope_epoch == al.ds_epoch) {
                            dsg.committed_ranks_mask |= rbit;
                            if (dsg.committed_ranks_mask == all_mask) {
                                dsg = {};
                            }
                        }
                    }
                    if (plan->launched_step_epoch != al.step_epoch || plan->launched_scope_is_bar != al.is_barrier) {
                        plan->launched_ranks_mask   = 0u;
                        plan->launched_step_epoch   = al.step_epoch;
                        plan->launched_scope_is_bar = al.is_barrier;
                    }
                    plan->launched_ranks_mask |= rbit;
                    if (plan->launched_ranks_mask == all_mask) {
                        plan->launched_ranks_mask = 0u;
                        Impl::PendingReplayLaunch rl{};
                        rl.token      = impl_->next_replay_launch_token++;
                        rl.plan_id    = plan->plan_id;
                        rl.exec_id    = al.exec_uid;
                        rl.step_epoch = al.step_epoch;
                        rl.is_barrier = al.is_barrier;
                        rl.consumed   = false;
                        impl_->pending_replay_launches.push_back(rl);
                        out_token = rl.token;
                    }
                }
            }
        }
    }
    if (need_abort) {
        (void) impl_->abort_group_locked(true);
        throw std::runtime_error(err_msg ? err_msg : "TpA2aCommunicator::commit_admitted_plan_launch: commit failed");
    }
    return out_token;
}

void TpA2aCommunicator::abort_admitted_plan_launch(uint64_t admit_cookie) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        if (admit_cookie != 0u) {
            impl_->admitted_plan_launches.erase(
                std::remove_if(impl_->admitted_plan_launches.begin(), impl_->admitted_plan_launches.end(),
                               [&](const Impl::AdmittedPlanLaunch & a) { return a.cookie == admit_cookie; }),
                impl_->admitted_plan_launches.end());
        }
    }
    (void) impl_->abort_group_locked(true);
}

uint64_t TpA2aCommunicator::begin_rank_group(bool is_capture) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::begin_rank_group: null communicator");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    auto peer_lease = impl_->ensure_not_quarantined_and_lease("begin_rank_group", false);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error("TpA2aCommunicator::begin_rank_group: another rank group lease is already active");
    }
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    std::memset(impl_->staged_present, 0, sizeof(impl_->staged_present));
    impl_->staged_arrived            = 0;
    impl_->active_group_is_capture   = is_capture;
    impl_->active_group_emitted_work = false;
    impl_->active_group_owner_tid    = std::this_thread::get_id();
    impl_->active_group_gen          = impl_->next_group_gen++;
    return impl_->active_group_gen;
}

void TpA2aCommunicator::end_rank_group(uint64_t group_gen) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::end_rank_group: null communicator");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (group_gen == 0u || impl_->active_group_gen != group_gen) {
        throw std::invalid_argument("TpA2aCommunicator::end_rank_group: stale or mismatched group generation");
    }
    // B05: Enforce owning driver thread on EVERY group transition!
    if (std::this_thread::get_id() != impl_->active_group_owner_tid) {
        throw std::runtime_error("TpA2aCommunicator::end_rank_group: staged rank group must be ended by its owning thread");
    }
    bool incomplete = false;
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        incomplete = (impl_->staged_arrived != 0);
        std::memset(impl_->staged_present, 0, sizeof(impl_->staged_present));
        impl_->staged_arrived            = 0;
        impl_->active_group_emitted_work = false;
        impl_->active_group_gen          = 0u;
    }
    if (incomplete) {
        (void) impl_->abort_group_locked(true);
        throw std::runtime_error("TpA2aCommunicator::end_rank_group: incomplete staged rank group");
    }
}

void TpA2aCommunicator::abort_rank_group(uint64_t group_gen) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    // B05: Reject 0 or stale/mismatched group_gen, enforce owning driver thread, AND abort already-emitted work!
    if (group_gen == 0u || impl_->active_group_gen != group_gen) {
        throw std::invalid_argument("TpA2aCommunicator::abort_rank_group: invalid, zero, or mismatched group generation");
    }
    if (std::this_thread::get_id() != impl_->active_group_owner_tid) {
        throw std::runtime_error("TpA2aCommunicator::abort_rank_group: staged rank group must be aborted by its owning thread");
    }
    bool had_emitted = false;
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        had_emitted = impl_->active_group_emitted_work || (impl_->staged_arrived > 0);
        std::memset(impl_->staged_present, 0, sizeof(impl_->staged_present));
        impl_->staged_arrived            = 0;
        impl_->active_group_emitted_work = false;
        impl_->active_group_gen          = 0u;
        if (impl_->active_group_is_capture && impl_->active_cap_plan.active) {
            impl_->revoke_active_capture_attempt_locked();
        }
    }
    if (had_emitted) {
        (void) impl_->abort_group_locked(true);
    }
}

void TpA2aCommunicator::abort_and_quarantine(bool *out_drained) {
    if (!impl_) {
        if (out_drained) *out_drained = true;
        return;
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const bool drained = impl_->abort_group_locked(true);
    if (out_drained) *out_drained = drained;
}

// R36 / R43: Zero-allocation teardown drain for ~q4g_backend (no std::vector / std::string allocations).
bool TpA2aCommunicator::teardown_drain_noalloc() noexcept {
    if (!impl_) return true;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    {
        std::lock_guard<std::mutex> flk(impl_->fault_mu);
        impl_->wake_preflight_abort_under_fault_mu(Impl::PreflightErrCode::Aborted);
    }
    return impl_->retire_all_streams_best_effort();
}

bool TpA2aCommunicator::needs_input_refill() const {
    if (!impl_) return false;
    return impl_->needs_refill_latched.load(std::memory_order_acquire);
}

void TpA2aCommunicator::graph_barrier_begin_step(const std::vector<void *> &rank_streams, uint32_t seq_stride) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::graph_barrier_begin_step: null communicator");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::graph_barrier_begin_step: cannot interpose while rank group lease is active");
    }
    if (!impl_->bar_ready || !impl_->all_fault_ready) {
        { std::lock_guard<std::mutex> alk(impl_->rank_agree_mu); impl_->last_call = LastCallInfo{}; }
        throw std::runtime_error("TpA2aCommunicator::graph_barrier_begin_step: barrier AR not ready");
    }
    auto peer_lease = impl_->ensure_not_quarantined_and_lease("graph_barrier_begin_step");
    // N05: Reject overlapping step before prior step has been flushed/synced!
    if (impl_->bar_step_open) {
        { std::lock_guard<std::mutex> alk(impl_->rank_agree_mu); impl_->last_call = LastCallInfo{}; }
        throw std::runtime_error(
            "TpA2aCommunicator::graph_barrier_begin_step: overlapping step while prior step is still open; "
            "call flush_rank_accounting() or sync_all() first");
    }
    // R33: Freeze any completed cold capture plan (dropping incomplete ones) BEFORE validating stride & live setter!
    uint64_t just_frozen_pid = 0u;
    if (impl_->active_cap_plan.active) {
        just_frozen_pid = impl_->freeze_active_capture_plan_locked(/*require_complete=*/false, 0u,
                                                                   /*drop_if_incomplete=*/true);
    }
    // N05: Reject zero stride or wrap-around exhaustion before issuing any sequence update.
    if (seq_stride == 0u || seq_stride > 0x10000000u) {
        { std::lock_guard<std::mutex> alk(impl_->rank_agree_mu); impl_->last_call = LastCallInfo{}; }
        throw std::invalid_argument(
            "TpA2aCommunicator::graph_barrier_begin_step: seq_stride must be in [1, 0x10000000]");
    }
    // R33: Check frozen captured barrier plan stride BEFORE emitting any live sequence setter!
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        const uint64_t cur_gen = impl_->alloc_gen.load(std::memory_order_acquire);
        uint32_t       just_frozen_stride = 0u;
        uint32_t       min_live_stride    = UINT32_MAX;
        bool           has_live_bar_plan  = false;
        for (const auto & p : impl_->captured_plans) {
            if (!p.valid || p.destroyed || p.alloc_gen != cur_gen || p.stride == 0u) continue;
            has_live_bar_plan = true;
            if (p.stride < min_live_stride) min_live_stride = p.stride;
            if (just_frozen_pid != 0u && p.plan_id == just_frozen_pid) just_frozen_stride = p.stride;
        }
        if (just_frozen_stride > 0u && seq_stride < just_frozen_stride) {
            throw std::invalid_argument(
                "TpA2aCommunicator::graph_barrier_begin_step: seq_stride smaller than frozen captured plan stride");
        }
        if (has_live_bar_plan && seq_stride < min_live_stride) {
            throw std::invalid_argument(
                "TpA2aCommunicator::graph_barrier_begin_step: seq_stride smaller than live captured barrier plan stride");
        }
    }
    if (impl_->bar_host_seq > 0x70000000u) {
        impl_->quarantined.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> alk(impl_->rank_agree_mu); impl_->last_call = LastCallInfo{}; }
        throw std::runtime_error(
            "TpA2aCommunicator::graph_barrier_begin_step: sequence space exhausted; call clear_fault_and_reset()");
    }
    const int n = (int) impl_->devices.size();
    if ((int) rank_streams.size() != n) {
        { std::lock_guard<std::mutex> alk(impl_->rank_agree_mu); impl_->last_call = LastCallInfo{}; }
        throw std::invalid_argument("TpA2aCommunicator::graph_barrier_begin_step: rank_streams size mismatch");
    }
    // R33 / N05 / A05: Live sequence setter MUST stay outside capture; check inside abort guard!
    try {
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
            q4g_stream_t st = reinterpret_cast<q4g_stream_t>(rank_streams[(size_t) r]);
            if (impl_->stream_is_capturing_checked(st)) {
                throw std::runtime_error(
                    "TpA2aCommunicator::graph_barrier_begin_step: cannot update live sequence on a capturing stream");
            }
        }
    } catch (...) {
        peer_lease.release();
        (void) impl_->abort_group_locked(true);
        throw;
    }
    const uint32_t base_seq = impl_->bar_host_seq;
    for (int r = 0; r < n; ++r) {
        impl_->record_touched_stream(r, reinterpret_cast<q4g_stream_t>(rank_streams[(size_t) r]));
    }
    try {
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
            q4g_stream_t st = reinterpret_cast<q4g_stream_t>(rank_streams[(size_t) r]);
            // N05: Fence prior commit stream -> sequence setter AND publish stream history ONLY after waits succeed!
            impl_->order_rank_stream_switch(r, st, false);
            impl_->maybe_fail_launch_rank(r);
            uint32_t * df = impl_->d_fault[(size_t) r];
            Q4_LAUNCH((&q4g_tp_set_seq_entry), dim3(1u, 1u, 1u), dim3(64u), 0, st, impl_->d_bar_seq[(size_t) r],
                      base_seq, df);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    } catch (...) {
        // N05: Abort cleanly even on the first failure (including stream-switch wait failure before launch 0)!
        peer_lease.release();
        (void) impl_->abort_group_locked(true);
        throw;
    }
    // B11 / R55: Expire any prior unclaimed replay tokens, reservations, and partial masks on new step boundary!
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        impl_->expire_replay_scope_locked();
    }
    impl_->bar_step_stride = seq_stride;
    impl_->bar_step_open   = true;
    ++impl_->bar_step_epoch;
    for (int r = 0; r < n; ++r) {
        impl_->bar_rank_last_seq_off[r].store(-1, std::memory_order_release);
    }
    impl_->bar_host_seq += seq_stride;
}

namespace {

// Shared helper for all three per-rank submission entry points (GraphBarrier, DeviceSync, DeviceSyncHC).
// Enforces B05 early group_gen/owner validation, B02 non-deadlocking lease, R33 cold capture plan, A06 capture
// identity + full preflight & staged/serial revocation, R34 event-before-tail checkpointing, R35 atomic count,
// R43 single fault_mu emission ordering point + hold-on-catch + DAG lock order, R44 descriptor construction
// AFTER submit_mu, R55 eager-vs-plan reservation check, and A05 drain_unresolved before unlock!
template <class ImplT>
void submit_rank_op_common(ImplT & impl, typename ImplT::LiveRankLaunchSpec sp, uint64_t group_gen,
                           const char * where) {
    q4g_shared_lock slk(impl.submit_mu);

    // B05: Validate staged group generation and owning driver thread FIRST, BEFORE calling SetDevice,
    // StreamIsCapturing, polling faults, or mutating/revoking active group or capture attempt state!
    const uint64_t active_gg = impl.active_group_gen;
    if (active_gg != 0u) {
        if (group_gen != active_gg) {
            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                        ": missing or stale group_gen for active staged rank group");
        }
        if (std::this_thread::get_id() != impl.active_group_owner_tid) {
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                     ": staged rank group must be driven by its owning thread");
        }
    } else if (group_gen != 0u) {
        throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                    ": stale group_gen passed with no active staged rank group");
    }

    // R43 / A05: Exclusive abort phase invoked AFTER fault_mu closure + drain_pending_count increment have
    // already been published and shared submit_mu is ready to drop.
    auto run_exclusive_abort_after_closure = [&](q4g_stream_t skip_capturing_stream = nullptr) noexcept {
        slk.unlock();
        if (impl.test_delay_exclusive_abort_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(impl.test_delay_exclusive_abort_ms));
        }
        std::unique_lock<q4g_rw_mutex> ulk(impl.submit_mu);
        const bool     drained = impl.abort_group_locked(true, true, skip_capturing_stream);
        const uint32_t rem     = impl.drain_pending_count.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
        if (drained && rem == 0u) {
            bool any_unsafe = false;
            for (size_t i = 0u; i < impl.devices.size(); ++i) {
                if (impl.drain_unsafe_rank_flag[i].load(std::memory_order_acquire) != 0u) {
                    any_unsafe = true;
                    break;
                }
            }
            if (!any_unsafe) {
                impl.drain_unresolved.store(false, std::memory_order_release);
            }
        }
    };

    // A05 / R43: Publish unresolved-drain state + quarantine + abort_seq under fault_mu BEFORE dropping
    // shared submit_mu or waking peers so ANY concurrently unwinding sibling immediately observes
    // drain_unsafe_any() == true and retains endpoint owners!
    auto close_and_abort_from_shared = [&](bool already_counted_pending = false,
                                           q4g_stream_t skip_capturing_stream = nullptr) noexcept {
        impl.drain_unresolved.store(true, std::memory_order_release);
        if (!already_counted_pending) {
            impl.drain_pending_count.fetch_add(1u, std::memory_order_acq_rel);
        }
        {
            std::lock_guard<std::mutex> flk(impl.fault_mu);
            impl.quarantined.store(true, std::memory_order_release);
            impl.wake_preflight_abort_under_fault_mu(ImplT::PreflightErrCode::Aborted);
        }
        run_exclusive_abort_after_closure(skip_capturing_stream);
    };

    // R44: Construct generation and algorithm metadata strictly AFTER acquiring submit_mu!
    sp.rec.generation = impl.alloc_gen.load(std::memory_order_acquire);
    if (sp.rec.kind != ImplT::RankOpKind::GraphBarrier) {
        const bool use_hier = impl.hier_enabled && ((sp.n_floats & 7u) == 0u) && q4g_tp_hier_sync_enabled();
        sp.rec.is_hier      = use_hier;
        sp.rec.algo         = use_hier ? ExecutedAlgo::P2pDeviceSyncHier : ExecutedAlgo::P2pDeviceSync;
    }

    if (impl.poll_live_fault(nullptr) || impl.quarantined.load(std::memory_order_acquire) ||
        impl.fault_latched.load(std::memory_order_acquire) || impl.needs_refill_latched.load(std::memory_order_acquire) ||
        impl.canary_unretired || impl.host_pool.is_poisoned() || impl.rank_pool.is_poisoned()) {
        impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::Quarantined);
        throw std::runtime_error(std::string("TpA2aCommunicator::") + where + ": communicator is quarantined");
    }
    const int  n                 = (int) impl.devices.size();
    const bool uncoord_live_base = (active_gg == 0u && n > 1 && !impl.test_emu_single_rank_launch);
    // B02 / R43: Check peer generation BEFORE preflight; serialize quarantine + abort_seq under fault_mu!
    if (n > 1 && impl.active != AllReduceMode::HostSummerBf16 &&
        q4g_peer_context_generation() != impl.mesh_ctx_gen) {
        {
            std::lock_guard<std::mutex> flk(impl.fault_mu);
            impl.quarantined.store(true, std::memory_order_release);
            impl.wake_preflight_abort_under_fault_mu(ImplT::PreflightErrCode::PeerInvalidated);
        }
        throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                 ": peer context generation invalidated");
    }
    const int r = sp.rank;
    if (r < 0 || r >= n) {
        impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live_base);
        throw std::out_of_range(std::string("TpA2aCommunicator::") + where + ": rank out of range");
    }

    // A05 / R33: Check capture status INSIDE the abort guard BEFORE live bar_step_open/stride validation!
    bool is_cap = false;
    try {
#if defined(Q4_GPU_EMU)
        std::lock_guard<std::mutex> emu_lk(impl.emu_rt_mu);
#endif
        Q4G_CHECK(Q4G(SetDevice)(impl.devices[(size_t) r]));
        is_cap = impl.stream_is_capturing_checked(sp.stream);
    } catch (...) {
        close_and_abort_from_shared();
        throw;
    }

    // B05: Validate capture mode match for active staged group BEFORE touching capture attempt state!
    if (active_gg != 0u && is_cap != impl.active_group_is_capture) {
        throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                    ": capture state does not match active staged rank group mode");
    }

    // A06: Uncoordinated live first arrival (not staged, not capturing) gets a failed-attempt identity and
    // quarantines so a corrected retry can NEVER pair with a late original peer!
    const bool uncoord_live = uncoord_live_base && !is_cap;

    auto revoke_cap_if_capturing = [&]() noexcept {
        if (is_cap) {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            impl.revoke_active_capture_attempt_locked(r, sp.stream, sp.capture_uid, sp.capture_queue);
        }
    };

    if (sp.rec.kind == ImplT::RankOpKind::GraphBarrier) {
        if (!impl.bar_ready || !impl.all_fault_ready) {
            revoke_cap_if_capturing();
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where + ": barrier AR not ready");
        }
        // R33: Guard seq_off against UINT32_MAX overflow before any arithmetic.
        if (sp.seq_off >= 0x10000000u) {
            revoke_cap_if_capturing();
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where + ": seq_off out of range");
        }
        if (sp.n_floats == 0u || sp.n_floats > impl.bar_max_floats || sp.in_ptr == nullptr || sp.out_ptr == nullptr) {
            revoke_cap_if_capturing();
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                        ": invalid rank, pointer, or n_floats");
        }
    } else {
        if (!impl.device_sync_ready || !impl.all_fault_ready || sp.n_floats == 0u ||
            sp.n_floats > (size_t) q4k_tp_sync_max_floats) {
            revoke_cap_if_capturing();
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where + ": device sync unavailable");
        }
        if (sp.in_ptr == nullptr || sp.out_ptr == nullptr) {
            revoke_cap_if_capturing();
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where + ": null input or output pointer");
        }
        if (sp.rec.kind == ImplT::RankOpKind::Hc) {
            if (sp.hc_E == 0u || sp.hc_E > 4096u || (sp.hc_E & 7u) != 0u || (sp.n_floats % sp.hc_E) != 0u ||
                (sp.n_floats / sp.hc_E) > (size_t) q4k_tp_sync_max_blocks || sp.hc_streams == nullptr ||
                sp.hc_post == nullptr || sp.hc_count <= 0 || sp.hc_count > 8 ||
                !std::isfinite(sp.hc_eps) || sp.hc_eps < 0.0f) {
                revoke_cap_if_capturing();
                impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
                throw std::invalid_argument(std::string("TpA2aCommunicator::") + where + ": invalid HC args");
            }
        }
    }

    uint8_t expected = 0u;
    if (!impl.rank_in_flight[r].compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
        throw std::runtime_error(std::string("TpA2aCommunicator::") + where + ": concurrent submission on same rank");
    }
    struct RankFlightGuard {
        std::atomic<uint8_t> & flag;
        ~RankFlightGuard() noexcept { flag.store(0u, std::memory_order_release); }
    } flight_guard{ impl.rank_in_flight[r] };

    // A06 / B11 / R33: Capture path validates descriptors & records provisional capture plan (NO 256-op split!).
    if (is_cap) {
        // A06: Staged capture group (begin_rank_group(true)) collects ALL n ranks and validates ALL descriptors
        // BEFORE mutating active_cap_plan or emitting ANY native capture node (zero-emission guarantee)!
        if (active_gg != 0u) {
            typename ImplT::LiveRankLaunchSpec ready_specs[q4k_tp_max_ranks];
            bool ready_to_emit = false;
            {
                std::lock_guard<std::mutex> plk(impl.preflight_mu);
                if (impl.staged_present[r] != 0u) {
                    throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                             ": duplicate rank inside active staged capture group");
                }
                sp.rec.is_capture          = true;
                sp.rec.capture_instance_id = 0u;
                sp.rec.logical_seq         = 0u;
                impl.staged_specs[r]       = sp;
                impl.staged_present[r]     = 1u;
                ++impl.staged_arrived;
                if (impl.staged_arrived < n) {
                    return;
                }
                bool all_match = true;
                for (int p = 1; p < n; ++p) {
                    if (!ImplT::rank_op_recs_match(impl.staged_specs[0].rec, impl.staged_specs[p].rec)) {
                        all_match = false;
                        break;
                    }
                }
                for (int p = 0; p < n; ++p) ready_specs[p] = impl.staged_specs[p];
                std::memset(impl.staged_present, 0, sizeof(impl.staged_present));
                impl.staged_arrived = 0;
                if (!all_match) {
                    throw std::invalid_argument(
                        std::string("TpA2aCommunicator::") + where +
                        ": capture descriptor mismatch in staged group (zero capture nodes emitted)");
                }
                // All n descriptors matched -> validate monotonic seq_off, capture identity, and append!
                if (!impl.active_cap_plan.active) {
                    impl.last_aborted_cap_instance_id        = 0u;
                    impl.last_aborted_cap_rank_mask          = 0u;
                    impl.active_cap_plan.active              = true;
                    impl.active_cap_plan.capture_instance_id = impl.next_capture_instance_id++;
                    impl.active_cap_plan.reserved_stride     = 0u;
                    impl.active_cap_plan.bound_ranks_mask    = 0u;
                    impl.active_cap_plan.ops.clear();
                    for (int i = 0; i < q4k_tp_max_ranks; ++i) {
                        impl.active_cap_plan.rank_counts[i]     = 0u;
                        impl.active_cap_plan.last_seq_off[i]    = -1;
                        impl.active_cap_plan.rank_exec_ids[i]   = 0u;
                        impl.active_cap_plan.rank_dev_ids[i]    = -1;
                        impl.active_cap_plan.rank_cap_stream[i] = nullptr;
                        impl.active_cap_plan.rank_cap_uid[i]    = 0u;
                        impl.active_cap_plan.rank_cap_queue[i]  = -1;
                        impl.last_aborted_cap_uids[i]           = 0u;
                        impl.last_aborted_cap_queues[i]         = -1;
                        impl.last_aborted_cap_streams[i]        = nullptr;
                    }
                }
                for (int p = 0; p < n; ++p) {
                    if (impl.active_cap_plan.rank_exec_ids[p] != 0u ||
                        (impl.active_cap_plan.rank_counts[p] > 0u &&
                         !ImplT::capture_identity_matches(impl.active_cap_plan.rank_cap_uid[p],
                                                          impl.active_cap_plan.rank_cap_queue[p],
                                                          impl.active_cap_plan.rank_cap_stream[p],
                                                          ready_specs[p].capture_uid,
                                                          ready_specs[p].capture_queue,
                                                          ready_specs[p].stream))) {
                        throw std::invalid_argument(
                            std::string("TpA2aCommunicator::") + where +
                            ": rank already bound or mismatched capture identity in staged capture group");
                    }
                }
                if (ready_specs[0].rec.kind == ImplT::RankOpKind::GraphBarrier) {
                    if (impl.active_cap_plan.reserved_stride > 0u &&
                        ready_specs[0].seq_off >= impl.active_cap_plan.reserved_stride) {
                        throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                                    ": capture seq_off exceeds reserved plan stride");
                    }
                    for (int p = 0; p < n; ++p) {
                        if (static_cast<int64_t>(ready_specs[p].seq_off) <= impl.active_cap_plan.last_seq_off[p]) {
                            throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                                        ": duplicate or non-monotonic capture seq_off");
                        }
                    }
                }
                const size_t op_idx = impl.active_cap_plan.ops.size();
                for (int p = 0; p < n; ++p) {
                    ready_specs[p].rec.capture_instance_id = impl.active_cap_plan.capture_instance_id;
                    ready_specs[p].rec.logical_seq         = (uint64_t) op_idx + 1u;
                    impl.active_cap_plan.rank_counts[p]    = op_idx + 1u;
                    if (op_idx == 0u) {
                        impl.active_cap_plan.rank_cap_stream[p] = ready_specs[p].stream;
                        impl.active_cap_plan.rank_cap_uid[p]    = ready_specs[p].capture_uid;
                        impl.active_cap_plan.rank_cap_queue[p]  = ready_specs[p].capture_queue;
                    }
                    if (ready_specs[p].rec.kind == ImplT::RankOpKind::GraphBarrier) {
                        impl.active_cap_plan.last_seq_off[p] = static_cast<int64_t>(ready_specs[p].seq_off);
                    }
                }
                impl.active_cap_plan.ops.push_back(ready_specs[0].rec);
                impl.active_group_emitted_work = true;
                ready_to_emit                  = true;
            }
            if (ready_to_emit) {
                q4g_peer_admission_lease peer_lease;
                if (n > 1 && impl.active != AllReduceMode::HostSummerBf16) {
                    peer_lease = q4g_peer_acquire_admission_lease(impl.mesh_ctx_gen);
                    if (!peer_lease.ok()) {
                        close_and_abort_from_shared();
                        throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                                 ": peer context generation invalidated");
                    }
                }
                for (int p = 0; p < n; ++p) impl.record_touched_stream(p, ready_specs[p].stream);
                try {
                    for (int p = 0; p < n; ++p) {
                        impl.emit_rank_launch_unchecked(ready_specs[p], /*is_cap=*/true);
                    }
                } catch (...) {
                    peer_lease.release();
                    close_and_abort_from_shared();
                    throw;
                }
            }
            return;
        }

        // Non-staged serial capture: plan stays provisional until ALL n ranks match AND bind their executables
        // (full bound_ranks_mask == all_mask). Any descriptor mismatch, second capture on an already-bound rank,
        // or capture-identity mismatch revokes every provisional executable of this capture attempt!
        bool   cap_mismatch         = false;
        size_t rotated_cap_ops_cnt  = 0u;
        {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            const uint32_t all_mask = (n >= 32) ? UINT32_MAX : ((1u << (unsigned) n) - 1u);
            if (!impl.active_cap_plan.active) {
                impl.last_aborted_cap_instance_id        = 0u;
                impl.last_aborted_cap_rank_mask          = 0u;
                impl.active_cap_plan.active              = true;
                impl.active_cap_plan.capture_instance_id = impl.next_capture_instance_id++;
                impl.active_cap_plan.reserved_stride     = 0u;
                impl.active_cap_plan.bound_ranks_mask    = 0u;
                impl.active_cap_plan.ops.clear();
                for (int i = 0; i < q4k_tp_max_ranks; ++i) {
                    impl.active_cap_plan.rank_counts[i]     = 0u;
                    impl.active_cap_plan.last_seq_off[i]    = -1;
                    impl.active_cap_plan.rank_exec_ids[i]   = 0u;
                    impl.active_cap_plan.rank_dev_ids[i]    = -1;
                    impl.active_cap_plan.rank_cap_stream[i] = nullptr;
                    impl.active_cap_plan.rank_cap_uid[i]    = 0u;
                    impl.active_cap_plan.rank_cap_queue[i]  = -1;
                    impl.last_aborted_cap_uids[i]           = 0u;
                    impl.last_aborted_cap_queues[i]         = -1;
                    impl.last_aborted_cap_streams[i]        = nullptr;
                }
            } else {
                // A06 / B11 / R43: Rotate ONLY when ALL n ranks completed descriptors AND bound all n executables!
                const size_t exp_cnt = impl.active_cap_plan.ops.size();
                bool prev_complete = (exp_cnt > 0u) && (impl.active_cap_plan.bound_ranks_mask == all_mask);
                for (int i = 0; i < n && prev_complete; ++i) {
                    if (impl.active_cap_plan.rank_counts[i] != exp_cnt || impl.active_cap_plan.rank_exec_ids[i] == 0u) {
                        prev_complete = false;
                    }
                }
                if (prev_complete && sp.rec.kind == ImplT::RankOpKind::GraphBarrier && sp.seq_off == 0u &&
                    impl.active_cap_plan.last_seq_off[r] >= 0) {
                    typename ImplT::CapturedPlan plan{};
                    plan.valid                 = true;
                    plan.destroyed             = false;
                    plan.has_bar_op            = false;
                    plan.plan_id               = impl.next_plan_id++;
                    plan.capture_instance_id   = impl.active_cap_plan.capture_instance_id;
                    plan.alloc_gen             = impl.alloc_gen.load(std::memory_order_acquire);
                    plan.bound_ranks_mask      = impl.active_cap_plan.bound_ranks_mask;
                    plan.launched_ranks_mask   = 0u;
                    plan.launched_step_epoch   = 0u;
                    plan.launched_scope_is_bar = false;
                    for (int i = 0; i < q4k_tp_max_ranks; ++i) {
                        plan.rank_exec_ids[i] = impl.active_cap_plan.rank_exec_ids[i];
                        plan.rank_dev_ids[i]  = impl.active_cap_plan.rank_dev_ids[i];
                    }
                    uint64_t max_off_p1 = impl.active_cap_plan.reserved_stride;
                    uint64_t tot_wb     = 0u;
                    for (const auto & op : impl.active_cap_plan.ops) {
                        if (op.kind == ImplT::RankOpKind::GraphBarrier) {
                            plan.has_bar_op     = true;
                            const uint64_t need = (uint64_t) op.seq_off + 1ull;
                            if (need > max_off_p1) max_off_p1 = need;
                        }
                        tot_wb += impl.wire_bytes_for_rec(op);
                    }
                    plan.stride           = (uint32_t) max_off_p1;
                    plan.total_wire_bytes = tot_wb;
                    plan.ops              = std::move(impl.active_cap_plan.ops);
                    const uint64_t pid    = plan.plan_id;
                    const uint64_t cid    = plan.capture_instance_id;
                    impl.captured_plans.push_back(std::move(plan));
                    for (auto & be : impl.bound_execs) {
                        if (be.capture_instance_id == cid && be.state == ImplT::BoundExecEntry::State::Provisional) {
                            be.plan_id = pid;
                            be.state   = ImplT::BoundExecEntry::State::Complete;
                        }
                    }
                    rotated_cap_ops_cnt                      = exp_cnt;
                    impl.active_cap_plan.capture_instance_id = impl.next_capture_instance_id++;
                    impl.active_cap_plan.reserved_stride     = 0u;
                    impl.active_cap_plan.bound_ranks_mask    = 0u;
                    impl.active_cap_plan.ops.clear();
                    for (int i = 0; i < q4k_tp_max_ranks; ++i) {
                        impl.active_cap_plan.rank_counts[i]     = 0u;
                        impl.active_cap_plan.last_seq_off[i]    = -1;
                        impl.active_cap_plan.rank_exec_ids[i]   = 0u;
                        impl.active_cap_plan.rank_dev_ids[i]    = -1;
                        impl.active_cap_plan.rank_cap_stream[i] = nullptr;
                        impl.active_cap_plan.rank_cap_uid[i]    = 0u;
                        impl.active_cap_plan.rank_cap_queue[i]  = -1;
                    }
                }
            }
            // A06: Reject starting a SECOND capture on a rank that ALREADY ended & bound its graph for this
            // incomplete attempt, OR emitting onto a different capture_uid/queue/stream for the same rank!
            if (impl.active_cap_plan.rank_exec_ids[r] != 0u) {
                cap_mismatch = true;
            }
            if (!cap_mismatch && impl.active_cap_plan.rank_counts[r] > 0u &&
                !ImplT::capture_identity_matches(impl.active_cap_plan.rank_cap_uid[r],
                                                 impl.active_cap_plan.rank_cap_queue[r],
                                                 impl.active_cap_plan.rank_cap_stream[r],
                                                 sp.capture_uid, sp.capture_queue, sp.stream)) {
                cap_mismatch = true;
            }
            if (!cap_mismatch && sp.rec.kind == ImplT::RankOpKind::GraphBarrier) {
                if (impl.active_cap_plan.reserved_stride > 0u && sp.seq_off >= impl.active_cap_plan.reserved_stride) {
                    cap_mismatch = true;
                }
                if (static_cast<int64_t>(sp.seq_off) <= impl.active_cap_plan.last_seq_off[r]) {
                    cap_mismatch = true;
                }
            }
            if (!cap_mismatch) {
                const size_t op_idx        = impl.active_cap_plan.rank_counts[r];
                sp.rec.is_capture          = true;
                sp.rec.capture_instance_id = impl.active_cap_plan.capture_instance_id;
                sp.rec.logical_seq         = (uint64_t) op_idx + 1u;
                if (op_idx == impl.active_cap_plan.ops.size()) {
                    impl.active_cap_plan.ops.push_back(sp.rec);
                } else if (!ImplT::rank_op_recs_match(impl.active_cap_plan.ops[op_idx], sp.rec)) {
                    cap_mismatch = true;
                }
                if (!cap_mismatch) {
                    if (op_idx == 0u) {
                        impl.active_cap_plan.rank_cap_stream[r] = sp.stream;
                        impl.active_cap_plan.rank_cap_uid[r]    = sp.capture_uid;
                        impl.active_cap_plan.rank_cap_queue[r]  = sp.capture_queue;
                    }
                    impl.active_cap_plan.rank_counts[r] = op_idx + 1u;
                    if (sp.rec.kind == ImplT::RankOpKind::GraphBarrier) {
                        impl.active_cap_plan.last_seq_off[r] = static_cast<int64_t>(sp.seq_off);
                    }
                }
            }
            if (cap_mismatch) {
                // A06 / R33: Revoke ALL provisional handles of this capture attempt immediately!
                impl.revoke_active_capture_attempt_locked(r, sp.stream, sp.capture_uid, sp.capture_queue);
            }
        }
        // R43: Update stats.graph_captures strictly OUTSIDE preflight_mu!
        if (rotated_cap_ops_cnt > 0u) {
            std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
            impl.stats.graph_captures += (uint64_t) rotated_cap_ops_cnt;
        }
        if (cap_mismatch) {
            close_and_abort_from_shared(false, sp.stream);
            throw std::invalid_argument(
                std::string("TpA2aCommunicator::") + where +
                ": capture plan descriptor/stride/identity mismatch across ranks (provisional capture revoked)");
        }
        q4g_peer_admission_lease peer_lease;
        if (n > 1 && impl.active != AllReduceMode::HostSummerBf16) {
            peer_lease = q4g_peer_acquire_admission_lease(impl.mesh_ctx_gen);
            if (!peer_lease.ok()) {
                close_and_abort_from_shared(false, sp.stream);
                throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                         ": peer context generation invalidated");
            }
        }
        impl.record_touched_stream(r, sp.stream);
        try {
            impl.emit_rank_launch_unchecked(sp, /*is_cap=*/true);
        } catch (...) {
            peer_lease.release();
            close_and_abort_from_shared(false, sp.stream);
            throw;
        }
        return;
    }

    // N05 / R55: Live (non-capturing) barrier submission REQUIRES an open step epoch (bar_step_open == true)
    // AND must not collide with a captured plan's shared barrier reservation on another rank!
    if (sp.rec.kind == ImplT::RankOpKind::GraphBarrier) {
        if (!impl.bar_step_open || impl.bar_step_stride == 0u || sp.seq_off >= impl.bar_step_stride) {
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::invalid_argument(
                std::string("TpA2aCommunicator::") + where +
                ": no open barrier step or seq_off out of active step stride");
        }
        const int64_t prev_off = impl.bar_rank_last_seq_off[r].load(std::memory_order_acquire);
        if (static_cast<int64_t>(sp.seq_off) <= prev_off) {
            impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
            throw std::invalid_argument(
                std::string("TpA2aCommunicator::") + where + ": duplicate or non-monotonic seq_off");
        }
        bool eager_plan_conflict = false;
        {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            for (const auto & sr : impl.step_barrier_reservations) {
                if (sr.step_epoch == impl.bar_step_epoch && sr.seq_off == sp.seq_off && sr.plan_id != 0u &&
                    (sr.admitted_ranks_mask != 0u || sr.committed_ranks_mask != 0u)) {
                    eager_plan_conflict = true;
                    break;
                }
            }
        }
        if (eager_plan_conflict) {
            close_and_abort_from_shared();
            throw std::runtime_error(
                std::string("TpA2aCommunicator::") + where +
                ": live barrier offset collides with a captured plan reservation on another rank; incomplete group cancelled");
        }
    } else {
        // R55: Live DeviceSync submission must not collide with an incomplete captured DeviceSync plan group!
        bool eager_ds_conflict = false;
        {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            const auto & dsg = impl.active_dev_sync_plan_group;
            if (dsg.plan_id != 0u && dsg.scope_epoch == impl.dev_sync_replay_epoch &&
                (dsg.admitted_ranks_mask != 0u || dsg.committed_ranks_mask != 0u)) {
                eager_ds_conflict = true;
            }
        }
        if (eager_ds_conflict) {
            close_and_abort_from_shared();
            throw std::runtime_error(
                std::string("TpA2aCommunicator::") + where +
                ": live device-sync submission collides with an incomplete captured plan group; incomplete group cancelled");
        }
    }

    // R34 / R43 / A05: Retire verified complete groups AND publish drain_unresolved + drain_pending_count
    // BEFORE setting quarantine on any fatal query error!
    try {
        impl.try_retire_completed_groups_locked(/*bump_pending_on_fatal=*/true);
    } catch (...) {
        close_and_abort_from_shared(/*already_counted_pending=*/true);
        throw;
    }
    if (impl.poll_live_fault(nullptr) || impl.quarantined.load(std::memory_order_acquire) ||
        impl.fault_latched.load(std::memory_order_acquire)) {
        {
            std::lock_guard<std::mutex> flk(impl.fault_mu);
            impl.wake_preflight_abort_under_fault_mu(ImplT::PreflightErrCode::Fault);
        }
        throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                 ": communicator faulted or quarantined prior to enqueue");
    }
    if (impl.rank_acct[(size_t) r].pending_count.load(std::memory_order_acquire) >= ImplT::kMaxPendingRankOps) {
        impl.abort_preflight_with_invalid_arg(ImplT::PreflightErrCode::InvalidArg, uncoord_live);
        throw std::runtime_error(
            std::string("TpA2aCommunicator::") + where +
            ": pending rank accounting capacity exceeded; call sync_all() or flush_rank_accounting()");
    }

    sp.rec.is_capture          = false;
    sp.rec.capture_instance_id = 0u;
    sp.rec.logical_seq         = (sp.rec.kind == ImplT::RankOpKind::GraphBarrier)
                                     ? ((uint64_t) (impl.bar_host_seq - impl.bar_step_stride) + (uint64_t) sp.seq_off)
                                     : (impl.sync_host_logical_seq[r] + 1u);

    auto record_live_accounting = [&](const typename ImplT::LiveRankLaunchSpec & item) {
        const int ir = item.rank;
        // R34: Record checkpoint EventRecord BEFORE advancing ra.tail!
        impl.record_rank_op_and_checkpoint(ir, item.rec, item.stream);
        if (item.rec.kind == ImplT::RankOpKind::GraphBarrier) {
            impl.bar_rank_last_seq_off[ir].store(static_cast<int64_t>(item.seq_off), std::memory_order_release);
            // R55: Also record eager barrier offset reservation (plan_id == 0) so another rank cannot mix in a plan!
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            const uint32_t irbit = (1u << (unsigned) ir);
            bool found = false;
            for (auto & sr : impl.step_barrier_reservations) {
                if (sr.step_epoch == impl.bar_step_epoch && sr.seq_off == item.seq_off && sr.plan_id == 0u) {
                    sr.admitted_ranks_mask  |= irbit;
                    sr.committed_ranks_mask |= irbit;
                    found = true;
                    break;
                }
            }
            if (!found) {
                typename ImplT::StepBarrierSlotReservation sr{};
                sr.step_epoch           = impl.bar_step_epoch;
                sr.seq_off              = item.seq_off;
                sr.plan_id              = 0u;
                sr.op                   = item.rec;
                sr.admitted_ranks_mask  = irbit;
                sr.committed_ranks_mask = irbit;
                impl.step_barrier_reservations.push_back(sr);
            }
        } else {
            impl.sync_host_logical_seq[ir] = item.rec.logical_seq;
        }
    };

    // A06 / B05 / R43 / R44: Staged live group mode (single owning driver holding active_group_gen).
    if (active_gg != 0u) {
        typename ImplT::LiveRankLaunchSpec ready_specs[q4k_tp_max_ranks];
        bool     ready_to_emit      = false;
        uint64_t admitted_abort_seq = 0u;
        {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            if (impl.staged_present[r] != 0u) {
                throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                         ": duplicate rank inside active staged group");
            }
            impl.staged_specs[r]   = sp;
            impl.staged_present[r] = 1u;
            ++impl.staged_arrived;
            if (impl.staged_arrived < n) {
                return;
            }
            bool all_match = true;
            for (int p = 1; p < n; ++p) {
                if (!ImplT::rank_op_recs_match(impl.staged_specs[0].rec, impl.staged_specs[p].rec)) {
                    all_match = false;
                    break;
                }
            }
            for (int p = 0; p < n; ++p) ready_specs[p] = impl.staged_specs[p];
            std::memset(impl.staged_present, 0, sizeof(impl.staged_present));
            impl.staged_arrived = 0;
            if (!all_match) {
                throw std::invalid_argument(std::string("TpA2aCommunicator::") + where +
                                            ": rank descriptor mismatch in staged group (zero launches emitted)");
            }
            impl.active_group_emitted_work = true;
            admitted_abort_seq             = impl.abort_seq.load(std::memory_order_acquire);
            ready_to_emit                  = true;
        }
        if (ready_to_emit) {
            q4g_peer_admission_lease peer_lease;
            if (n > 1 && impl.active != AllReduceMode::HostSummerBf16) {
                peer_lease = q4g_peer_acquire_admission_lease(impl.mesh_ctx_gen);
                if (!peer_lease.ok()) {
                    close_and_abort_from_shared();
                    throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                             ": peer context generation invalidated");
                }
            }
            for (int p = 0; p < n; ++p) impl.record_touched_stream(p, ready_specs[p].stream);
            try {
                for (int p = 0; p < n; ++p) {
                    {
                        std::unique_lock<std::mutex> flk(impl.fault_mu);
                        if (impl.poll_live_fault_locked(nullptr) ||
                            impl.quarantined.load(std::memory_order_acquire) ||
                            impl.fault_latched.load(std::memory_order_acquire) ||
                            impl.abort_seq.load(std::memory_order_acquire) != admitted_abort_seq) {
                            flk.unlock();
                            peer_lease.release();
                            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                                     ": communicator faulted or aborted prior to staged emit");
                        }
                        try {
                            impl.emit_rank_launch_unchecked(ready_specs[p], false);
                        } catch (...) {
                            // R43 / A05: Publish closure while STILL HOLDING fault_mu!
                            impl.drain_unresolved.store(true, std::memory_order_release);
                            impl.drain_pending_count.fetch_add(1u, std::memory_order_acq_rel);
                            impl.quarantined.store(true, std::memory_order_release);
                            impl.wake_preflight_abort_under_fault_mu(ImplT::PreflightErrCode::Aborted);
                            flk.unlock();
                            peer_lease.release();
                            run_exclusive_abort_after_closure();
                            throw;
                        }
                    }
                    record_live_accounting(ready_specs[p]);
                }
            } catch (...) {
                if (peer_lease.ok()) peer_lease.release();
                if (slk.owns_lock()) close_and_abort_from_shared();
                throw;
            }
        }
        return;
    }

    // A06 / B02 / R43: Normal live multi-rank mode -> concurrent N-rank preflight rendezvous BEFORE acquiring peer
    // lease, then share ONE fault_mu ordering point between final abort_seq/fault admission check and emit!
    const uint64_t admitted_abort_seq =
        (n > 1 && !impl.test_emu_single_rank_launch) ? impl.preflight_rendezvous(r, sp.rec)
                                                     : impl.abort_seq.load(std::memory_order_acquire);

    if (r == 0 && impl.test_pause_rank0_after_preflight.load(std::memory_order_acquire)) {
        impl.rank0_after_preflight_arrived.store(true, std::memory_order_release);
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (impl.test_pause_rank0_after_preflight.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < dl) {
            std::this_thread::yield();
        }
    }

    q4g_peer_admission_lease peer_lease;
    if (n > 1 && impl.active != AllReduceMode::HostSummerBf16) {
        peer_lease = q4g_peer_acquire_admission_lease(impl.mesh_ctx_gen);
        if (!peer_lease.ok()) {
            close_and_abort_from_shared();
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                     ": peer context generation invalidated");
        }
    }

    impl.record_touched_stream(r, sp.stream);
    {
        std::unique_lock<std::mutex> flk(impl.fault_mu);
        if (impl.poll_live_fault_locked(nullptr) || impl.quarantined.load(std::memory_order_acquire) ||
            impl.fault_latched.load(std::memory_order_acquire) ||
            impl.abort_seq.load(std::memory_order_acquire) != admitted_abort_seq) {
            flk.unlock();
            peer_lease.release();
            throw std::runtime_error(std::string("TpA2aCommunicator::") + where +
                                     ": communicator faulted, quarantined, or aborted prior to emit");
        }
        try {
            impl.emit_rank_launch_unchecked(sp, false);
        } catch (...) {
            // R43 / A05: Hold fault_mu while publishing drain_unresolved, drain_pending_count, quarantine,
            // AND advancing abort_seq BEFORE unlocking fault_mu and releasing peer_lease!
            // Then run exclusive drain AFTER releasing shared submit_mu!
            impl.drain_unresolved.store(true, std::memory_order_release);
            impl.drain_pending_count.fetch_add(1u, std::memory_order_acq_rel);
            impl.quarantined.store(true, std::memory_order_release);
            impl.wake_preflight_abort_under_fault_mu(ImplT::PreflightErrCode::Aborted);
            flk.unlock();
            peer_lease.release();
            run_exclusive_abort_after_closure();
            throw;
        }
    }
    try {
        record_live_accounting(sp);
    } catch (...) {
        peer_lease.release();
        close_and_abort_from_shared();
        throw;
    }
}

}  // namespace

void TpA2aCommunicator::graph_barrier_all_reduce_rank(int rank, void *rank_stream, const float *in_ptr, float *out_ptr,
                                                      size_t n_floats, uint32_t seq_off, const float *residual_ptr,
                                                      uint64_t group_gen, uint64_t capture_uid, int capture_queue) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::graph_barrier_all_reduce_rank: null communicator");
    }
    Impl::LiveRankLaunchSpec sp{};
    sp.rank             = rank;
    sp.stream           = reinterpret_cast<q4g_stream_t>(rank_stream);
    sp.in_ptr           = in_ptr;
    sp.out_ptr          = out_ptr;
    sp.res_ptr          = residual_ptr;
    sp.n_floats         = n_floats;
    sp.seq_off          = seq_off;
    sp.capture_uid      = capture_uid;
    sp.capture_queue    = capture_queue;
    sp.rec.kind         = Impl::RankOpKind::GraphBarrier;
    sp.rec.algo         = ExecutedAlgo::P2pGraphBarrier;
    sp.rec.seq_off      = seq_off;
    sp.rec.n_floats     = n_floats;
    sp.rec.has_residual = (residual_ptr != nullptr);
    sp.rec.is_hier      = false;
    submit_rank_op_common(*impl_, sp, group_gen, "graph_barrier_all_reduce_rank");
}

void TpA2aCommunicator::discard_rank_accounting() {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::discard_rank_accounting: cannot interpose while rank group lease is active");
    }
    impl_->discard_rank_accounting_locked();
}

namespace {

template <class ImplT>
void flush_rank_accounting_impl(ImplT & impl, bool from_graph_replay, uint64_t launch_token,
                                uint32_t replayed_collectives, uint64_t replayed_wire_bytes) {
    if (impl.active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::flush_rank_accounting: cannot interpose while rank group lease is active");
    }
    // R33: Freeze completed capture plan OR drop incomplete partial-rank capture plan cleanly!
    if (impl.active_cap_plan.active) {
        (void) impl.freeze_active_capture_plan_locked(/*require_complete=*/false, 0u, /*drop_if_incomplete=*/true);
    }

    // A05 / B05: Retire EVERY tracked external caller stream independently of whether rank accounting is empty!
    const int n = (int) impl.devices.size();
    bool has_tracked_external = false;
    {
        std::lock_guard<std::mutex> lk(impl.stream_track_mu);
        for (int r = 0; r < n && !has_tracked_external; ++r) {
            if (impl.touched_stream_count[r] > 0u || impl.touched_default_stream[r] || impl.touched_overflow[r]) {
                has_tracked_external = true;
            }
        }
    }
    bool needs_stream_wait = from_graph_replay || impl.bar_step_open || impl.test_fail_sync_all || has_tracked_external;
    {
        std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
        if (impl.pending_fast_tail > impl.pending_fast_head) needs_stream_wait = true;
        for (size_t r = 0u; r < impl.rank_acct.size() && !needs_stream_wait; ++r) {
            if (impl.rank_acct[r].tail > impl.rank_acct[r].head) needs_stream_wait = true;
        }
    }
    if (needs_stream_wait) {
        bool drain_ok = !impl.test_fail_retire && !impl.test_fail_sync_all;
        auto sync_if_not_capturing = [&](q4g_stream_t st) {
            // A05: Route capture-status exceptions through drain_ok (never bypass quarantine/abort!).
            bool cap = false;
            try {
                cap = q4g_tp_stream_is_capturing_checked(st);
            } catch (...) {
                drain_ok = false;
                return;
            }
            if (cap) return;
            if (Q4G(StreamSynchronize)(st) != Q4G(Success)) {
                drain_ok = false;
            }
        };
        for (int r = 0; r < n; ++r) {
            if (Q4G(SetDevice)(impl.devices[(size_t) r]) != Q4G(Success)) {
                drain_ok = false;
                continue;
            }
            if (r < (int) impl.streams.size() && impl.streams[(size_t) r] != nullptr) {
                sync_if_not_capturing(impl.streams[(size_t) r]);
            }
            if (r < (int) impl.h2d_streams.size() && impl.h2d_streams[(size_t) r] != nullptr) {
                sync_if_not_capturing(impl.h2d_streams[(size_t) r]);
            }
            q4g_stream_t snap[ImplT::kMaxTrackedStreams] = {};
            size_t       cnt                             = 0u;
            bool         had_def                         = false;
            bool         had_ovf                         = false;
            {
                std::lock_guard<std::mutex> lk(impl.stream_track_mu);
                cnt     = impl.touched_stream_count[r];
                had_def = impl.touched_default_stream[r];
                had_ovf = impl.touched_overflow[r];
                for (size_t i = 0u; i < cnt; ++i) snap[i] = impl.touched_streams[r][i];
            }
            if (had_ovf) {
                if (Q4G(DeviceSynchronize)() != Q4G(Success)) drain_ok = false;
            } else {
                for (size_t i = 0u; i < cnt; ++i) {
                    if (snap[i] != nullptr) sync_if_not_capturing(snap[i]);
                }
                if (had_def) sync_if_not_capturing(nullptr);
            }
        }
        if (!drain_ok) {
            (void) impl.abort_group_locked(true);
            throw std::runtime_error("TpA2aCommunicator::flush_rank_accounting: submitting stream sync failed; "
                                     "communicator quarantined and commit refused");
        }
    }
    // A04 / R43: Automatically check device faults BEFORE crediting any rank-mode, fast-1k, or replay stats.
    BarrierFaultInfo fi{};
    if (impl.poll_live_fault(&fi)) {
        (void) impl.abort_group_locked(true);
        throw std::runtime_error("TpA2aCommunicator::flush_rank_accounting: device barrier/sync fault detected "
                                 "(rank=" + std::to_string(fi.rank) + " peer=" + std::to_string(fi.peer) +
                                 " block=" + std::to_string(fi.block) + " seq_hi=" + std::to_string(fi.seq_hi) +
                                 " seq=" + std::to_string(fi.seq) + "); commit refused");
    }

    impl.credit_pending_fast_ops_locked();
    impl.commit_rank_accounting_locked(/*require_valid=*/true);

    // N05 / B11 / R55: Close barrier step, expire unclaimed replay tokens, clear reservations, and advance scope!
    auto close_step_and_masks = [&]() noexcept {
        {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            impl.expire_replay_scope_locked();
        }
        impl.bar_step_open   = false;
        impl.bar_step_stride = 0u;
        for (int r = 0; r < n; ++r) {
            impl.bar_rank_last_seq_off[r].store(-1, std::memory_order_release);
        }
    };

    // B11 / N05: Require a single-use unconsumed verified executable launch token with an EXACT non-zero
    // operation scope epoch (bar_step_epoch for barrier plans; dev_sync_replay_epoch for stride-0 plans)!
    if (from_graph_replay) {
        struct ReplayExitGuard {
            decltype(close_step_and_masks) & fn;
            ~ReplayExitGuard() noexcept { fn(); }
        } replay_exit_guard{ close_step_and_masks };
        if (launch_token == 0u && replayed_collectives == 0u) {
            throw std::invalid_argument(
                "TpA2aCommunicator::flush_rank_accounting: replay flush requires positive replayed_collectives");
        }
        std::vector<typename ImplT::RankOpRec> ops_to_credit;
        bool                                   credited_bar_step = false;
        {
            std::lock_guard<std::mutex> plk(impl.preflight_mu);
            const uint64_t cur_gen = impl.alloc_gen.load(std::memory_order_acquire);
            bool           has_in_scope_dev_sync = false;
            for (const auto & rl : impl.pending_replay_launches) {
                if (!rl.consumed && !rl.is_barrier && rl.step_epoch != 0u &&
                    rl.step_epoch == impl.dev_sync_replay_epoch) {
                    has_in_scope_dev_sync = true;
                    break;
                }
            }
            if (!has_in_scope_dev_sync &&
                (impl.bar_step_epoch == 0u || impl.bar_step_epoch <= impl.bar_last_credited_step_epoch)) {
                throw std::runtime_error(
                    "TpA2aCommunicator::flush_rank_accounting: duplicate or unstarted graph replay credit rejected");
            }
            auto           matched_rl = impl.pending_replay_launches.end();
            const typename ImplT::CapturedPlan * matched_plan = nullptr;
            for (auto it = impl.pending_replay_launches.begin(); it != impl.pending_replay_launches.end(); ++it) {
                if (it->consumed || it->step_epoch == 0u) continue;
                if (launch_token != 0u && it->token != launch_token) continue;
                if (it->is_barrier) {
                    if (!impl.bar_step_open || impl.bar_step_epoch == 0u ||
                        impl.bar_step_epoch <= impl.bar_last_credited_step_epoch ||
                        it->step_epoch != impl.bar_step_epoch) {
                        continue;
                    }
                } else {
                    if (it->step_epoch != impl.dev_sync_replay_epoch) {
                        continue;
                    }
                }
                const typename ImplT::CapturedPlan * plan = nullptr;
                for (const auto & p : impl.captured_plans) {
                    if (p.plan_id == it->plan_id) {
                        plan = &p;
                        break;
                    }
                }
                if (plan == nullptr || !plan->valid || plan->destroyed || plan->alloc_gen != cur_gen) continue;
                if (it->is_barrier && plan->stride > impl.bar_step_stride) continue;
                if (replayed_collectives != 0u && plan->ops.size() != (size_t) replayed_collectives) continue;
                if ((replayed_collectives != 0u || replayed_wire_bytes != 0u) &&
                    plan->total_wire_bytes != replayed_wire_bytes) {
                    continue;
                }
                matched_rl        = it;
                matched_plan      = plan;
                credited_bar_step = it->is_barrier;
                break;
            }
            if (matched_rl == impl.pending_replay_launches.end() || matched_plan == nullptr) {
                throw std::invalid_argument(
                    "TpA2aCommunicator::flush_rank_accounting: no live unconsumed in-scope executable launch matches replay "
                    "(skipped launch, expired scope, destroyed executable, or mismatched totals rejected)");
            }
            matched_rl->consumed = true;
            ops_to_credit        = matched_plan->ops;
            impl.pending_replay_launches.erase(matched_rl);
        }
        if (credited_bar_step) {
            impl.bar_last_credited_step_epoch = impl.bar_step_epoch;
        }
        std::lock_guard<std::mutex> alk(impl.rank_agree_mu);
        impl.stats.graph_replays  += 1u;
        impl.stats.graph_launches += 1u;
        for (const auto & op : ops_to_credit) {
            typename ImplT::RankOpRec live_op = op;
            live_op.is_capture                = false;
            impl.credit_single_rank_op_locked(live_op);
        }
    }

    // B05 / N05 / B11: Retire completed external stream handles, clear partial masks, and close live barrier step!
    impl.clear_completed_external_streams(/*keep_capturing_only=*/true);
    close_step_and_masks();
}

}  // namespace

void TpA2aCommunicator::flush_rank_accounting(bool from_graph_replay, uint32_t replayed_collectives,
                                              uint64_t replayed_wire_bytes) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    flush_rank_accounting_impl(*impl_, from_graph_replay, 0u, replayed_collectives, replayed_wire_bytes);
}

void TpA2aCommunicator::flush_rank_accounting_for_launch(uint64_t launch_token, uint32_t replayed_collectives,
                                                         uint64_t replayed_wire_bytes) {
    if (!impl_) return;
    if (launch_token == 0u) {
        throw std::invalid_argument(
            "TpA2aCommunicator::flush_rank_accounting_for_launch: launch_token must be non-zero");
    }
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    flush_rank_accounting_impl(*impl_, true, launch_token, replayed_collectives, replayed_wire_bytes);
}

bool TpA2aCommunicator::check_fault(BarrierFaultInfo *out) {
    if (out) *out = BarrierFaultInfo{};
    if (!impl_) return false;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const bool faulted = impl_->poll_live_fault(out);
    if (faulted) {
        impl_->discard_rank_accounting_locked();
    }
    return faulted;
}

bool TpA2aCommunicator::check_barrier_fault(BarrierFaultInfo *out) {
    return check_fault(out);
}

void TpA2aCommunicator::clear_fault_and_reset() {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::clear_fault_and_reset: cannot interpose while rank group lease is active");
    }
    // R32: Refuse reset while a canary kernel failed retirement and its storage is held in quarantine!
    if (impl_->canary_unretired) {
        impl_->quarantined.store(true, std::memory_order_release);
        impl_->invalidate_all_graphs();
        throw std::runtime_error("TpA2aCommunicator::clear_fault_and_reset: unretired canary kernel holds "
                                 "communicator storage; recreate communicator instead of resetting");
    }
    // A05: Refuse reset if any worker pool is poisoned (must destroy/recreate communicator).
    if (impl_->host_pool.is_poisoned() || impl_->rank_pool.is_poisoned()) {
        impl_->quarantined.store(true, std::memory_order_release);
        impl_->invalidate_all_graphs();
        throw std::runtime_error("TpA2aCommunicator::clear_fault_and_reset: worker pool is poisoned; "
                                 "recreate communicator instead of resetting");
    }
    // A05: NEVER ignore drain errors! Refuse reset if any stream drain fails.
    if (!impl_->retire_all_streams_best_effort()) {
        impl_->quarantined.store(true, std::memory_order_release);
        impl_->invalidate_all_graphs();
        throw std::runtime_error("TpA2aCommunicator::clear_fault_and_reset: stream retirement failed; "
                                 "communicator remains quarantined");
    }

    // A05: Place a device-wide DeviceSynchronize() fence across ALL ranks BEFORE any reset writes begin!
    const int n = (int) impl_->devices.size();
    try {
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
            Q4G_CHECK(Q4G(DeviceSynchronize)());
        }
        impl_->clear_fault_buffers_checked();
        const size_t sync_flags_bytes = (size_t) q4k_tp_sync_max_blocks * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t sync_seq_bytes   = (size_t) q4k_tp_sync_max_blocks * sizeof(uint64_t);
        const size_t fast_flag_bytes  = (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t votes_bytes      = (size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
        const size_t decs_bytes       = (size_t) q4k_tp_2pc_slots * sizeof(uint64_t);
        const size_t bar_flag_bytes   = (size_t) n * (size_t) q4k_tp_bar_slots * (size_t) q4k_tp_bar_max_blocks *
                                        (size_t) q4k_tp_bar_flag_stride * sizeof(uint32_t);
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
            q4g_stream_t rs = impl_->streams[(size_t) r];
            if ((size_t) r < impl_->d_sync_flags.size() && impl_->d_sync_flags[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_flags[(size_t) r], 0, sync_flags_bytes, rs));
            }
            if ((size_t) r < impl_->d_sync_seq.size() && impl_->d_sync_seq[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_seq[(size_t) r], 0, sync_seq_bytes, rs));
            }
            if ((size_t) r < impl_->d_sync_commit_decisions.size() && impl_->d_sync_commit_decisions[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_commit_decisions[(size_t) r], 0, decs_bytes, rs));
            }
            if (r == 0 && !impl_->d_sync_commit_votes.empty() && impl_->d_sync_commit_votes[0] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_commit_votes[0], 0, votes_bytes, rs));
            }
            if (r == 0 && !impl_->d_sync_coord_decisions.empty() && impl_->d_sync_coord_decisions[0] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_coord_decisions[0], 0, decs_bytes, rs));
            }
            if (r == 0 && !impl_->d_sync_commit_acks.empty() && impl_->d_sync_commit_acks[0] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_sync_commit_acks[0], 0, votes_bytes, rs));
            }
            for (int sl = 0; sl < 2; ++sl) {
                if ((size_t) r < impl_->d_fast_flag[sl].size() && impl_->d_fast_flag[sl][(size_t) r] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_flag[sl][(size_t) r], 0, fast_flag_bytes, rs));
                }
                if ((size_t) r < impl_->d_fast_commit_decisions[sl].size() &&
                    impl_->d_fast_commit_decisions[sl][(size_t) r] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_commit_decisions[sl][(size_t) r], 0, decs_bytes, rs));
                }
                if (r == 0 && !impl_->d_fast_commit_votes[sl].empty() && impl_->d_fast_commit_votes[sl][0] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_commit_votes[sl][0], 0, votes_bytes, rs));
                }
                if (r == 0 && !impl_->d_fast_coord_decisions[sl].empty() &&
                    impl_->d_fast_coord_decisions[sl][0] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_coord_decisions[sl][0], 0, decs_bytes, rs));
                }
                if (r == 0 && !impl_->d_fast_commit_acks[sl].empty() &&
                    impl_->d_fast_commit_acks[sl][0] != nullptr) {
                    Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_fast_commit_acks[sl][0], 0, votes_bytes, rs));
                }
            }
            if ((size_t) r < impl_->d_bar_flags.size() && impl_->d_bar_flags[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_flags[(size_t) r], 0, bar_flag_bytes, rs));
            }
            if ((size_t) r < impl_->d_bar_seq.size() && impl_->d_bar_seq[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_seq[(size_t) r], 0, sizeof(uint32_t), rs));
            }
            if ((size_t) r < impl_->d_bar_commit_decisions.size() && impl_->d_bar_commit_decisions[(size_t) r] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_commit_decisions[(size_t) r], 0, decs_bytes, rs));
            }
            if (r == 0 && !impl_->d_bar_commit_votes.empty() && impl_->d_bar_commit_votes[0] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_commit_votes[0], 0, votes_bytes, rs));
            }
            if (r == 0 && !impl_->d_bar_coord_decisions.empty() && impl_->d_bar_coord_decisions[0] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_coord_decisions[0], 0, decs_bytes, rs));
            }
            if (r == 0 && !impl_->d_bar_commit_acks.empty() && impl_->d_bar_commit_acks[0] != nullptr) {
                Q4G_CHECK(Q4G(MemsetAsync)(impl_->d_bar_commit_acks[0], 0, votes_bytes, rs));
            }
            Q4G_CHECK(Q4G(StreamSynchronize)(rs));
            Q4G_CHECK(Q4G(DeviceSynchronize)());
        }
    } catch (...) {
        impl_->quarantined.store(true, std::memory_order_release);
        impl_->invalidate_all_graphs();
        throw;
    }

    impl_->reset_fast_host_ctrl_on_host();
    impl_->fast_seq                     = 0u;
    impl_->bar_host_seq                 = 1u;
    impl_->bar_step_stride              = 0u;
    impl_->bar_step_open                = false;
    impl_->bar_step_epoch               = 0u;
    impl_->bar_last_credited_step_epoch = 0u;
    impl_->dev_sync_replay_epoch        = 1u;
    impl_->last_frozen_bar_plan_stride  = 0u;
    impl_->push_slot                    = 0;
    impl_->rs_slot                      = 0u;
    impl_->eager_reads_pending          = false;
    impl_->send_bank_pending[0]         = false;
    impl_->send_bank_pending[1]         = false;
    impl_->fast_bank_pending[0]         = false;
    impl_->fast_bank_pending[1]         = false;
    impl_->clear_fast_bank_stream_tracking();
    for (int r = 0; r < q4k_tp_max_ranks; ++r) {
        impl_->bar_rank_last_seq_off[r].store(-1, std::memory_order_release);
        impl_->sync_host_logical_seq[r] = 0u;
        impl_->drain_unsafe_rank_flag[r].store(0u, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        impl_->revoke_active_capture_attempt_locked();
        impl_->last_aborted_cap_instance_id = 0u;
        impl_->last_aborted_cap_rank_mask   = 0u;
        // A06: Keep all pre-reset bound executables marked Revoked until explicitly destroyed!
        for (auto & be : impl_->bound_execs) {
            if (be.state != Impl::BoundExecEntry::State::Destroyed) {
                be.state = Impl::BoundExecEntry::State::Revoked;
            }
        }
        impl_->captured_plans.clear();
        impl_->admitted_plan_launches.clear();
        impl_->step_barrier_reservations.clear();
        impl_->active_dev_sync_plan_group = {};
        impl_->pending_replay_launches.clear();
        impl_->pending_deferred_credits.clear();
    }
    ++impl_->reset_epoch;
    impl_->clear_tracked_streams();
    {
        std::lock_guard<std::mutex> flk(impl_->fault_mu);
        impl_->fault_latched.store(false, std::memory_order_release);
        impl_->latched_fault = BarrierFaultInfo{};
    }
    impl_->needs_refill_latched.store(false, std::memory_order_release);
    impl_->drain_unresolved.store(false, std::memory_order_release);
    impl_->quarantined.store(false, std::memory_order_release);
    impl_->invalidate_all_graphs();
    impl_->alloc_gen.fetch_add(1u, std::memory_order_acq_rel);
    impl_->direct_alloc_gen.fetch_add(1u, std::memory_order_acq_rel);
    impl_->rs_alloc_gen.fetch_add(1u, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> alk(impl_->rank_agree_mu);
        impl_->last_call = LastCallInfo{};
    }
    impl_->discard_rank_accounting_locked();
}

void TpA2aCommunicator::set_barrier_timeout_ticks(uint64_t ticks) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->bar_timeout_ticks = ticks;
}

void TpA2aCommunicator::set_sync_timeout_ticks(uint64_t ticks) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->sync_timeout_ticks = ticks;
}

void TpA2aCommunicator::set_fast_1k_timeout_ticks(uint64_t ticks) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->fast_1k_timeout_ticks = ticks;
}

void TpA2aCommunicator::sync_all() {
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error("TpA2aCommunicator::sync_all: cannot interpose while rank group lease is active");
    }
    const int n = (int) impl_->devices.size();

    q4g_stream_t ext_streams[q4k_tp_max_ranks][Impl::kMaxTrackedStreams] = {};
    size_t       ext_counts[q4k_tp_max_ranks]                            = {};
    bool         ext_def[q4k_tp_max_ranks]                               = {};
    bool         ext_ovf[q4k_tp_max_ranks]                               = {};
    bool         any_external_non_ovf                                    = false;
    bool         any_overflow                                            = false;
    {
        std::lock_guard<std::mutex> lk(impl_->stream_track_mu);
        for (int r = 0; r < n; ++r) {
            ext_counts[r] = impl_->touched_stream_count[r];
            ext_def[r]    = impl_->touched_default_stream[r];
            ext_ovf[r]    = impl_->touched_overflow[r];
            for (size_t i = 0u; i < ext_counts[r]; ++i) ext_streams[r][i] = impl_->touched_streams[r][i];
            if ((ext_counts[r] > 0u || ext_def[r]) && !ext_ovf[r]) any_external_non_ovf = true;
            if (ext_ovf[r]) any_overflow = true;
        }
    }

    // A05 / C02: Stack-allocated per-rank timing arrays (ZERO heap allocations outside recovery!)
    // measuring individual device-wide fence durations separately from cumulative elapsed time!
    double mgd_finish_us[q4k_tp_max_ranks] = {};
    double ext_finish_us[q4k_tp_max_ranks] = {};
    double ovf_indiv_us[q4k_tp_max_ranks]  = {};
    double dev_wide_wait_us                = 0.0;
    try {
        if (impl_->test_fail_sync_all) {
            throw std::runtime_error("TpA2aCommunicator::sync_all: injected sync failure");
        }
        for (int r = 0; r < n; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
            Q4G_CHECK(Q4G(EventRecord)(impl_->done_ev[(size_t) r], impl_->streams[(size_t) r]));
        }
        const auto t_start                   = std::chrono::steady_clock::now();
        uint8_t    mgd_done[q4k_tp_max_ranks] = {};
        uint8_t    ext_done[q4k_tp_max_ranks] = {};
        int        remaining                  = n;
        for (int r = 0; r < n; ++r) {
            if ((ext_counts[r] == 0u && !ext_def[r]) || ext_ovf[r]) {
                ext_done[(size_t) r] = 1u;
            }
        }
        // Phase 1: Non-blocking concurrent polling of managed queues + non-overflow external streams.
        while (remaining > 0) {
            bool progressed = false;
            for (int r = 0; r < n; ++r) {
                if (mgd_done[(size_t) r] && ext_done[(size_t) r]) continue;
                Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
                const auto   now    = std::chrono::steady_clock::now();
                const double cur_us = std::chrono::duration<double, std::micro>(now - t_start).count();
                const double min_mgd_us =
                    ((size_t) r < impl_->test_delay_rank_sync_ms.size() && impl_->test_delay_rank_sync_ms[(size_t) r] > 0)
                        ? ((double) impl_->test_delay_rank_sync_ms[(size_t) r] * 1000.0)
                        : 0.0;
                const double min_ext_us =
                    ((size_t) r < impl_->test_delay_ext_sync_ms.size() && impl_->test_delay_ext_sync_ms[(size_t) r] > 0)
                        ? ((double) impl_->test_delay_ext_sync_ms[(size_t) r] * 1000.0)
                        : 0.0;
                if (!mgd_done[(size_t) r]) {
                    bool m_ok = true;
                    const q4g_error_t q1 = Q4G(EventQuery)(impl_->done_ev[(size_t) r]);
                    if (q1 == Q4G(ErrorNotReady)) {
                        m_ok = false;
                    } else {
                        Q4G_CHECK(q1);
                    }
                    if (m_ok && (size_t) r < impl_->h2d_streams.size() && impl_->h2d_streams[(size_t) r] != nullptr) {
                        const q4g_error_t q2 = Q4G(StreamQuery)(impl_->h2d_streams[(size_t) r]);
                        if (q2 == Q4G(ErrorNotReady)) {
                            m_ok = false;
                        } else {
                            Q4G_CHECK(q2);
                        }
                    }
                    if (m_ok && cur_us >= min_mgd_us) {
                        mgd_done[(size_t) r]      = 1u;
                        mgd_finish_us[(size_t) r] = cur_us;
                        progressed                = true;
                    }
                }
                if (!ext_done[(size_t) r]) {
                    bool e_ok = true;
                    for (size_t i = 0u; i < ext_counts[r]; ++i) {
                        if (ext_streams[r][i] == nullptr) continue;
                        const q4g_error_t qe = Q4G(StreamQuery)(ext_streams[r][i]);
                        if (qe == Q4G(ErrorNotReady)) {
                            e_ok = false;
                            break;
                        }
                        Q4G_CHECK(qe);
                    }
                    if (e_ok && ext_def[r]) {
                        const q4g_error_t qd = Q4G(StreamQuery)(nullptr);
                        if (qd == Q4G(ErrorNotReady)) {
                            e_ok = false;
                        } else {
                            Q4G_CHECK(qd);
                        }
                    }
                    if (e_ok && cur_us >= min_ext_us) {
                        ext_done[(size_t) r]      = 1u;
                        ext_finish_us[(size_t) r] = cur_us;
                        progressed                = true;
                    }
                }
                if (mgd_done[(size_t) r] && ext_done[(size_t) r]) {
                    --remaining;
                }
            }
            if (remaining > 0 && !progressed) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        }
        // Phase 2 (C02): Measure EACH overflow rank's individual DeviceSynchronize() fence duration (t_r1 - t_r0)
        // separately so an earlier slow rank or managed delay is NEVER attributed to a later idle overflow rank!
        if (any_overflow) {
            const auto t_ovf_start = std::chrono::steady_clock::now();
            for (int r = 0; r < n; ++r) {
                if (!ext_ovf[r]) continue;
                Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
                const auto t_r0 = std::chrono::steady_clock::now();
                if ((size_t) r < impl_->test_delay_ext_sync_ms.size() && impl_->test_delay_ext_sync_ms[(size_t) r] > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(impl_->test_delay_ext_sync_ms[(size_t) r]));
                }
                Q4G_CHECK(Q4G(DeviceSynchronize)());
                const auto t_r1 = std::chrono::steady_clock::now();
                ovf_indiv_us[(size_t) r] = std::chrono::duration<double, std::micro>(t_r1 - t_r0).count();
            }
            const auto t_ovf_end = std::chrono::steady_clock::now();
            dev_wide_wait_us     = std::chrono::duration<double, std::micro>(t_ovf_end - t_ovf_start).count();
        }
    } catch (...) {
        // A05: Ordinary sync_all() failure runs full group abort, retiring streams and latching unsafe endpoints!
        (void) impl_->abort_group_locked(true);
        throw;
    }

    int32_t mgd_slow_r = -1, ext_slow_r = -1, ovf_slow_r = -1, all_slow_r = -1;
    double  mgd_slow_us = -1.0, ext_slow_us = -1.0, ovf_slow_us = -1.0, all_slow_us = -1.0;
    for (int r = 0; r < n; ++r) {
        if (mgd_finish_us[(size_t) r] > mgd_slow_us) {
            mgd_slow_us = mgd_finish_us[(size_t) r];
            mgd_slow_r  = r;
        }
        const bool has_non_ovf_ext = ((ext_counts[r] > 0u || ext_def[r]) && !ext_ovf[r]);
        if (has_non_ovf_ext && ext_finish_us[(size_t) r] > ext_slow_us) {
            ext_slow_us = ext_finish_us[(size_t) r];
            ext_slow_r  = r;
        }
        if (ext_ovf[r] && ovf_indiv_us[(size_t) r] > ovf_slow_us) {
            ovf_slow_us = ovf_indiv_us[(size_t) r];
            ovf_slow_r  = r;
        }
        double total_r = mgd_finish_us[(size_t) r];
        if (has_non_ovf_ext) total_r = std::max(total_r, ext_finish_us[(size_t) r]);
        if (ext_ovf[r]) total_r = std::max(total_r, ovf_indiv_us[(size_t) r]);
        if (total_r > all_slow_us) {
            all_slow_us = total_r;
            all_slow_r  = r;
        }
    }
    impl_->eager_reads_pending = false;
    // N05 / B11 / R55: Consume/invalidate barrier step epoch, expire unclaimed replay tokens, and clear reservations!
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        impl_->expire_replay_scope_locked();
    }
    impl_->bar_step_open       = false;
    impl_->bar_step_stride     = 0u;
    for (int r = 0; r < n; ++r) {
        impl_->bar_rank_last_seq_off[r].store(-1, std::memory_order_release);
    }
    impl_->clear_tracked_streams();
    {
        std::lock_guard<std::mutex> alk(impl_->rank_agree_mu);
        impl_->stats.sync_calls                        += 1u;
        impl_->stats.slowest_rank                       = all_slow_r;
        impl_->stats.slowest_rank_wait_us               = (all_slow_us >= 0.0) ? all_slow_us : 0.0;
        impl_->stats.managed_slowest_rank               = mgd_slow_r;
        impl_->stats.managed_slowest_wait_us            = (mgd_slow_us >= 0.0) ? mgd_slow_us : 0.0;
        impl_->stats.external_slowest_rank              = any_external_non_ovf ? ext_slow_r : -1;
        impl_->stats.external_slowest_wait_us           = (any_external_non_ovf && ext_slow_us >= 0.0) ? ext_slow_us : 0.0;
        impl_->stats.external_overflow_device_sync      = any_overflow;
        impl_->stats.external_device_wide_wait_us       = dev_wide_wait_us;
        impl_->stats.external_overflow_slowest_rank     = any_overflow ? ovf_slow_r : -1;
        impl_->stats.external_overflow_slowest_wait_us  = (any_overflow && ovf_slow_us >= 0.0) ? ovf_slow_us : 0.0;
    }

    // A04: Automatically poll device faults AFTER managed + external streams finish and BEFORE crediting stats!
    BarrierFaultInfo fi{};
    if (impl_->poll_live_fault(&fi)) {
        (void) impl_->abort_group_locked(true);
        throw std::runtime_error("TpA2aCommunicator::sync_all: device barrier/sync fault detected "
                                 "(rank=" + std::to_string(fi.rank) + " peer=" + std::to_string(fi.peer) +
                                 " block=" + std::to_string(fi.block) + " seq_hi=" + std::to_string(fi.seq_hi) +
                                 " seq=" + std::to_string(fi.seq) + ")");
    }
    impl_->credit_pending_fast_ops_locked();
    impl_->commit_rank_accounting_locked(/*require_valid=*/false);
}

bool TpA2aCommunicator::supports_rank_device_sync(size_t n_floats) const {
    if (!impl_) return false;
    q4g_shared_lock slk(impl_->submit_mu);
    return impl_->device_sync_ready && impl_->all_fault_ready && !impl_->quarantined.load(std::memory_order_acquire) &&
           !impl_->fault_latched.load(std::memory_order_acquire) && !impl_->canary_unretired && n_floats > 0u &&
           n_floats <= (size_t) q4k_tp_sync_max_floats;
}

void TpA2aCommunicator::all_reduce_rank_on_stream(int rank,
                                                  void *native_stream,
                                                  const float *in_ptr,
                                                  float *out_ptr,
                                                  size_t n_floats,
                                                  const float *residual_ptr,
                                                  uint64_t group_gen,
                                                  uint64_t capture_uid,
                                                  int capture_queue) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::all_reduce_rank_on_stream: null communicator");
    }
    Impl::LiveRankLaunchSpec sp{};
    sp.rank             = rank;
    sp.stream           = reinterpret_cast<q4g_stream_t>(native_stream);
    sp.in_ptr           = in_ptr;
    sp.out_ptr          = out_ptr;
    sp.res_ptr          = residual_ptr;
    sp.n_floats         = n_floats;
    sp.capture_uid      = capture_uid;
    sp.capture_queue    = capture_queue;
    sp.rec.kind         = Impl::RankOpKind::Regular;
    sp.rec.n_floats     = n_floats;
    sp.rec.has_residual = (residual_ptr != nullptr);
    submit_rank_op_common(*impl_, sp, group_gen, "all_reduce_rank_on_stream");
}

void TpA2aCommunicator::all_reduce_rank_hc_on_stream(int rank,
                                                     void *native_stream,
                                                     const float *in_ptr,
                                                     float *out_ptr,
                                                     size_t n_floats,
                                                     float *hc_streams,
                                                     const float *hc_post,
                                                     const float *hc_norm_w,
                                                     uint32_t hc_E,
                                                     int32_t hc_count,
                                                     float hc_eps,
                                                     uint64_t group_gen,
                                                     uint64_t capture_uid,
                                                     int capture_queue) {
    if (!impl_) {
        throw std::runtime_error("TpA2aCommunicator::all_reduce_rank_hc_on_stream: null communicator");
    }
    Impl::LiveRankLaunchSpec sp{};
    sp.rank             = rank;
    sp.stream           = reinterpret_cast<q4g_stream_t>(native_stream);
    sp.in_ptr           = in_ptr;
    sp.out_ptr          = out_ptr;
    sp.n_floats         = n_floats;
    sp.hc_streams       = hc_streams;
    sp.hc_post          = hc_post;
    sp.hc_norm_w        = hc_norm_w;
    sp.hc_E             = hc_E;
    sp.hc_count         = hc_count;
    sp.hc_eps           = hc_eps;
    sp.capture_uid      = capture_uid;
    sp.capture_queue    = capture_queue;
    sp.rec.kind         = Impl::RankOpKind::Hc;
    sp.rec.n_floats     = n_floats;
    sp.rec.hc_E         = hc_E;
    sp.rec.hc_count     = hc_count;
    sp.rec.hc_has_norm  = (hc_norm_w != nullptr);
    sp.rec.hc_eps_bits  = Impl::canonical_eps_bits(hc_eps);
    sp.rec.has_residual = false;
    submit_rank_op_common(*impl_, sp, group_gen, "all_reduce_rank_hc_on_stream");
}

int TpA2aCommunicator::capture_all_reduce(const std::vector<const float *> &rank_in,
                                          const std::vector<float *> &rank_out,
                                          size_t n_floats,
                                          const std::vector<const float *> &rank_residual) {
    // B05: Hold submit_mu exclusively across admission, drain, AND capture!
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error(
            "TpA2aCommunicator::capture_all_reduce: cannot interpose while rank group lease is active");
    }
    auto peer_lease = impl_->ensure_not_quarantined_and_lease("capture_all_reduce");
    impl_->validate_args(rank_in, rank_out, n_floats, rank_residual);
    const int n = (int) impl_->devices.size();
    if (n_floats == 0u || impl_->active == AllReduceMode::HostSummerBf16) {
        return -1;
    }
    if (n > 1 && !impl_->full_p2p) {
        return -1;
    }

    for (int r = 0; r < n; ++r) {
        Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
        Q4G_CHECK(Q4G(StreamSynchronize)(impl_->streams[(size_t) r]));
        if ((size_t) r < impl_->h2d_streams.size() && impl_->h2d_streams[(size_t) r] != nullptr) {
            Q4G_CHECK(Q4G(StreamSynchronize)(impl_->h2d_streams[(size_t) r]));
        }
    }
    impl_->eager_reads_pending = false;

    Q4G_CHECK(Q4G(SetDevice)(impl_->devices[0]));
    if (Q4G(StreamBeginCapture)(impl_->streams[0], Q4G(StreamCaptureModeRelaxed)) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return -1;
    }

    TpGraphGuard gg{ impl_->devices[0], nullptr };
    try {
#if defined(Q4_GPU_EMU)
        std::vector<q4g_stream_t> emu_st((size_t) n, impl_->streams[0]);
        const q4g_stream_t *      cap_st = emu_st.data();
#else
        const q4g_stream_t *      cap_st = nullptr;
#endif
        if (impl_->active == AllReduceMode::P2pA2aDirect) {
            impl_->enqueue_p2p_direct(rank_in, rank_out, n_floats, rank_residual, true, cap_st);
        } else {
            impl_->enqueue_p2p_copy(rank_in, rank_out, n_floats, rank_residual, true, cap_st);
        }
        Q4G_CHECK(Q4G(SetDevice)(impl_->devices[0]));
        Q4G_CHECK(Q4G(StreamEndCapture)(impl_->streams[0], &gg.g));
    } catch (...) {
        q4g_graph_t discard = nullptr;
        (void) Q4G(SetDevice)(impl_->devices[0]);
        (void) Q4G(StreamEndCapture)(impl_->streams[0], &discard);
        if (discard != nullptr) (void) Q4G(GraphDestroy)(discard);
        (void) Q4G(GetLastError)();
        return -1;
    }

    TpGraphExecGuard xg{ impl_->devices[0], nullptr };
    if (q4g_graph_instantiate(&xg.x, gg.g) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return -1;
    }
    int out_id = -1;
    {
        std::lock_guard<std::mutex> glk(impl_->graphs_mu);
        // R48: Reserve BOTH quarantine teardown capacity AND graphs vector capacity BEFORE releasing xg!
        if (impl_->test_fail_graph_reserve) {
            impl_->test_fail_graph_reserve = false;
            throw std::bad_alloc();
        }
        impl_->ensure_teardown_qnode_capacity(impl_->graphs.size() + 1u);
        impl_->graphs.reserve(impl_->graphs.size() + 1u);

        Impl::GraphSlot slot{};
        slot.exec          = xg.release();
        slot.n_elem        = n_floats;
        slot.live          = true;
        slot.uses_rs_banks = false;
        slot.has_residual  = !rank_residual.empty();
        slot.mode_captured = impl_->active;
        slot.captured_gen  = impl_->direct_alloc_gen.load(std::memory_order_acquire);
        impl_->graphs.push_back(slot);
        out_id = (int) impl_->graphs.size() - 1;
    }
    {
        std::lock_guard<std::mutex> alk(impl_->rank_agree_mu);
        impl_->stats.graph_captures++;
    }
    return out_id;
}

DeferredCreditToken TpA2aCommunicator::replay_captured_deferred_credit(int graph_id) {
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    return replay_captured_submit_locked(*impl_, graph_id);
}

void TpA2aCommunicator::replay_captured(int graph_id) {
    // R45: Single lock covers replay submit + commit atomically.
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const DeferredCreditToken tok = replay_captured_submit_locked(*impl_, graph_id);
    commit_deferred_credit_locked(*impl_, tok);
}

void TpA2aCommunicator::free_captured(int graph_id) {
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    std::lock_guard<std::mutex>    glk(impl_->graphs_mu);
    if (graph_id < 0 || graph_id >= (int) impl_->graphs.size() || !impl_->graphs[(size_t) graph_id].live) {
        return;
    }
    auto &slot = impl_->graphs[(size_t) graph_id];
    if (slot.exec != nullptr) {
        Q4G_CHECK(Q4G(SetDevice)(impl_->devices[0]));
        Q4G_CHECK(Q4G(GraphExecDestroy)(slot.exec));
        slot.exec = nullptr;
    }
    slot.live = false;
}

int TpA2aCommunicator::n_ranks() const { return (int) impl_->devices.size(); }
const std::vector<int> &TpA2aCommunicator::devices() const { return impl_->devices; }
bool TpA2aCommunicator::full_p2p_mesh() const { return impl_->full_p2p; }
bool TpA2aCommunicator::full_p2p_copy_mesh() const { return impl_->full_p2p_copy; }
bool TpA2aCommunicator::uses_non_atomic_2pc() const { return impl_->use_non_atomic_2pc; }
bool TpA2aCommunicator::full_p2p_d2d_pull_mesh() const { return impl_->full_p2p_d2d_pull; }
bool TpA2aCommunicator::fast_1k_host_mapped() const { return impl_ && impl_->fast_1k_host_mapped; }
bool TpA2aCommunicator::nvgw_4gpu_detected() const { return impl_ && impl_->nvgw_topo.valid; }

bool TpA2aCommunicator::p2p_pair(int dst_rank, int src_rank) const {
    const int n = (int) impl_->devices.size();
    if (dst_rank < 0 || dst_rank >= n || src_rank < 0 || src_rank >= n) return false;
    return impl_->p2p_matrix[(size_t) dst_rank * (size_t) n + (size_t) src_rank] != 0u;
}

bool TpA2aCommunicator::p2p_copy_pair(int exec_rank, int remote_rank) const {
    const int n = (int) impl_->devices.size();
    if (exec_rank < 0 || exec_rank >= n || remote_rank < 0 || remote_rank >= n) return false;
    return impl_->p2p_copy_matrix[(size_t) exec_rank * (size_t) n + (size_t) remote_rank] != 0u;
}

bool TpA2aCommunicator::p2p_copy_pull_pair(int exec_rank, int remote_rank) const {
    const int n = (int) impl_->devices.size();
    if (exec_rank < 0 || exec_rank >= n || remote_rank < 0 || remote_rank >= n) return false;
    return impl_->p2p_copy_pull_matrix[(size_t) exec_rank * (size_t) n + (size_t) remote_rank] != 0u;
}

bool TpA2aCommunicator::p2p_d2d_pull_pair(int exec_rank, int remote_rank) const {
    const int n = (int) impl_->devices.size();
    if (exec_rank < 0 || exec_rank >= n || remote_rank < 0 || remote_rank >= n) return false;
    return impl_->p2p_d2d_pull_matrix[(size_t) exec_rank * (size_t) n + (size_t) remote_rank] != 0u;
}

AllReduceMode TpA2aCommunicator::effective_mode() const { return impl_->active; }
size_t TpA2aCommunicator::max_floats() const { return impl_->max_floats; }

void *TpA2aCommunicator::stream_handle(int rank) const {
    if (rank < 0 || rank >= (int) impl_->streams.size()) {
        throw std::out_of_range("TpA2aCommunicator::stream_handle: rank out of range");
    }
    return reinterpret_cast<void *>(impl_->streams[(size_t) rank]);
}

A2aStats TpA2aCommunicator::stats() const {
    return stats_snapshot();
}

A2aStats TpA2aCommunicator::stats_snapshot() const {
    if (!impl_) return A2aStats{};
    std::lock_guard<std::mutex> alk(impl_->rank_agree_mu);
    return impl_->stats;
}

LastCallInfo TpA2aCommunicator::last_call() const {
    if (!impl_) return LastCallInfo{};
    std::lock_guard<std::mutex> alk(impl_->rank_agree_mu);
    return impl_->last_call;
}

void TpA2aCommunicator::reset_stats() {
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->active_group_gen != 0u) {
        throw std::runtime_error("TpA2aCommunicator::reset_stats: cannot interpose while rank group lease is active");
    }
    // R45 / B11: Refuse statistics reset while deferred handoffs are outstanding; otherwise advance
    // reset_epoch and invalidate pending replay tokens and partial plan launch masks!
    if (!impl_->pending_deferred_credits.empty()) {
        throw std::runtime_error(
            "TpA2aCommunicator::reset_stats: cannot reset stats while deferred credit handoffs are outstanding");
    }
    ++impl_->reset_epoch;
    {
        std::lock_guard<std::mutex> plk(impl_->preflight_mu);
        impl_->expire_replay_scope_locked();
    }
    {
        std::lock_guard<std::mutex> alk(impl_->rank_agree_mu);
        impl_->stats     = A2aStats{};
        impl_->last_call = LastCallInfo{};
    }
    impl_->discard_rank_accounting_locked();
}

uint64_t TpA2aCommunicator::instance_id() const {
    return impl_ ? impl_->instance_id : 0u;
}

uint64_t TpA2aCommunicator::alloc_generation() const {
    if (!impl_) return 0u;
    return impl_->alloc_gen.load(std::memory_order_acquire);
}

uint64_t TpA2aCommunicator::direct_graph_generation() const {
    if (!impl_) return 0u;
    return impl_->direct_alloc_gen.load(std::memory_order_acquire);
}

uint64_t TpA2aCommunicator::rs_graph_generation() const {
    if (!impl_) return 0u;
    return impl_->rs_alloc_gen.load(std::memory_order_acquire);
}

uint64_t TpA2aCommunicator::send_bank_wait_count() const {
    if (!impl_) return 0u;
    q4g_shared_lock slk(impl_->submit_mu);
    return impl_->send_bank_waits;
}

uint64_t TpA2aCommunicator::caller_stream_bridge_count() const {
    if (!impl_) return 0u;
    q4g_shared_lock slk(impl_->submit_mu);
    return impl_->caller_stream_bridges;
}

uint64_t TpA2aCommunicator::rank_stream_switch_count() const {
    if (!impl_) return 0u;
    return impl_->rank_stream_switches.load(std::memory_order_acquire);
}

uint64_t TpA2aCommunicator::fast_1k_bank_wait_count() const {
    if (!impl_) return 0u;
    q4g_shared_lock slk(impl_->submit_mu);
    return impl_->fast_bank_waits;
}

uint64_t TpA2aCommunicator::gpu_launch_count() const {
    if (!impl_) return 0u;
    return impl_->gpu_launches.load(std::memory_order_acquire);
}

size_t TpA2aCommunicator::tracked_stream_count(int rank) const {
    if (!impl_ || rank < 0 || rank >= (int) impl_->devices.size()) return 0u;
    std::lock_guard<std::mutex> lk(impl_->stream_track_mu);
    return impl_->touched_stream_count[rank] + (impl_->touched_default_stream[rank] ? 1u : 0u);
}

// R35: Race-free atomic load of pending rank op count against concurrent rank submissions and reset!
size_t TpA2aCommunicator::pending_rank_op_count(int rank) const {
    if (!impl_ || rank < 0 || rank >= (int) impl_->rank_acct.size()) return 0u;
    return impl_->rank_acct[(size_t) rank].pending_count.load(std::memory_order_acquire);
}

size_t TpA2aCommunicator::pending_replay_launch_count() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    size_t cnt = 0u;
    for (const auto & rl : impl_->pending_replay_launches) {
        if (!rl.consumed) ++cnt;
    }
    return cnt;
}

bool TpA2aCommunicator::peer_disabled() const {
    return impl_ && impl_->peer_disabled;
}

bool TpA2aCommunicator::is_quarantined() const {
    if (!impl_) return false;
    return impl_->quarantined.load(std::memory_order_acquire) ||
           impl_->fault_latched.load(std::memory_order_acquire) ||
           impl_->needs_refill_latched.load(std::memory_order_acquire) ||
           impl_->canary_unretired ||
           impl_->host_pool.is_poisoned() || impl_->rank_pool.is_poisoned();
}

bool TpA2aCommunicator::drain_unsafe_any() const {
    if (!impl_) return false;
    if (impl_->drain_unresolved.load(std::memory_order_acquire) ||
        impl_->drain_pending_count.load(std::memory_order_acquire) > 0u) {
        return true;
    }
    const int n = (int) impl_->devices.size();
    for (int r = 0; r < n; ++r) {
        if (impl_->drain_unsafe_rank_flag[r].load(std::memory_order_acquire) != 0u) return true;
    }
    return false;
}

bool TpA2aCommunicator::drain_unsafe_rank(int rank) const {
    if (!impl_ || rank < 0 || rank >= (int) impl_->devices.size()) return false;
    if (impl_->drain_unresolved.load(std::memory_order_acquire) ||
        impl_->drain_pending_count.load(std::memory_order_acquire) > 0u) {
        return true;
    }
    return impl_->drain_unsafe_rank_flag[rank].load(std::memory_order_acquire) != 0u;
}

void TpA2aCommunicator::set_test_fail_stripe(int stripe_idx, int stage) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_stripe_idx   = stripe_idx;
    impl_->test_fail_stripe_stage = stage;
}

void TpA2aCommunicator::set_test_fail_retire(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_retire = fail;
}

void TpA2aCommunicator::set_test_fail_sync_all(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_sync_all = fail;
}

void TpA2aCommunicator::set_test_fail_replay_bank_record(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_replay_bank_record = fail;
}

void TpA2aCommunicator::set_test_force_multi_numa(bool enable) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->is_multi_numa = enable;
    if (enable && !impl_->host_summer_alloc) {
        impl_->ensure_host_summer_buffers(-1, -1, -1);
    }
}

void TpA2aCommunicator::set_test_inject_fault(uint32_t rank, uint32_t peer, uint32_t block, uint32_t algo_id) {
    if (!impl_ || impl_->h_fault == nullptr) return;
    // Allow concurrent fault injection during active rank polls without blocking on submit_mu.
    const uint32_t r = (rank < (uint32_t) impl_->devices.size()) ? rank : 0u;
    uint32_t *     f = impl_->h_fault + (size_t) r * (size_t) q4k_tp_fault_words;
    f[1]             = 42u;
    f[2]             = rank;
    f[3]             = peer;
    f[4]             = block;
    f[5]             = 0u;
    f[6]             = algo_id;
    f[7]             = q4k_tp_fault_timeout;
    q4g_tp_host_store_rel_u32(&f[0], 1u);
}

void TpA2aCommunicator::set_test_fail_rank_spawn_at(int rank) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->rank_pool.set_test_fail_spawn_at(rank);
}

void TpA2aCommunicator::set_test_fail_rank_bind_at(int rank) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->rank_pool.set_test_fail_bind_at(rank);
}

void TpA2aCommunicator::set_test_fail_launch_rank(int rank) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_launch_rank = rank;
}

void TpA2aCommunicator::set_test_delay_rank_sync_ms(int rank, int ms) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (rank >= 0 && (size_t) rank < impl_->test_delay_rank_sync_ms.size()) {
        impl_->test_delay_rank_sync_ms[(size_t) rank] = ms;
    }
}

void TpA2aCommunicator::set_test_delay_ext_sync_ms(int rank, int ms) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (rank >= 0 && (size_t) rank < impl_->test_delay_ext_sync_ms.size()) {
        impl_->test_delay_ext_sync_ms[(size_t) rank] = ms;
    }
}

void TpA2aCommunicator::set_test_striped_min_floats(size_t min_floats) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_striped_min_floats = min_floats;
}

void TpA2aCommunicator::set_test_hold_retire_not_ready(bool hold) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_hold_retire_not_ready = hold;
}

void TpA2aCommunicator::set_test_emu_single_rank_launch(bool enable) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_emu_single_rank_launch = enable;
}

void TpA2aCommunicator::set_test_2pc_hooks_emu(Tp2pcHookFn pre_decide, Tp2pcHookFn pre_copy, void * ud) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_2pc_pre_decide = pre_decide;
    impl_->test_2pc_pre_copy   = pre_copy;
    impl_->test_2pc_hook_ud    = ud;
}

void TpA2aCommunicator::set_test_2pc_post_vote_hook_emu(Tp2pcHookFn post_vote, void * ud) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_2pc_post_vote = post_vote;
    impl_->test_2pc_hook_ud   = ud;
}

void TpA2aCommunicator::set_test_fail_graph_reserve(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_graph_reserve = fail;
}

void TpA2aCommunicator::set_test_fail_retire_query_fatal(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_retire_query_fatal = fail;
}

void TpA2aCommunicator::set_test_fail_rank_ev_record(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_rank_ev_record = fail;
}

void TpA2aCommunicator::set_test_pause_before_rank_ev_record(bool enable) {
    if (!impl_) return;
    if (enable) {
        impl_->rank_ev_pause_arrived.store(false, std::memory_order_release);
    }
    impl_->test_pause_before_rank_ev_rec.store(enable, std::memory_order_release);
}

bool TpA2aCommunicator::test_rank_ev_pause_arrived() const {
    if (!impl_) return false;
    return impl_->rank_ev_pause_arrived.load(std::memory_order_acquire);
}

void TpA2aCommunicator::test_poll_retire_completed_groups() {
    if (!impl_) return;
    q4g_shared_lock slk(impl_->submit_mu);
    impl_->try_retire_completed_groups_locked();
}

void TpA2aCommunicator::set_test_delay_exclusive_abort_ms(int ms) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_delay_exclusive_abort_ms = ms;
}

void TpA2aCommunicator::set_test_fail_deferred_credit_reserve(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_deferred_credit_reserve = fail;
}

void TpA2aCommunicator::set_test_fail_replay_admit_reserve(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_replay_admit_reserve = fail;
}

void TpA2aCommunicator::set_test_fail_replay_commit(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_replay_commit = fail;
}

void TpA2aCommunicator::set_test_fail_bind_alloc(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_bind_alloc = fail;
}

void TpA2aCommunicator::set_test_pause_before_retire_query(bool enable) {
    if (!impl_) return;
    if (enable) {
        impl_->retire_query_pause_arrived.store(false, std::memory_order_release);
    }
    impl_->test_pause_before_retire_query.store(enable, std::memory_order_release);
}

bool TpA2aCommunicator::test_retire_query_pause_arrived() const {
    if (!impl_) return false;
    return impl_->retire_query_pause_arrived.load(std::memory_order_acquire);
}

void TpA2aCommunicator::set_test_pause_rank0_after_preflight(bool enable) {
    if (!impl_) return;
    if (enable) {
        impl_->rank0_after_preflight_arrived.store(false, std::memory_order_release);
    }
    impl_->test_pause_rank0_after_preflight.store(enable, std::memory_order_release);
}

bool TpA2aCommunicator::test_rank0_after_preflight_arrived() const {
    if (!impl_) return false;
    return impl_->rank0_after_preflight_arrived.load(std::memory_order_acquire);
}

void TpA2aCommunicator::set_test_fail_capture_query(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_capture_query = fail;
}

void TpA2aCommunicator::set_test_delay_ext_stream_reclaim(void * stream, bool hold) {
    q4g_tp_set_ext_stream_delayed(reinterpret_cast<q4g_stream_t>(stream), hold);
}

void TpA2aCommunicator::set_test_force_host_sum_threads(int threads) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_force_host_sum_threads = threads;
}

int TpA2aCommunicator::last_host_sum_workers_used() const {
    if (!impl_) return 0;
    return impl_->host_pool.last_workers_used();
}

void TpA2aCommunicator::set_test_fail_stream_switch(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_stream_switch = fail;
}

void TpA2aCommunicator::set_test_fail_canary_record_exc(bool fail) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    impl_->test_fail_canary_record_exc = fail;
}

void TpA2aCommunicator::set_test_fault_poll_barrier(int expected_waiters) {
    if (!impl_) return;
    std::lock_guard<std::mutex> blk(impl_->test_fault_barrier_mu);
    impl_->test_fault_barrier_target  = expected_waiters;
    impl_->test_fault_barrier_arrived = 0;
    if (expected_waiters <= 0) {
        impl_->test_fault_barrier_cv.notify_all();
    }
}

size_t TpA2aCommunicator::live_captured_graph_count() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> glk(impl_->graphs_mu);
    size_t cnt = 0u;
    for (const auto & g : impl_->graphs) {
        if (g.live) ++cnt;
    }
    return cnt;
}

size_t TpA2aCommunicator::live_capture_plan_count() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> plk(impl_->preflight_mu);
    size_t cnt = 0u;
    for (const auto & p : impl_->captured_plans) {
        if (p.valid && !p.destroyed) ++cnt;
    }
    return cnt;
}

void TpA2aCommunicator::set_test_force_hier_islands(const std::vector<int> & numa_nodes) {
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const int n = (int) impl_->devices.size();
    if ((int) numa_nodes.size() != n || n < 4) {
        impl_->hier_enabled = false;
        return;
    }
    std::vector<int> uniq;
    for (int nd : numa_nodes) {
        if (nd >= 0 && std::find(uniq.begin(), uniq.end(), nd) == uniq.end()) uniq.push_back(nd);
    }
    if (uniq.size() != 2u) {
        impl_->hier_enabled = false;
        return;
    }
    uint32_t mask0 = 0u, mask1 = 0u;
    int32_t  cnt0 = 0, cnt1 = 0;
    bool     all_mapped = true;
    impl_->hier_my_isl.assign((size_t) n, -1);
    for (int r = 0; r < n; ++r) {
        if (numa_nodes[(size_t) r] == uniq[0]) {
            mask0 |= (1u << (uint32_t) r);
            impl_->hier_isl0[cnt0++]       = (uint8_t) r;
            impl_->hier_my_isl[(size_t) r] = 0;
        } else if (numa_nodes[(size_t) r] == uniq[1]) {
            mask1 |= (1u << (uint32_t) r);
            impl_->hier_isl1[cnt1++]       = (uint8_t) r;
            impl_->hier_my_isl[(size_t) r] = 1;
        } else {
            all_mapped = false;
            break;
        }
    }
    if (all_mapped && cnt0 > 0 && cnt1 > 0 && (cnt0 + cnt1) == n) {
        impl_->hier_enabled = true;
        impl_->hier_mask0   = mask0;
        impl_->hier_mask1   = mask1;
        impl_->hier_cnt0    = cnt0;
        impl_->hier_cnt1    = cnt1;
    } else {
        impl_->hier_enabled = false;
        impl_->hier_my_isl.assign((size_t) n, -1);
    }
}

void TpA2aCommunicator::test_enable_device_sync_emu() {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->device_sync_ready) return;
    const int n = (int) impl_->devices.size();
    if (n < 2 || !impl_->all_fault_ready) return;
    const size_t sync_recv_bytes  = (size_t) n * (size_t) q4k_tp_sync_max_floats * sizeof(uint16_t);
    const size_t sync_flags_bytes = (size_t) q4k_tp_sync_max_blocks * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
    const size_t sync_seq_bytes   = (size_t) q4k_tp_sync_max_blocks * sizeof(uint64_t);
    const size_t sync_stage_bytes = (size_t) q4k_tp_sync_max_floats * sizeof(float);
    const size_t votes_bytes      = (size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
    const size_t decs_bytes       = (size_t) q4k_tp_2pc_slots * sizeof(uint64_t);
    for (int r = 0; r < n; ++r) {
        Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_recv[0][(size_t) r]), sync_recv_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_recv[1][(size_t) r]), sync_recv_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_flags[(size_t) r]), sync_flags_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_seq[(size_t) r]), sync_seq_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_stage[(size_t) r]), sync_stage_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_commit_decisions[(size_t) r]), decs_bytes));
        if (r == 0) {
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_commit_votes[0]), votes_bytes));
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_coord_decisions[0]), decs_bytes));
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_sync_commit_acks[0]), votes_bytes));
            Q4G_CHECK(Q4G(Memset)(impl_->d_sync_commit_votes[0], 0, votes_bytes));
            Q4G_CHECK(Q4G(Memset)(impl_->d_sync_coord_decisions[0], 0, decs_bytes));
            Q4G_CHECK(Q4G(Memset)(impl_->d_sync_commit_acks[0], 0, votes_bytes));
        }
        Q4G_CHECK(Q4G(Memset)(impl_->d_sync_flags[(size_t) r], 0, sync_flags_bytes));
        Q4G_CHECK(Q4G(Memset)(impl_->d_sync_seq[(size_t) r], 0, sync_seq_bytes));
        Q4G_CHECK(Q4G(Memset)(impl_->d_sync_commit_decisions[(size_t) r], 0, decs_bytes));
    }
    if (impl_->sync_timeout_ticks == 0u) impl_->sync_timeout_ticks = 64u;
    impl_->device_sync_ready = true;
    impl_->ensure_teardown_qnode_capacity();
#endif
}

void TpA2aCommunicator::test_enable_graph_barrier_emu() {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->bar_ready) return;
    const int n = (int) impl_->devices.size();
    if (n < 2 || !impl_->all_fault_ready) return;
    const size_t bmax       = std::min<size_t>(std::max<size_t>(impl_->max_floats, 4096u), 32768u);
    const size_t bstr       = (bmax + 7u) & ~7ull;
    const size_t recv_tot_b = (size_t) n * (size_t) q4k_tp_bar_slots * bstr * sizeof(uint16_t);
    const size_t flag_tot_b = (size_t) n * (size_t) q4k_tp_bar_slots * (size_t) q4k_tp_bar_max_blocks *
                              (size_t) q4k_tp_bar_flag_stride * sizeof(uint32_t);
    const size_t stage_b    = bstr * sizeof(float);
    const size_t votes_b    = (size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
    const size_t decs_b     = (size_t) q4k_tp_2pc_slots * sizeof(uint64_t);
    impl_->d_bar_recv_bf16.assign((size_t) n, nullptr);
    impl_->d_bar_flags.assign((size_t) n, nullptr);
    impl_->d_bar_seq.assign((size_t) n, nullptr);
    impl_->d_bar_stage.assign((size_t) n, nullptr);
    impl_->d_bar_commit_votes.assign((size_t) n, nullptr);
    impl_->d_bar_coord_decisions.assign((size_t) n, nullptr);
    impl_->d_bar_commit_acks.assign((size_t) n, nullptr);
    impl_->d_bar_commit_decisions.assign((size_t) n, nullptr);
    for (int r = 0; r < n; ++r) {
        Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_recv_bf16[(size_t) r]), recv_tot_b));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_flags[(size_t) r]), flag_tot_b));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_seq[(size_t) r]), sizeof(uint32_t)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_stage[(size_t) r]), stage_b));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_commit_decisions[(size_t) r]), decs_b));
        if (r == 0) {
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_commit_votes[0]), votes_b));
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_coord_decisions[0]), decs_b));
            Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_bar_commit_acks[0]), votes_b));
            Q4G_CHECK(Q4G(Memset)(impl_->d_bar_commit_votes[0], 0, votes_b));
            Q4G_CHECK(Q4G(Memset)(impl_->d_bar_coord_decisions[0], 0, decs_b));
            Q4G_CHECK(Q4G(Memset)(impl_->d_bar_commit_acks[0], 0, votes_b));
        }
        Q4G_CHECK(Q4G(Memset)(impl_->d_bar_recv_bf16[(size_t) r], 0, recv_tot_b));
        Q4G_CHECK(Q4G(Memset)(impl_->d_bar_flags[(size_t) r], 0, flag_tot_b));
        Q4G_CHECK(Q4G(Memset)(impl_->d_bar_seq[(size_t) r], 0, sizeof(uint32_t)));
        Q4G_CHECK(Q4G(Memset)(impl_->d_bar_commit_decisions[(size_t) r], 0, decs_b));
    }
    impl_->bar_max_floats  = bmax;
    impl_->bar_slot_stride = bstr;
    impl_->bar_host_seq    = 1u;
    impl_->bar_step_stride = 0u;
    if (impl_->bar_timeout_ticks == 0u) impl_->bar_timeout_ticks = 64u;
    impl_->bar_ready = true;
    impl_->ensure_teardown_qnode_capacity();
#endif
}

void TpA2aCommunicator::test_enable_fast_1k_emu() {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (impl_->fast_1k_enabled) return;
    const int n = (int) impl_->devices.size();
    if (n < 2 || !impl_->all_fault_ready) return;
    const size_t fast_slot_b = (size_t) n * kFast1kMaxFloats * sizeof(uint16_t);
    const size_t flag_b      = (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
    const size_t stage_b     = kFast1kMaxFloats * sizeof(float);
    const size_t votes_b     = (size_t) q4k_tp_2pc_slots * (size_t) q4k_tp_max_ranks * sizeof(uint64_t);
    const size_t decs_b      = (size_t) q4k_tp_2pc_slots * sizeof(uint64_t);
    const int    hm_mode     = q4g_tp_fast_hostmap_mode();
    const bool   use_hm      = (hm_mode == 1) || (hm_mode == 2 && impl_->is_multi_numa && n >= 5);
    if (use_hm) {
        const Impl::FastHostLayout layout = Impl::compute_fast_host_layout(n, /*include_2pc=*/true);
        for (int sl = 0; sl < 2; ++sl) {
            void * hm_raw = nullptr;
            Q4G_CHECK(q4g_malloc_host_mapped(&hm_raw, layout.total_bytes));
            impl_->h_fast_host_mem[sl] = static_cast<uint8_t *>(hm_raw);
            std::memset(impl_->h_fast_host_mem[sl], 0, layout.total_bytes);
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
                void * dp_base = nullptr;
                Q4G_CHECK(q4g_host_device_ptr(&dp_base, impl_->h_fast_host_mem[sl]));
                uint8_t * base = static_cast<uint8_t *>(dp_base);
                impl_->d_fast_host_buf[sl][(size_t) r]       = reinterpret_cast<uint16_t *>(base);
                impl_->d_fast_host_flag[sl][(size_t) r]      = reinterpret_cast<uint64_t *>(base + layout.off_flag);
                impl_->d_fast_host_votes[sl][(size_t) r]     = reinterpret_cast<uint64_t *>(base + layout.off_votes);
                impl_->d_fast_host_coord_dec[sl][(size_t) r] = reinterpret_cast<uint64_t *>(base + layout.off_coord_dec);
                impl_->d_fast_host_acks[sl][(size_t) r]      = reinterpret_cast<uint64_t *>(base + layout.off_acks);
                impl_->d_fast_host_peer_dec[sl][(size_t) r]  = reinterpret_cast<uint64_t *>(base + layout.off_peer_dec);
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_stage[sl][(size_t) r]), stage_b));
            }
        }
        impl_->fast_host_layout        = layout;
        impl_->fast_1k_host_mapped     = true;
        impl_->fast_1k_host_mapped_2pc = true;
    } else {
        for (int sl = 0; sl < 2; ++sl) {
            for (int r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(impl_->devices[(size_t) r]));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_buf[sl][(size_t) r]), fast_slot_b));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_flag[sl][(size_t) r]), flag_b));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_stage[sl][(size_t) r]), stage_b));
                Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_commit_decisions[sl][(size_t) r]), decs_b));
                if (r == 0) {
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_commit_votes[sl][0]), votes_b));
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_coord_decisions[sl][0]), decs_b));
                    Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&impl_->d_fast_commit_acks[sl][0]), votes_b));
                    Q4G_CHECK(Q4G(Memset)(impl_->d_fast_commit_votes[sl][0], 0, votes_b));
                    Q4G_CHECK(Q4G(Memset)(impl_->d_fast_coord_decisions[sl][0], 0, decs_b));
                    Q4G_CHECK(Q4G(Memset)(impl_->d_fast_commit_acks[sl][0], 0, votes_b));
                }
                Q4G_CHECK(Q4G(Memset)(impl_->d_fast_buf[sl][(size_t) r], 0, fast_slot_b));
                Q4G_CHECK(Q4G(Memset)(impl_->d_fast_flag[sl][(size_t) r], 0, flag_b));
                Q4G_CHECK(Q4G(Memset)(impl_->d_fast_commit_decisions[sl][(size_t) r], 0, decs_b));
            }
        }
    }
    if (impl_->fast_1k_timeout_ticks == 0u) impl_->fast_1k_timeout_ticks = 64u;
    impl_->fast_1k_enabled = true;
    impl_->ensure_teardown_qnode_capacity();
#endif
}

bool TpA2aCommunicator::test_run_canary_emu(int kind, int fail_side, int fail_op, int delay_ms,
                                            bool fail_alloc_before_transfer) {
#if defined(Q4_GPU_EMU)
    if (!impl_) return false;
    if (kind == 0 && !impl_->bar_ready) {
        test_enable_graph_barrier_emu();
    } else if ((kind == 1 || kind == 2) && !impl_->device_sync_ready) {
        test_enable_device_sync_emu();
    } else if (kind == 3 && !impl_->fast_1k_enabled) {
        test_enable_fast_1k_emu();
    }
    Impl::CanaryFaultInject inj{};
    inj.fail_side                  = fail_side;
    inj.fail_op                    = fail_op;
    inj.delay_ms                   = delay_ms;
    inj.fail_alloc_before_transfer = fail_alloc_before_transfer;
    const auto ck = static_cast<Impl::CanaryKind>(kind);
    return impl_->run_bounded_canary(ck, *this, inj);
#else
    (void) kind;
    (void) fail_side;
    (void) fail_op;
    (void) delay_ms;
    (void) fail_alloc_before_transfer;
    return false;
#endif
}

void TpA2aCommunicator::test_preseed_sync_flags_emu(uint64_t val, int skip_block) {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const int n = (int) impl_->devices.size();
    for (int r = 0; r < n; ++r) {
        if ((size_t) r >= impl_->d_sync_flags.size() || impl_->d_sync_flags[(size_t) r] == nullptr) continue;
        for (uint32_t bx = 0u; bx < q4k_tp_sync_max_blocks; ++bx) {
            for (int p = 0; p < q4k_tp_max_ranks; ++p) {
                const uint64_t v = ((int) bx == skip_block && p != r) ? 0ull : val;
                impl_->d_sync_flags[(size_t) r][(size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) p] = v;
            }
        }
    }
#else
    (void) val;
    (void) skip_block;
#endif
}

void TpA2aCommunicator::test_preseed_bar_flags_emu(uint32_t seq, int skip_block) {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const int n = (int) impl_->devices.size();
    const uint32_t slot = seq & (uint32_t) (q4k_tp_bar_slots - 1);
    const size_t rank_flag_span = (size_t) q4k_tp_bar_slots * (size_t) q4k_tp_bar_max_blocks *
                                  (size_t) q4k_tp_bar_flag_stride;
    for (int r = 0; r < n; ++r) {
        if ((size_t) r >= impl_->d_bar_flags.size() || impl_->d_bar_flags[(size_t) r] == nullptr) continue;
        for (int p = 0; p < n; ++p) {
            if (p == r) continue;
            for (int bx = 0; bx < q4k_tp_bar_max_blocks; ++bx) {
                const size_t foff = ((size_t) slot * (size_t) q4k_tp_bar_max_blocks + (size_t) bx) *
                                    (size_t) q4k_tp_bar_flag_stride;
                impl_->d_bar_flags[(size_t) r][(size_t) p * rank_flag_span + foff] = (bx == skip_block) ? 0u : seq;
            }
        }
    }
#else
    (void) seq;
    (void) skip_block;
#endif
}

void TpA2aCommunicator::test_preseed_sync_commit_emu(uint64_t gen, bool ok_votes, bool ok_decisions) {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const int      n       = (int) impl_->devices.size();
    const size_t   slot    = (size_t) (gen & (q4k_tp_2pc_slots - 1u));
    const uint64_t vote_ok = (gen == 0ull) ? 0ull : q4k_tp_2pc_ok_vote(gen);
    const uint64_t dec_ok  = (gen == 0ull) ? 0ull : q4k_tp_2pc_commit_token(gen);
    if (!impl_->d_sync_commit_votes.empty() && impl_->d_sync_commit_votes[0] != nullptr) {
        for (int r = 0; r < n; ++r) {
            impl_->d_sync_commit_votes[0][slot * (size_t) q4k_tp_max_ranks + (size_t) r] = ok_votes ? vote_ok : 0ull;
        }
    }
    if (!impl_->d_sync_coord_decisions.empty() && impl_->d_sync_coord_decisions[0] != nullptr) {
        impl_->d_sync_coord_decisions[0][slot] = ok_decisions ? dec_ok : 0ull;
    }
    if (gen == 0ull && !impl_->d_sync_commit_acks.empty() && impl_->d_sync_commit_acks[0] != nullptr) {
        for (int r = 0; r < n; ++r) {
            impl_->d_sync_commit_acks[0][slot * (size_t) q4k_tp_max_ranks + (size_t) r] = 0ull;
        }
    }
    for (int r = 0; r < n; ++r) {
        if ((size_t) r < impl_->d_sync_commit_decisions.size() && impl_->d_sync_commit_decisions[(size_t) r] != nullptr) {
            impl_->d_sync_commit_decisions[(size_t) r][slot] = ok_decisions ? dec_ok : 0ull;
        }
    }
#else
    (void) gen;
    (void) ok_votes;
    (void) ok_decisions;
#endif
}

void TpA2aCommunicator::test_preseed_bar_commit_emu(uint64_t gen, bool ok_votes, bool ok_decisions) {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    const int      n       = (int) impl_->devices.size();
    const size_t   slot    = (size_t) (gen & (q4k_tp_2pc_slots - 1u));
    const uint64_t vote_ok = (gen == 0ull) ? 0ull : q4k_tp_2pc_ok_vote(gen);
    const uint64_t dec_ok  = (gen == 0ull) ? 0ull : q4k_tp_2pc_commit_token(gen);
    if (!impl_->d_bar_commit_votes.empty() && impl_->d_bar_commit_votes[0] != nullptr) {
        for (int r = 0; r < n; ++r) {
            impl_->d_bar_commit_votes[0][slot * (size_t) q4k_tp_max_ranks + (size_t) r] = ok_votes ? vote_ok : 0ull;
        }
    }
    if (!impl_->d_bar_coord_decisions.empty() && impl_->d_bar_coord_decisions[0] != nullptr) {
        impl_->d_bar_coord_decisions[0][slot] = ok_decisions ? dec_ok : 0ull;
    }
    if (gen == 0ull && !impl_->d_bar_commit_acks.empty() && impl_->d_bar_commit_acks[0] != nullptr) {
        for (int r = 0; r < n; ++r) {
            impl_->d_bar_commit_acks[0][slot * (size_t) q4k_tp_max_ranks + (size_t) r] = 0ull;
        }
    }
    for (int r = 0; r < n; ++r) {
        if ((size_t) r < impl_->d_bar_commit_decisions.size() && impl_->d_bar_commit_decisions[(size_t) r] != nullptr) {
            impl_->d_bar_commit_decisions[(size_t) r][slot] = ok_decisions ? dec_ok : 0ull;
        }
    }
#else
    (void) gen;
    (void) ok_votes;
    (void) ok_decisions;
#endif
}

void TpA2aCommunicator::test_preseed_sync_fault_winner_emu(int rank, uint32_t val) {
#if defined(Q4_GPU_EMU)
    if (!impl_) return;
    std::unique_lock<q4g_rw_mutex> slk(impl_->submit_mu);
    if (rank >= 0 && (size_t) rank < impl_->d_fault_winner.size() && impl_->d_fault_winner[(size_t) rank] != nullptr) {
        impl_->d_fault_winner[(size_t) rank][0] = val;
    }
#else
    (void) rank;
    (void) val;
#endif
}

uint64_t TpA2aCommunicator::test_read_sync_seq_emu(int rank) const {
#if defined(Q4_GPU_EMU)
    if (!impl_) return 0ull;
    q4g_shared_lock slk(impl_->submit_mu);
    if (rank < 0 || (size_t) rank >= impl_->d_sync_seq.size() || impl_->d_sync_seq[(size_t) rank] == nullptr) {
        return 0ull;
    }
    return impl_->d_sync_seq[(size_t) rank][0];
#else
    (void) rank;
    return 0ull;
#endif
}

TpInternalPoolTestReport tp_run_internal_pool_selftests() {
    TpInternalPoolTestReport rep{};

    // 0. A01 / B03: Strict unsigned watchdog / timeout parser rejects malformed, signed, trailing-garbage, overflow.
    {
        bool ok = true;
        ok = ok && (q4g_tp_parse_u64_strict(nullptr, 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("", 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("abc", 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("-1", 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("+100", 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("10ms", 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("0", 2000ull, false, 60000ull) == 2000ull);
        ok = ok && (q4g_tp_parse_u64_strict("0", 30000ull, true, 3600000ull) == 0ull);
        ok = ok && (q4g_tp_parse_u64_strict("999999999999999999999999", 30000ull, true, 3600000ull) == 30000ull);
        ok = ok && (q4g_tp_parse_u64_strict("250", 30000ull, true, 3600000ull) == 250ull);
        rep.passed_malformed_watchdog = ok;
    }

    // 1. TpHostSummerPool: BF16 & Q8S512 alternating widths (1, 2, 4, 8, 2, 1) exact full-range parity.
    {
        TpHostSummerPool pool;
        constexpr int    kNr    = 4;
        constexpr size_t kNf    = 65536u;
        std::vector<std::vector<uint16_t>> srcs(kNr, std::vector<uint16_t>(kNf));
        const uint16_t *                   ptrs[kNr];
        for (int r = 0; r < kNr; ++r) {
            for (size_t i = 0; i < kNf; ++i) {
                const float v = (float) (((int) (i % 97u) - 48) * 0.0625f + (float) (r + 1) * 0.125f);
                srcs[(size_t) r][i] = q4::fp32_to_bf16(v);
            }
            ptrs[r] = srcs[(size_t) r].data();
        }
        std::vector<uint16_t> ref0(kNf, 0u), out0(kNf, 0u), out1(kNf, 0u);
        q4g_tp_sum_bf16_chunk(ptrs, ref0.data(), nullptr, kNr, 0u, kNf);
        const int widths[] = { 1, 2, 4, 8, 2, 1, 6, 4 };
        bool      ok       = true;
        for (int w : widths) {
            std::fill(out0.begin(), out0.end(), 0u);
            std::fill(out1.begin(), out1.end(), 0u);
            pool.run_range(ptrs, out0.data(), out1.data(), kNr, 0u, kNf, w);
            if (out0 != ref0 || out1 != ref0) ok = false;
        }
        rep.passed_bf16_widths = ok;

        constexpr size_t kSb = 128u;
        std::vector<std::vector<uint8_t>> qsrcs(kNr, std::vector<uint8_t>(kSb * (size_t) q4k_tp_q8s512_bytes));
        const uint8_t *                   qptrs[kNr];
        for (int r = 0; r < kNr; ++r) {
            for (size_t sb = 0; sb < kSb; ++sb) {
                const size_t off = sb * (size_t) q4k_tp_q8s512_bytes;
                auto * dq = reinterpret_cast<int8_t *>(qsrcs[(size_t) r].data() + off);
                auto * dd = reinterpret_cast<uint16_t *>(qsrcs[(size_t) r].data() + off + 512u);
                for (int b = 0; b < 16; ++b) {
                    dd[b] = q4::fp32_to_bf16(0.01f * (float) (r + 1 + (b & 3)));
                    for (int k = 0; k < 32; ++k) {
                        dq[b * 32 + k] = (int8_t) (((int) ((sb + (size_t) b + (size_t) k + (size_t) r) % 201u)) - 100);
                    }
                }
            }
            qptrs[r] = qsrcs[(size_t) r].data();
        }
        std::vector<uint8_t> qref(kSb * (size_t) q4k_tp_q8s512_bytes, 0u);
        std::vector<uint8_t> qout0(qref.size(), 0u), qout1(qref.size(), 0u);
        q4g_tp_sum_q8s512_chunk(qptrs, qref.data(), nullptr, kNr, 0u, kSb);
        bool qok = true;
        for (int w : widths) {
            if (!qout0.empty()) std::memset(qout0.data(), 0, qout0.size());
            if (!qout1.empty()) std::memset(qout1.data(), 0, qout1.size());
            pool.run_q8s512_range(qptrs, qout0.data(), qout1.data(), kNr, 0u, kSb, w);
            if (qout0 != qref || qout1 != qref) qok = false;
        }
        rep.passed_q8s512_widths = qok;
    }

    // 2. TpHostSummerPool: coordinated pre-sleep lost-wakeup latch (full-range verification).
    {
        TpHostSummerPool pool;
        pool.set_test_spin_iters(0);
        std::atomic<int> locked_sleepers{0};
        pool.set_test_wait_lock_hook([&](int) {
            locked_sleepers.fetch_add(1, std::memory_order_release);
        });
        pool.set_test_pre_sleep_hook([](int w) {
            if (w & 1) std::this_thread::yield();
        });
        constexpr size_t kNf = 32768u;
        std::vector<uint16_t> s0(kNf, q4::fp32_to_bf16(1.0f));
        std::vector<uint16_t> s1(kNf, q4::fp32_to_bf16(2.0f));
        std::vector<uint16_t> out(kNf, 0u);
        const uint16_t * ptrs[2] = { s0.data(), s1.data() };
        const uint16_t   expect  = q4::fp32_to_bf16(3.0f);
        bool             ok      = true;
        for (int it = 0; it < 60; ++it) {
            std::fill(out.begin(), out.end(), 0u);
            pool.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, (it & 1) ? 4 : 6);
            for (size_t i = 0; i < kNf; ++i) {
                if (out[i] != expect) { ok = false; break; }
            }
        }
        pool.set_test_wait_lock_hook(nullptr);
        pool.set_test_pre_sleep_hook(nullptr);
        rep.passed_pre_sleep_race = ok && (locked_sleepers.load(std::memory_order_acquire) > 0);
    }

    // 3. TpHostSummerPool: thread creation failure rollback + recovery at smaller & full widths (full-range check).
    {
        TpHostSummerPool pool;
        pool.set_test_fail_spawn_at(3);
        constexpr size_t kNf = 32768u;
        std::vector<uint16_t> s0(kNf, q4::fp32_to_bf16(1.5f));
        std::vector<uint16_t> s1(kNf, q4::fp32_to_bf16(2.5f));
        std::vector<uint16_t> out(kNf, 0u);
        const uint16_t * ptrs[2] = { s0.data(), s1.data() };
        const uint16_t   expect  = q4::fp32_to_bf16(4.0f);
        bool caught = false;
        try {
            pool.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 5);
        } catch (const std::runtime_error &) {
            caught = true;
        }
        const bool balanced_after_fail = (pool.worker_count() == pool.slot_count() && pool.worker_count() == 2u);
        pool.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 3);
        bool ok_small = true;
        for (size_t i = 0; i < kNf; ++i) if (out[i] != expect) { ok_small = false; break; }
        std::fill(out.begin(), out.end(), 0u);
        pool.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 5);
        bool ok_full = (pool.worker_count() == 4u && pool.slot_count() == 4u);
        for (size_t i = 0; i < kNf && ok_full; ++i) if (out[i] != expect) ok_full = false;
        rep.passed_spawn_rollback = caught && balanced_after_fail && ok_small && ok_full;
    }

    // 4. N10 / A01: TpHostSummerPool owned pointer-table proof with latch-held worker + caller overwriting
    //    stack_ptrs with a VALID poison buffer (99.0f) while worker is paused BEFORE release -> full-range verify!
    {
        std::mutex              hmu;
        std::condition_variable hcv;
        bool                    entered = false;
        bool                    release = false;
        TpHostSummerPool        pool;
        pool.set_watchdog_ms(25u);
        pool.set_test_pause_hook([&](int w, uint64_t) {
            if (w == 2) {
                std::unique_lock<std::mutex> lk(hmu);
                entered = true;
                hcv.notify_all();
                hcv.wait(lk, [&]() { return release; });
            }
        });
        constexpr size_t      kNf = 32768u;
        std::vector<uint16_t> s0(kNf, q4::fp32_to_bf16(1.0f));
        std::vector<uint16_t> s1(kNf, q4::fp32_to_bf16(2.0f));
        std::vector<uint16_t> poison(kNf, q4::fp32_to_bf16(99.0f));
        std::vector<uint16_t> out(kNf, 0u);
        bool                  timed_out = false;
        {
            const uint16_t * stack_ptrs[2] = { s0.data(), s1.data() };
            try {
                pool.run_range(stack_ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
            } catch (const std::runtime_error &) {
                timed_out = true;
            }
            // Overwrite caller pointer table with valid poison pointers BEFORE releasing the paused worker!
            const uint16_t * volatile * vp = stack_ptrs;
            vp[0] = poison.data();
            vp[1] = poison.data();
        }
        // A01: Even tiny inline shortcuts (n_floats=64, force_threads=1) MUST fail while poisoned!
        const uint16_t * ptrs[2] = { s0.data(), s1.data() };
        bool refused_inline = false;
        try {
            pool.run_range(ptrs, out.data(), nullptr, 2, 0u, 64u, 1);
        } catch (const std::runtime_error &) {
            refused_inline = true;
        }
        bool refused_after = false;
        try {
            pool.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
        } catch (const std::runtime_error &) {
            refused_after = true;
        }
        const bool poisoned = pool.is_poisoned();
        {
            std::lock_guard<std::mutex> lk(hmu);
            release = true;
        }
        hcv.notify_all();
        pool.shutdown();
        const uint16_t expect_sum = q4::fp32_to_bf16(3.0f);
        const uint16_t poison_sum = q4::fp32_to_bf16(198.0f);
        bool           no_poison  = true;
        for (size_t i = 0; i < kNf; ++i) {
            if (out[i] == poison_sum) { no_poison = false; break; }
        }
        bool main_ok = true;
        for (size_t i = 0; i < 8192u; ++i) {
            if (out[i] != expect_sum) { main_ok = false; break; }
        }
        rep.passed_watchdog_quar    = entered && timed_out && poisoned && refused_after && !pool.is_poisoned();
        rep.passed_poison_inline    = refused_inline;
        rep.passed_owned_ptr_tables = entered && timed_out && no_poison && main_ok;
    }

    // 4b. N10: Prove paused running worker REALLY reads owned `srcs_copy` (NOT mutated caller `stack_ptrs`!)
    //     by holding worker 1 inside `test_running_pause_hook`, overwriting `stack_ptrs` to `poison` from a
    //     concurrent observer thread BEFORE releasing worker 1, and checking EVERY element in worker 1's slice!
    //     Uses bounded wait_for + RAII exit release so mutator NEVER hangs even on early cancellation.
    {
        TpHostSummerPool        pool;
        pool.set_watchdog_ms(20u);
        std::mutex              rmu;
        std::condition_variable rcv;
        bool                    w1_entered = false;
        bool                    w1_release = false;
        bool                    run_done   = false;
        std::atomic<bool>       worker_finished{false};
        pool.set_test_running_pause_hook([&](int w, uint64_t) {
            if (w == 1) {
                std::unique_lock<std::mutex> lk(rmu);
                w1_entered = true;
                rcv.notify_all();
                rcv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return w1_release; });
                worker_finished.store(true, std::memory_order_release);
            }
        });
        constexpr size_t      kNf = 32768u;
        std::vector<uint16_t> s0(kNf, q4::fp32_to_bf16(1.5f));
        std::vector<uint16_t> s1(kNf, q4::fp32_to_bf16(2.5f));
        std::vector<uint16_t> poison(kNf, q4::fp32_to_bf16(50.0f));
        std::vector<uint16_t> out(kNf, 0u);
        const uint16_t        expect = q4::fp32_to_bf16(4.0f);
        const uint16_t *      stack_ptrs[2] = { s0.data(), s1.data() };
        std::atomic<bool>     mutated_before_release{false};
        std::thread           mutator([&]() {
            std::unique_lock<std::mutex> lk(rmu);
            rcv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return w1_entered || run_done; });
            if (w1_entered) {
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                stack_ptrs[0] = poison.data();
                stack_ptrs[1] = poison.data();
                mutated_before_release.store(true, std::memory_order_release);
                lk.lock();
            }
            w1_release = true;
            rcv.notify_all();
        });
        bool threw         = false;
        bool joined_before = false;
        try {
            pool.run_range(stack_ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
        } catch (const std::runtime_error &) {
            threw         = true;
            joined_before = worker_finished.load(std::memory_order_acquire);
        }
        {
            std::lock_guard<std::mutex> lk(rmu);
            run_done   = true;
            w1_release = true;
        }
        rcv.notify_all();
        mutator.join();
        bool all_range_ok = true;
        for (size_t i = 0; i < kNf; ++i) {
            if (out[i] != expect) { all_range_ok = false; break; }
        }
        const bool poisoned = pool.is_poisoned();
        pool.shutdown();
        rep.passed_host_running_join =
            threw && joined_before && mutated_before_release.load() && all_range_ok && poisoned;
        rep.passed_owned_ptr_tables = rep.passed_owned_ptr_tables && all_range_ok;
    }

    // 5. TpRankWorkerPool: A02 complete rollback on partial spawn AND bind failure, pre-sleep race,
    //    exception propagation + reuse, and watchdog quarantine.
    {
        TpRankWorkerPool rpool;
        rpool.set_test_spin_iters(0);
        rpool.set_test_pre_sleep_hook([](int r) {
            if (r & 1) std::this_thread::yield();
        });
        std::vector<int> devs = { 0, 0, 0, 0 };
        std::vector<int> numa = { -1, -1, -1, -1 };

        rpool.set_test_fail_spawn_at(2);
        bool spawn_caught = false;
        try {
            rpool.init(devs, numa);
        } catch (const std::runtime_error &) {
            spawn_caught = true;
        }
        const bool rolled_back_spawn = (!rpool.active() && rpool.worker_count() == 0u && rpool.slot_count() == 0u);

        rpool.set_test_fail_bind_at(2);
        bool bind_caught = false;
        try {
            rpool.init(devs, numa);
        } catch (const std::runtime_error &) {
            bind_caught = true;
        }
        const bool rolled_back_bind = (!rpool.active() && rpool.worker_count() == 0u && rpool.slot_count() == 0u);

        rpool.init(devs, numa);
        bool race_ok = spawn_caught && rolled_back_spawn && rpool.active() && (rpool.worker_count() == 4u);
        for (int it = 0; it < 60; ++it) {
            std::atomic<int> sum{0};
            rpool.run([&](int r) { sum.fetch_add(r + 1, std::memory_order_relaxed); });
            if (sum.load() != 10) race_ok = false;
        }
        rpool.set_test_pre_sleep_hook(nullptr);
        rep.passed_rank_pool_race     = race_ok;
        rep.passed_rank_bind_rollback = bind_caught && rolled_back_bind && rpool.active();

        bool err_caught = false;
        try {
            rpool.run([&](int r) {
                if (r == 2) throw std::runtime_error("injected rank pool error");
            });
        } catch (const std::runtime_error &) {
            err_caught = true;
        }
        std::atomic<int> after_sum{0};
        rpool.run([&](int r) { after_sum.fetch_add(r + 1, std::memory_order_relaxed); });

        std::mutex              rmu;
        std::condition_variable rcv;
        bool                    r_rel = false;
        rpool.set_watchdog_ms(25u);
        rpool.set_test_pause_hook([&](int r, uint64_t) {
            if (r == 3) {
                std::unique_lock<std::mutex> lk(rmu);
                rcv.wait(lk, [&]() { return r_rel; });
            }
        });
        bool r_wd_caught = false;
        try {
            rpool.run([](int) {});
        } catch (const std::runtime_error &) {
            r_wd_caught = true;
        }
        const bool r_poisoned = rpool.is_poisoned();
        bool       r_refused  = false;
        try {
            rpool.run([](int) {});
        } catch (const std::runtime_error &) {
            r_refused = true;
        }
        {
            std::lock_guard<std::mutex> lk(rmu);
            r_rel = true;
        }
        rcv.notify_all();
        rpool.shutdown();
        rep.passed_rank_pool_throw = err_caught && (after_sum.load() == 10) && r_wd_caught && r_poisoned && r_refused;
    }

    // 6. A01 / N10: Prove TpRankWorkerPool::wait() JOINS an already-running submitter (kSlotRunning)
    //    writing to borrowed storage BEFORE throwing on timeout, supervisor hook reads worker_count() +
    //    slot_count() + watchdog_ms() without deadlock and fires EXACTLY ONCE, and supervisor spawn failure
    //    after ordinary workers exist rolls back cleanly with ZERO abandoned worker invocations!
    {
        TpRankWorkerPool rpool;
        std::vector<int> devs = { 0, 0, 0, 0 };
        std::vector<int> numa = { -1, -1, -1, -1 };
        rpool.init(devs, numa);
        rpool.set_watchdog_ms(20u);
        std::mutex              smu;
        std::condition_variable scv;
        bool                    escalated_obs   = false;
        bool                    release_worker  = false;
        uint64_t                hook_wd_read    = 0u;
        size_t                  hook_wc_read    = 0u;
        size_t                  hook_sc_read    = 0u;
        rpool.set_escalation_policy(TpRankWorkerPool::EscalationPolicy::InvokeHookAndWait,
                                    [&](uint64_t, uint64_t) {
                                        // A01: Reading watchdog_ms(), worker_count(), and slot_count() from the
                                        // supervisor hook MUST NEVER deadlock!
                                        hook_wd_read = rpool.watchdog_ms();
                                        hook_wc_read = rpool.worker_count();
                                        hook_sc_read = rpool.slot_count();
                                        {
                                            std::lock_guard<std::mutex> lk(smu);
                                            escalated_obs = true;
                                        }
                                        scv.notify_all();
                                    });
        std::atomic<bool> worker_finished{false};
        rpool.set_test_running_pause_hook([&](int r, uint64_t) {
            if (r == 2) {
                std::unique_lock<std::mutex> lk(smu);
                scv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return release_worker; });
                worker_finished.store(true, std::memory_order_release);
            }
        });
        std::thread observer([&]() {
            std::unique_lock<std::mutex> lk(smu);
            scv.wait_for(lk, std::chrono::milliseconds(1500), [&]() { return escalated_obs; });
            release_worker = true;
            scv.notify_all();
        });
        int  borrowed_out[4] = { 0, 0, 0, 0 };
        bool threw           = false;
        bool joined_before   = false;
        try {
            rpool.run([&](int r) { borrowed_out[r] = 100 + r; });
        } catch (const std::runtime_error &) {
            threw         = true;
            joined_before = worker_finished.load(std::memory_order_acquire);
        }
        {
            std::lock_guard<std::mutex> lk(smu);
            release_worker = true;
        }
        scv.notify_all();
        observer.join();
        const bool poisoned     = rpool.is_poisoned();
        const bool wrote_all    = (borrowed_out[0] == 100 && borrowed_out[1] == 101 &&
                                   borrowed_out[2] == 102 && borrowed_out[3] == 103);
        const bool hook_ok      = escalated_obs && (hook_wd_read == 20u) && (hook_wc_read == 4u) &&
                                  (hook_sc_read == 4u) && (rpool.escalation_count() == 1u);
        rpool.shutdown();
        rep.passed_rank_running_join   = threw && joined_before && wrote_all && poisoned;
        rep.passed_supervisor_escalate = hook_ok;
        rep.passed_a01_hook_lockfree   = hook_ok;

        // A01: Inject supervisor spawn failure AFTER ordinary workers already exist in BOTH pools ->
        // ZERO workers may execute the borrowed job, pool rolls back cleanly, and subsequent run succeeds!
        bool rank_pre_pub_ok = false;
        {
            TpRankWorkerPool rp;
            rp.init(devs, numa);
            // Warm up ordinary workers first without supervisor (watchdog == 0), then enable watchdog + fail spawn!
            std::atomic<int> warm{0};
            rp.run([&](int) { warm.fetch_add(1, std::memory_order_relaxed); });
            rp.set_watchdog_ms(20u);
            rp.set_test_fail_supervisor_spawn(true);
            std::atomic<int> leaked_exec{0};
            bool             spawn_threw = false;
            try {
                rp.run([&](int) { leaked_exec.fetch_add(1, std::memory_order_relaxed); });
            } catch (const std::runtime_error &) {
                spawn_threw = true;
            }
            std::atomic<int> retry_exec{0};
            rp.run([&](int) { retry_exec.fetch_add(1, std::memory_order_relaxed); });
            rank_pre_pub_ok = (warm.load() == 4) && spawn_threw && (leaked_exec.load() == 0) &&
                              !rp.is_poisoned() && (retry_exec.load() == 4);
            rp.shutdown();
        }
        bool host_pre_pub_ok = false;
        {
            TpHostSummerPool hp;
            constexpr size_t      kNf = 32768u;
            std::vector<uint16_t> s0(kNf, q4::fp32_to_bf16(1.0f));
            std::vector<uint16_t> s1(kNf, q4::fp32_to_bf16(2.0f));
            std::vector<uint16_t> out(kNf, 0u);
            const uint16_t *      ptrs[2] = { s0.data(), s1.data() };
            hp.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 4);  // spawns 3 workers first (watchdog == 0)
            const size_t wc_before = hp.worker_count();
            std::fill(out.begin(), out.end(), 0u);
            hp.set_watchdog_ms(20u);
            hp.set_test_fail_supervisor_spawn(true);
            bool spawn_threw = false;
            try {
                hp.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
            } catch (const std::runtime_error &) {
                spawn_threw = true;
            }
            bool untouched = true;
            for (size_t i = 0; i < kNf; ++i) {
                if (out[i] != 0u) { untouched = false; break; }
            }
            hp.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
            const uint16_t exp = q4::fp32_to_bf16(3.0f);
            bool           retry_ok = true;
            for (size_t i = 0; i < kNf; ++i) {
                if (out[i] != exp) { retry_ok = false; break; }
            }
            host_pre_pub_ok = (wc_before == 3u) && spawn_threw && untouched && !hp.is_poisoned() && retry_ok;
            hp.shutdown();
        }
        rep.passed_a01_supervisor_pre_pub = rank_pre_pub_ok && host_pre_pub_ok;
    }

    // 7. R37: Infrastructure hook exception BEFORE running transition (in test_pause_hook) AND AFTER running
    //    transition (in test_running_pause_hook) -> BOTH stored before finish-guard ack, collected on wait(),
    //    poisoning the pool and refusing reuse!
    {
        TpRankWorkerPool rpool_pre;
        std::vector<int> devs = { 0, 0, 0, 0 };
        std::vector<int> numa = { -1, -1, -1, -1 };
        rpool_pre.init(devs, numa);
        rpool_pre.set_test_pause_hook([](int r, uint64_t) {
            if (r == 1) throw std::runtime_error("R37 pre-run infra throw");
        });
        bool pre_rank_threw = false;
        try {
            rpool_pre.run([](int) {});
        } catch (const std::runtime_error &) {
            pre_rank_threw = true;
        }
        const bool pre_rank_pois = rpool_pre.is_poisoned();
        bool pre_rank_refused = false;
        try {
            rpool_pre.run([](int) {});
        } catch (const std::runtime_error &) {
            pre_rank_refused = true;
        }
        rpool_pre.shutdown();

        TpHostSummerPool hpool_pre;
        hpool_pre.set_test_pause_hook([](int w, uint64_t) {
            if (w == 1) throw std::runtime_error("R37 host pre-run infra throw");
        });
        constexpr size_t      kNf = 32768u;
        std::vector<uint16_t> s0(kNf, q4::fp32_to_bf16(1.0f));
        std::vector<uint16_t> s1(kNf, q4::fp32_to_bf16(2.0f));
        std::vector<uint16_t> out(kNf, 0u);
        const uint16_t *      ptrs[2] = { s0.data(), s1.data() };
        bool pre_host_threw = false;
        try {
            hpool_pre.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
        } catch (const std::runtime_error &) {
            pre_host_threw = true;
        }
        const bool pre_host_pois = hpool_pre.is_poisoned();
        hpool_pre.shutdown();
        rep.passed_r37_infra_pre_run =
            pre_rank_threw && pre_rank_pois && pre_rank_refused && pre_host_threw && pre_host_pois;

        TpRankWorkerPool rpool_post;
        rpool_post.init(devs, numa);
        rpool_post.set_test_running_pause_hook([](int r, uint64_t) {
            if (r == 2) throw std::runtime_error("R37 post-run infra throw");
        });
        bool post_rank_threw = false;
        try {
            rpool_post.run([](int) {});
        } catch (const std::runtime_error &) {
            post_rank_threw = true;
        }
        const bool post_rank_pois = rpool_post.is_poisoned();
        bool post_rank_refused = false;
        try {
            rpool_post.run([](int) {});
        } catch (const std::runtime_error &) {
            post_rank_refused = true;
        }
        rpool_post.shutdown();

        TpHostSummerPool hpool_post;
        hpool_post.set_test_running_pause_hook([](int w, uint64_t) {
            if (w == 2) throw std::runtime_error("R37 host post-run infra throw");
        });
        bool post_host_threw = false;
        try {
            hpool_post.run_range(ptrs, out.data(), nullptr, 2, 0u, kNf, 4);
        } catch (const std::runtime_error &) {
            post_host_threw = true;
        }
        const bool post_host_pois = hpool_post.is_poisoned();
        hpool_post.shutdown();
        rep.passed_r37_infra_post_run =
            post_rank_threw && post_rank_pois && post_rank_refused && post_host_threw && post_host_pois;
    }

    return rep;
}

void *tp_dev_alloc(int device_id, size_t bytes) {
    void *ptr = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&ptr, bytes));
    return ptr;
}

void tp_dev_free(int device_id, void *ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void tp_copy_h2d(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
}

void tp_copy_d2h(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
namespace {

__device__ __forceinline__ uint16_t nvgw_f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float nvgw_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t nvgw_pack2_bf16(float a, float b) {
    return static_cast<uint32_t>(nvgw_f32_to_bf16(a)) |
           (static_cast<uint32_t>(nvgw_f32_to_bf16(b)) << 16);
}

__device__ __forceinline__ uint4 nvgw_pack8_bf16(const float4 lo, const float4 hi) {
    uint4 out;
    out.x = nvgw_pack2_bf16(lo.x, lo.y);
    out.y = nvgw_pack2_bf16(lo.z, lo.w);
    out.z = nvgw_pack2_bf16(hi.x, hi.y);
    out.w = nvgw_pack2_bf16(hi.z, hi.w);
    return out;
}

__device__ __forceinline__ void nvgw_unpack8_bf16(uint4 v, float4 &lo, float4 &hi) {
    lo.x = nvgw_bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffu));
    lo.y = nvgw_bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
    lo.z = nvgw_bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffu));
    lo.w = nvgw_bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
    hi.x = nvgw_bf16_to_f32(static_cast<uint16_t>(v.z & 0xffffu));
    hi.y = nvgw_bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
    hi.z = nvgw_bf16_to_f32(static_cast<uint16_t>(v.w & 0xffffu));
    hi.w = nvgw_bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ uint4 nvgw_ld_sys_u4(const uint4 *ptr) {
    const volatile uint32_t *p = reinterpret_cast<const volatile uint32_t *>(ptr);
    uint4 v;
    v.x = p[0];
    v.y = p[1];
    v.z = p[2];
    v.w = p[3];
    return v;
}

__device__ __forceinline__ void nvgw_st_flag(uint32_t *ptr, uint32_t seq) {
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t *>(ptr) = seq;
}

__device__ __forceinline__ void nvgw_wait_flag(const uint32_t *ptr, uint32_t seq) {
    const volatile uint32_t *vp = reinterpret_cast<const volatile uint32_t *>(ptr);
    while (*vp != seq) {}
    __threadfence_system();
}

// 128-bit uint4 1-Barrier 0-PCIe NVLink Gateway 4-GPU BF16 AllReduce kernel.
// - nv_cl writes its packed BF16 slice over NVLink P2P to nv_gw (0 bytes over PCIe),
//   waits for nv_gw's NVLink P2P result, and unpacks locally.
// - nv_gw folds nv_cl's slice over NVLink, then participates with nv_p0 and nv_p1 in a
//   3-way 1-barrier host-mapped 128-bit uint4 AllReduce and pushes the final sum back to nv_cl.
__global__ void __launch_bounds__(256)
q4g_tp_nvgw_1bar_4gpu_bf16_kernel(Nvgw1Bar4GpuArgs a) {
    const int n_u4    = static_cast<int>(a.n_floats >> 3);  // 8 floats (8 BF16) per uint4
    const int per_u4  = (n_u4 + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int lo_u4   = min(n_u4, static_cast<int>(blockIdx.x) * per_u4);
    const int hi_u4   = min(n_u4, lo_u4 + per_u4);
    const int tid     = static_cast<int>(threadIdx.x);
    float4 *x4        = reinterpret_cast<float4 *>(a.x);

    if (a.rank == a.topo.nv_cl) {
        uint4 *nv_in_u4  = reinterpret_cast<uint4 *>(a.nv_in);
        uint4 *nv_out_u4 = reinterpret_cast<uint4 *>(a.nv_out);
        for (int u = lo_u4 + tid; u < hi_u4; u += static_cast<int>(blockDim.x)) {
            nv_in_u4[u] = nvgw_pack8_bf16(x4[u * 2], x4[u * 2 + 1]);
        }
        __syncthreads();
        if (tid == 0) {
            nvgw_st_flag(a.nv_flag_in + blockIdx.x, a.seq);
            nvgw_wait_flag(a.nv_flag_out + blockIdx.x, a.seq);
        }
        __syncthreads();
        for (int u = lo_u4 + tid; u < hi_u4; u += static_cast<int>(blockDim.x)) {
            float4 f0, f1;
            nvgw_unpack8_bf16(nvgw_ld_sys_u4(nv_out_u4 + u), f0, f1);
            x4[u * 2]     = f0;
            x4[u * 2 + 1] = f1;
        }
        return;
    }

    const int role    = (a.rank == a.topo.nv_p0) ? 0 : ((a.rank == a.topo.nv_p1) ? 1 : 2);
    const size_t hs_u4 = static_cast<size_t>(a.h_stride) >> 3;
    auto hrow_u4 = [&](int r) -> uint4 * {
        return reinterpret_cast<uint4 *>(a.h_rows) +
               (static_cast<size_t>(r) * static_cast<size_t>(a.slots) + static_cast<size_t>(a.slot)) * hs_u4;
    };
    auto hflg = [&](int r) -> uint32_t * {
        return a.h_flags +
               (((static_cast<size_t>(r) * static_cast<size_t>(a.slots) + static_cast<size_t>(a.slot)) *
                     static_cast<size_t>(a.blocks) +
                 static_cast<size_t>(blockIdx.x)) *
                8u);
    };

    if (role == 2) {
        if (tid == 0) {
            nvgw_wait_flag(a.nv_flag_in + blockIdx.x, a.seq);
        }
        __syncthreads();
        const uint4 *nv_in_u4 = reinterpret_cast<const uint4 *>(a.nv_in);
        uint4 *rm = hrow_u4(2);
        for (int u = lo_u4 + tid; u < hi_u4; u += static_cast<int>(blockDim.x)) {
            float4 c0, c1;
            nvgw_unpack8_bf16(nvgw_ld_sys_u4(nv_in_u4 + u), c0, c1);
            float4 g0 = x4[u * 2];
            float4 g1 = x4[u * 2 + 1];
            g0.x += c0.x; g0.y += c0.y; g0.z += c0.z; g0.w += c0.w;
            g1.x += c1.x; g1.y += c1.y; g1.z += c1.z; g1.w += c1.w;
            rm[u] = nvgw_pack8_bf16(g0, g1);
        }
    } else {
        uint4 *rm = hrow_u4(role);
        for (int u = lo_u4 + tid; u < hi_u4; u += static_cast<int>(blockDim.x)) {
            rm[u] = nvgw_pack8_bf16(x4[u * 2], x4[u * 2 + 1]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        nvgw_st_flag(hflg(role), a.seq);
        for (int r = 0; r < 3; ++r) {
            if (r != role) nvgw_wait_flag(hflg(r), a.seq);
        }
    }
    __syncthreads();

    const uint4 *r0 = hrow_u4(0);
    const uint4 *r1 = hrow_u4(1);
    const uint4 *r2 = hrow_u4(2);
    uint4 *nv_out_u4 = (role == 2) ? reinterpret_cast<uint4 *>(a.nv_out) : nullptr;
    for (int u = lo_u4 + tid; u < hi_u4; u += static_cast<int>(blockDim.x)) {
        float4 a0, a1, b0, b1, c0, c1;
        nvgw_unpack8_bf16(nvgw_ld_sys_u4(r0 + u), a0, a1);
        nvgw_unpack8_bf16(nvgw_ld_sys_u4(r1 + u), b0, b1);
        nvgw_unpack8_bf16(nvgw_ld_sys_u4(r2 + u), c0, c1);
        float4 s0{a0.x + b0.x + c0.x, a0.y + b0.y + c0.y, a0.z + b0.z + c0.z, a0.w + b0.w + c0.w};
        float4 s1{a1.x + b1.x + c1.x, a1.y + b1.y + c1.y, a1.z + b1.z + c1.z, a1.w + b1.w + c1.w};
        x4[u * 2]     = s0;
        x4[u * 2 + 1] = s1;
        if (nv_out_u4 != nullptr) {
            nv_out_u4[u] = nvgw_pack8_bf16(s0, s1);
        }
    }
    if (role == 2) {
        __syncthreads();
        if (tid == 0) {
            nvgw_st_flag(a.nv_flag_out + blockIdx.x, a.seq);
        }
    }
}

}  // namespace
#endif

bool tp_launch_nvgw_1bar_4gpu_bf16(const Nvgw1Bar4GpuArgs &args, void *stream) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (!args.topo.valid || args.x == nullptr || args.h_rows == nullptr || args.h_flags == nullptr ||
        args.nv_in == nullptr || args.nv_out == nullptr || args.nv_flag_in == nullptr ||
        args.nv_flag_out == nullptr || args.n_floats == 0 || (args.n_floats & 7u) != 0u ||
        args.slots <= 0 || args.blocks <= 0) {
        return false;
    }
    const int n_u4 = static_cast<int>(args.n_floats >> 3);
    const int grid = std::max(1, std::min(args.blocks, (n_u4 + 255) / 256));
    Nvgw1Bar4GpuArgs launch_args = args;
    launch_args.blocks = grid;
    q4g_tp_nvgw_1bar_4gpu_bf16_kernel<<<static_cast<unsigned>(grid), 256u, 0,
                                        static_cast<cudaStream_t>(stream)>>>(launch_args);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) args;
    (void) stream;
    return false;
#endif
}

}  // namespace maya::tp
