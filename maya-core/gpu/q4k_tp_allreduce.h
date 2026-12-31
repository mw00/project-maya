// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_tp_allreduce.h - Backend-neutral device kernels for 1-hop P2P All-to-All BF16
// Tensor-Parallel AllReduce, vectorized P2P-push Reduce-Scatter + AllGather (for large
// prefill tensors), graph-capturable single-kernel device-side P2P push-barrier AllReduce
// (for decode/verify windows with zero host sync), and BF16 unpack + residual add for
// pinned host-summer fallback.
//
// Written strictly against q4_gpu.h so the same bodies compile for CUDA, HIP, SYCL, Metal,
// and CPU emulation (-DQ4_GPU_EMU). Fixed rank accumulation order (0 .. n_ranks-1) guarantees
// bit-identical FP32 outputs on every TP rank.
#pragma once

#include "q4_gpu.h"

#include <cstdint>
#if defined(Q4_GPU_EMU)
#    include <atomic>
#endif
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#    include <intrin.h>
#endif

constexpr int      q4k_tp_max_ranks       = 8;
constexpr int      q4k_tp_nt              = 256;
constexpr uint32_t q4k_tp_sync_max_blocks = 16u;
constexpr uint32_t q4k_tp_sync_max_floats = 65536u;  // covers T<=16 * E<=4096 (16*3072 = 49152)
constexpr uint32_t q4k_tp_q8s512_elems    = 512u;
constexpr uint32_t q4k_tp_q8s512_bytes    = 544u;    // 512B int8 + 16x uint16 bf16 scales (32B aligned)
// B10: Shared finite/scale-underflow thresholds for Q8S512 (device, scalar host, AVX-512 host):
// 0x1p-119f (~1.5046e-36f) ensures d = amax / 127 >= FLT_MIN (normal BF16) AND 127 / amax <= 8.44e37f < FLT_MAX.
constexpr float    q4k_tp_q8s512_min_amax = 0x1p-119f;
constexpr float    q4k_tp_q8s512_max_abs  = 3.38953139e38f;  // max finite BF16 (0x7f7f)

struct q4a_tp_pack_q8s512 {
    uint8_t *     dst = nullptr;
    const float * src = nullptr;
    uint32_t      n   = 0;  // multiple of 512
};

struct q4a_tp_unpack_q8s512 {
    float *         dst      = nullptr;
    const uint8_t * src      = nullptr;
    const float *   residual = nullptr;
    uint32_t        n        = 0;  // multiple of 512
};

constexpr int      q4k_tp_bar_slots         = 4;
constexpr int      q4k_tp_bar_max_blocks    = 16;
constexpr int      q4k_tp_bar_flag_stride   = 16;   // 64-byte cache line per flag
constexpr uint32_t q4k_tp_2pc_slots         = 16u;  // A04 / R31: power-of-2 ring of generation-tagged 2PC slots
constexpr uint32_t q4k_tp_fault_words       = 8u;   // {faulted, seq_lo, rank, peer, block, seq_hi, algo_id, status}
constexpr size_t   q4k_tp_sync_lds_bytes    = 64u;  // s_gen(8) + s_red(32) + s_fault_peer(4) + s_abort(4) + pad
constexpr size_t   q4k_tp_bar_lds_bytes     = 64u + 512u * 16u;  // 64B control + 512x uint4 local_pk (N01 / N02)
constexpr uint32_t q4k_tp_algo_barrier      = 1u;
constexpr uint32_t q4k_tp_algo_device_sync  = 2u;
constexpr uint32_t q4k_tp_algo_hier_sync    = 3u;
constexpr uint32_t q4k_tp_algo_fast_1k      = 4u;
constexpr uint32_t q4k_tp_fault_timeout     = 1u;
constexpr uint32_t q4k_tp_fault_peer_abort  = 2u;
constexpr uint32_t q4k_tp_fault_bad_gen     = 3u;   // N05: unexpected generation 0
constexpr uint32_t q4k_tp_fault_dec_lost    = 4u;   // A04: decision slot overwritten before safe observation

// A04: Generation-tagged 64-bit atomic decision token encoding for mutually exclusive COMMIT vs ABORT CAS.
// Low 2 bits: 0/1 = pending/unused, 2 = COMMIT, 3 = ABORT. Upper 62 bits = monotonic generation >= 1.
Q4_HD uint64_t q4k_tp_2pc_commit_token(uint64_t gen) { return (gen << 2) | 2ull; }
Q4_HD uint64_t q4k_tp_2pc_abort_token(uint64_t gen)  { return (gen << 2) | 3ull; }
Q4_HD uint64_t q4k_tp_2pc_ok_vote(uint64_t gen)      { return (gen << 1) | 1ull; }
Q4_HD uint64_t q4k_tp_2pc_abort_vote(uint64_t gen)   { return (gen << 1); }

// A04 / N05 / R31: Single-CTA 2-phase commit agreement header shared by regular, barrier, fast-1k, and HC commits.
// Uses a generation-tagged shared atomic decision word per ring slot (`coord_decisions[gen & 15]`) with mutually
// exclusive PENDING -> COMMIT vs PENDING -> ABORT CAS transitions, plus per-rank local mirror words for fast spinning.
struct q4a_tp_2pc_header {
    const uint64_t * d_seq_u64                        = nullptr;  // if non-null: gen = *d_seq_u64
    const uint32_t * d_seq_u32                        = nullptr;  // else if non-null: gen = (uint64_t)((*d_seq_u32) + seq_off)
    uint64_t         explicit_gen                     = 0;        // else: gen = explicit_gen
    uint32_t         seq_off                          = 0;
    uint64_t *       coord_votes                      = nullptr;  // Rank 0's [q4k_tp_2pc_slots * q4k_tp_max_ranks] vote slots
    uint64_t *       coord_decisions                  = nullptr;  // Rank 0's [q4k_tp_2pc_slots] authoritative CAS decision words
    uint64_t *       coord_acks                       = nullptr;  // Rank 0's [q4k_tp_2pc_slots * q4k_tp_max_ranks] reader-retirement acks (A04)
    uint64_t *       peer_decisions[q4k_tp_max_ranks] = {};       // Rank p's [q4k_tp_2pc_slots] local mirrored decision words
    uint32_t *       d_fault                          = nullptr;  // my rank's host-mapped fault record [8]
    uint32_t *       d_fault_winner                   = nullptr;  // my rank's device-local fault winner flag
    uint64_t         timeout_ticks                    = 0;        // 0 => default (1ULL << 32)
    uint32_t         algo_id                          = 0;
    uint32_t         non_atomic_2pc                   = 0;        // 1 => Access=1, NativeAtomic=0 single-writer 2PC (zero peer CAS)
    int32_t          my_rank                          = 0;
    int32_t          n_ranks                          = 0;
#if defined(Q4_GPU_EMU)
    // Deterministic EMU test hooks for A04 delayed coordinator / post-vote slot collision / R31 delayed stage copy.
    void (*emu_pre_decide_hook)(int32_t rank, uint64_t gen, void * ud) = nullptr;
    void (*emu_post_vote_hook)(int32_t rank, uint64_t gen, void * ud)  = nullptr;
    void (*emu_pre_copy_hook)(int32_t rank, uint64_t gen, void * ud)   = nullptr;
    void * emu_hook_ud                                                 = nullptr;
#endif
};

struct q4a_tp_push_barrier_bf16 {
    const float *    src                         = nullptr;
    float *          dst                         = nullptr;
    float *          stage_dst                   = nullptr;  // A04: stage buffer before 2PC group commit
    const float *    residual                    = nullptr;
    uint16_t *       peer_recv[q4k_tp_max_ranks] = {};  // peer_recv[p]: peer p buffer receiving my_rank (kSlots)
    const uint16_t * my_recv[q4k_tp_max_ranks]   = {};  // my_recv[s]:   my local buffer receiving rank s (kSlots)
    uint32_t *       peer_flag[q4k_tp_max_ranks] = {};  // peer_flag[p]: peer p flag array for my_rank
    const uint32_t * my_flag[q4k_tp_max_ranks]   = {};  // my_flag[s]:   my local flag array for rank s
    const uint32_t * d_seq                       = nullptr;
    uint32_t *       d_fault                     = nullptr;  // [8]: {faulted, seq_lo, rank, peer, block, seq_hi, algo_id, status}
    uint32_t *       d_fault_winner              = nullptr;  // device-local HBM single-winner system-scope CAS flag
    uint64_t         timeout_ticks               = 0;        // 0 => default (1ULL << 32)
    uint32_t         seq_off                     = 0;
    uint32_t         slot_stride_u16             = 0;
    uint32_t         n                           = 0;
    int32_t          my_rank                     = 0;
    int32_t          n_ranks                     = 0;
    q4a_tp_2pc_header inline_2pc                 = {};
    uint32_t         use_inline_2pc              = 0;        // 1 => run 2PC inline in single-CTA fast path before writing dst
};

struct q4a_tp_commit_stage_f32 {
    q4a_tp_2pc_header hdr;
    float *           dst       = nullptr;
    const float *     stage_src = nullptr;
    uint32_t          n         = 0;
};

struct q4a_tp_commit_hc_f32 {
    q4a_tp_2pc_header hdr;
    const float *     stage_src  = nullptr;  // [hc_tokens * hc_E] reduced un-normed FP32
    float *           dst        = nullptr;  // optional un-normed output copy
    float *           hc_streams = nullptr;  // [hc_tokens][hc_count][hc_E]
    const float *     hc_post    = nullptr;  // [hc_tokens][hc_count]
    const float *     hc_norm_w  = nullptr;  // [hc_E] (optional)
    uint32_t          hc_tokens  = 0;
    uint32_t          hc_E       = 0;
    int32_t           hc_count   = 0;
    float             hc_eps     = 1e-5f;
};

struct q4a_tp_pack_bf16 {
    uint16_t *    dst = nullptr;
    const float * src = nullptr;
    uint32_t      n   = 0;
};

struct q4a_tp_pack_push_bf16 {
    uint16_t *    dst[q4k_tp_max_ranks] = {};  // dst[0..n_ranks-1] (local + remote peer buffers)
    const float * src                   = nullptr;
    uint32_t      n                     = 0;
    int32_t       n_ranks               = 0;
};

struct q4a_tp_reduce_bf16 {
    float *          dst                    = nullptr;
    const float *    residual               = nullptr;  // optional; nullptr => no residual add
    const uint16_t * src[q4k_tp_max_ranks]  = {};       // src[0..n_ranks-1] in fixed rank order
    uint32_t         n                      = 0;
    int32_t          n_ranks                = 0;
};

struct q4a_tp_unpack_bf16 {
    float *          dst      = nullptr;
    const uint16_t * src      = nullptr;
    const float *    residual = nullptr;  // optional; nullptr => pure unpack
    uint32_t         n        = 0;
};

// Phase 1 of vectorized P2P-push Reduce-Scatter + AllGather:
// Each rank packs its local FP32 partial to BF16 and pushes chunk p directly into peer p's
// local receive slot via coalesced 16-byte posted P2P writes (zero non-posted P2P reads).
struct q4a_tp_rs_scatter_bf16 {
    const float * src                       = nullptr;
    uint16_t *    dst_peers[q4k_tp_max_ranks] = {};  // dst_peers[p] = peer p's recv slice for my_rank
    uint32_t      n                         = 0;
    uint32_t      chunk_elems               = 0;     // multiple of 8
    int32_t       n_ranks                   = 0;
    int32_t       my_rank                   = 0;
};

// Phase 2 of vectorized P2P-push Reduce-Scatter + AllGather:
// Each rank reduces its owned chunk from local VRAM in exact fixed 0..n_ranks-1 order and
// broadcasts the FP32 result to all peers' output slices via rotated 16-byte posted P2P writes.
struct q4a_tp_rs_reduce_ag_f32 {
    const uint16_t * local_recv               = nullptr;  // [n_ranks][chunk_stride] BF16 in local VRAM
    float *          out_peers[q4k_tp_max_ranks] = {};    // out_peers[p] = rank_out[p] + my_chunk_start
    uint32_t         chunk_len                = 0;
    uint32_t         chunk_stride             = 0;
    int32_t          n_ranks                  = 0;
    int32_t          my_rank                  = 0;
};

// Single-kernel, CUDA-Graph-capturable, double-buffered device-side P2P Push + Local-Flag
// Spin-Barrier + Fixed-Order BF16 Reduce, with optional fused iHC post-norm scatter.
// Zero host synchronization, zero PCIe reads (only posted P2P writes), zero PCIe spin traffic.
struct q4a_tp_push_sync_bf16 {
    const float * src                          = nullptr;
    float *       dst                          = nullptr;
    float *       stage_dst                    = nullptr;  // A04: optional multi-CTA stage buffer before fault-checked commit
    const float * residual                     = nullptr;  // optional; nullptr => no residual add
    uint16_t *    peer_recv0[q4k_tp_max_ranks] = {};       // slot 0: [n_ranks][recv_stride] BF16 on peer p
    uint16_t *    peer_recv1[q4k_tp_max_ranks] = {};       // slot 1: [n_ranks][recv_stride] BF16 on peer p
    uint64_t *    peer_flags[q4k_tp_max_ranks] = {};       // [max_blocks][q4k_tp_max_ranks] monotonic seq on peer p
    uint64_t *    local_seq                    = nullptr;  // [0] unified per-rank logical generation counter (A06)
    uint64_t      explicit_gen                 = 0;        // >0 => override logical generation directly
    uint32_t      use_shared_seq               = 0;        // 1 => local_seq[0] was pre-incremented for all CTAs (A06)
    uint32_t      n                            = 0;
    uint32_t      recv_stride                  = 0;        // >= n (multiple of 8)
    int32_t       n_ranks                      = 0;
    int32_t       my_rank                      = 0;
    // Optional fused iHC post-norm scatter (1 CTA per token, hc_E <= 4096, (hc_E & 7) == 0):
    //   y_norm = rms_norm(y_reduced, hc_norm_w, hc_eps)
    //   hc_streams[t][s][d] += y_norm[t][d] * hc_post[t][s]   (s = 0 .. hc_count-1)
    float *       hc_streams                   = nullptr;
    const float * hc_post                      = nullptr;
    const float * hc_norm_w                    = nullptr;
    uint32_t      hc_E                         = 0;
    int32_t       hc_count                     = 0;
    float         hc_eps                       = 1e-5f;
    // Optional 2-level NUMA-island hierarchy with per-block rotating leaders
    // (packed into u64 scalars so dynamic leader selection uses 0B local stack):
    uint32_t      hier_mask0                   = 0u;
    uint32_t      hier_mask1                   = 0u;
    uint64_t      hier_isl0_packed             = 0ull;  // byte k = k-th rank in island 0
    uint64_t      hier_isl1_packed             = 0ull;  // byte k = k-th rank in island 1
    int32_t       hier_cnt0                    = 0;
    int32_t       hier_cnt1                    = 0;
    int32_t       hier_my_isl                  = -1;  // 0 or 1; < 0 => flat 1-hop mode
    // Bounded peer wait fault reporting (W2 / R7 / N8):
    uint32_t *        d_fault                      = nullptr;  // [8] host-mapped fault record
    uint32_t *        d_fault_winner               = nullptr;  // device-local HBM single-winner CAS flag
    uint64_t          timeout_ticks                = 0;        // 0 => default (1ULL << 32)
    q4a_tp_2pc_header inline_2pc                   = {};
    uint32_t          use_inline_2pc               = 0;        // 1 => run 2PC inline in single-CTA path before publishing outputs
};

Q4_HD uint32_t q4k_tp_grid_x(uint32_t n) {
    if (n == 0u) {
        return 0u;
    }
    // 4 elements per work-item keeps launch overhead tiny at decode sizes (n = 3072..163840)
    // while saturating SMs/CUs on larger prefill tiles.
    const uint32_t per_blk = (uint32_t) q4k_tp_nt * 4u;
    return (n - 1u) / per_blk + 1u;
}

Q4_HD uint32_t q4k_tp_sync_grid_x(uint32_t n) {
    if (n == 0u) return 0u;
    // 1 CTA for n <= 4096 (T=1 decode: 1536 or 3072 floats -> 6-12 elems/thread, 0 inter-CTA overhead).
    // Up to q4k_tp_sync_max_blocks (16) CTAs for T=2..8 verify windows (up to 32768 floats).
    const uint32_t g = (n + 4095u) / 4096u;
    return g > q4k_tp_sync_max_blocks ? q4k_tp_sync_max_blocks : g;
}

Q4_DEV void q4k_tp_threadfence_system() {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    __threadfence_system();
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#elif defined(Q4_GPU_EMU) && !defined(__SANITIZE_THREAD__)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

Q4_DEV uint64_t q4k_tp_clock64() {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return (uint64_t) clock64();
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return (uint64_t) clock64();
#elif defined(Q4_GPU_EMU)
    static std::atomic<uint64_t> emu_clock{0u};
    return emu_clock.fetch_add(1u, std::memory_order_relaxed);
#else
    return 0ull;
#endif
}

// B04: System-scope atomic CAS for per-rank fault winner latch (visible across GPUs and host).
Q4_DEV uint32_t q4k_tp_cas_sys_u32(uint32_t * ptr, uint32_t expected, uint32_t desired) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return atomicCAS_system(ptr, expected, desired);
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    __threadfence_system();
    const uint32_t old = atomicCAS(ptr, expected, desired);
    __threadfence_system();
    return old;
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    uint32_t exp = expected;
    (void) __hip_atomic_compare_exchange_strong(ptr, &exp, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_SYSTEM);
    return exp;
#    else
    __threadfence_system();
    const uint32_t old = atomicCAS(ptr, expected, desired);
    __threadfence_system();
    return old;
#    endif
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32_t>(_InterlockedCompareExchange(
        reinterpret_cast<volatile long *>(ptr), static_cast<long>(desired), static_cast<long>(expected)));
#    else
    uint32_t exp = expected;
    (void) __atomic_compare_exchange_n(ptr, &exp, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return exp;
#    endif
#else
    const uint32_t old = *ptr;
    if (old == expected) *ptr = desired;
    return old;
#endif
}

// B04 / R57: System-scope atomic fetch-add for order-independent two-device probe arrival barriers.
Q4_DEV uint32_t q4k_tp_atomic_add_sys_u32(uint32_t * ptr, uint32_t val) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return atomicAdd_system(ptr, val);
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    __threadfence_system();
    const uint32_t old = atomicAdd(ptr, val);
    __threadfence_system();
    return old;
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    return __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
#    else
    __threadfence_system();
    const uint32_t old = atomicAdd(ptr, val);
    __threadfence_system();
    return old;
#    endif
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32_t>(
        _InterlockedExchangeAdd(reinterpret_cast<volatile long *>(ptr), static_cast<long>(val)));
#    else
    return __atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL);
#    endif
#else
    const uint32_t old = *ptr;
    *ptr               = old + val;
    return old;
#endif
}

// A04 / B04: System-scope 64-bit atomic CAS for mutually exclusive 2PC PENDING -> COMMIT vs PENDING -> ABORT.
Q4_DEV uint64_t q4k_tp_cas_sys_u64(uint64_t * ptr, uint64_t expected, uint64_t desired) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return static_cast<uint64_t>(atomicCAS_system(reinterpret_cast<unsigned long long *>(ptr),
                                                  static_cast<unsigned long long>(expected),
                                                  static_cast<unsigned long long>(desired)));
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    __threadfence_system();
    const uint64_t old = static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(ptr),
                                                         static_cast<unsigned long long>(expected),
                                                         static_cast<unsigned long long>(desired)));
    __threadfence_system();
    return old;
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    uint64_t exp = expected;
    (void) __hip_atomic_compare_exchange_strong(ptr, &exp, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_SYSTEM);
    return exp;
#    else
    __threadfence_system();
    const uint64_t old = static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(ptr),
                                                         static_cast<unsigned long long>(expected),
                                                         static_cast<unsigned long long>(desired)));
    __threadfence_system();
    return old;
#    endif
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint64_t>(_InterlockedCompareExchange64(
        reinterpret_cast<volatile long long *>(ptr), static_cast<long long>(desired),
        static_cast<long long>(expected)));
#    else
    uint64_t exp = expected;
    (void) __atomic_compare_exchange_n(ptr, &exp, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return exp;
#    endif
#else
    const uint64_t old = *ptr;
    if (old == expected) *ptr = desired;
    return old;
#endif
}

// Shared-memory / block-local atomicMin helper (CUDA/HIP/EMU, portable to native MSVC per B12).
Q4_DEV void q4k_tp_atomic_min_u32(uint32_t * ptr, uint32_t val) {
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    (void) atomicMin(ptr, val);
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    long cur = _InterlockedCompareExchange(reinterpret_cast<volatile long *>(ptr), 0L, 0L);
    while (val < static_cast<uint32_t>(cur)) {
        const long prev =
            _InterlockedCompareExchange(reinterpret_cast<volatile long *>(ptr), static_cast<long>(val), cur);
        if (prev == cur) break;
        cur = prev;
    }
#    else
    uint32_t cur = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    while (val < cur) {
        if (__atomic_compare_exchange_n(ptr, &cur, val, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
    }
#    endif
#else
    if (val < *ptr) *ptr = val;
#endif
}

// Single-winner per-rank fault publication using system-scope CAS on device-local HBM followed by plain posted
// writes to host-mapped memory (zero PCIe AtomicOps) and system-scope release store on word 0 (B04 / B12).
Q4_DEV void q4k_tp_publish_fault(uint32_t * d_fault, uint32_t * d_fault_winner, uint64_t seq,
                                 uint32_t rank, uint32_t peer, uint32_t block, uint32_t algo_id, uint32_t status) {
    if (d_fault_winner != nullptr) {
        if (q4k_tp_cas_sys_u32(d_fault_winner, 0u, 1u) != 0u) return;
    }
    if (d_fault == nullptr) return;
    volatile uint32_t * df = d_fault;
    df[1] = (uint32_t) (seq & 0xffffffffull);
    df[2] = rank;
    df[3] = peer;
    df[4] = block;
    df[5] = (uint32_t) (seq >> 32);
    df[6] = algo_id;
    df[7] = status;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __threadfence_system();
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(d_fault), "r"(1u) : "memory");
    __threadfence_system();
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    __hip_atomic_store(d_fault, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#    else
    __atomic_store_n(d_fault, 1u, __ATOMIC_RELEASE);
#    endif
    __threadfence_system();
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    (void) _InterlockedExchange(reinterpret_cast<volatile long *>(d_fault), 1L);
#    else
    __atomic_store_n(&d_fault[0], 1u, __ATOMIC_RELEASE);
#    endif
#else
    q4k_tp_threadfence_system();
    df[0] = 1u;
    q4k_tp_threadfence_system();
#endif
}

Q4_DEV uint32_t q4k_tp_ld_acq_u32(const uint32_t * ptr) {
    if (ptr == nullptr) return 0u;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    return __hip_atomic_load(const_cast<uint32_t *>(ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#    else
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#    endif
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32_t>(
        _InterlockedCompareExchange(reinterpret_cast<volatile long *>(const_cast<uint32_t *>(ptr)), 0L, 0L));
#    else
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#    endif
#else
    return *reinterpret_cast<const volatile uint32_t *>(ptr);
#endif
}

Q4_DEV void q4k_tp_st_release_sys_u64(uint64_t * ptr, uint64_t val) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#    else
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#    endif
    __threadfence_system();
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t *>(ptr) = val;
    __threadfence_system();
#elif defined(_MSC_VER) && !defined(__clang__)
    (void) _InterlockedExchange64(reinterpret_cast<volatile long long *>(ptr), static_cast<long long>(val));
#else
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#endif
}

Q4_DEV uint64_t q4k_tp_ld_acquire_sys_u64(const uint64_t * ptr) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t val = 0u;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    const uint64_t val =
        __hip_atomic_load(const_cast<uint64_t *>(ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#    else
    const uint64_t val = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#    endif
    __threadfence_system();
    return val;
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint64_t val = *reinterpret_cast<const volatile uint64_t *>(ptr);
    __threadfence_system();
    return val;
#elif defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint64_t>(
        _InterlockedCompareExchange64(reinterpret_cast<volatile long long *>(const_cast<uint64_t *>(ptr)), 0LL, 0LL));
#else
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#endif
}

// A04: Atomically transition generation `gen` in `slot_ptr` from undecided (< gen) to `desired` (COMMIT or ABORT).
// Returns the authoritative winning token for `gen` (or a newer token if cur_gen > gen, signaling lost decision).
Q4_DEV uint64_t q4k_tp_atomic_decide_2pc(uint64_t * slot_ptr, uint64_t gen, uint64_t desired, bool * out_won) {
    if (out_won != nullptr) *out_won = false;
    uint64_t cur = q4k_tp_ld_acquire_sys_u64(slot_ptr);
    for (;;) {
        const uint64_t cur_gen = cur >> 2;
        const uint64_t cur_st  = cur & 3ull;
        if (cur_gen == gen && (cur_st == 2ull || cur_st == 3ull)) {
            return cur;
        }
        if (cur_gen > gen) {
            return cur;
        }
        const uint64_t prev = q4k_tp_cas_sys_u64(slot_ptr, cur, desired);
        if (prev == cur) {
            if (out_won != nullptr) *out_won = true;
            return desired;
        }
        cur = prev;
    }
}

Q4_DEV uint32_t q4k_tp_pack2_bf16(float a, float b) {
    return (uint32_t) q4_f32_to_bf16(a) | ((uint32_t) q4_f32_to_bf16(b) << 16);
}

// Constant-case selector keeps peer pointer arrays in .param memory (0B local stack frame).
template <typename Ptr>
Q4_DEV Ptr q4k_tp_select_peer(const Ptr (&arr)[q4k_tp_max_ranks], int32_t idx) {
    switch (idx) {
        case 0: return arr[0];
        case 1: return arr[1];
        case 2: return arr[2];
        case 3: return arr[3];
        case 4: return arr[4];
        case 5: return arr[5];
        case 6: return arr[6];
        default: return arr[7];
    }
}

// Alignment-safe 8-float pack to BF16 uint4 (A06 / N02): uses float4 only when 16B aligned on GPU.
Q4_DEV uint4 q4k_tp_load_pack8_bf16(const float * src, uint32_t v, bool aligned16) {
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    if (aligned16) {
        const float4 * const s4 = reinterpret_cast<const float4 *>(src);
        const float4         f0 = s4[2u * v + 0u];
        const float4         f1 = s4[2u * v + 1u];
        uint4 pkt;
        pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
        pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
        pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
        pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
        return pkt;
    }
#else
    (void) aligned16;
#endif
    const uint32_t i = v << 3;
    uint4 pkt;
    pkt.x = q4k_tp_pack2_bf16(src[i + 0u], src[i + 1u]);
    pkt.y = q4k_tp_pack2_bf16(src[i + 2u], src[i + 3u]);
    pkt.z = q4k_tp_pack2_bf16(src[i + 4u], src[i + 5u]);
    pkt.w = q4k_tp_pack2_bf16(src[i + 6u], src[i + 7u]);
    return pkt;
}

// Alignment-safe 8-float store with optional residual (A06 / N02).
Q4_DEV void q4k_tp_store8_f32_vals(float * dst, const float * residual, uint32_t v,
                                   float s0, float s1, float s2, float s3,
                                   float s4, float s5, float s6, float s7,
                                   bool dst_aligned16, bool res_aligned16) {
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    if (residual != nullptr) {
        if (res_aligned16) {
            const float4 * const r4 = reinterpret_cast<const float4 *>(residual);
            const float4         x0 = r4[2u * v + 0u];
            const float4         x1 = r4[2u * v + 1u];
            s0 += x0.x; s1 += x0.y; s2 += x0.z; s3 += x0.w;
            s4 += x1.x; s5 += x1.y; s6 += x1.z; s7 += x1.w;
        } else {
            const uint32_t i = v << 3;
            s0 += residual[i + 0u]; s1 += residual[i + 1u]; s2 += residual[i + 2u]; s3 += residual[i + 3u];
            s4 += residual[i + 4u]; s5 += residual[i + 5u]; s6 += residual[i + 6u]; s7 += residual[i + 7u];
        }
    }
    if (dst_aligned16) {
        float4 * const d4 = reinterpret_cast<float4 *>(dst);
        d4[2u * v + 0u]   = make_float4(s0, s1, s2, s3);
        d4[2u * v + 1u]   = make_float4(s4, s5, s6, s7);
        return;
    }
#else
    (void) dst_aligned16;
    (void) res_aligned16;
    if (residual != nullptr) {
        const uint32_t i = v << 3;
        s0 += residual[i + 0u]; s1 += residual[i + 1u]; s2 += residual[i + 2u]; s3 += residual[i + 3u];
        s4 += residual[i + 4u]; s5 += residual[i + 5u]; s6 += residual[i + 6u]; s7 += residual[i + 7u];
    }
#endif
    const uint32_t i = v << 3;
    dst[i + 0u] = s0; dst[i + 1u] = s1; dst[i + 2u] = s2; dst[i + 3u] = s3;
    dst[i + 4u] = s4; dst[i + 5u] = s5; dst[i + 6u] = s6; dst[i + 7u] = s7;
}

Q4_DEV void q4k_tp_store_bf16_u4_safe(uint32_t v, uint4 pkt, float * dst, const float * residual,
                                      bool dst_aligned16, bool res_aligned16) {
    q4k_tp_store8_f32_vals(dst, residual, v,
                           q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu)),
                           q4_bf16_to_f32((uint16_t) (pkt.x >> 16)),
                           q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu)),
                           q4_bf16_to_f32((uint16_t) (pkt.y >> 16)),
                           q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu)),
                           q4_bf16_to_f32((uint16_t) (pkt.z >> 16)),
                           q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu)),
                           q4_bf16_to_f32((uint16_t) (pkt.w >> 16)),
                           dst_aligned16, res_aligned16);
}

// N01: Uniform CTA-wide fault-winner snapshot via thread 0 + unconditional q4_sync (zero warp divergence).
Q4_DEV bool q4k_tp_cta_check_abort(const q4_item & it, uint32_t * s_abort, const uint32_t * d_fault_winner) {
    if ((uint32_t) it.tid() == 0u) {
        *s_abort = (d_fault_winner != nullptr && q4k_tp_ld_acq_u32(d_fault_winner) != 0u) ? 1u : 0u;
    }
    q4_sync(it);
    return (*s_abort != 0u);
}

// A04: Wait (bounded by wait_limit) until every follower p in [1, n_ranks) has acknowledged observing any
// prior generation (< gen) occupying this 16-slot ring entry. Prevents any aliasing generation (e.g. gen+16)
// from overwriting a committed decision word or follower mirror before all readers retire the prior decision.
Q4_DEV bool q4k_tp_2pc_wait_prev_slot_retired(const uint64_t * ack_row, const uint64_t * dec_word, uint64_t gen,
                                              int32_t n_ranks, uint64_t wait_limit, uint32_t * out_unacked_peer) {
    const uint64_t cur_dec = q4k_tp_ld_acquire_sys_u64(dec_word);
    const uint64_t prev_gen = cur_dec >> 2;
    const uint64_t prev_st  = cur_dec & 3ull;
    if (prev_gen == 0ull || prev_gen >= gen || (prev_st != 2ull && prev_st != 3ull)) {
        return true;
    }
    if (ack_row == nullptr) {
        if (out_unacked_peer != nullptr) *out_unacked_peer = 0xffffffffu;
        return false;
    }
    const uint64_t t0 = q4k_tp_clock64();
    for (;;) {
        uint32_t missing = 0xffffffffu;
        for (int32_t p = 1; p < n_ranks; ++p) {
            if (q4k_tp_ld_acquire_sys_u64(ack_row + (size_t) p) < prev_gen) {
                missing = (uint32_t) p;
                break;
            }
        }
        if (missing == 0xffffffffu) {
            return true;
        }
        const uint64_t now_dec = q4k_tp_ld_acquire_sys_u64(dec_word);
        if ((now_dec >> 2) >= gen) {
            return true;
        }
        if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
            if (out_unacked_peer != nullptr) *out_unacked_peer = missing;
            return false;
        }
    }
}

// Early posted OK vote helper for single-CTA overlapped inline 2PC (follower ranks only).
Q4_DEV bool q4k_tp_2pc_post_ok_vote_lane0(const q4a_tp_2pc_header & h, uint64_t gen) {
    if (gen == 0ull || h.n_ranks <= 1 || h.my_rank == 0 || h.coord_votes == nullptr) return false;
    const uint32_t   slot     = (uint32_t) (gen & (uint64_t) (q4k_tp_2pc_slots - 1u));
    uint64_t * const vote_row = h.coord_votes + (size_t) slot * (size_t) q4k_tp_max_ranks;
    q4k_tp_st_release_sys_u64(vote_row + (size_t) h.my_rank, q4k_tp_2pc_ok_vote(gen));
    return true;
}

// A04 / N01 / N05 / R31: Lane-0 2PC atomic decision protocol shared by q4k_tp_2pc_agree and concurrent EMU tests.
Q4_DEV bool q4k_tp_2pc_agree_lane0(const q4a_tp_2pc_header & h, bool follower_ok_vote_sent = false) {
    uint64_t gen = h.explicit_gen;
    if (h.d_seq_u64 != nullptr) {
        gen = *h.d_seq_u64;
    } else if (h.d_seq_u32 != nullptr) {
        const uint32_t base_seq = *h.d_seq_u32;
        gen                     = (base_seq == 0u) ? 0ull : (uint64_t) (base_seq + h.seq_off);
    }
    const bool local_fault =
        (h.d_fault_winner != nullptr && q4k_tp_ld_acq_u32(h.d_fault_winner) != 0u);
    uint32_t ok = 0u;
    if (gen == 0ull) {
        // N05: Fault explicitly on unexpected generation 0 instead of silently declining commit.
        q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, 0ull, (uint32_t) h.my_rank, 0xffffffffu, 0u,
                             h.algo_id, q4k_tp_fault_bad_gen);
        ok = 0u;
    } else if (h.n_ranks <= 1) {
        ok = local_fault ? 0u : 1u;
    } else if (h.coord_votes == nullptr || h.coord_decisions == nullptr || h.coord_acks == nullptr) {
        q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank, 0xffffffffu, 0u,
                             h.algo_id, q4k_tp_fault_dec_lost);
        ok = 0u;
    } else {
        const uint32_t slot       = (uint32_t) (gen & (uint64_t) (q4k_tp_2pc_slots - 1u));
        const uint64_t wait_limit = (h.timeout_ticks > 0ull) ? h.timeout_ticks : (1ULL << 32);
        const uint64_t commit_tok = q4k_tp_2pc_commit_token(gen);
        const uint64_t abort_tok  = q4k_tp_2pc_abort_token(gen);
        const uint64_t ok_vote    = q4k_tp_2pc_ok_vote(gen);
        const uint64_t abort_vote = q4k_tp_2pc_abort_vote(gen);
        const uint64_t my_vote    = local_fault ? abort_vote : ok_vote;
        uint64_t * const vote_row = h.coord_votes + (size_t) slot * (size_t) q4k_tp_max_ranks;
        uint64_t * const ack_row  = h.coord_acks + (size_t) slot * (size_t) q4k_tp_max_ranks;
        uint64_t * const dec_word = h.coord_decisions + (size_t) slot;

        if (h.my_rank == 0) {
            // A04: Block slot reuse until EVERY follower has acknowledged any prior decision in this slot!
            // On timeout, leave dec_word and peer_decisions UNTOUCHED so delayed readers still observe prior COMMIT.
            uint32_t unacked_peer = 0xffffffffu;
            if (!q4k_tp_2pc_wait_prev_slot_retired(ack_row, dec_word, gen, h.n_ranks, wait_limit, &unacked_peer)) {
                q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank, unacked_peer, 0u,
                                     h.algo_id, q4k_tp_fault_timeout);
                return false;
            }
            bool     group_ok    = !local_fault;
            uint32_t timed_out_p = 0xffffffffu;
            uint32_t abort_peer  = 0xffffffffu;
            if (group_ok) {
                const uint64_t t0 = q4k_tp_clock64();
                for (int32_t p = 1; p < h.n_ranks; ++p) {
                    const uint64_t * const vp = vote_row + (size_t) p;
                    uint64_t               v  = q4k_tp_ld_acquire_sys_u64(vp);
                    while (v < abort_vote) {
                        if (h.non_atomic_2pc == 0u) {
                            // If a follower already won ABORT on the shared decision word, stop polling early.
                            const uint64_t cur_d = q4k_tp_ld_acquire_sys_u64(dec_word);
                            if (cur_d == abort_tok || (cur_d >> 2) > gen) {
                                group_ok   = false;
                                abort_peer = (uint32_t) p;
                                break;
                            }
                        }
                        if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                            group_ok    = false;
                            timed_out_p = (uint32_t) p;
                            break;
                        }
                        v = q4k_tp_ld_acquire_sys_u64(vp);
                    }
                    if (!group_ok) break;
                    if (v != ok_vote) {
                        group_ok   = false;
                        abort_peer = (uint32_t) p;
                        break;
                    }
                }
            }
#if defined(Q4_GPU_EMU)
            if (h.emu_pre_decide_hook != nullptr) {
                h.emu_pre_decide_hook(h.my_rank, gen, h.emu_hook_ud);
            }
#endif
            const uint64_t desired = group_ok ? commit_tok : abort_tok;
            uint64_t       decided = desired;
            if (h.non_atomic_2pc != 0u) {
                // Consumer PCIe (Access=1, NativeAtomic=0): rank 0 is the sole writer of dec_word
                // and peer_decisions[p]; plain system-scoped release store requires zero peer atomics.
                q4k_tp_st_release_sys_u64(dec_word, desired);
            } else {
                bool won_cas = false;
                decided = q4k_tp_atomic_decide_2pc(dec_word, gen, desired, &won_cas);
            }
            if (decided == commit_tok || decided == abort_tok) {
                for (int32_t p = 1; p < h.n_ranks; ++p) {
                    uint64_t * const dp = q4k_tp_select_peer(h.peer_decisions, p);
                    if (dp != nullptr) {
                        q4k_tp_st_release_sys_u64(dp + (size_t) slot, decided);
                    }
                }
            }
            if (decided == commit_tok) {
                ok = 1u;
            } else {
                if (timed_out_p != 0xffffffffu) {
                    q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                         timed_out_p, 0u, h.algo_id, q4k_tp_fault_timeout);
                } else if (abort_peer != 0xffffffffu) {
                    q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                         abort_peer, 0u, h.algo_id, q4k_tp_fault_peer_abort);
                } else if ((decided >> 2) > gen) {
                    q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                         0xffffffffu, 0u, h.algo_id, q4k_tp_fault_dec_lost);
                } else if (!local_fault) {
                    // A timed-out follower won ABORT before our COMMIT CAS ran!
                    q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                         0xffffffffu, 0u, h.algo_id, q4k_tp_fault_peer_abort);
                }
                ok = 0u;
            }
        } else {
            // A04: vote_row[my_rank] is dedicated to this follower and only reused after rank 0 has
            // already consumed my_rank's previous vote for this slot; rank 0 enforces local slot
            // retirement before writing dec_word/peer_decisions. Followers only check slot retirement
            // before attempting an atomic ABORT CAS on the slow fault/timeout path.
            if (!follower_ok_vote_sent || local_fault) {
                q4k_tp_st_release_sys_u64(vote_row + (size_t) h.my_rank, my_vote);
            }
#if defined(Q4_GPU_EMU)
            if (h.emu_post_vote_hook != nullptr) {
                h.emu_post_vote_hook(h.my_rank, gen, h.emu_hook_ud);
            }
#endif
            if (local_fault) {
                // Local fault prevented a yes-vote (abort_vote already published to vote_row).
                if (h.non_atomic_2pc == 0u) {
                    uint32_t unacked_peer = 0xffffffffu;
                    if (q4k_tp_2pc_wait_prev_slot_retired(ack_row, dec_word, gen, h.n_ranks, wait_limit,
                                                          &unacked_peer)) {
                        // Attempt to stamp ABORT on shared decision word when peer native atomics exist.
                        bool won_cas = false;
                        (void) q4k_tp_atomic_decide_2pc(dec_word, gen, abort_tok, &won_cas);
                    }
                }
                q4k_tp_st_release_sys_u64(ack_row + (size_t) h.my_rank, gen);
                ok = 0u;
            } else {
                uint64_t * const my_dec_arr = q4k_tp_select_peer(h.peer_decisions, h.my_rank);
                uint64_t         decided    = 0ull;
                bool             timed_out  = false;
                if (my_dec_arr != nullptr) {
                    const uint64_t * const local_dp = my_dec_arr + (size_t) slot;
                    const uint64_t         t0       = q4k_tp_clock64();
                    uint64_t               d        = q4k_tp_ld_acquire_sys_u64(local_dp);
                    while ((d >> 2) < gen) {
                        if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                            timed_out = true;
                            break;
                        }
                        d = q4k_tp_ld_acquire_sys_u64(local_dp);
                    }
                    if (!timed_out && (d == commit_tok || d == abort_tok)) {
                        decided = d;
                    }
                } else {
                    timed_out = true;
                }
                if (decided != commit_tok && decided != abort_tok) {
                    if (h.non_atomic_2pc != 0u) {
                        // Non-atomic single-writer 2PC: inspect coordinator decision via plain acquire
                        // load (zero cross-GPU atomicCAS) and latch timeout/abort/lost fault cleanly.
                        const uint64_t cur = q4k_tp_ld_acquire_sys_u64(dec_word);
                        if (cur == commit_tok) {
                            decided = commit_tok;
                        } else if (cur == abort_tok) {
                            decided = abort_tok;
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                                 0u, 0u, h.algo_id, q4k_tp_fault_peer_abort);
                        } else if ((cur >> 2) > gen) {
                            decided = cur;
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                                 0u, 0u, h.algo_id, q4k_tp_fault_dec_lost);
                        } else {
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                                 0u, 0u, h.algo_id, q4k_tp_fault_timeout);
                        }
                    } else {
                        // A04: Wait for any prior generation in this slot to retire before attempting CAS on dec_word!
                        uint32_t unacked_peer = 0xffffffffu;
                        if (!q4k_tp_2pc_wait_prev_slot_retired(ack_row, dec_word, gen, h.n_ranks, wait_limit,
                                                               &unacked_peer)) {
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank, unacked_peer,
                                                 0u, h.algo_id, q4k_tp_fault_timeout);
                            return false;
                        }
                        // A04: Resolve timeout or unmirrored state strictly through the ONE shared atomic decision!
                        // CAS PENDING -> ABORT; if coordinator already won COMMIT, honor COMMIT.
                        bool won_abort = false;
                        decided        = q4k_tp_atomic_decide_2pc(dec_word, gen, abort_tok, &won_abort);
                        if (decided == abort_tok && won_abort) {
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                                 0u, 0u, h.algo_id, q4k_tp_fault_timeout);
                        } else if (decided == abort_tok) {
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                                 0u, 0u, h.algo_id, q4k_tp_fault_peer_abort);
                        } else if (decided != commit_tok) {
                            // Unobservable decision (cur_gen > gen): retain stage and block publication!
                            q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                                 0u, 0u, h.algo_id, q4k_tp_fault_dec_lost);
                        }
                    }
                } else if (decided == abort_tok) {
                    q4k_tp_publish_fault(h.d_fault, h.d_fault_winner, gen, (uint32_t) h.my_rank,
                                         0u, 0u, h.algo_id, q4k_tp_fault_peer_abort);
                }
                // A04: Acknowledge retirement of `gen` so future aliasing generations may reuse this slot safely!
                q4k_tp_st_release_sys_u64(ack_row + (size_t) h.my_rank, gen);
                ok = (decided == commit_tok) ? 1u : 0u;
            }
        }
    }
    return ok != 0u;
}

// A04 / N01 / N05 / R31: Single-CTA 2PC atomic decision protocol executed before any rank publishes outputs
// (or updates HC streams). Coordinator and followers resolve through ONE generation-tagged atomic decision word
// (`coord_decisions[gen & 15]`) with mutually exclusive PENDING -> COMMIT vs PENDING -> ABORT CAS transitions.
// A timed-out follower NEVER locally revokes a yes-vote without resolving through that shared atomic decision.
// Unexpected gen == 0 or an unobservable decision slot publishes a fault and blocks publication.
Q4_DEV bool q4k_tp_2pc_agree(const q4_item & it, unsigned char * lds, const q4a_tp_2pc_header & h,
                             bool follower_ok_vote_sent = false) {
    const uint32_t   tid         = (uint32_t) it.tid();
    uint32_t * const s_commit_ok = reinterpret_cast<uint32_t *>(lds + 48);
    if (tid == 0u) {
        *s_commit_ok = q4k_tp_2pc_agree_lane0(h, follower_ok_vote_sent) ? 1u : 0u;
    }
    q4_sync(it);
    return (*s_commit_ok != 0u);
}

// A04 / N01 / N05 / R31: Single-CTA 2PC commit kernel for regular, barrier, and fast-1k paths.
// Publishes stage_src -> dst ONLY after mutually exclusive 2PC COMMIT across all ranks.
template <int NT>
Q4_DEV void q4k_tp_commit_stage_f32(const q4_item & it, unsigned char * lds, const q4a_tp_commit_stage_f32 a) {
    if (!q4k_tp_2pc_agree(it, lds, a.hdr)) return;
    if (a.n == 0u || a.dst == nullptr || a.stage_src == nullptr) return;
    const uint32_t tid = (uint32_t) it.tid();
#if defined(Q4_GPU_EMU)
    if (tid == 0u && a.hdr.emu_pre_copy_hook != nullptr) {
        uint64_t g = a.hdr.explicit_gen;
        if (a.hdr.d_seq_u64 != nullptr) g = *a.hdr.d_seq_u64;
        else if (a.hdr.d_seq_u32 != nullptr) g = (uint64_t) ((*a.hdr.d_seq_u32) + a.hdr.seq_off);
        a.hdr.emu_pre_copy_hook(a.hdr.my_rank, g, a.hdr.emu_hook_ud);
    }
    q4_sync(it);
#endif
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    if ((((uintptr_t) a.dst & 15u) == 0u) && (((uintptr_t) a.stage_src & 15u) == 0u) && ((a.n & 3u) == 0u)) {
        const uint32_t       n4 = a.n >> 2;
        float4 * const       d4 = reinterpret_cast<float4 *>(a.dst);
        const float4 * const s4 = reinterpret_cast<const float4 *>(a.stage_src);
        for (uint32_t v = tid; v < n4; v += (uint32_t) NT) {
            d4[v] = s4[v];
        }
        return;
    }
#endif
    for (uint32_t i = tid; i < a.n; i += (uint32_t) NT) {
        a.dst[i] = a.stage_src[i];
    }
}

// A04 / N01 / N05: Single-CTA 2PC commit kernel for fused iHC post-norm scatter.
// Leaves hc_streams untouched unless EVERY rank in the group reaches positive 2PC agreement.
template <int NT>
Q4_DEV void q4k_tp_commit_hc_f32(const q4_item & it, unsigned char * lds, const q4a_tp_commit_hc_f32 a) {
    if (!q4k_tp_2pc_agree(it, lds, a.hdr)) return;
    if (a.stage_src == nullptr || a.hc_streams == nullptr || a.hc_post == nullptr ||
        a.hc_count <= 0 || a.hc_E == 0u || a.hc_tokens == 0u) {
        return;
    }
    const uint32_t tid   = (uint32_t) it.tid();
    float * const  s_red = reinterpret_cast<float *>(lds + 8);
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const uint32_t e8 = a.hc_E >> 3;
    const uint32_t e4 = a.hc_E >> 2;
    if ((a.hc_E & 7u) == 0u && e8 <= 2u * (uint32_t) NT &&
        (((uintptr_t) a.stage_src & 15u) == 0u) && (((uintptr_t) a.hc_streams & 15u) == 0u) &&
        (a.hc_norm_w == nullptr || (((uintptr_t) a.hc_norm_w & 15u) == 0u)) &&
        (a.dst == nullptr || (((uintptr_t) a.dst & 15u) == 0u))) {
        const float4 * const nw4 = reinterpret_cast<const float4 *>(a.hc_norm_w);
        for (uint32_t tok = 0u; tok < a.hc_tokens; ++tok) {
            const float4 * const y4 = reinterpret_cast<const float4 *>(a.stage_src + (size_t) tok * (size_t) a.hc_E);
            float4 * const       d4 = (a.dst != nullptr)
                                          ? reinterpret_cast<float4 *>(a.dst + (size_t) tok * (size_t) a.hc_E)
                                          : nullptr;
            // Use the exact same stride-8 element assignment (tid, tid + NT) as q4k_tp_push_sync_bf16
            // so T=1 inline HC and T=2..8 staged commit produce bit-identical RMSNorm sums (0 ULP).
            float4 y0a{}, y0b{}, y1a{}, y1b{};
            float  ss = 0.0f;
            if (tid < e8) {
                const uint32_t d0 = 2u * tid;
                y0a               = y4[d0 + 0u];
                y0b               = y4[d0 + 1u];
                if (d4 != nullptr) {
                    d4[d0 + 0u] = y0a;
                    d4[d0 + 1u] = y0b;
                }
                if (nw4 != nullptr) {
                    ss = q4_fma(y0a.x, y0a.x, ss);
                    ss = q4_fma(y0a.y, y0a.y, ss);
                    ss = q4_fma(y0a.z, y0a.z, ss);
                    ss = q4_fma(y0a.w, y0a.w, ss);
                    ss = q4_fma(y0b.x, y0b.x, ss);
                    ss = q4_fma(y0b.y, y0b.y, ss);
                    ss = q4_fma(y0b.z, y0b.z, ss);
                    ss = q4_fma(y0b.w, y0b.w, ss);
                }
            }
            if (tid + (uint32_t) NT < e8) {
                const uint32_t d1 = 2u * (tid + (uint32_t) NT);
                y1a               = y4[d1 + 0u];
                y1b               = y4[d1 + 1u];
                if (d4 != nullptr) {
                    d4[d1 + 0u] = y1a;
                    d4[d1 + 1u] = y1b;
                }
                if (nw4 != nullptr) {
                    ss = q4_fma(y1a.x, y1a.x, ss);
                    ss = q4_fma(y1a.y, y1a.y, ss);
                    ss = q4_fma(y1a.z, y1a.z, ss);
                    ss = q4_fma(y1a.w, y1a.w, ss);
                    ss = q4_fma(y1b.x, y1b.x, ss);
                    ss = q4_fma(y1b.y, y1b.y, ss);
                    ss = q4_fma(y1b.z, y1b.z, ss);
                    ss = q4_fma(y1b.w, y1b.w, ss);
                }
            }
            float r_rms = 1.0f;
            if (nw4 != nullptr) {
                float ws = ss;
                ws += q4_shfl_xor(it, ws, 16);
                ws += q4_shfl_xor(it, ws, 8);
                ws += q4_shfl_xor(it, ws, 4);
                ws += q4_shfl_xor(it, ws, 2);
                ws += q4_shfl_xor(it, ws, 1);
                if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
                q4_sync(it);
                float bsum = (tid < 8u) ? s_red[tid] : 0.0f;
                bsum += q4_shfl_xor(it, bsum, 4);
                bsum += q4_shfl_xor(it, bsum, 2);
                bsum += q4_shfl_xor(it, bsum, 1);
                if (tid == 0u) s_red[0] = 1.0f / q4_sqrtf(bsum / (float) a.hc_E + a.hc_eps);
                q4_sync(it);
                r_rms = s_red[0];
                if (a.hc_tokens > 1u) {
                    q4_sync(it);
                }
            }
            const float * const pt = a.hc_post + (size_t) tok * (size_t) a.hc_count;
            float4 * const      x4 =
                reinterpret_cast<float4 *>(a.hc_streams + (size_t) tok * (size_t) a.hc_count * (size_t) a.hc_E);
            auto scatter_v8 = [&](uint32_t v_loc, float4 fa, float4 fb) {
                const size_t d4_i = (size_t) v_loc * 2u;
                if (nw4 != nullptr) {
                    const float4 wa = nw4[d4_i + 0u];
                    const float4 wb = nw4[d4_i + 1u];
                    fa.x *= r_rms * wa.x; fa.y *= r_rms * wa.y; fa.z *= r_rms * wa.z; fa.w *= r_rms * wa.w;
                    fb.x *= r_rms * wb.x; fb.y *= r_rms * wb.y; fb.z *= r_rms * wb.z; fb.w *= r_rms * wb.w;
                }
                if (a.hc_count == 4) {
                    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
                    auto add_s = [&](size_t s_idx, float pv) {
                        float4 xa = x4[s_idx * (size_t) e4 + d4_i + 0u];
                        float4 xb = x4[s_idx * (size_t) e4 + d4_i + 1u];
                        xa.x = q4_fma(fa.x, pv, xa.x); xa.y = q4_fma(fa.y, pv, xa.y);
                        xa.z = q4_fma(fa.z, pv, xa.z); xa.w = q4_fma(fa.w, pv, xa.w);
                        xb.x = q4_fma(fb.x, pv, xb.x); xb.y = q4_fma(fb.y, pv, xb.y);
                        xb.z = q4_fma(fb.z, pv, xb.z); xb.w = q4_fma(fb.w, pv, xb.w);
                        x4[s_idx * (size_t) e4 + d4_i + 0u] = xa;
                        x4[s_idx * (size_t) e4 + d4_i + 1u] = xb;
                    };
                    add_s(0u, p0); add_s(1u, p1); add_s(2u, p2); add_s(3u, p3);
                } else {
                    for (int32_t s = 0; s < a.hc_count; ++s) {
                        const float pv = pt[s];
                        float4 xa = x4[(size_t) s * (size_t) e4 + d4_i + 0u];
                        float4 xb = x4[(size_t) s * (size_t) e4 + d4_i + 1u];
                        xa.x = q4_fma(fa.x, pv, xa.x); xa.y = q4_fma(fa.y, pv, xa.y);
                        xa.z = q4_fma(fa.z, pv, xa.z); xa.w = q4_fma(fa.w, pv, xa.w);
                        xb.x = q4_fma(fb.x, pv, xb.x); xb.y = q4_fma(fb.y, pv, xb.y);
                        xb.z = q4_fma(fb.z, pv, xb.z); xb.w = q4_fma(fb.w, pv, xb.w);
                        x4[(size_t) s * (size_t) e4 + d4_i + 0u] = xa;
                        x4[(size_t) s * (size_t) e4 + d4_i + 1u] = xb;
                    }
                }
            };
            if (tid < e8) scatter_v8(tid, y0a, y0b);
            if (tid + (uint32_t) NT < e8) scatter_v8(tid + (uint32_t) NT, y1a, y1b);
        }
        return;
    }
#endif
    for (uint32_t tok = 0u; tok < a.hc_tokens; ++tok) {
        const float * const y_tok = a.stage_src + (size_t) tok * (size_t) a.hc_E;
        float               r_rms = 1.0f;
        if (a.hc_norm_w != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = tid; d < a.hc_E; d += (uint32_t) NT) {
                const float v = y_tok[d];
                ss            = q4_fma(v, v, ss);
            }
            float ws = ss;
            ws += q4_shfl_xor(it, ws, 16);
            ws += q4_shfl_xor(it, ws, 8);
            ws += q4_shfl_xor(it, ws, 4);
            ws += q4_shfl_xor(it, ws, 2);
            ws += q4_shfl_xor(it, ws, 1);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
            q4_sync(it);
            float bsum = (tid < 8u) ? s_red[tid] : 0.0f;
            bsum += q4_shfl_xor(it, bsum, 4);
            bsum += q4_shfl_xor(it, bsum, 2);
            bsum += q4_shfl_xor(it, bsum, 1);
            if (tid == 0u) s_red[0] = 1.0f / q4_sqrtf(bsum / (float) a.hc_E + a.hc_eps);
            q4_sync(it);
            r_rms = s_red[0];
            q4_sync(it);
        }
        const float * const pt = a.hc_post + (size_t) tok * (size_t) a.hc_count;
        float * const       xt = a.hc_streams + (size_t) tok * (size_t) a.hc_count * (size_t) a.hc_E;
        for (uint32_t d = tid; d < a.hc_E; d += (uint32_t) NT) {
            float yv = y_tok[d];
            if (a.dst != nullptr) {
                a.dst[(size_t) tok * (size_t) a.hc_E + d] = yv;
            }
            if (a.hc_norm_w != nullptr) {
                yv = yv * r_rms * a.hc_norm_w[d];
            }
            for (int32_t s = 0; s < a.hc_count; ++s) {
                xt[(size_t) s * (size_t) a.hc_E + d] = q4_fma(yv, pt[s], xt[(size_t) s * (size_t) a.hc_E + d]);
            }
        }
        q4_sync(it);
    }
}

template <int NT>
Q4_DEV void q4k_tp_pack_bf16(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_pack_bf16 a) {
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    if ((((uintptr_t) a.src & 15u) == 0u) && (((uintptr_t) a.dst & 15u) == 0u) && ((a.n & 7u) == 0u)) {
        const uint32_t n_v8  = a.n >> 3;
        const uint32_t v_idx = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
        const uint32_t step  = (uint32_t) it.nbx() * (uint32_t) NT;
        const float4 * const s4 = reinterpret_cast<const float4 *>(a.src);
        uint4 * const        d4 = reinterpret_cast<uint4 *>(a.dst);
        for (uint32_t v = v_idx; v < n_v8; v += step) {
            const float4 f0 = s4[2u * v + 0u];
            const float4 f1 = s4[2u * v + 1u];
            uint4 pkt;
            pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
            pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
            pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
            pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
            d4[v] = pkt;
        }
        return;
    }
#endif
    const uint32_t base = (uint32_t) it.bx() * ((uint32_t) NT * 4u) + (uint32_t) it.tid();
    Q4_UNROLL
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t idx = base + k * (uint32_t) NT;
        if (idx < a.n) {
            a.dst[idx] = q4_f32_to_bf16(a.src[idx]);
        }
    }
}

template <int NT>
Q4_DEV void q4k_tp_pack_push_bf16(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_pack_push_bf16 a) {
    // Pack 4 contiguous FP32 elements per thread into a single 64-bit coalesced posted write
    // to every rank's receive buffer (local HBM + remote P2P BAR), minimizing PCIe TLP overhead.
    const uint32_t qidx = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    const uint32_t idx0 = qidx * 4u;
    if (idx0 >= a.n) return;
    if (idx0 + 3u < a.n) {
        const uint16_t b0 = q4_f32_to_bf16(a.src[idx0 + 0u]);
        const uint16_t b1 = q4_f32_to_bf16(a.src[idx0 + 1u]);
        const uint16_t b2 = q4_f32_to_bf16(a.src[idx0 + 2u]);
        const uint16_t b3 = q4_f32_to_bf16(a.src[idx0 + 3u]);
        const uint64_t pk = (uint64_t) b0 | ((uint64_t) b1 << 16) | ((uint64_t) b2 << 32) | ((uint64_t) b3 << 48);
        for (int32_t p = 0; p < a.n_ranks; ++p) {
            if (a.dst[p] != nullptr) {
                reinterpret_cast<uint64_t *>(a.dst[p])[qidx] = pk;
            }
        }
        return;
    }
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t idx = idx0 + k;
        if (idx < a.n) {
            const uint16_t b = q4_f32_to_bf16(a.src[idx]);
            for (int32_t p = 0; p < a.n_ranks; ++p) {
                if (a.dst[p] != nullptr) {
                    a.dst[p][idx] = b;
                }
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_tp_reduce_bf16(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_reduce_bf16 a) {
    const uint32_t qidx = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    const uint32_t idx0 = qidx * 4u;
    if (idx0 >= a.n) return;
    if (idx0 + 3u < a.n) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int32_t r = 0; r < a.n_ranks; ++r) {
            const uint64_t pk = reinterpret_cast<const uint64_t *>(a.src[r])[qidx];
            acc0 = acc0 + q4_bf16_to_f32((uint16_t) (pk & 0xffffu));
            acc1 = acc1 + q4_bf16_to_f32((uint16_t) ((pk >> 16) & 0xffffu));
            acc2 = acc2 + q4_bf16_to_f32((uint16_t) ((pk >> 32) & 0xffffu));
            acc3 = acc3 + q4_bf16_to_f32((uint16_t) ((pk >> 48) & 0xffffu));
        }
        if (a.residual != nullptr) {
            acc0 = acc0 + a.residual[idx0 + 0u];
            acc1 = acc1 + a.residual[idx0 + 1u];
            acc2 = acc2 + a.residual[idx0 + 2u];
            acc3 = acc3 + a.residual[idx0 + 3u];
        }
        a.dst[idx0 + 0u] = acc0;
        a.dst[idx0 + 1u] = acc1;
        a.dst[idx0 + 2u] = acc2;
        a.dst[idx0 + 3u] = acc3;
        return;
    }
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t idx = idx0 + k;
        if (idx < a.n) {
            float acc = 0.0f;
            for (int32_t r = 0; r < a.n_ranks; ++r) {
                acc = acc + q4_bf16_to_f32(q4k_tp_select_peer(a.src, r)[idx]);
            }
            if (a.residual != nullptr) {
                acc = acc + a.residual[idx];
            }
            a.dst[idx] = acc;
        }
    }
}

template <int NT>
Q4_DEV void q4k_tp_unpack_bf16(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_unpack_bf16 a) {
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    if ((((uintptr_t) a.src & 15u) == 0u) && (((uintptr_t) a.dst & 15u) == 0u) && ((a.n & 7u) == 0u) &&
        (a.residual == nullptr || (((uintptr_t) a.residual & 15u) == 0u))) {
        const uint32_t n_v8  = a.n >> 3;
        const uint32_t v_idx = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
        const uint32_t step  = (uint32_t) it.nbx() * (uint32_t) NT;
        const uint4 * const  s4 = reinterpret_cast<const uint4 *>(a.src);
        float4 * const       d4 = reinterpret_cast<float4 *>(a.dst);
        const float4 * const r4 = reinterpret_cast<const float4 *>(a.residual);
        for (uint32_t v = v_idx; v < n_v8; v += step) {
            const uint4 pkt = s4[v];
            float4 o0 = make_float4(q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu)),
                                    q4_bf16_to_f32((uint16_t) (pkt.x >> 16)),
                                    q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu)),
                                    q4_bf16_to_f32((uint16_t) (pkt.y >> 16)));
            float4 o1 = make_float4(q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu)),
                                    q4_bf16_to_f32((uint16_t) (pkt.z >> 16)),
                                    q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu)),
                                    q4_bf16_to_f32((uint16_t) (pkt.w >> 16)));
            if (r4 != nullptr) {
                const float4 x0 = r4[2u * v + 0u];
                const float4 x1 = r4[2u * v + 1u];
                o0.x += x0.x; o0.y += x0.y; o0.z += x0.z; o0.w += x0.w;
                o1.x += x1.x; o1.y += x1.y; o1.z += x1.z; o1.w += x1.w;
            }
            d4[2u * v + 0u] = o0;
            d4[2u * v + 1u] = o1;
        }
        return;
    }
#endif
    const uint32_t base = (uint32_t) it.bx() * ((uint32_t) NT * 4u) + (uint32_t) it.tid();
    Q4_UNROLL
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t idx = base + k * (uint32_t) NT;
        if (idx < a.n) {
            float v = q4_bf16_to_f32(a.src[idx]);
            if (a.residual != nullptr) {
                v = v + a.residual[idx];
            }
            a.dst[idx] = v;
        }
    }
}

// H42c2b: Compact Q8_0 544-byte superblock pack/unpack (512 floats -> 512B int8 + 16x FP16 scales, 32 floats/block).
// 1.88x less PCIe wire traffic than BF16 with higher mantissa precision; 100% Volta sm_70 / HIP / EMU portable.
template <int NT>
Q4_DEV void q4k_tp_pack_q8s512(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_pack_q8s512 a) {
    static_assert(NT == 256, "q4k_tp_pack_q8s512: NT must be 256");
    const uint32_t sb   = (uint32_t) it.bx();
    const uint32_t n_sb = a.n >> 9;
    if (sb >= n_sb) return;
    const uint32_t warp = (uint32_t) it.tid() >> 5;
    const uint32_t lane = (uint32_t) it.tid() & 31u;
    const float * const src_sb = a.src + (size_t) sb * 512u;
    int8_t * const      dst_q  = reinterpret_cast<int8_t *>(a.dst + (size_t) sb * (size_t) q4k_tp_q8s512_bytes);
    uint16_t * const    dst_d  = reinterpret_cast<uint16_t *>(a.dst + (size_t) sb * (size_t) q4k_tp_q8s512_bytes + 512u);

    Q4_UNROLL
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t blk = warp + pass * 8u;
        const uint32_t idx = blk * 32u + lane;
        const float    raw = src_sb[idx];
        // B10: Sanitize non-finite values and clamp to max finite BF16 range before scale/reciprocal.
        const uint32_t vu  = q4_as_u32(raw);
        float          v   = raw;
        if ((vu & 0x7f800000u) == 0x7f800000u) {
            if ((vu & 0x007fffffu) != 0u) {
                v = 0.0f;
            } else {
                v = ((vu & 0x80000000u) != 0u) ? -q4k_tp_q8s512_max_abs : q4k_tp_q8s512_max_abs;
            }
        } else if (v > q4k_tp_q8s512_max_abs) {
            v = q4k_tp_q8s512_max_abs;
        } else if (v < -q4k_tp_q8s512_max_abs) {
            v = -q4k_tp_q8s512_max_abs;
        }
        float am = q4_fabsf(v);
        am = q4_max(am, q4_shfl_xor(it, am, 16));
        am = q4_max(am, q4_shfl_xor(it, am, 8));
        am = q4_max(am, q4_shfl_xor(it, am, 4));
        am = q4_max(am, q4_shfl_xor(it, am, 2));
        am = q4_max(am, q4_shfl_xor(it, am, 1));
        float d = 0.0f;
        int   q = 0;
        if (am >= q4k_tp_q8s512_min_amax) {
            d               = am * (1.0f / 127.0f);
            const float inv = 127.0f / am;
            float       s   = v * inv;
            if (!(s == s)) s = 0.0f;
            if (s > 127.0f) s = 127.0f;
            if (s < -127.0f) s = -127.0f;
            q = (int) q4_rintf(s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        dst_q[idx] = (int8_t) q;
        if (lane == 0u) {
            dst_d[blk] = q4_f32_to_bf16(d);
        }
    }
}

template <int NT>
Q4_DEV void q4k_tp_unpack_q8s512(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_unpack_q8s512 a) {
    static_assert(NT == 256, "q4k_tp_unpack_q8s512: NT must be 256");
    const uint32_t sb   = (uint32_t) it.bx();
    const uint32_t n_sb = a.n >> 9;
    if (sb >= n_sb) return;
    const uint32_t warp = (uint32_t) it.tid() >> 5;
    const uint32_t lane = (uint32_t) it.tid() & 31u;
    const int8_t * const   src_q  = reinterpret_cast<const int8_t *>(a.src + (size_t) sb * (size_t) q4k_tp_q8s512_bytes);
    const uint16_t * const src_d  = reinterpret_cast<const uint16_t *>(a.src + (size_t) sb * (size_t) q4k_tp_q8s512_bytes + 512u);
    float * const          dst_sb = a.dst + (size_t) sb * 512u;
    const float * const    res_sb = (a.residual != nullptr) ? (a.residual + (size_t) sb * 512u) : nullptr;

    Q4_UNROLL
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t blk = warp + pass * 8u;
        const uint32_t idx = blk * 32u + lane;
        const float    d   = q4_bf16_to_f32(src_d[blk]);
        float          v   = (float) (int) src_q[idx] * d;
        if (res_sb != nullptr) {
            v = v + res_sb[idx];
        }
        dst_sb[idx] = v;
    }
}

// Phase 1 of P2P-push Reduce-Scatter + AllGather: grid = (chunk_v8_blocks, n_ranks, 1).
// Each thread converts 8 contiguous FP32 values into 16 bytes (uint4) of BF16 and issues a
// single coalesced posted P2P write to peer p's local receive buffer.
template <int NT>
Q4_DEV void q4k_tp_rs_scatter_bf16(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_rs_scatter_bf16 a) {
    // Rotate destination peer across ranks so all ranks do not target peer 0 simultaneously.
    const int32_t p = (a.my_rank + it.by()) % a.n_ranks;
    const uint32_t c_start = (uint32_t) p * a.chunk_elems;
    if (c_start >= a.n) return;
    const uint32_t c_len = (a.n - c_start) < a.chunk_elems ? (a.n - c_start) : a.chunk_elems;
    const uint32_t n_v8  = c_len >> 3;
    (void) n_v8;
    const uint32_t v_idx = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();

    const float * const src_c = a.src + c_start;
    uint16_t * const    dst_c = q4k_tp_select_peer(a.dst_peers, p);

#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const bool vec_ok = (((uintptr_t) src_c & 15u) == 0u) && (((uintptr_t) dst_c & 15u) == 0u);
    if (vec_ok) {
        if (v_idx < n_v8) {
            const float4 f0 = reinterpret_cast<const float4 *>(src_c)[2u * v_idx + 0u];
            const float4 f1 = reinterpret_cast<const float4 *>(src_c)[2u * v_idx + 1u];
            uint4 pkt;
            pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
            pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
            pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
            pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
            reinterpret_cast<uint4 *>(dst_c)[v_idx] = pkt;
        }
        const uint32_t tail0 = n_v8 << 3;
        if (it.bx() == 0 && tail0 < c_len) {
            const uint32_t i = tail0 + (uint32_t) it.tid();
            if (i < c_len) {
                dst_c[i] = q4_f32_to_bf16(src_c[i]);
            }
        }
        return;
    }
#endif
    const uint32_t i0 = v_idx << 3;
    if (i0 < c_len) {
        Q4_UNROLL
        for (uint32_t k = 0; k < 8u; ++k) {
            if (i0 + k < c_len) {
                dst_c[i0 + k] = q4_f32_to_bf16(src_c[i0 + k]);
            }
        }
    }
}

// Phase 2 of P2P-push Reduce-Scatter + AllGather: grid = (chunk_v8_blocks, 1, 1).
// Reduces all n_ranks local BF16 slices in exact fixed 0..n_ranks-1 order, then broadcasts
// the FP32 result to all peers via rotated 16-byte posted P2P float4 writes.
template <int NT>
Q4_DEV void q4k_tp_rs_reduce_ag_f32(const q4_item & it, unsigned char * /*lds*/, const q4a_tp_rs_reduce_ag_f32 a) {
    const uint32_t c_len = a.chunk_len;
    if (c_len == 0u) return;
    const uint32_t n_v8  = c_len >> 3;
    (void) n_v8;
    const uint32_t v_idx = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();

#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    bool vec_ok = (((uintptr_t) a.local_recv & 15u) == 0u) && ((a.chunk_stride & 7u) == 0u);
    for (int32_t r = 0; r < a.n_ranks; ++r) {
        float * const dp = q4k_tp_select_peer(a.out_peers, r);
        if (dp != nullptr && ((uintptr_t) dp & 15u) != 0u) vec_ok = false;
    }
    if (vec_ok) {
        if (v_idx < n_v8) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const uint32_t stride_v8 = a.chunk_stride >> 3;
            const uint4 * const base_v = reinterpret_cast<const uint4 *>(a.local_recv);
            for (int32_t r = 0; r < a.n_ranks; ++r) {
                const uint4 pkt = base_v[(size_t) r * (size_t) stride_v8 + v_idx];
                s0 = s0 + q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                s1 = s1 + q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                s2 = s2 + q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                s3 = s3 + q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                s4 = s4 + q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                s5 = s5 + q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                s6 = s6 + q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                s7 = s7 + q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
            }
            const float4 o0 = make_float4(s0, s1, s2, s3);
            const float4 o1 = make_float4(s4, s5, s6, s7);
            for (int32_t k = 0; k < a.n_ranks; ++k) {
                const int32_t p = (a.my_rank + k) % a.n_ranks;
                float * const dp = q4k_tp_select_peer(a.out_peers, p);
                if (dp == nullptr) continue;
                float4 * const dst_v = reinterpret_cast<float4 *>(dp);
                dst_v[2u * v_idx + 0u] = o0;
                dst_v[2u * v_idx + 1u] = o1;
            }
        }
        const uint32_t tail0 = n_v8 << 3;
        if (it.bx() == 0 && tail0 < c_len) {
            const uint32_t i = tail0 + (uint32_t) it.tid();
            if (i < c_len) {
                float acc = 0.0f;
                for (int32_t r = 0; r < a.n_ranks; ++r) {
                    acc = acc + q4_bf16_to_f32(a.local_recv[(size_t) r * (size_t) a.chunk_stride + i]);
                }
                for (int32_t k = 0; k < a.n_ranks; ++k) {
                    const int32_t p = (a.my_rank + k) % a.n_ranks;
                    float * const dp = q4k_tp_select_peer(a.out_peers, p);
                    if (dp != nullptr) dp[i] = acc;
                }
            }
        }
        return;
    }
#endif
    const uint32_t i0 = v_idx << 3;
    if (i0 < c_len) {
        Q4_UNROLL
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t i = i0 + j;
            if (i < c_len) {
                float acc = 0.0f;
                for (int32_t r = 0; r < a.n_ranks; ++r) {
                    acc = acc + q4_bf16_to_f32(a.local_recv[(size_t) r * (size_t) a.chunk_stride + i]);
                }
                for (int32_t k = 0; k < a.n_ranks; ++k) {
                    const int32_t p = (a.my_rank + k) % a.n_ranks;
                    float * const dp = q4k_tp_select_peer(a.out_peers, p);
                    if (dp != nullptr) dp[i] = acc;
                }
            }
        }
    }
}

// Single-kernel graph-capturable device-side P2P Push-Barrier AllReduce.
// Grid: (G, 1, 1) where G = q4k_tp_sync_grid_x(n) <= q4k_tp_sync_max_blocks.
// Block: NT (256).
template <int NT>
Q4_DEV void q4k_tp_push_sync_bf16(const q4_item & it, unsigned char * lds, const q4a_tp_push_sync_bf16 a) {
    const uint32_t bx  = (uint32_t) it.bx();
    const uint32_t nbx = (uint32_t) it.nbx();
    const uint32_t tid = (uint32_t) it.tid();
    uint64_t * const s_gen        = reinterpret_cast<uint64_t *>(lds);
    uint32_t * const s_fault_peer = reinterpret_cast<uint32_t *>(lds + 40);
    uint32_t * const s_abort      = reinterpret_cast<uint32_t *>(lds + 44);
    const uint64_t   wait_limit   = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 32);

    if (tid == 0u) {
        // A06: Unified per-rank logical generation across ALL blocks (no per-block drift across alternating widths).
        uint64_t g = a.explicit_gen;
        if (g == 0ull) {
            if (a.use_shared_seq != 0u) {
                g = a.local_seq[0];
            } else {
                g              = a.local_seq[0] + 1ull;
                a.local_seq[0] = g;
            }
        }
        s_gen[0]      = g;
        *s_fault_peer = 0xffffffffu;
        *s_abort      = 0u;
    }
    q4_sync(it);

    const uint64_t gen  = s_gen[0];
    if (gen == 0ull) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, 0ull, (uint32_t) a.my_rank, 0xffffffffu, bx,
                                 q4k_tp_algo_device_sync, q4k_tp_fault_bad_gen);
        }
        q4_sync(it);
        return;
    }
    const uint32_t slot = (uint32_t) (gen & 1ull);

    // A06: Unified 8-element-aligned block partition shared identically by vector and scalar paths.
    const uint32_t total_v8 = (a.n + 7u) >> 3;
    const uint32_t blk_v8   = (total_v8 + nbx - 1u) / nbx;
    const uint32_t v0       = bx * blk_v8;
    const uint32_t n_v8     = a.n >> 3;
    const uint32_t v1       = (v0 + blk_v8) < n_v8 ? (v0 + blk_v8) : n_v8;
    const uint32_t e0       = (v0 << 3) < a.n ? (v0 << 3) : a.n;
    const uint32_t e1_raw   = (v0 + blk_v8) << 3;
    const uint32_t e1       = (e1_raw < a.n) ? e1_raw : a.n;
    float * const  out_ptr  = (a.stage_dst != nullptr) ? a.stage_dst : a.dst;
    // A04: When stage_dst is supplied, defer HC RMSNorm + hc_streams scatter to Phase 2 2PC commit kernel!
    const bool     inline_hc = (a.stage_dst == nullptr && a.hc_streams != nullptr && a.hc_post != nullptr &&
                                a.hc_count > 0 && a.hc_E > 0u);
    (void) v1;
    const size_t   my_off   = (size_t) a.my_rank * (size_t) a.recv_stride;

#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const bool hc_vec_ok  = !inline_hc ||
                            (a.hc_E <= 4096u && (a.hc_E & 7u) == 0u && (((uintptr_t) a.hc_streams & 15u) == 0u) &&
                             (a.hc_norm_w == nullptr || (((uintptr_t) a.hc_norm_w & 15u) == 0u)));
    const bool vec_ok = ((a.n & 7u) == 0u) && (((uintptr_t) a.src & 15u) == 0u) &&
                        (((uintptr_t) out_ptr & 15u) == 0u) && ((a.recv_stride & 7u) == 0u) &&
                        (a.residual == nullptr || (((uintptr_t) a.residual & 15u) == 0u)) && hc_vec_ok;
    if (vec_ok) {
        const float4 * const src4 = reinterpret_cast<const float4 *>(a.src);
        const uint32_t stride_v8  = a.recv_stride >> 3;
        const size_t   my_v8_off  = (size_t) a.my_rank * (size_t) stride_v8;
        for (uint32_t v = v0 + tid; v < v1; v += (uint32_t) NT) {
            const float4 f0 = src4[2u * v + 0u];
            const float4 f1 = src4[2u * v + 1u];
            uint4 pkt;
            pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
            pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
            pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
            pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
            for (int32_t k = 1; k < a.n_ranks; ++k) {
                const int32_t p = (a.my_rank + k) % a.n_ranks;
                uint16_t * const base = (slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, p) : q4k_tp_select_peer(a.peer_recv1, p);
                reinterpret_cast<uint4 *>(base)[my_v8_off + v] = pkt;
            }
        }

        // Every thread flushes its own posted P2P writes to system scope before CTA sync,
        // guaranteeing visibility before threads 1..n_ranks-1 publish release flags.
        q4k_tp_threadfence_system();
        q4_sync(it);

        if (tid >= 1u && (int32_t) tid < a.n_ranks) {
            const int32_t p = (a.my_rank + (int32_t) tid) % a.n_ranks;
            q4k_tp_st_release_sys_u64(q4k_tp_select_peer(a.peer_flags, p) + (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) a.my_rank,
                                      gen);
        }
        if ((int32_t) tid < a.n_ranks && (int32_t) tid != a.my_rank) {
            const uint64_t * const lf =
                q4k_tp_select_peer(a.peer_flags, a.my_rank) + (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) tid;
            const uint64_t t0 = q4k_tp_clock64();
            while (q4k_tp_ld_acquire_sys_u64(lf) < gen) {
                if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                    atomicMin(s_fault_peer, tid);
                    break;
                }
            }
        }
        q4_sync(it);
        if (*s_fault_peer != 0xffffffffu) {
            if (tid == 0u) {
                q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, gen, (uint32_t) a.my_rank, *s_fault_peer, bx,
                                     q4k_tp_algo_device_sync, q4k_tp_fault_timeout);
            }
            q4_sync(it);
            if (a.use_inline_2pc == 0u || nbx != 1u) {
                return;
            }
        }
        // A04 / N01: Uniform CTA-wide fault abort check (zero warp divergence before sync/shuffles).
        const bool aborted = q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner);
        if (aborted && (a.use_inline_2pc == 0u || nbx != 1u)) {
            return;
        }

        const uint16_t * const local_base =
            (slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, a.my_rank) : q4k_tp_select_peer(a.peer_recv1, a.my_rank);
        const uint4 * const local_v = reinterpret_cast<const uint4 *>(local_base);

        // Single-CTA overlapped inline 2PC (A04 / N01 / N05 / R31):
        // Followers post OK vote right after peer flag sync, all ranks reduce into registers while votes
        // cross PCIe, and outputs (dst / hc_streams) are written ONLY after positive 2PC COMMIT.
        if (a.use_inline_2pc != 0u && nbx == 1u && a.n <= 4096u) {
            q4a_tp_2pc_header h2 = a.inline_2pc;
            h2.d_seq_u64         = nullptr;
            h2.d_seq_u32         = nullptr;
            h2.explicit_gen      = gen;
            bool vote_sent       = false;
            if (!aborted && tid == 0u) {
                vote_sent = q4k_tp_2pc_post_ok_vote_lane0(h2, gen);
            }
            float r0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float r1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float r_rms = 1.0f;
            const uint32_t lim_v8 = inline_hc ? (a.hc_E >> 3) : n_v8;
            if (!aborted) {
                float ss = 0.0f;
                if (tid < lim_v8) {
                    const uint32_t v = v0 + tid;
                    for (int32_t r = 0; r < a.n_ranks; ++r) {
                        uint4 pkt;
                        if (r == a.my_rank) {
                            const float4 f0 = src4[2u * v + 0u];
                            const float4 f1 = src4[2u * v + 1u];
                            pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
                            pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
                            pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
                            pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
                        } else {
                            pkt = local_v[(size_t) r * (size_t) stride_v8 + v];
                        }
                        r0[0] = r0[0] + q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                        r0[1] = r0[1] + q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                        r0[2] = r0[2] + q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                        r0[3] = r0[3] + q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                        r0[4] = r0[4] + q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                        r0[5] = r0[5] + q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                        r0[6] = r0[6] + q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                        r0[7] = r0[7] + q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
                    }
                    if (inline_hc && a.hc_norm_w != nullptr) {
                        Q4_UNROLL
                        for (int k = 0; k < 8; ++k) ss = q4_fma(r0[k], r0[k], ss);
                    }
                }
                if (tid + (uint32_t) NT < lim_v8) {
                    const uint32_t v = v0 + tid + (uint32_t) NT;
                    for (int32_t r = 0; r < a.n_ranks; ++r) {
                        uint4 pkt;
                        if (r == a.my_rank) {
                            const float4 f0 = src4[2u * v + 0u];
                            const float4 f1 = src4[2u * v + 1u];
                            pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
                            pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
                            pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
                            pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
                        } else {
                            pkt = local_v[(size_t) r * (size_t) stride_v8 + v];
                        }
                        r1[0] = r1[0] + q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                        r1[1] = r1[1] + q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                        r1[2] = r1[2] + q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                        r1[3] = r1[3] + q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                        r1[4] = r1[4] + q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                        r1[5] = r1[5] + q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                        r1[6] = r1[6] + q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                        r1[7] = r1[7] + q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
                    }
                    if (inline_hc && a.hc_norm_w != nullptr) {
                        Q4_UNROLL
                        for (int k = 0; k < 8; ++k) ss = q4_fma(r1[k], r1[k], ss);
                    }
                }
                if (inline_hc && a.hc_norm_w != nullptr) {
                    float ws = ss;
                    ws += q4_shfl_xor(it, ws, 16);
                    ws += q4_shfl_xor(it, ws, 8);
                    ws += q4_shfl_xor(it, ws, 4);
                    ws += q4_shfl_xor(it, ws, 2);
                    ws += q4_shfl_xor(it, ws, 1);
                    float * const s_red = reinterpret_cast<float *>(lds + 8);
                    if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
                    q4_sync(it);
                    float bsum = (tid < 8u) ? s_red[tid] : 0.0f;
                    bsum += q4_shfl_xor(it, bsum, 4);
                    bsum += q4_shfl_xor(it, bsum, 2);
                    bsum += q4_shfl_xor(it, bsum, 1);
                    if (tid == 0u) s_red[0] = 1.0f / q4_sqrtf(bsum / (float) a.hc_E + a.hc_eps);
                    q4_sync(it);
                    r_rms = s_red[0];
                }
            }
            if (!q4k_tp_2pc_agree(it, lds, h2, vote_sent)) {
                return;
            }
            if (inline_hc) {
                const bool           write_dst = (a.dst != nullptr && a.dst != a.hc_streams);
                float4 * const       dst4      = write_dst ? reinterpret_cast<float4 *>(a.dst) : nullptr;
                const float * const  pt        = a.hc_post;
                float4 * const       x4        = reinterpret_cast<float4 *>(a.hc_streams);
                const float4 * const nw4       = reinterpret_cast<const float4 *>(a.hc_norm_w);
                const size_t         e4        = (size_t) a.hc_E >> 2;
                auto publish_hc_v8 = [&](uint32_t v_loc, float * rv) {
                    const size_t d4 = (size_t) v_loc * 2u;
                    if (dst4 != nullptr) {
                        dst4[d4 + 0u] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                        dst4[d4 + 1u] = make_float4(rv[4], rv[5], rv[6], rv[7]);
                    }
                    if (nw4 != nullptr) {
                        const float4 w0 = nw4[d4 + 0u];
                        const float4 w1 = nw4[d4 + 1u];
                        rv[0] *= r_rms * w0.x; rv[1] *= r_rms * w0.y; rv[2] *= r_rms * w0.z; rv[3] *= r_rms * w0.w;
                        rv[4] *= r_rms * w1.x; rv[5] *= r_rms * w1.y; rv[6] *= r_rms * w1.z; rv[7] *= r_rms * w1.w;
                    }
                    if (a.hc_count == 4) {
                        const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
                        auto add_stream = [&](size_t s_idx, float pv) {
                            float4 a0 = x4[s_idx * e4 + d4 + 0u];
                            float4 a1 = x4[s_idx * e4 + d4 + 1u];
                            a0.x = q4_fma(rv[0], pv, a0.x); a0.y = q4_fma(rv[1], pv, a0.y);
                            a0.z = q4_fma(rv[2], pv, a0.z); a0.w = q4_fma(rv[3], pv, a0.w);
                            a1.x = q4_fma(rv[4], pv, a1.x); a1.y = q4_fma(rv[5], pv, a1.y);
                            a1.z = q4_fma(rv[6], pv, a1.z); a1.w = q4_fma(rv[7], pv, a1.w);
                            x4[s_idx * e4 + d4 + 0u] = a0;
                            x4[s_idx * e4 + d4 + 1u] = a1;
                        };
                        add_stream(0u, p0); add_stream(1u, p1); add_stream(2u, p2); add_stream(3u, p3);
                    } else {
                        for (int32_t s = 0; s < a.hc_count; ++s) {
                            const float pv = pt[s];
                            float4 a0 = x4[(size_t) s * e4 + d4 + 0u];
                            float4 a1 = x4[(size_t) s * e4 + d4 + 1u];
                            a0.x = q4_fma(rv[0], pv, a0.x); a0.y = q4_fma(rv[1], pv, a0.y);
                            a0.z = q4_fma(rv[2], pv, a0.z); a0.w = q4_fma(rv[3], pv, a0.w);
                            a1.x = q4_fma(rv[4], pv, a1.x); a1.y = q4_fma(rv[5], pv, a1.y);
                            a1.z = q4_fma(rv[6], pv, a1.z); a1.w = q4_fma(rv[7], pv, a1.w);
                            x4[(size_t) s * e4 + d4 + 0u] = a0;
                            x4[(size_t) s * e4 + d4 + 1u] = a1;
                        }
                    }
                };
                if (tid < lim_v8) publish_hc_v8(tid, r0);
                if (tid + (uint32_t) NT < lim_v8) publish_hc_v8(tid + (uint32_t) NT, r1);
            } else {
                float4 * const       dst4 = reinterpret_cast<float4 *>(out_ptr);
                const float4 * const res4 = reinterpret_cast<const float4 *>(a.residual);
                auto publish_f32_v8 = [&](uint32_t v, float * rv) {
                    if (res4 != nullptr) {
                        const float4 q0 = res4[2u * v + 0u];
                        const float4 q1 = res4[2u * v + 1u];
                        rv[0] += q0.x; rv[1] += q0.y; rv[2] += q0.z; rv[3] += q0.w;
                        rv[4] += q1.x; rv[5] += q1.y; rv[6] += q1.z; rv[7] += q1.w;
                    }
                    dst4[2u * v + 0u] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                    dst4[2u * v + 1u] = make_float4(rv[4], rv[5], rv[6], rv[7]);
                };
                if (tid < lim_v8) publish_f32_v8(v0 + tid, r0);
                if (tid + (uint32_t) NT < lim_v8) publish_f32_v8(v0 + tid + (uint32_t) NT, r1);
            }
            return;
        }

        // Optional inline iHC post-norm scatter (only when stage_dst == nullptr; staged mode runs in commit_hc_f32).
        if (inline_hc && a.hc_E <= 4096u && (a.hc_E & 7u) == 0u && ((uintptr_t) a.hc_streams & 15u) == 0u &&
            (a.hc_norm_w == nullptr || (((uintptr_t) a.hc_norm_w & 15u) == 0u))) {
            const uint32_t e_v8 = a.hc_E >> 3;
            float r0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float r1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float ss    = 0.0f;
            if (tid < e_v8) {
                const uint32_t v = v0 + tid;
                for (int32_t r = 0; r < a.n_ranks; ++r) {
                    uint4 pkt;
                    if (r == a.my_rank) {
                        const float4 f0 = src4[2u * v + 0u];
                        const float4 f1 = src4[2u * v + 1u];
                        pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
                        pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
                        pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
                        pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
                    } else {
                        pkt = local_v[(size_t) r * (size_t) stride_v8 + v];
                    }
                    r0[0] = r0[0] + q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                    r0[1] = r0[1] + q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                    r0[2] = r0[2] + q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                    r0[3] = r0[3] + q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                    r0[4] = r0[4] + q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                    r0[5] = r0[5] + q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                    r0[6] = r0[6] + q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                    r0[7] = r0[7] + q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
                }
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) ss = q4_fma(r0[k], r0[k], ss);
            }
            if (tid + (uint32_t) NT < e_v8) {
                const uint32_t v = v0 + tid + (uint32_t) NT;
                for (int32_t r = 0; r < a.n_ranks; ++r) {
                    uint4 pkt;
                    if (r == a.my_rank) {
                        const float4 f0 = src4[2u * v + 0u];
                        const float4 f1 = src4[2u * v + 1u];
                        pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
                        pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
                        pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
                        pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
                    } else {
                        pkt = local_v[(size_t) r * (size_t) stride_v8 + v];
                    }
                    r1[0] = r1[0] + q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                    r1[1] = r1[1] + q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                    r1[2] = r1[2] + q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                    r1[3] = r1[3] + q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                    r1[4] = r1[4] + q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                    r1[5] = r1[5] + q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                    r1[6] = r1[6] + q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                    r1[7] = r1[7] + q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
                }
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) ss = q4_fma(r1[k], r1[k], ss);
            }

            float r_rms = 1.0f;
            if (a.hc_norm_w != nullptr) {
                float ws = ss;
                ws += q4_shfl_xor(it, ws, 16);
                ws += q4_shfl_xor(it, ws, 8);
                ws += q4_shfl_xor(it, ws, 4);
                ws += q4_shfl_xor(it, ws, 2);
                ws += q4_shfl_xor(it, ws, 1);
                float * const s_red = reinterpret_cast<float *>(lds + 8);
                if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
                q4_sync(it);
                float bsum = (tid < 8u) ? s_red[tid] : 0.0f;
                bsum += q4_shfl_xor(it, bsum, 4);
                bsum += q4_shfl_xor(it, bsum, 2);
                bsum += q4_shfl_xor(it, bsum, 1);
                if (tid == 0u) s_red[0] = 1.0f / q4_sqrtf(bsum / (float) a.hc_E + a.hc_eps);
                q4_sync(it);
                r_rms = s_red[0];
            }

            const float * const  pt  = a.hc_post + (size_t) bx * (size_t) a.hc_count;
            float * const        xt  = a.hc_streams + (size_t) bx * (size_t) a.hc_count * (size_t) a.hc_E;
            const float4 * const nw4 = reinterpret_cast<const float4 *>(a.hc_norm_w);
            if (tid < e_v8) {
                if (nw4 != nullptr) {
                    const float4 w0 = nw4[2u * tid + 0u];
                    const float4 w1 = nw4[2u * tid + 1u];
                    r0[0] *= r_rms * w0.x; r0[1] *= r_rms * w0.y; r0[2] *= r_rms * w0.z; r0[3] *= r_rms * w0.w;
                    r0[4] *= r_rms * w1.x; r0[5] *= r_rms * w1.y; r0[6] *= r_rms * w1.z; r0[7] *= r_rms * w1.w;
                }
                const size_t d4 = (size_t) tid * 2u;
                if (a.hc_count == 4) {
                    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
                    const size_t e4 = (size_t) a.hc_E >> 2;
                    float4 * const x4 = reinterpret_cast<float4 *>(xt);
                    auto add_stream = [&](size_t s_idx, float pv) {
                        float4 a0 = x4[s_idx * e4 + d4 + 0u];
                        float4 a1 = x4[s_idx * e4 + d4 + 1u];
                        a0.x = q4_fma(r0[0], pv, a0.x); a0.y = q4_fma(r0[1], pv, a0.y);
                        a0.z = q4_fma(r0[2], pv, a0.z); a0.w = q4_fma(r0[3], pv, a0.w);
                        a1.x = q4_fma(r0[4], pv, a1.x); a1.y = q4_fma(r0[5], pv, a1.y);
                        a1.z = q4_fma(r0[6], pv, a1.z); a1.w = q4_fma(r0[7], pv, a1.w);
                        x4[s_idx * e4 + d4 + 0u] = a0;
                        x4[s_idx * e4 + d4 + 1u] = a1;
                    };
                    add_stream(0u, p0); add_stream(1u, p1); add_stream(2u, p2); add_stream(3u, p3);
                } else {
                    const size_t e4 = (size_t) a.hc_E >> 2;
                    float4 * const x4 = reinterpret_cast<float4 *>(xt);
                    for (int32_t s = 0; s < a.hc_count; ++s) {
                        const float pv = pt[s];
                        float4 a0 = x4[(size_t) s * e4 + d4 + 0u];
                        float4 a1 = x4[(size_t) s * e4 + d4 + 1u];
                        a0.x = q4_fma(r0[0], pv, a0.x); a0.y = q4_fma(r0[1], pv, a0.y);
                        a0.z = q4_fma(r0[2], pv, a0.z); a0.w = q4_fma(r0[3], pv, a0.w);
                        a1.x = q4_fma(r0[4], pv, a1.x); a1.y = q4_fma(r0[5], pv, a1.y);
                        a1.z = q4_fma(r0[6], pv, a1.z); a1.w = q4_fma(r0[7], pv, a1.w);
                        x4[(size_t) s * e4 + d4 + 0u] = a0;
                        x4[(size_t) s * e4 + d4 + 1u] = a1;
                    }
                }
            }
            if (tid + (uint32_t) NT < e_v8) {
                const uint32_t v1_loc = tid + (uint32_t) NT;
                if (nw4 != nullptr) {
                    const float4 w0 = nw4[2u * v1_loc + 0u];
                    const float4 w1 = nw4[2u * v1_loc + 1u];
                    r1[0] *= r_rms * w0.x; r1[1] *= r_rms * w0.y; r1[2] *= r_rms * w0.z; r1[3] *= r_rms * w0.w;
                    r1[4] *= r_rms * w1.x; r1[5] *= r_rms * w1.y; r1[6] *= r_rms * w1.z; r1[7] *= r_rms * w1.w;
                }
                const size_t d4 = (size_t) v1_loc * 2u;
                if (a.hc_count == 4) {
                    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
                    const size_t e4 = (size_t) a.hc_E >> 2;
                    float4 * const x4 = reinterpret_cast<float4 *>(xt);
                    auto add_stream = [&](size_t s_idx, float pv) {
                        float4 a0 = x4[s_idx * e4 + d4 + 0u];
                        float4 a1 = x4[s_idx * e4 + d4 + 1u];
                        a0.x = q4_fma(r1[0], pv, a0.x); a0.y = q4_fma(r1[1], pv, a0.y);
                        a0.z = q4_fma(r1[2], pv, a0.z); a0.w = q4_fma(r1[3], pv, a0.w);
                        a1.x = q4_fma(r1[4], pv, a1.x); a1.y = q4_fma(r1[5], pv, a1.y);
                        a1.z = q4_fma(r1[6], pv, a1.z); a1.w = q4_fma(r1[7], pv, a1.w);
                        x4[s_idx * e4 + d4 + 0u] = a0;
                        x4[s_idx * e4 + d4 + 1u] = a1;
                    };
                    add_stream(0u, p0); add_stream(1u, p1); add_stream(2u, p2); add_stream(3u, p3);
                } else {
                    const size_t e4 = (size_t) a.hc_E >> 2;
                    float4 * const x4 = reinterpret_cast<float4 *>(xt);
                    for (int32_t s = 0; s < a.hc_count; ++s) {
                        const float pv = pt[s];
                        float4 a0 = x4[(size_t) s * e4 + d4 + 0u];
                        float4 a1 = x4[(size_t) s * e4 + d4 + 1u];
                        a0.x = q4_fma(r1[0], pv, a0.x); a0.y = q4_fma(r1[1], pv, a0.y);
                        a0.z = q4_fma(r1[2], pv, a0.z); a0.w = q4_fma(r1[3], pv, a0.w);
                        a1.x = q4_fma(r1[4], pv, a1.x); a1.y = q4_fma(r1[5], pv, a1.y);
                        a1.z = q4_fma(r1[6], pv, a1.z); a1.w = q4_fma(r1[7], pv, a1.w);
                        x4[(size_t) s * e4 + d4 + 0u] = a0;
                        x4[(size_t) s * e4 + d4 + 1u] = a1;
                    }
                }
            }
            return;
        }

        float4 * const         dst4       = reinterpret_cast<float4 *>(out_ptr);
        const float4 * const   res4       = reinterpret_cast<const float4 *>(a.residual);
        for (uint32_t v = v0 + tid; v < v1; v += (uint32_t) NT) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int32_t r = 0; r < a.n_ranks; ++r) {
                uint4 pkt;
                if (r == a.my_rank) {
                    const float4 f0 = src4[2u * v + 0u];
                    const float4 f1 = src4[2u * v + 1u];
                    pkt.x = q4k_tp_pack2_bf16(f0.x, f0.y);
                    pkt.y = q4k_tp_pack2_bf16(f0.z, f0.w);
                    pkt.z = q4k_tp_pack2_bf16(f1.x, f1.y);
                    pkt.w = q4k_tp_pack2_bf16(f1.z, f1.w);
                } else {
                    pkt = local_v[(size_t) r * (size_t) stride_v8 + v];
                }
                s0 = s0 + q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                s1 = s1 + q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                s2 = s2 + q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                s3 = s3 + q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                s4 = s4 + q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                s5 = s5 + q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                s6 = s6 + q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                s7 = s7 + q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
            }
            if (res4 != nullptr) {
                const float4 r0 = res4[2u * v + 0u];
                const float4 r1 = res4[2u * v + 1u];
                s0 = s0 + r0.x; s1 = s1 + r0.y; s2 = s2 + r0.z; s3 = s3 + r0.w;
                s4 = s4 + r1.x; s5 = s5 + r1.y; s6 = s6 + r1.z; s7 = s7 + r1.w;
            }
            dst4[2u * v + 0u] = make_float4(s0, s1, s2, s3);
            dst4[2u * v + 1u] = make_float4(s4, s5, s6, s7);
        }
        return;
    }
#endif

    // Portable scalar fallback using the exact same [e0, e1) partition as the vector path (A06).
    for (uint32_t i = e0 + tid; i < e1; i += (uint32_t) NT) {
        const uint16_t bv = q4_f32_to_bf16(a.src[i]);
        for (int32_t k = 0; k < a.n_ranks; ++k) {
            const int32_t p = (a.my_rank + k) % a.n_ranks;
            uint16_t * const base = (slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, p) : q4k_tp_select_peer(a.peer_recv1, p);
            base[my_off + i] = bv;
        }
    }
    q4k_tp_threadfence_system();
    q4_sync(it);
    if ((int32_t) tid < a.n_ranks) {
        const int32_t p = (a.my_rank + (int32_t) tid) % a.n_ranks;
        q4k_tp_st_release_sys_u64(q4k_tp_select_peer(a.peer_flags, p) + (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) a.my_rank, gen);
    }
    if ((int32_t) tid < a.n_ranks) {
        const uint64_t * const lf =
            q4k_tp_select_peer(a.peer_flags, a.my_rank) + (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) tid;
        const uint64_t t0 = q4k_tp_clock64();
        while (q4k_tp_ld_acquire_sys_u64(lf) < gen) {
            if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                atomicMin(s_fault_peer, tid);
                break;
            }
        }
    }
    q4_sync(it);
    if (*s_fault_peer != 0xffffffffu) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, gen, (uint32_t) a.my_rank, *s_fault_peer, bx,
                                 q4k_tp_algo_device_sync, q4k_tp_fault_timeout);
        }
        q4_sync(it);
        return;
    }
    if (q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner)) {
        return;
    }
    const uint16_t * const local_base =
        (slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, a.my_rank) : q4k_tp_select_peer(a.peer_recv1, a.my_rank);
    if (inline_hc) {
        float ss = 0.0f;
        for (uint32_t i = e0 + tid; i < e1; i += (uint32_t) NT) {
            float acc = 0.0f;
            for (int32_t r = 0; r < a.n_ranks; ++r) {
                acc = acc + q4_bf16_to_f32(local_base[(size_t) r * (size_t) a.recv_stride + i]);
            }
            out_ptr[i] = acc;
            ss = q4_fma(acc, acc, ss);
        }
        float r_rms = 1.0f;
        if (a.hc_norm_w != nullptr) {
            float ws = ss;
            ws += q4_shfl_xor(it, ws, 16);
            ws += q4_shfl_xor(it, ws, 8);
            ws += q4_shfl_xor(it, ws, 4);
            ws += q4_shfl_xor(it, ws, 2);
            ws += q4_shfl_xor(it, ws, 1);
            float * const s_red = reinterpret_cast<float *>(lds + 8);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
            q4_sync(it);
            float bsum = (tid < 8u) ? s_red[tid] : 0.0f;
            bsum += q4_shfl_xor(it, bsum, 4);
            bsum += q4_shfl_xor(it, bsum, 2);
            bsum += q4_shfl_xor(it, bsum, 1);
            if (tid == 0u) s_red[0] = 1.0f / q4_sqrtf(bsum / (float) a.hc_E + a.hc_eps);
            q4_sync(it);
            r_rms = s_red[0];
        }
        const float * const pt = a.hc_post + (size_t) bx * (size_t) a.hc_count;
        float * const       xt = a.hc_streams + (size_t) bx * (size_t) a.hc_count * (size_t) a.hc_E;
        for (uint32_t d = tid; d < a.hc_E; d += (uint32_t) NT) {
            float yv = out_ptr[e0 + d];
            if (a.hc_norm_w != nullptr) yv = yv * r_rms * a.hc_norm_w[d];
            for (int32_t s = 0; s < a.hc_count; ++s) {
                xt[(size_t) s * (size_t) a.hc_E + d] = q4_fma(yv, pt[s], xt[(size_t) s * (size_t) a.hc_E + d]);
            }
        }
        return;
    }
    for (uint32_t i = e0 + tid; i < e1; i += (uint32_t) NT) {
        float acc = 0.0f;
        for (int32_t r = 0; r < a.n_ranks; ++r) {
            acc = acc + q4_bf16_to_f32(local_base[(size_t) r * (size_t) a.recv_stride + i]);
        }
        if (a.residual != nullptr) acc = acc + a.residual[i];
        out_ptr[i] = acc;
    }
}

Q4_DEV float q4k_tp_bf16_u4_ss(uint4 pkt) {
    const float v0 = q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
    const float v1 = q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
    const float v2 = q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
    const float v3 = q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
    const float v4 = q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
    const float v5 = q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
    const float v6 = q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
    const float v7 = q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
    float ss = q4_fma(v0, v0, 0.0f);
    ss = q4_fma(v1, v1, ss);
    ss = q4_fma(v2, v2, ss);
    ss = q4_fma(v3, v3, ss);
    ss = q4_fma(v4, v4, ss);
    ss = q4_fma(v5, v5, ss);
    ss = q4_fma(v6, v6, ss);
    ss = q4_fma(v7, v7, ss);
    return ss;
}

Q4_DEV void q4k_tp_hc_scatter_u4(uint32_t v_loc, uint4 pkt, float r_rms, const float4 * nw4,
                                 const float * pt, float4 * x4, size_t e4, int32_t hc_count) {
    float4 o0 = make_float4(q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.x >> 16)),
                            q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.y >> 16)));
    float4 o1 = make_float4(q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.z >> 16)),
                            q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.w >> 16)));
    if (nw4 != nullptr) {
        const float4 w0 = nw4[2u * v_loc + 0u];
        const float4 w1 = nw4[2u * v_loc + 1u];
        o0.x *= r_rms * w0.x; o0.y *= r_rms * w0.y; o0.z *= r_rms * w0.z; o0.w *= r_rms * w0.w;
        o1.x *= r_rms * w1.x; o1.y *= r_rms * w1.y; o1.z *= r_rms * w1.z; o1.w *= r_rms * w1.w;
    }
    const size_t d4 = (size_t) v_loc * 2u;
    for (int32_t s = 0; s < hc_count; ++s) {
        const float pv = pt[s];
        float4 a0 = x4[(size_t) s * e4 + d4 + 0u];
        float4 a1 = x4[(size_t) s * e4 + d4 + 1u];
        a0.x = q4_fma(o0.x, pv, a0.x); a0.y = q4_fma(o0.y, pv, a0.y);
        a0.z = q4_fma(o0.z, pv, a0.z); a0.w = q4_fma(o0.w, pv, a0.w);
        a1.x = q4_fma(o1.x, pv, a1.x); a1.y = q4_fma(o1.y, pv, a1.y);
        a1.z = q4_fma(o1.z, pv, a1.z); a1.w = q4_fma(o1.w, pv, a1.w);
        x4[(size_t) s * e4 + d4 + 0u] = a0;
        x4[(size_t) s * e4 + d4 + 1u] = a1;
    }
}

Q4_DEV void q4k_tp_store_bf16_u4(uint32_t v, uint4 pkt, float4 * dst4, const float4 * res4) {
    float4 o0 = make_float4(q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.x >> 16)),
                            q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.y >> 16)));
    float4 o1 = make_float4(q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.z >> 16)),
                            q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu)),
                            q4_bf16_to_f32((uint16_t) (pkt.w >> 16)));
    if (res4 != nullptr) {
        const float4 x0 = res4[2u * v + 0u];
        const float4 x1 = res4[2u * v + 1u];
        o0.x += x0.x; o0.y += x0.y; o0.z += x0.z; o0.w += x0.w;
        o1.x += x1.x; o1.y += x1.y; o1.z += x1.z; o1.w += x1.w;
    }
    dst4[2u * v + 0u] = o0;
    dst4[2u * v + 1u] = o1;
}

// 2-Level NUMA-Island Device-Side P2P Push-Barrier AllReduce (+ optional fused iHC post-norm)
// with per-block rotating island leaders (balances multi-token leader PCIe BW across all GPUs
// in each island while keeping canonical island0 + island1 ascending-rank order, 0B stack/spill,
// single-kernel CUDA-Graph capturable, and bit-identical between T=1 and T=2..8 verify windows).
// A06: Never switches locally to flat push_sync on unaligned pointers; handles any pointer alignment
// via safe scalar load/store helpers while keeping identical hierarchical wire packets and flags.
template <int NT>
Q4_DEV void q4k_tp_push_sync_hier_bf16(const q4_item & it, unsigned char * lds, const q4a_tp_push_sync_bf16 a) {
    float * const  out_ptr   = (a.stage_dst != nullptr) ? a.stage_dst : a.dst;
    const bool     inline_hc = (a.stage_dst == nullptr && a.hc_streams != nullptr && a.hc_post != nullptr &&
                                a.hc_count > 0 && a.hc_E > 0u && a.hc_E <= 4096u);
    const bool     src_al16  = (((uintptr_t) a.src & 15u) == 0u);
    const bool     dst_al16  = (((uintptr_t) out_ptr & 15u) == 0u);
    const bool     res_al16  = (a.residual == nullptr || (((uintptr_t) a.residual & 15u) == 0u));
    const uint32_t bx        = (uint32_t) it.bx();
    const uint32_t nbx       = (uint32_t) it.nbx();
    const uint32_t tid       = (uint32_t) it.tid();
    uint64_t * const s_gen        = reinterpret_cast<uint64_t *>(lds);
    uint32_t * const s_fault_peer = reinterpret_cast<uint32_t *>(lds + 40);
    uint32_t * const s_abort      = reinterpret_cast<uint32_t *>(lds + 44);
    const uint64_t   wait_limit   = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 32);

    if (tid == 0u) {
        uint64_t g = a.explicit_gen;
        if (g == 0ull) {
            if (a.use_shared_seq != 0u) {
                g = a.local_seq[0];
            } else {
                g              = a.local_seq[0] + 1ull;
                a.local_seq[0] = g;
            }
        }
        s_gen[0]      = g;
        *s_fault_peer = 0xffffffffu;
        *s_abort      = 0u;
    }
    q4_sync(it);

    const uint64_t gen       = s_gen[0];
    if (gen == 0ull) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, 0ull, (uint32_t) a.my_rank, 0xffffffffu, bx,
                                 q4k_tp_algo_hier_sync, q4k_tp_fault_bad_gen);
        }
        q4_sync(it);
        return;
    }
    const uint32_t slot      = (uint32_t) (gen & 1ull);
    const uint32_t n_v8      = a.n >> 3;
    const uint32_t per_blk   = (n_v8 + nbx - 1u) / nbx;
    const uint32_t v0        = bx * per_blk;
    const uint32_t v1        = (v0 + per_blk) < n_v8 ? (v0 + per_blk) : n_v8;
    const uint32_t stride_v8 = a.recv_stride >> 3;

    uint4 * const my_recv =
        reinterpret_cast<uint4 *>((slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, a.my_rank)
                                               : q4k_tp_select_peer(a.peer_recv1, a.my_rank));
    const int32_t  ld0     = (int32_t) ((a.hier_isl0_packed >> ((bx % (uint32_t) a.hier_cnt0) << 3)) & 0xffu);
    const int32_t  ld1     = (int32_t) ((a.hier_isl1_packed >> ((bx % (uint32_t) a.hier_cnt1) << 3)) & 0xffu);
    const int32_t  my_ld   = (a.hier_my_isl == 0) ? ld0 : ld1;
    const int32_t  oth_ld  = (a.hier_my_isl == 0) ? ld1 : ld0;
    const uint32_t my_mask = (a.hier_my_isl == 0) ? a.hier_mask0 : a.hier_mask1;

    const bool fast_2iter = (v1 - v0) <= (uint32_t) (2 * NT);
    const bool h0         = (v0 + tid) < v1;
    const bool h1         = (v0 + tid + (uint32_t) NT) < v1;
    uint4      p0         = make_uint4(0u, 0u, 0u, 0u);
    uint4      p1         = make_uint4(0u, 0u, 0u, 0u);

    if (a.my_rank != my_ld) {
        // Non-leader: 1 local intra-NUMA push to my_ld, wait for final broadcast from my_ld.
        uint4 * const ld_recv =
            reinterpret_cast<uint4 *>((slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, my_ld)
                                                   : q4k_tp_select_peer(a.peer_recv1, my_ld));
        const size_t my_v8_off = (size_t) a.my_rank * (size_t) stride_v8;
        for (uint32_t v = v0 + tid; v < v1; v += (uint32_t) NT) {
            ld_recv[my_v8_off + v] = q4k_tp_load_pack8_bf16(a.src, v, src_al16);
        }
        q4k_tp_threadfence_system();
        q4_sync(it);
        if (tid == 0u) {
            q4k_tp_st_release_sys_u64(q4k_tp_select_peer(a.peer_flags, my_ld) +
                                          (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) a.my_rank,
                                      gen);
            const uint64_t * const lf = q4k_tp_select_peer(a.peer_flags, a.my_rank) +
                                        (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) my_ld;
            const uint64_t t0 = q4k_tp_clock64();
            while (q4k_tp_ld_acquire_sys_u64(lf) < gen) {
                if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                    atomicMin(s_fault_peer, (uint32_t) my_ld);
                    break;
                }
            }
        }
        q4_sync(it);
        if (*s_fault_peer != 0xffffffffu) {
            if (tid == 0u) {
                q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, gen, (uint32_t) a.my_rank, *s_fault_peer, bx,
                                     q4k_tp_algo_hier_sync, q4k_tp_fault_timeout);
            }
            q4_sync(it);
            return;
        }

        if (!fast_2iter) {
            if (q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner)) {
                return;
            }
            for (uint32_t v = v0 + tid; v < v1; v += (uint32_t) NT) {
                q4k_tp_store_bf16_u4_safe(v, my_recv[v], out_ptr, a.residual, dst_al16, res_al16);
            }
            return;
        }
        if (h0) p0 = my_recv[v0 + tid];
        if (h1) p1 = my_recv[v0 + tid + (uint32_t) NT];
    } else {
        // Island leader for block bx:
        // Step 1: Wait for all intra-island non-leader members.
        if ((int32_t) tid < a.n_ranks && (int32_t) tid != a.my_rank && ((my_mask >> tid) & 1u) != 0u) {
            const uint64_t * const lf =
                q4k_tp_select_peer(a.peer_flags, a.my_rank) + (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) tid;
            const uint64_t t0 = q4k_tp_clock64();
            while (q4k_tp_ld_acquire_sys_u64(lf) < gen) {
                if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                    atomicMin(s_fault_peer, tid);
                    break;
                }
            }
        }
        q4_sync(it);
        if (*s_fault_peer != 0xffffffffu) {
            if (tid == 0u) {
                q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, gen, (uint32_t) a.my_rank, *s_fault_peer, bx,
                                     q4k_tp_algo_hier_sync, q4k_tp_fault_timeout);
            }
            q4_sync(it);
            return;
        }

        // Step 2: Reduce my island in ascending rank order -> push ONE BF16 packet to oth_ld across UPI.
        uint4 * const oth_recv =
            reinterpret_cast<uint4 *>((slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, oth_ld)
                                                   : q4k_tp_select_peer(a.peer_recv1, oth_ld));
        const size_t my_v8_off = (size_t) a.my_rank * (size_t) stride_v8;
        auto reduce_island_v = [&](uint32_t v) -> uint4 {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int32_t r = 0; r < a.n_ranks; ++r) {
                if (((my_mask >> (uint32_t) r) & 1u) == 0u) continue;
                const uint4 pkt = (r == a.my_rank) ? q4k_tp_load_pack8_bf16(a.src, v, src_al16)
                                                   : my_recv[(size_t) r * (size_t) stride_v8 + v];
                s0 += q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu));
                s1 += q4_bf16_to_f32((uint16_t) (pkt.x >> 16));
                s2 += q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu));
                s3 += q4_bf16_to_f32((uint16_t) (pkt.y >> 16));
                s4 += q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu));
                s5 += q4_bf16_to_f32((uint16_t) (pkt.z >> 16));
                s6 += q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu));
                s7 += q4_bf16_to_f32((uint16_t) (pkt.w >> 16));
            }
            uint4 is_pkt;
            is_pkt.x = q4k_tp_pack2_bf16(s0, s1);
            is_pkt.y = q4k_tp_pack2_bf16(s2, s3);
            is_pkt.z = q4k_tp_pack2_bf16(s4, s5);
            is_pkt.w = q4k_tp_pack2_bf16(s6, s7);
            oth_recv[my_v8_off + v] = is_pkt;
            return is_pkt;
        };
        uint4 my_is0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 my_is1 = make_uint4(0u, 0u, 0u, 0u);
        if (fast_2iter) {
            if (h0) my_is0 = reduce_island_v(v0 + tid);
            if (h1) my_is1 = reduce_island_v(v0 + tid + (uint32_t) NT);
        } else {
            for (uint32_t v = v0 + tid; v < v1; v += (uint32_t) NT) {
                my_recv[my_v8_off + v] = reduce_island_v(v);
            }
        }
        q4k_tp_threadfence_system();
        q4_sync(it);

        // Step 3: Cross-UPI 2-leader handshake (ONLY 1 flag each way!).
        if (tid == 0u) {
            q4k_tp_st_release_sys_u64(q4k_tp_select_peer(a.peer_flags, oth_ld) +
                                          (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) a.my_rank,
                                      gen);
            const uint64_t * const lf =
                q4k_tp_select_peer(a.peer_flags, a.my_rank) + (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) oth_ld;
            const uint64_t t0 = q4k_tp_clock64();
            while (q4k_tp_ld_acquire_sys_u64(lf) < gen) {
                if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                    atomicMin(s_fault_peer, (uint32_t) oth_ld);
                    break;
                }
            }
        }
        q4_sync(it);
        if (*s_fault_peer != 0xffffffffu) {
            if (tid == 0u) {
                q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, gen, (uint32_t) a.my_rank, *s_fault_peer, bx,
                                     q4k_tp_algo_hier_sync, q4k_tp_fault_timeout);
            }
            q4_sync(it);
            return;
        }

        // Step 4: Combine (island0 + island1) in fixed canonical order -> broadcast locally to island non-leaders.
        const size_t off_oth = (size_t) oth_ld * (size_t) stride_v8;
        auto combine_q = [&](uint32_t v, uint4 q0, uint4 q1) -> uint4 {
            const float s0 = q4_bf16_to_f32((uint16_t) (q0.x & 0xffffu)) + q4_bf16_to_f32((uint16_t) (q1.x & 0xffffu));
            const float s1 = q4_bf16_to_f32((uint16_t) (q0.x >> 16)) + q4_bf16_to_f32((uint16_t) (q1.x >> 16));
            const float s2 = q4_bf16_to_f32((uint16_t) (q0.y & 0xffffu)) + q4_bf16_to_f32((uint16_t) (q1.y & 0xffffu));
            const float s3 = q4_bf16_to_f32((uint16_t) (q0.y >> 16)) + q4_bf16_to_f32((uint16_t) (q1.y >> 16));
            const float s4 = q4_bf16_to_f32((uint16_t) (q0.z & 0xffffu)) + q4_bf16_to_f32((uint16_t) (q1.z & 0xffffu));
            const float s5 = q4_bf16_to_f32((uint16_t) (q0.z >> 16)) + q4_bf16_to_f32((uint16_t) (q1.z >> 16));
            const float s6 = q4_bf16_to_f32((uint16_t) (q0.w & 0xffffu)) + q4_bf16_to_f32((uint16_t) (q1.w & 0xffffu));
            const float s7 = q4_bf16_to_f32((uint16_t) (q0.w >> 16)) + q4_bf16_to_f32((uint16_t) (q1.w >> 16));
            uint4 fin;
            fin.x = q4k_tp_pack2_bf16(s0, s1);
            fin.y = q4k_tp_pack2_bf16(s2, s3);
            fin.z = q4k_tp_pack2_bf16(s4, s5);
            fin.w = q4k_tp_pack2_bf16(s6, s7);
            for (int32_t p = 0; p < a.n_ranks; ++p) {
                if (p != a.my_rank && ((my_mask >> (uint32_t) p) & 1u) != 0u) {
                    uint4 * const pr = reinterpret_cast<uint4 *>((slot == 0u) ? q4k_tp_select_peer(a.peer_recv0, p)
                                                                              : q4k_tp_select_peer(a.peer_recv1, p));
                    pr[v] = fin;
                }
            }
            return fin;
        };

        if (!fast_2iter) {
            const size_t off_ld0 = (size_t) ld0 * (size_t) stride_v8;
            const size_t off_ld1 = (size_t) ld1 * (size_t) stride_v8;
            const bool   aborted = q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner);
            for (uint32_t v = v0 + tid; v < v1; v += (uint32_t) NT) {
                const uint4 fin = combine_q(v, my_recv[off_ld0 + v], my_recv[off_ld1 + v]);
                if (!aborted) {
                    q4k_tp_store_bf16_u4_safe(v, fin, out_ptr, a.residual, dst_al16, res_al16);
                }
            }
            q4k_tp_threadfence_system();
            q4_sync(it);
            if ((int32_t) tid < a.n_ranks && (int32_t) tid != a.my_rank && ((my_mask >> tid) & 1u) != 0u) {
                q4k_tp_st_release_sys_u64(q4k_tp_select_peer(a.peer_flags, (int32_t) tid) +
                                              (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) a.my_rank,
                                          gen);
            }
            return;
        }
        if (h0) {
            const uint32_t vv  = v0 + tid;
            const uint4    oth = my_recv[off_oth + vv];
            p0                 = (a.hier_my_isl == 0) ? combine_q(vv, my_is0, oth) : combine_q(vv, oth, my_is0);
        }
        if (h1) {
            const uint32_t vv  = v0 + tid + (uint32_t) NT;
            const uint4    oth = my_recv[off_oth + vv];
            p1                 = (a.hier_my_isl == 0) ? combine_q(vv, my_is1, oth) : combine_q(vv, oth, my_is1);
        }
        // Release local non-leaders BEFORE local epilogue so they run in parallel with leader.
        q4k_tp_threadfence_system();
        q4_sync(it);
        if ((int32_t) tid < a.n_ranks && (int32_t) tid != a.my_rank && ((my_mask >> tid) & 1u) != 0u) {
            q4k_tp_st_release_sys_u64(q4k_tp_select_peer(a.peer_flags, (int32_t) tid) +
                                          (size_t) bx * (size_t) q4k_tp_max_ranks + (size_t) a.my_rank,
                                      gen);
        }
    }

    // Shared zero-spill fast_2iter epilogue (both leader and non-leader converge here).
    // N01: Uniform CTA abort check BEFORE any shuffle/sync in HC epilogue.
    if (q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner)) {
        return;
    }
    if (inline_hc) {
        float ss = 0.0f;
        if (h0) ss += q4k_tp_bf16_u4_ss(p0);
        if (h1) ss += q4k_tp_bf16_u4_ss(p1);
        float r_rms = 1.0f;
        if (a.hc_norm_w != nullptr) {
            float ws = ss;
            ws += q4_shfl_xor(it, ws, 16);
            ws += q4_shfl_xor(it, ws, 8);
            ws += q4_shfl_xor(it, ws, 4);
            ws += q4_shfl_xor(it, ws, 2);
            ws += q4_shfl_xor(it, ws, 1);
            float * const s_red = reinterpret_cast<float *>(lds + 8);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
            q4_sync(it);
            float bsum = (tid < 8u) ? s_red[tid] : 0.0f;
            bsum += q4_shfl_xor(it, bsum, 4);
            bsum += q4_shfl_xor(it, bsum, 2);
            bsum += q4_shfl_xor(it, bsum, 1);
            if (tid == 0u) s_red[0] = 1.0f / q4_sqrtf(bsum / (float) a.hc_E + a.hc_eps);
            q4_sync(it);
            r_rms = s_red[0];
        }
        const float * const pt = a.hc_post + (size_t) bx * (size_t) a.hc_count;
        float * const       xt = a.hc_streams + (size_t) bx * (size_t) a.hc_count * (size_t) a.hc_E;
        auto scatter_pkt = [&](uint32_t v_loc, uint4 pkt) {
            float vals[8] = {
                q4_bf16_to_f32((uint16_t) (pkt.x & 0xffffu)), q4_bf16_to_f32((uint16_t) (pkt.x >> 16)),
                q4_bf16_to_f32((uint16_t) (pkt.y & 0xffffu)), q4_bf16_to_f32((uint16_t) (pkt.y >> 16)),
                q4_bf16_to_f32((uint16_t) (pkt.z & 0xffffu)), q4_bf16_to_f32((uint16_t) (pkt.z >> 16)),
                q4_bf16_to_f32((uint16_t) (pkt.w & 0xffffu)), q4_bf16_to_f32((uint16_t) (pkt.w >> 16))
            };
            const uint32_t d0 = v_loc << 3;
            if (a.hc_norm_w != nullptr) {
                Q4_UNROLL
                for (uint32_t k = 0u; k < 8u; ++k) vals[k] *= r_rms * a.hc_norm_w[d0 + k];
            }
            for (int32_t s = 0; s < a.hc_count; ++s) {
                const float pv = pt[s];
                float * const xs = xt + (size_t) s * (size_t) a.hc_E + d0;
                Q4_UNROLL
                for (uint32_t k = 0u; k < 8u; ++k) xs[k] = q4_fma(vals[k], pv, xs[k]);
            }
        };
        if (h0) scatter_pkt(tid, p0);
        if (h1) scatter_pkt(tid + (uint32_t) NT, p1);
    } else {
        if (h0) q4k_tp_store_bf16_u4_safe(v0 + tid, p0, out_ptr, a.residual, dst_al16, res_al16);
        if (h1) q4k_tp_store_bf16_u4_safe(v0 + tid + (uint32_t) NT, p1, out_ptr, a.residual, dst_al16, res_al16);
    }
}

Q4_DEV uint64_t q4k_tp_ld_cv_u64(const uint64_t * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#elif defined(Q4_GPU_EMU)
    return *p;
#else
    return *reinterpret_cast<const volatile uint64_t *>(p);
#endif
}

Q4_DEV uint4 q4k_tp_ld_cv_u128(const uint4 * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
#elif defined(Q4_GPU_EMU)
    return *p;
#else
    const volatile uint32_t * vp = reinterpret_cast<const volatile uint32_t *>(p);
    uint4 v;
    v.x = vp[0]; v.y = vp[1]; v.z = vp[2]; v.w = vp[3];
    return v;
#endif
}

Q4_DEV uint32_t q4k_tp_ld_acq_sys_u32(const uint32_t * p) {
    return q4k_tp_ld_acq_u32(p);
}

Q4_DEV void q4k_tp_st_rel_sys_u32(uint32_t * p, uint32_t v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    __threadfence_system();
#    if defined(__HIP_MEMORY_SCOPE_SYSTEM)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#    else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#    endif
    __threadfence_system();
#elif defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
    (void) _InterlockedExchange(reinterpret_cast<volatile long *>(p), static_cast<long>(v));
#    else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#    endif
#else
    *reinterpret_cast<volatile uint32_t *>(p) = v;
#endif
}

Q4_DEV void q4k_tp_sleep_ns(uint32_t ns) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void) ns;
#endif
}

// Single-kernel device-side P2P-push + local-HBM flag-spin BF16 AllReduce (CUDA Graph safe).
// Uses system-scoped release/acquire flag synchronization and 128-bit dynamic-SMEM-staged parallel-warp
// peer broadcast for common decode hidden sizes (n <= 4096, n % 8 == 0, 1 CTA).
// N01 / N02: Zero static __shared__ (safe in CPU-EMU & TSan), alignment-safe FP32 loads/stores on fast path,
// uniform CTA fault abort check, and identical wire layout + grid across aligned and unaligned ranks.
template <int NT>
Q4_DEV void q4k_tp_push_barrier_bf16(const q4_item & it, unsigned char * lds, const q4a_tp_push_barrier_bf16 a) {
    const uint32_t bx   = (uint32_t) it.bx();
    const uint32_t nbx  = (uint32_t) it.nbx();
    const uint32_t tid  = (uint32_t) it.tid();
    const int32_t  mr   = a.my_rank;
    const int32_t  nr   = a.n_ranks;
    if (a.n == 0u || nr <= 0) return;

    const uint32_t base_seq = (a.d_seq != nullptr) ? (*a.d_seq) : 0u;
    if (base_seq == 0u) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, 0ull, (uint32_t) mr, 0xffffffffu, bx,
                                 q4k_tp_algo_barrier, q4k_tp_fault_bad_gen);
        }
        q4_sync(it);
        return;
    }
    const uint32_t seq  = base_seq + a.seq_off;
    if (seq == 0u) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, 0ull, (uint32_t) mr, 0xffffffffu, bx,
                                 q4k_tp_algo_barrier, q4k_tp_fault_bad_gen);
        }
        q4_sync(it);
        return;
    }
    const uint32_t slot = seq & (uint32_t) (q4k_tp_bar_slots - 1);
    const size_t   soff = (size_t) slot * (size_t) a.slot_stride_u16;
    const size_t   foff = ((size_t) slot * (size_t) q4k_tp_bar_max_blocks + (size_t) bx) *
                          (size_t) q4k_tp_bar_flag_stride;
    float * const  bar_out = (a.stage_dst != nullptr) ? a.stage_dst : a.dst;

    uint32_t * const s_fault_peer = reinterpret_cast<uint32_t *>(lds + 0);
    uint32_t * const s_abort      = reinterpret_cast<uint32_t *>(lds + 4);
    if (tid == 0u) {
        *s_fault_peer = 0xffffffffu;
        *s_abort      = 0u;
    }
    q4_sync(it);
    const uint64_t wait_limit = (a.timeout_ticks > 0ull) ? a.timeout_ticks : (1ULL << 32);

    // Fast path: 1 CTA, n <= 4096, multiple of 8 (covers E=2048, 3072, 4096 decode with 8 KiB dynamic SMEM).
    if (nbx == 1u && a.n <= 4096u && (a.n & 7u) == 0u && NT == 256) {
        uint4 * const  local_pk = reinterpret_cast<uint4 *>(lds + 64);
        const uint32_t n8       = a.n >> 3;
        const bool     src_al16 = (((uintptr_t) a.src & 15u) == 0u);
        const bool     dst_al16 = (((uintptr_t) bar_out & 15u) == 0u);
        const bool     res_al16 = (a.residual == nullptr || (((uintptr_t) a.residual & 15u) == 0u));
        for (uint32_t i = tid; i < n8; i += 256u) {
            local_pk[i] = q4k_tp_load_pack8_bf16(a.src, i, src_al16);
        }
        q4_sync(it);

        const int32_t n_rem = nr - 1;
        if (n_rem > 0) {
            const int32_t wp   = (int32_t) (tid >> 5);
            const int32_t lane = (int32_t) (tid & 31u);
            const int32_t wpp  = 8 / n_rem;
            if (wpp >= 1) {
                const int32_t grp  = wp / wpp;
                const int32_t subw = wp - grp * wpp;
                if (grp < n_rem) {
                    const int32_t p = (mr + 1 + grp) % nr;
                    uint4 * const d4 = reinterpret_cast<uint4 *>(a.peer_recv[p] + soff);
                    for (uint32_t i = (uint32_t) (subw * 32 + lane); i < n8; i += (uint32_t) (wpp * 32)) {
                        d4[i] = local_pk[i];
                    }
                }
            } else {
                for (int32_t step = 1; step < nr; ++step) {
                    const int32_t p = (mr + step) % nr;
                    uint4 * const d4 = reinterpret_cast<uint4 *>(a.peer_recv[p] + soff);
                    for (uint32_t i = tid; i < n8; i += 256u) {
                        d4[i] = local_pk[i];
                    }
                }
            }
            q4k_tp_threadfence_system();
            q4_sync(it);

            if ((int32_t) tid < n_rem) {
                const int32_t p = (mr + 1 + (int32_t) tid) % nr;
                q4k_tp_st_rel_sys_u32(a.peer_flag[p] + foff, seq);
            }
            q4_sync(it);

            if ((int32_t) tid < n_rem) {
                const int32_t p = (mr + 1 + (int32_t) tid) % nr;
                const uint32_t * const lf = a.my_flag[p] + foff;
                const uint64_t t0 = q4k_tp_clock64();
                while ((int32_t) (q4k_tp_ld_acq_sys_u32(lf) - seq) < 0) {
                    if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                        atomicMin(s_fault_peer, (uint32_t) p);
                        break;
                    }
                }
            }
            q4_sync(it);
            if (*s_fault_peer != 0xffffffffu) {
                if (tid == 0u) {
                    q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, (uint64_t) seq, (uint32_t) mr, *s_fault_peer, bx,
                                         q4k_tp_algo_barrier, q4k_tp_fault_timeout);
                }
                q4_sync(it);
                if (a.use_inline_2pc == 0u) {
                    return;
                }
            }
        }

        const bool aborted = q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner);
        if (a.use_inline_2pc != 0u) {
            // Single-CTA overlapped inline 2PC (A04 / N01 / N05 / R31):
            // Followers post OK vote before reducing into registers; dst is written ONLY after 2PC COMMIT.
            q4a_tp_2pc_header h2 = a.inline_2pc;
            h2.d_seq_u32         = nullptr;
            h2.d_seq_u64         = nullptr;
            h2.explicit_gen      = (uint64_t) seq;
            bool vote_sent       = false;
            if (!aborted && tid == 0u) {
                vote_sent = q4k_tp_2pc_post_ok_vote_lane0(h2, (uint64_t) seq);
            }
            float reg0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float reg1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (!aborted) {
                auto reduce_v8 = [&](uint32_t idx, float * acc) {
                    for (int32_t r = 0; r < nr; ++r) {
                        const uint4 pk =
                            (r == mr) ? local_pk[idx]
                                      : q4k_tp_ld_cv_u128(reinterpret_cast<const uint4 *>(a.my_recv[r] + soff) + idx);
                        acc[0] = acc[0] + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                        acc[1] = acc[1] + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                        acc[2] = acc[2] + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                        acc[3] = acc[3] + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                        acc[4] = acc[4] + q4_bf16_to_f32((uint16_t) (pk.z & 0xffffu));
                        acc[5] = acc[5] + q4_bf16_to_f32((uint16_t) (pk.z >> 16));
                        acc[6] = acc[6] + q4_bf16_to_f32((uint16_t) (pk.w & 0xffffu));
                        acc[7] = acc[7] + q4_bf16_to_f32((uint16_t) (pk.w >> 16));
                    }
                };
                if (tid < n8) reduce_v8(tid, reg0);
                if (tid + 256u < n8) reduce_v8(tid + 256u, reg1);
            }
            if (!q4k_tp_2pc_agree(it, lds, h2, vote_sent)) {
                return;
            }
            if (tid < n8) {
                q4k_tp_store8_f32_vals(bar_out, a.residual, tid, reg0[0], reg0[1], reg0[2], reg0[3], reg0[4], reg0[5],
                                       reg0[6], reg0[7], dst_al16, res_al16);
            }
            if (tid + 256u < n8) {
                q4k_tp_store8_f32_vals(bar_out, a.residual, tid + 256u, reg1[0], reg1[1], reg1[2], reg1[3], reg1[4],
                                       reg1[5], reg1[6], reg1[7], dst_al16, res_al16);
            }
            return;
        }
        if (aborted) {
            return;
        }
        for (uint32_t i = tid; i < n8; i += 256u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            for (int32_t r = 0; r < nr; ++r) {
                const uint4 pk = (r == mr) ? local_pk[i]
                                           : q4k_tp_ld_cv_u128(reinterpret_cast<const uint4 *>(a.my_recv[r] + soff) + i);
                acc0 = acc0 + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                acc1 = acc1 + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                acc2 = acc2 + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                acc3 = acc3 + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                acc4 = acc4 + q4_bf16_to_f32((uint16_t) (pk.z & 0xffffu));
                acc5 = acc5 + q4_bf16_to_f32((uint16_t) (pk.z >> 16));
                acc6 = acc6 + q4_bf16_to_f32((uint16_t) (pk.w & 0xffffu));
                acc7 = acc7 + q4_bf16_to_f32((uint16_t) (pk.w >> 16));
            }
            q4k_tp_store8_f32_vals(bar_out, a.residual, i, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                                   dst_al16, res_al16);
        }
        return;
    }

    // Medium verify-window fast path: 1 CTA, 4096 < n <= 16384, multiple of 8 (covers T=2..4 GLM53/NC verify).
    // Uses 128-bit coalesced P2P pushes, 1 flag per peer, and overlapped inline 2PC staged in a.stage_dst
    // so a.dst is NEVER written unless positive 2PC COMMIT succeeds (A04 / N01 / N05 / R31).
    if (nbx == 1u && a.n > 4096u && a.n <= 16384u && (a.n & 7u) == 0u && NT == 256 &&
        a.use_inline_2pc != 0u && a.stage_dst != nullptr) {
        const uint32_t n8       = a.n >> 3;
        const bool     src_al16 = (((uintptr_t) a.src & 15u) == 0u);
        const bool     stg_al16 = (((uintptr_t) a.stage_dst & 15u) == 0u);
        const bool     dst_al16 = (((uintptr_t) a.dst & 15u) == 0u);
        const bool     res_al16 = (a.residual == nullptr || (((uintptr_t) a.residual & 15u) == 0u));
        (void) dst_al16;
        uint4 * const  my_d4    = reinterpret_cast<uint4 *>(a.peer_recv[mr] + soff);
        for (uint32_t i = tid; i < n8; i += 256u) {
            const uint4 pk = q4k_tp_load_pack8_bf16(a.src, i, src_al16);
            my_d4[i]       = pk;
            for (int32_t step = 1; step < nr; ++step) {
                const int32_t p = (mr + step) % nr;
                reinterpret_cast<uint4 *>(a.peer_recv[p] + soff)[i] = pk;
            }
        }
        q4k_tp_threadfence_system();
        q4_sync(it);

        const int32_t n_rem = nr - 1;
        if (n_rem > 0) {
            if ((int32_t) tid < n_rem) {
                const int32_t p = (mr + 1 + (int32_t) tid) % nr;
                q4k_tp_st_rel_sys_u32(a.peer_flag[p] + foff, seq);
            }
            q4_sync(it);
            if ((int32_t) tid < n_rem) {
                const int32_t p = (mr + 1 + (int32_t) tid) % nr;
                const uint32_t * const lf = a.my_flag[p] + foff;
                const uint64_t t0 = q4k_tp_clock64();
                while ((int32_t) (q4k_tp_ld_acq_sys_u32(lf) - seq) < 0) {
                    if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                        atomicMin(s_fault_peer, (uint32_t) p);
                        break;
                    }
                }
            }
            q4_sync(it);
            if (*s_fault_peer != 0xffffffffu) {
                if (tid == 0u) {
                    q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, (uint64_t) seq, (uint32_t) mr, *s_fault_peer, bx,
                                         q4k_tp_algo_barrier, q4k_tp_fault_timeout);
                }
                q4_sync(it);
            }
        }
        const bool aborted   = q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner);
        q4a_tp_2pc_header h2 = a.inline_2pc;
        h2.d_seq_u32         = nullptr;
        h2.d_seq_u64         = nullptr;
        h2.explicit_gen      = (uint64_t) seq;
        bool vote_sent       = false;
        if (!aborted && tid == 0u) {
            vote_sent = q4k_tp_2pc_post_ok_vote_lane0(h2, (uint64_t) seq);
        }
        if (!aborted) {
            for (uint32_t i = tid; i < n8; i += 256u) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
                for (int32_t r = 0; r < nr; ++r) {
                    const uint4 * const rptr = reinterpret_cast<const uint4 *>(a.my_recv[r] + soff) + i;
                    const uint4 pk = (r == mr) ? (*rptr) : q4k_tp_ld_cv_u128(rptr);
                    acc0 = acc0 + q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
                    acc1 = acc1 + q4_bf16_to_f32((uint16_t) (pk.x >> 16));
                    acc2 = acc2 + q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
                    acc3 = acc3 + q4_bf16_to_f32((uint16_t) (pk.y >> 16));
                    acc4 = acc4 + q4_bf16_to_f32((uint16_t) (pk.z & 0xffffu));
                    acc5 = acc5 + q4_bf16_to_f32((uint16_t) (pk.z >> 16));
                    acc6 = acc6 + q4_bf16_to_f32((uint16_t) (pk.w & 0xffffu));
                    acc7 = acc7 + q4_bf16_to_f32((uint16_t) (pk.w >> 16));
                }
                q4k_tp_store8_f32_vals(a.stage_dst, a.residual, i, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                                       stg_al16, res_al16);
            }
        }
        if (!q4k_tp_2pc_agree(it, lds, h2, vote_sent)) {
            return;
        }
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
        if (dst_al16 && stg_al16) {
            const uint32_t       n4 = a.n >> 2;
            float4 * const       d4 = reinterpret_cast<float4 *>(a.dst);
            const float4 * const s4 = reinterpret_cast<const float4 *>(a.stage_dst);
            for (uint32_t v = tid; v < n4; v += 256u) {
                d4[v] = s4[v];
            }
            return;
        }
#endif
        for (uint32_t i = tid; i < a.n; i += 256u) {
            a.dst[i] = a.stage_dst[i];
        }
        return;
    }

    // General path (arbitrary n / multi-CTA).
    const uint32_t n_q = (a.n + 3u) >> 2;
    if (n_q == 0u) return;
    const uint32_t per = (n_q + nbx - 1u) / nbx;
    const uint32_t lo  = bx * per;
    const uint32_t hi  = (lo + per < n_q) ? (lo + per) : n_q;

    for (uint32_t q = lo + tid; q < hi; q += (uint32_t) NT) {
        const uint32_t i0 = q * 4u;
        const uint16_t b0 = (i0 + 0u < a.n) ? q4_f32_to_bf16(a.src[i0 + 0u]) : 0u;
        const uint16_t b1 = (i0 + 1u < a.n) ? q4_f32_to_bf16(a.src[i0 + 1u]) : 0u;
        const uint16_t b2 = (i0 + 2u < a.n) ? q4_f32_to_bf16(a.src[i0 + 2u]) : 0u;
        const uint16_t b3 = (i0 + 3u < a.n) ? q4_f32_to_bf16(a.src[i0 + 3u]) : 0u;
        const uint64_t pk = (uint64_t) b0 | ((uint64_t) b1 << 16) | ((uint64_t) b2 << 32) | ((uint64_t) b3 << 48);
        reinterpret_cast<uint64_t *>(a.peer_recv[mr] + soff)[q] = pk;
        for (int32_t step = 1; step < nr; ++step) {
            const int32_t p = (mr + step) % nr;
            reinterpret_cast<uint64_t *>(a.peer_recv[p] + soff)[q] = pk;
        }
    }

    q4k_tp_threadfence_system();
    q4_sync(it);

    const int32_t n_rem = nr - 1;
    if ((int32_t) tid < n_rem) {
        const int32_t p = (mr + 1 + (int32_t) tid) % nr;
        q4k_tp_st_rel_sys_u32(a.peer_flag[p] + foff, seq);
    }
    q4_sync(it);

    if ((int32_t) tid < n_rem) {
        const int32_t p = (mr + 1 + (int32_t) tid) % nr;
        const uint32_t * const lf = a.my_flag[p] + foff;
        const uint64_t t0 = q4k_tp_clock64();
        while ((int32_t) (q4k_tp_ld_acq_sys_u32(lf) - seq) < 0) {
            q4k_tp_sleep_ns(8u);
            if ((uint64_t) (q4k_tp_clock64() - t0) >= wait_limit) {
                atomicMin(s_fault_peer, (uint32_t) p);
                break;
            }
        }
    }
    q4_sync(it);
    if (*s_fault_peer != 0xffffffffu) {
        if (tid == 0u) {
            q4k_tp_publish_fault(a.d_fault, a.d_fault_winner, (uint64_t) seq, (uint32_t) mr, *s_fault_peer, bx,
                                 q4k_tp_algo_barrier, q4k_tp_fault_timeout);
        }
        q4_sync(it);
        return;
    }
    if (q4k_tp_cta_check_abort(it, s_abort, a.d_fault_winner)) {
        return;
    }

    for (uint32_t q = lo + tid; q < hi; q += (uint32_t) NT) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int32_t r = 0; r < nr; ++r) {
            const uint64_t * const ptr = reinterpret_cast<const uint64_t *>(a.my_recv[r] + soff) + q;
            const uint64_t pk = (r == mr) ? (*ptr) : q4k_tp_ld_cv_u64(ptr);
            acc0 = acc0 + q4_bf16_to_f32((uint16_t) (pk & 0xffffu));
            acc1 = acc1 + q4_bf16_to_f32((uint16_t) ((pk >> 16) & 0xffffu));
            acc2 = acc2 + q4_bf16_to_f32((uint16_t) ((pk >> 32) & 0xffffu));
            acc3 = acc3 + q4_bf16_to_f32((uint16_t) ((pk >> 48) & 0xffffu));
        }
        const uint32_t i0 = q * 4u;
        if (i0 + 3u < a.n) {
            if (a.residual != nullptr) {
                acc0 += a.residual[i0 + 0u];
                acc1 += a.residual[i0 + 1u];
                acc2 += a.residual[i0 + 2u];
                acc3 += a.residual[i0 + 3u];
            }
            bar_out[i0 + 0u] = acc0;
            bar_out[i0 + 1u] = acc1;
            bar_out[i0 + 2u] = acc2;
            bar_out[i0 + 3u] = acc3;
        } else {
            const float vals[4] = {acc0, acc1, acc2, acc3};
            for (uint32_t k = 0; k < 4u; ++k) {
                if (i0 + k < a.n) {
                    const float v = vals[k];
                    bar_out[i0 + k] = (a.residual != nullptr) ? (v + a.residual[i0 + k]) : v;
                }
            }
        }
    }
}
