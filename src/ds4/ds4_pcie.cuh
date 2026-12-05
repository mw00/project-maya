// src/ds4/ds4_pcie.cuh - the decode path's PCIe lane on the device (see ds4_pcie.hpp): the GPU pulls the experts the
// host read into pinned memory into its staging slots itself (as GLM's moe_fetch_kernel does) - the host only reads and
// writes flags, never calls the GPU's API while the device waits on it (a thread that enqueues the layers can be
// blocked in the driver until the device moves on, and with it every other thread's call).  Included by ds4_model.cu
// alone (its one translation unit), and the tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace maya::ds4::pcie {

/// A request's pull (host-mapped, a ring of them by seq): `seq` once src is set; src[i] the device address of pick i's
/// expert in pinned memory (0: not streamed), laid out as its blob (gate, up, down at the layer's offsets);
/// ready[i][r] == seq once its matrix r is read (bad[i]: a read failed - the pick is left out, its weight lost); done ==
/// seq once the device pulled every one (the host times the stream lane by it).
constexpr int kPullEnt = 16 * 8;   // a window's entries (kWin tokens x 8 picks)
constexpr int kSlots = 16;          // a pull's streamed experts at most (a window's; a token's: its picks)
// GPU-written only with MAYA_DS4_FETCH_DIAG=1. Read after done==seq/quiescence and diag.seq==seq.
// Appended to Pull: all existing field offsets/flags and CPU publication remain unchanged.
struct FetchDiag {
    unsigned long long enter_ns;
    unsigned long long ready_poll_ns;   // CTA0/thread0: ready polling + the existing system fence
    unsigned long long copy_cta0_ns;    // sum of timed CTA0 copy spans
    unsigned long long copy_bytes;     // whole-grid logical bytes, includes original 16-byte padding
    unsigned copy_mats;
    unsigned seq;
    unsigned live_slots;
    unsigned bad_slots;
    unsigned check_seq;             // valid only after done==seq and check_seq==seq
    unsigned checked_bytes;
    unsigned candidate_diff_bytes;
    unsigned dst_diff_bytes;
    unsigned checked_chunks;
    unsigned checked_mats;
    unsigned checked_ctas;
    unsigned check_coverage;
    unsigned meta_seq;
    unsigned meta_snapshot_values;   // logical mapped uint64 values, not hardware PCIe transactions
    unsigned meta_checked_values;
    unsigned meta_diff_values;
    unsigned meta_checked_ctas;
    unsigned meta_coverage;
    unsigned zc_checked_slots;
    unsigned zc_contract_diff;
    unsigned zc_eligible_slots;
    unsigned zc_skipped_mats;
};
struct Pull {
    unsigned seq;
    unsigned done;
    unsigned dma_seq;   // DMA finalizer completed, read with done; uses a former padding word
    unsigned pad;
    unsigned long long src[kSlots];
    unsigned ready[kSlots][4];
    unsigned bad[kSlots];
    unsigned long long mat[kSlots][3];   // (0: src + the matrix's offset) pick i's matrix r where it lies - pulled in place
    signed char ent[kPullEnt];      // (a verify window) entry t * 8 + i's slot when its expert streams, else -1
    unsigned long long t_beg, t_end;   // the device's clock (ns) when it saw the pull, when its last block was done
    unsigned long long dst[kSlots];    // (0: its staging slot) where pick i lands - a recent slot it then stays in
    FetchDiag diag;
};
// the fetch kernel's device flags: the pull, each pick's matrices, then the blocks done (the last one sets Pull::done)
constexpr int kPullCnt = 1 + kSlots * 3;
// Device-only CHECK counters; no atomics on host-mapped Pull memory.
constexpr int kCheckBytes = kPullCnt + 1, kCheckDiff = kCheckBytes + 1, kCheckDstDiff = kCheckBytes + 2;
constexpr int kCheckChunks = kCheckBytes + 3, kCheckMats = kCheckBytes + 4, kCheckCtas = kCheckBytes + 5;
constexpr int kCheckCoverage = kCheckBytes + 6;
constexpr int kMetaChecked = kCheckBytes + 7, kMetaDiff = kMetaChecked + 1, kMetaCtas = kMetaChecked + 2;
constexpr int kMetaCoverage = kMetaChecked + 3, kMetaZcChecked = kMetaChecked + 4, kMetaZcDiff = kMetaChecked + 5;
constexpr int kMetaWords = (kMetaZcDiff + 2) & ~1;   // uint64-aligned in the existing device dflag allocation
constexpr int kMetaSrc = 0, kMetaMat = kSlots, kMetaDst = 4 * kSlots;
constexpr int kMetaZc = kMetaWords + 2 * 5 * kSlots, kPullFlags = kMetaZc + kSlots;

/// A layer's matrices in its blob: offsets and bytes (each a multiple of 16 when rounded up: the slots' matrices start
/// 256-aligned, the copy may run into the padding after one)
struct Mats {
    size_t off[3], bytes[3];
};

// the device's clock in ns (NVIDIA's globaltimer; HIP's wall clock, 100 MHz on gfx11/gfx12); 0 on other AMD GPUs,
// whose wall clock may tick at another rate - the host then times the pull itself
__device__ __forceinline__ unsigned long long pull_clock() {
#if !defined(MAYA_USE_HIP)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#elif defined(__GFX11__) || defined(__GFX12__)
    return (unsigned long long) wall_clock64() * 10ull;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void pull_nap() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(500);
#endif
}

// grid: up to one block a multiprocessor.  Block 0's thread 0 polls the host's flags (the others wait on device copies
// of them in dflag [kPullFlags] - so the link is not flooded with polls); each streamed pick's matrices, each once read,
// copied from pinned memory into its slot (vram + i stride; copy 0: the kernels read them where they lie - an
// integrated GPU); then pick i's slot into plan2[i] (the second gate / up's plan: the streamed picks alone) and plan[i]
// (the down pass and the sum take a streamed expert as a VRAM one); the last block to finish sets the pull's done
__device__ __forceinline__ uint4 fetch_shadow_load(const uint4* src) {
    uint4 v;
#if defined(__CUDA_ARCH__) && !defined(MAYA_USE_HIP)
    // Opaque to the optimiser: do not fold the candidate load into the reference load.
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
#else
    const volatile unsigned* p = (const volatile unsigned*) src;
    v = make_uint4(p[0], p[1], p[2], p[3]);
#endif
    return v;
}
__device__ __forceinline__ unsigned fetch_diff_bytes(unsigned a, unsigned b) {
    const unsigned d = a ^ b;
    return ((d & 0xffu) != 0) + ((d & 0xff00u) != 0) + ((d & 0xff0000u) != 0) + ((d & 0xff000000u) != 0);
}
template <bool DMA>
__device__ __forceinline__ void fetch_reference_word(const uint4* src, uint4* dst, size_t j, bool check,
                                                     const uint4& shadow, unsigned& bytes, unsigned& diff,
                                                     unsigned& dst_diff, unsigned& chunks) {
    if constexpr (DMA) { if (!check) return; }
    const uint4 ref = src[j];
    if constexpr (!DMA) dst[j] = ref;   // DMA CHECK leaves the real destination owned by DMA.
    if (check) {
        uint4 got = shadow;
        if constexpr (!DMA) {
            __threadfence_block();
            const volatile unsigned* p = (const volatile unsigned*) (dst + j);
            got = make_uint4(p[0], p[1], p[2], p[3]);
        }
        bytes += 16;
        ++chunks;
        diff += fetch_diff_bytes(shadow.x, ref.x) + fetch_diff_bytes(shadow.y, ref.y) +
                fetch_diff_bytes(shadow.z, ref.z) + fetch_diff_bytes(shadow.w, ref.w);
        dst_diff += fetch_diff_bytes(got.x, ref.x) + fetch_diff_bytes(got.y, ref.y) +
                    fetch_diff_bytes(got.z, ref.z) + fetch_diff_bytes(got.w, ref.w);
    }
}
__global__ void fetch_dma_begin_kernel(Pull* p) {
    ((volatile Pull*) p)->t_beg = pull_clock();
}

inline void fetch_dma_begin(Pull* p, cudaStream_t s) {
    fetch_dma_begin_kernel<<<1, 1, 0, s>>>(p);
}

// META bits: 1 mirror, 2 reference-owned metadata CHECK, 4 validated-ZC ready bypass.
template <int LOADS = 1, bool DIAG = false, bool CHECK = false, int META = 0, bool DMA = false>
__global__ void __launch_bounds__(256) stream_fetch_kernel(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram,
                                                           size_t stride, Mats m, int copy, unsigned long long* plan,
                                                           unsigned long long* plan2, int k, unsigned long long* wplan,
                                                           int went) {
    __shared__ unsigned long long s_src[kSlots], s_mat[kSlots][3], s_dst[kSlots];
    __shared__ unsigned s_bad[kSlots];
    __shared__ unsigned s_zc[kSlots];
    const int tid = threadIdx.x;
    volatile const Pull* vp = (volatile const Pull*) p;
    volatile unsigned* df = dflag;
    volatile unsigned long long* gm = (volatile unsigned long long*) (dflag + kMetaWords);
    unsigned long long ready_ns = 0, copy_ns = 0, copy_bytes = 0;
    unsigned copy_mats = 0;
    unsigned checked = 0, different = 0, dst_different = 0, chunks = 0, mats = 0, coverage = 0;
    unsigned meta_checked = 0, meta_diff = 0, meta_coverage = 0, zc_checked = 0, zc_diff = 0;
    unsigned zc_eligible = 0, zc_skipped = 0;
    if (tid == 0) {
        if (blockIdx.x == 0) {
            if constexpr (DIAG) {
                p->diag.seq = 0u;
                p->diag.enter_ns = DMA ? vp->t_beg : pull_clock();
            }
            if constexpr (!DMA) {
                while (vp->seq != seq) pull_nap();
            }
            __threadfence_system();
            if constexpr (!DMA) ((volatile Pull*) p)->t_beg = pull_clock();
            if constexpr (CHECK) {
                for (int f = kCheckBytes; f <= kCheckCoverage; ++f) df[f] = 0u;
                __threadfence();   // reset device counters before publishing to the other CTAs
            }
            if constexpr (META & 2)
                for (int f = kMetaChecked; f <= kMetaZcDiff; ++f) df[f] = 0u;
            if constexpr (META == 0) {
                df[0] = seq;
                __threadfence();
            }
        } else {
            if constexpr (META == 0) {
                while (df[0] != seq) pull_nap();
                __threadfence();
            }
        }
    }
    __syncthreads();
    if constexpr (META != 0) {
        if (blockIdx.x == 0) {
            if (tid < kSlots) {
                gm[kMetaSrc + tid] = tid < k ? vp->src[tid] : 0ull;
                gm[kMetaDst + tid] = tid < k ? vp->dst[tid] : 0ull;
                df[kMetaZc + tid] = 0u;
            }
            if (tid < 3 * kSlots) gm[kMetaMat + tid] = tid < 3 * k ? vp->mat[tid / 3][tid % 3] : 0ull;
            __syncthreads();
            if constexpr (META & 6) {
                if (tid < k && gm[kMetaSrc + tid] != 0ull && gm[kMetaMat + 3 * tid] != 0ull &&
                    gm[kMetaMat + 3 * tid + 1] != 0ull && gm[kMetaMat + 3 * tid + 2] != 0ull) {
                    // This is the opt-in producer contract: nonzero mat[0..2] is a fully pinned ZC source,
                    // ready[0..2]/bad were release-published BEFORE seq. Non-ZC producers never take this path.
                    const bool ready = vp->bad[tid] == 0u && vp->ready[tid][0] == seq &&
                                       vp->ready[tid][1] == seq && vp->ready[tid][2] == seq;
                    df[kMetaZc + tid] = ready ? 1u : 0u;
                    if constexpr (META & 2) { zc_checked = 1; zc_diff = ready ? 0u : 1u; }
                }
            }
            __threadfence();   // every mirror writer releases its own stores before the publication barrier
            __syncthreads();
            if (tid == 0) {
                __threadfence();   // publish mirror, ZC readiness and counter reset before GPU consumption
                df[0] = seq;
                __threadfence();
            }
        } else if (tid == 0) {
            while (df[0] != seq) pull_nap();
            __threadfence();
        }
        __syncthreads();
    }
    if (tid < kSlots) {
        if constexpr (META != 0 && !(META & 2)) {
            s_src[tid] = gm[kMetaSrc + tid];
            for (int r = 0; r < 3; ++r) s_mat[tid][r] = gm[kMetaMat + 3 * tid + r];
            const unsigned long long dst = gm[kMetaDst + tid];
            s_dst[tid] = dst != 0ull ? dst : (unsigned long long) (vram + (size_t) tid * stride);
        } else {
            s_src[tid] = tid < k ? vp->src[tid] : 0ull;
            for (int r = 0; r < 3; ++r) s_mat[tid][r] = tid < k ? vp->mat[tid][r] : 0ull;
            if constexpr (META & 2) {
                const unsigned long long dst = tid < k ? vp->dst[tid] : 0ull;
                s_dst[tid] = dst != 0ull ? dst : (unsigned long long) (vram + (size_t) tid * stride);
                if (tid < k) {
                    meta_checked = 5;
                    meta_diff = (gm[kMetaSrc + tid] != s_src[tid]) + (gm[kMetaDst + tid] != dst);
                    for (int r = 0; r < 3; ++r) meta_diff += gm[kMetaMat + 3 * tid + r] != s_mat[tid][r];
                    meta_coverage = 31u | (s_src[tid] == 0ull ? 1u << 5 : 0u) |
                                    (s_mat[tid][0] != 0ull ? 1u << 6 : 0u) | (dst == 0ull ? 1u << 7 : 1u << 8);
                }
            } else {
                s_dst[tid] = tid < k && vp->dst[tid] != 0ull ? vp->dst[tid] : (unsigned long long) (vram + (size_t) tid * stride);
            }
        }
        if constexpr (META != 0) s_zc[tid] = df[kMetaZc + tid];
        s_bad[tid] = 0u;
    }
    __syncthreads();
    if constexpr (META != 0 && DIAG)
        if (blockIdx.x == 0 && tid == 0)
            for (int i = 0; i < k; ++i) zc_eligible += s_zc[i] != 0u;
    for (int i = 0; i < k; ++i) {
        if (s_src[i] == 0ull) continue;
        for (int r = 0; r < 3; ++r) {
            if constexpr (!DMA) {
                const int f = 1 + 3 * i + r;
                bool bypass = false;
                if constexpr ((META & 4) && !(META & 2)) bypass = s_zc[i] != 0u;
                if (bypass) {
                    if (blockIdx.x == 0 && tid == 0) {
                        df[f] = seq;   // retain GPU per-matrix publication, no repeated host-ready/system fence
                        __threadfence();
                        if constexpr (DIAG) ++zc_skipped;
                    }
                } else if (tid == 0) {
                    if (blockIdx.x == 0) {
                        const unsigned long long before = DIAG ? pull_clock() : 0ull;
                        while (vp->ready[i][r] != seq) pull_nap();
                        __threadfence_system();
                        if constexpr (DIAG) ready_ns += pull_clock() - before;
                        df[f] = vp->bad[i] != 0u ? ~seq : seq;   // (a failed read: ~seq - no other request's seq soon)
                        __threadfence();
                    } else {
                        while (df[f] != seq && df[f] != ~seq) pull_nap();
                        __threadfence();
                    }
                    if (df[f] != seq) s_bad[i] = 1u;
                }
                __syncthreads();
            }
            if constexpr (DMA && !CHECK) continue;
            if (s_bad[i] || !copy) continue;
            const uint4* src = (const uint4*) (s_mat[i][r] != 0ull ? s_mat[i][r] : s_src[i] + m.off[r]);
            uint4* dst = (uint4*) (s_dst[i] + m.off[r]);
            const size_t n16 = (m.bytes[r] + 15) / 16;
            unsigned long long copy_start = 0;
            if constexpr (DIAG && !DMA) {
                if (blockIdx.x == 0) {
                    if (tid == 0) copy_start = pull_clock();
                    __syncthreads();
                }
            }
            const size_t step = (size_t) gridDim.x * blockDim.x;
            if constexpr (CHECK) {
                const size_t first = (size_t) blockIdx.x * blockDim.x + tid;
                for (size_t j = first; j < n16; j += LOADS * step) {
                    bool tail = false;
#pragma unroll
                    for (int u = 0; u < LOADS; ++u) tail = tail || j + u * step == n16 - 1;
                    // Bound per real matrix: each CTA leader's first/last stripe groups + the actual tail owner.
                    const bool sample = (tid == 0 && (j == first || n16 - j <= LOADS * step)) || tail;
                    uint4 shadow[LOADS] = {};
                    if (sample) {
#pragma unroll
                        for (int u = 0; u < LOADS; ++u)
                            if (j + u * step < n16) shadow[u] = fetch_shadow_load((DMA ? dst : src) + j + u * step);
                    }
#pragma unroll
                    for (int u = 0; u < LOADS; ++u)
                        if (j + u * step < n16) {
                        fetch_reference_word<DMA>(src, dst, j + u * step, sample, shadow[u],
                                                  checked, different, dst_different, chunks);
                            if (sample) coverage |= 1u << (12 + u);
                        }
                    if (sample) {
                        coverage |= (1u << r) | (s_mat[i][r] != 0ull ? 1u << 3 : 1u << 4) |
                                    (s_dst[i] != (unsigned long long) (vram + (size_t) i * stride) ? 1u << 5 : 1u << 6) |
                                    (j == first ? 1u << 8 : 0u) | (n16 - j <= LOADS * step ? 1u << 9 : 0u) |
                                    (tail ? 1u << 10 : 0u) | (j + (LOADS - 1) * step >= n16 ? 1u << 16 : 0u);
                    }
                }
                if (blockIdx.x == 0 && tid == 0 && n16 != 0) ++mats;
            } else if constexpr (!DMA) for (size_t j = (size_t) blockIdx.x * blockDim.x + tid; j < n16; j += LOADS * step) {
                uint4 v[LOADS];
#pragma unroll
                for (int u = 0; u < LOADS; ++u)
                    if (j + u * step < n16) v[u] = src[j + u * step];
#pragma unroll
                for (int u = 0; u < LOADS; ++u)
                    if (j + u * step < n16) dst[j + u * step] = v[u];
            }
            if constexpr (DIAG && !DMA) {
                if (blockIdx.x == 0) {
                    __syncthreads();
                    if (tid == 0) {
                        copy_ns += pull_clock() - copy_start;
                        copy_bytes += (unsigned long long) n16 * 16;
                        if (n16 != 0) ++copy_mats;
                    }
                }
            }
        }
    }
    if constexpr (CHECK) {
        if (chunks != 0) {
            atomicAdd(dflag + kCheckBytes, checked);
            atomicAdd(dflag + kCheckDiff, different);
            atomicAdd(dflag + kCheckDstDiff, dst_different);
            atomicAdd(dflag + kCheckChunks, chunks);
            atomicOr(dflag + kCheckCoverage, coverage);
            if (tid == 0) atomicAdd(dflag + kCheckCtas, 1u);
        }
        if (mats != 0) atomicAdd(dflag + kCheckMats, mats);
    }
    if constexpr (META & 2) {
        if (meta_checked != 0) {
            atomicAdd(dflag + kMetaChecked, meta_checked);
            atomicAdd(dflag + kMetaDiff, meta_diff);
            atomicOr(dflag + kMetaCoverage, meta_coverage);
        }
        if (tid == 0 && k > 0) atomicAdd(dflag + kMetaCtas, 1u);
        if (zc_checked != 0) atomicAdd(dflag + kMetaZcChecked, zc_checked);
        if (zc_diff != 0) atomicAdd(dflag + kMetaZcDiff, zc_diff);
    }
    __syncthreads();
    if (tid == 0) {
        if constexpr (DIAG) {
            if (blockIdx.x == 0) {
                p->diag.ready_poll_ns = ready_ns;
                p->diag.copy_cta0_ns = copy_ns;
                p->diag.copy_bytes = copy_bytes;
                p->diag.copy_mats = copy_mats;
                unsigned live = 0, bad = 0;
                for (int i = 0; i < k; ++i)
                    if (s_src[i] != 0ull) {
                        ++live;
                        if (s_bad[i]) ++bad;
                    }
                p->diag.live_slots = live;
                p->diag.bad_slots = bad;
                p->diag.check_seq = 0u;
                p->diag.meta_seq = 0u;
                if constexpr (META != 0) {
                    p->diag.meta_snapshot_values = 5u * k;
                    p->diag.zc_eligible_slots = zc_eligible;
                    p->diag.zc_skipped_mats = zc_skipped;
                }
                p->diag.seq = seq;
                __threadfence_system();   // diag visible before this CTA contributes to done
            }
        }
        __threadfence();
        if (atomicAdd(&dflag[kPullCnt], 1u) == gridDim.x - 1) {
            dflag[kPullCnt] = 0u;
            if constexpr (CHECK) {
                p->diag.checked_bytes = df[kCheckBytes];
                p->diag.candidate_diff_bytes = df[kCheckDiff];
                p->diag.dst_diff_bytes = df[kCheckDstDiff];
                p->diag.checked_chunks = df[kCheckChunks];
                p->diag.checked_mats = df[kCheckMats];
                p->diag.checked_ctas = df[kCheckCtas];
                p->diag.check_coverage = df[kCheckCoverage];
                p->diag.check_seq = seq;
            }
            if constexpr (META != 0 && DIAG) {
                p->diag.meta_checked_values = (META & 2) ? df[kMetaChecked] : 0u;
                p->diag.meta_diff_values = (META & 2) ? df[kMetaDiff] : 0u;
                p->diag.meta_checked_ctas = (META & 2) ? df[kMetaCtas] : 0u;
                p->diag.meta_coverage = (META & 2) ? df[kMetaCoverage] : 0u;
                p->diag.zc_checked_slots = (META & 2) ? df[kMetaZcChecked] : 0u;
                p->diag.zc_contract_diff = (META & 2) ? df[kMetaZcDiff] : 0u;
                p->diag.meta_seq = seq;
            }
            if constexpr (DMA) ((volatile Pull*) p)->dma_seq = seq;
            ((volatile Pull*) p)->t_end = pull_clock();
            __threadfence_system();
            ((volatile Pull*) p)->done = seq;
            __threadfence_system();
        }
    }
    if (blockIdx.x == 0 && tid < k && wplan == nullptr) {
        const unsigned long long d = s_src[tid] == 0ull || s_bad[tid] ? 0ull : copy ? s_dst[tid] : s_src[tid];
        plan2[tid] = d;
        if (d != 0ull) plan[tid] = d;
    }
    // (a verify window) each entry whose expert streamed: its slot into the window's plan - the grouping that follows
    // takes it as a VRAM expert (a failed read: the entry stays the CPU lane's, which left it out - the token goes
    // without it, as a token does)
    if (blockIdx.x == 0 && wplan != nullptr)
        for (int e = tid; e < went; e += blockDim.x) {
            const int i = vp->ent[e];
            if (i < 0 || i >= k || s_src[i] == 0ull || s_bad[i]) continue;
            wplan[e] = copy ? s_dst[i] : s_src[i];
        }
}

// Independent copy/diagnostic switches; no extra kernel, CUDA allocation or CPU callbacks.
// SM70. DIAG adds CTA0 barriers and timestamps for copy attribution.
inline int fetch_mode() {
#if !defined(MAYA_USE_HIP)
    static const int requested = [] {
        const char* p = std::getenv("MAYA_DS4_FETCH_PREFETCH");
        const char* d = std::getenv("MAYA_DS4_FETCH_DIAG");
        const char* c = std::getenv("MAYA_DS4_FETCH_CHECK");
        const char* m = std::getenv("MAYA_DS4_FETCH_META");
        const char* mc = std::getenv("MAYA_DS4_FETCH_META_CHECK");
        const char* z = std::getenv("MAYA_DS4_FETCH_ZC_READY");
        const bool meta_check = mc != nullptr && std::strcmp(mc, "1") == 0;
        const int meta = (m != nullptr && std::strcmp(m, "1") == 0 ? 1 : 0) |
                         (meta_check ? 3 : 0) | (z != nullptr && std::strcmp(z, "1") == 0 ? 5 : 0);
        return (p != nullptr && std::strcmp(p, "4") == 0 ? 1 : 0) |
               (d != nullptr && std::strcmp(d, "1") == 0 ? 2 : 0) |
               (c != nullptr && std::strcmp(c, "1") == 0 ? 6 : 0) |
               (meta_check ? 2 : 0) | (meta << 3);   // either CHECK enables DIAG
    }();
    if (requested == 0) return 0;
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        v = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    major == 7 && minor == 0 ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2 ? requested : 0;
#else
    return 0;
#endif
}
template <int META, bool DMA>
inline void fetch_launch_meta(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, const Mats& m,
                              bool copy, unsigned long long* plan, unsigned long long* plan2, int k,
                              unsigned long long* wplan, int went, int blocks, cudaStream_t s, int mode) {
    if (mode & 4)
        stream_fetch_kernel<4, true, true, META, DMA><<<blocks, 256, 0, s>>>(p, seq, dflag, vram, stride, m, copy ? 1 : 0, plan, plan2, k, wplan, went);
    else if (mode == 3)
        stream_fetch_kernel<4, true, false, META, DMA><<<blocks, 256, 0, s>>>(p, seq, dflag, vram, stride, m, copy ? 1 : 0, plan, plan2, k, wplan, went);
    else if (mode == 2)
        stream_fetch_kernel<1, true, false, META, DMA><<<blocks, 256, 0, s>>>(p, seq, dflag, vram, stride, m, copy ? 1 : 0, plan, plan2, k, wplan, went);
    else if (mode == 1)
        stream_fetch_kernel<4, false, false, META, DMA><<<blocks, 256, 0, s>>>(p, seq, dflag, vram, stride, m, copy ? 1 : 0, plan, plan2, k, wplan, went);
    else
        stream_fetch_kernel<1, false, false, META, DMA><<<blocks, 256, 0, s>>>(p, seq, dflag, vram, stride, m, copy ? 1 : 0, plan, plan2, k, wplan, went);
}
template <bool DMA = false>
inline void fetch_launch(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, const Mats& m,
                         bool copy, unsigned long long* plan, unsigned long long* plan2, int k,
                         unsigned long long* wplan, int went, int blocks, cudaStream_t s) {
    const int requested = fetch_mode(), mode = requested & 7, meta = requested >> 3;
    if (meta & 2)   // reference-owned MCHECK also suppresses the proposed ZC bypass
        fetch_launch_meta<3, DMA>(p, seq, dflag, vram, stride, m, copy, plan, plan2, k, wplan, went, blocks, s, mode);
    else if (meta & 4)
        fetch_launch_meta<5, DMA>(p, seq, dflag, vram, stride, m, copy, plan, plan2, k, wplan, went, blocks, s, mode);
    else if (meta & 1)
        fetch_launch_meta<1, DMA>(p, seq, dflag, vram, stride, m, copy, plan, plan2, k, wplan, went, blocks, s, mode);
    else
        fetch_launch_meta<0, DMA>(p, seq, dflag, vram, stride, m, copy, plan, plan2, k, wplan, went, blocks, s, mode);
}

inline void stream_fetch(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, const Mats& m,
                         bool copy, unsigned long long* plan, unsigned long long* plan2, int k, int blocks,
                         cudaStream_t s) {
    fetch_launch(p, seq, dflag, vram, stride, m, copy, plan, plan2, k, nullptr, 0, blocks, s);
}
// (a verify window of T tokens) the streamed experts pulled as above, then their entries' slots into its plan
template <bool DMA = false>
inline void stream_fetch_win(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, const Mats& m,
                             bool copy, unsigned long long* wplan, int T, int blocks, cudaStream_t s) {
    fetch_launch<DMA>(p, seq, dflag, vram, stride, m, copy, nullptr, nullptr, kSlots, wplan, T * 8, blocks, s);
}

}  // namespace maya::ds4::pcie
