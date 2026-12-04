// src/ik2/ik2_off.cu - maya-ik2's offload token path (ik2_off.cuh): the GPU fetch of a token's missing experts.
#include "ik2_off.cuh"

#include "ik2_exact.h"
#include "ik2_exact_x3.h"

namespace ik2::k {
namespace {

// an expert's place in pinned host memory as the device sees it: the layer's base + e * stride, or (stride 0: Windows,
// only the experts the VRAM tier does not hold pinned, a run's device address of its own) the layer's row of the table
__device__ __forceinline__ const uint8_t* off_src(const uint8_t* host, size_t hstride, int e) {
    return hstride ? host + (size_t) e * hstride : ((const uint8_t* const*) host)[e];
}

__global__ void off_fetch_plan_kernel(const uint8_t** blob, const int* __restrict__ top, int K, int key0,
                                      const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, OffCount* cnt,
                                      uint32_t* heat) {
    const int lane = threadIdx.x;
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    if (heat && lane < K) atomicAdd(heat + key0 + top[lane], 1u);
    int n_fetch = 0, n_tier = 0, n_stage = 0;
    for (int i = 0; i < K; ++i) {
        if (blob[i]) {   // in the tier
            ++n_tier;
            continue;
        }
        const int key = key0 + top[i];
        int found = -1;
        for (int b = 0; b < st.n; b += 32) {
            const int s = b + lane;
            const unsigned m = __ballot_sync(0xffffffffu, s < st.n && st.tag[s] == key);
            if (m) {
                found = b + __ffs(m) - 1;
                break;
            }
        }
        if (lane == 0) {
            if (found >= 0) {   // still in staging from an earlier visit
                st.used[found] = seq;
                blob[i] = st.data + (size_t) found * st.sb;
                ++n_stage;
            } else {            // the clock's next slot this visit does not use (st.n >= K: there is one)
                int h = *st.hand, s = h;
                for (int t = 0; t < st.n; ++t) {
                    s = h;
                    h = h + 1 == st.n ? 0 : h + 1;
                    if (st.used[s] != seq) break;
                }
                *st.hand = h;
                st.tag[s] = key;
                st.used[s] = seq;
                uint8_t* dst = st.data + (size_t) s * st.sb;
                blob[i] = dst;
                fl->src[n_fetch] = off_src(host, hstride, top[i]);
                fl->dst[n_fetch] = dst;
                ++n_fetch;
            }
        }
        __syncwarp();
    }
    if (lane == 0) {
        fl->n = n_fetch;
        cnt->picks += (unsigned long long) K;
        cnt->tier += (unsigned long long) n_tier;
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_fetch;
        cnt->bytes += (unsigned long long) n_fetch * hstride;
    }
}

// off_fetch_plan for a verify window's picks grouped by expert (group_route's blob / n / row; top [S] the picks, a
// group's expert top[row[g * GM]]): a group the tier does not hold is found in staging or copied there once for all
// its tokens.  The copies' list in runs of kOffMaxK (fl [n_fl]); st.n >= S, so the clock always finds a slot the
// window does not use.  One warp.
__global__ void off_fetch_plan_win_kernel(const uint8_t** blob, const int* __restrict__ n, const int* __restrict__ row,
                                          int GM, const int* __restrict__ top, int S, int key0, const uint8_t* host,
                                          size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                                          uint32_t* heat) {
    const int lane = threadIdx.x;
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    if (heat)
        for (int i = lane; i < S; i += 32) atomicAdd(heat + key0 + top[i], 1u);
    int n_fetch = 0, n_tier = 0, n_stage = 0;
    for (int g = 0; g < S; ++g) {
        const int ng = n[g];
        if (ng == 0) break;   // (past the last group)
        if (blob[g]) {        // in the tier
            n_tier += ng;
            continue;
        }
        const int e = top[row[g * GM]];
        const int key = key0 + e;
        int found = -1;
        for (int b = 0; b < st.n; b += 32) {
            const int s = b + lane;
            const unsigned m = __ballot_sync(0xffffffffu, s < st.n && st.tag[s] == key);
            if (m) {
                found = b + __ffs(m) - 1;
                break;
            }
        }
        if (lane == 0) {
            if (found >= 0) {
                st.used[found] = seq;
                blob[g] = st.data + (size_t) found * st.sb;
                n_stage += ng;
            } else {
                int h = *st.hand, s = h;
                for (int t = 0; t < st.n; ++t) {
                    s = h;
                    h = h + 1 == st.n ? 0 : h + 1;
                    if (st.used[s] != seq) break;
                }
                *st.hand = h;
                st.tag[s] = key;
                st.used[s] = seq;
                uint8_t* dst = st.data + (size_t) s * st.sb;
                blob[g] = dst;
                if (n_fetch < n_fl * kOffMaxK) {
                    fl[n_fetch / kOffMaxK].src[n_fetch % kOffMaxK] = off_src(host, hstride, e);
                    fl[n_fetch / kOffMaxK].dst[n_fetch % kOffMaxK] = dst;
                }
                ++n_fetch;
            }
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (int j = 0; j < n_fl; ++j) {
            const int left = n_fetch - j * kOffMaxK;
            fl[j].n = left < 0 ? 0 : left > kOffMaxK ? kOffMaxK : left;
        }
        cnt->picks += (unsigned long long) S;
        cnt->tier += (unsigned long long) n_tier;
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_fetch;
        cnt->bytes += (unsigned long long) n_fetch * hstride;
    }
}

#ifdef MAYA_USE_SYCL
// (Intel: the picks in VRAM already and the fetched ones as two lists, the plan's list where the host reads it)
__global__ void off_fetch_split_kernel(const uint8_t* const* blob, int K, const OffFetch* __restrict__ fl,
                                       const uint8_t** held, const uint8_t** got, OffFetch* hl) {
    if (threadIdx.x) return;
    const int n = fl->n;
    for (int i = 0; i < K; ++i) {
        bool f = false;
        for (int j = 0; j < n; ++j) f = f || fl->dst[j] == blob[i];
        held[i] = f ? nullptr : blob[i];
        got[i] = f ? blob[i] : nullptr;
    }
    for (int j = 0; j < n; ++j) hl->src[j] = fl->src[j], hl->dst[j] = fl->dst[j];
    hl->n = n;
}
#endif

// 4 x 16 bytes in flight a thread: the bus's latency (a microsecond or two) hidden by many reads at once
__global__ void off_fetch_copy_kernel(const OffFetch* __restrict__ fl, size_t n16) {
    const int n = fl->n;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t t0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < n; ++j) {
        const uint4* src = (const uint4*) fl->src[j];
        uint4* dst = (uint4*) fl->dst[j];
        size_t i = t0;
        for (; i + 3 * stride < n16; i += 4 * stride) {
            const uint4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
            dst[i] = a, dst[i + stride] = b, dst[i + 2 * stride] = c, dst[i + 3 * stride] = d;
        }
        for (; i < n16; i += stride) dst[i] = src[i];
    }
}

// ---- the lane-parity mode

// the staging slot holding key, -1: none (the whole warp)
__device__ int stage_find(const OffStage& st, int key) {
    const int lane = threadIdx.x;
    for (int b = 0; b < st.n; b += 32) {
        const unsigned m = __ballot_sync(0xffffffffu, b + lane < st.n && st.tag[b + lane] == key);
        if (m) return b + __ffs(m) - 1;
    }
    return -1;
}
// (lane 0) the clock's next slot this visit does not use, now key's
__device__ int stage_take(const OffStage& st, int key, uint32_t seq) {
    int h = *st.hand, s = h;
    for (int t = 0; t < st.n; ++t) {
        s = h;
        h = h + 1 == st.n ? 0 : h + 1;
        if (st.used[s] != seq) break;
    }
    *st.hand = h;
    st.tag[s] = key;
    st.used[s] = seq;
    return s;
}

// off_fetch_plan on another GPU of the split (its share of the misses): only the picks whose block is `mark` (the
// experts it fetches) found in its staging or copied there; every other pick (its own experts', or null: another
// GPU's) left as it is.  No heat (GPU 0 counts every pick).  One warp.
__global__ void off_peer_plan_kernel(const uint8_t** blob, const int* __restrict__ top, int K, int key0,
                                     const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, OffCount* cnt,
                                     const uint8_t* mark) {
    const int lane = threadIdx.x;
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    int n_fetch = 0, n_stage = 0, n_mine = 0;
    for (int i = 0; i < K; ++i) {
        if (blob[i] != mark) continue;
        ++n_mine;
        const int f = stage_find(st, key0 + top[i]);
        if (lane == 0) {
            if (f >= 0) {
                st.used[f] = seq;
                blob[i] = st.data + (size_t) f * st.sb;
                ++n_stage;
            } else {
                const int s = stage_take(st, key0 + top[i], seq);
                uint8_t* dst = st.data + (size_t) s * st.sb;
                blob[i] = dst;
                fl->src[n_fetch] = off_src(host, hstride, top[i]);
                fl->dst[n_fetch] = dst;
                ++n_fetch;
            }
        }
        __syncwarp();
    }
    if (lane == 0) {
        fl->n = n_fetch;
        cnt->picks += (unsigned long long) n_mine;
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_fetch;
        cnt->bytes += (unsigned long long) n_fetch * hstride;
    }
}

// off_peer_plan for parts (IK2_PART): a `mark` pick's part found in staging or listed, its slot in pblob, its blob
// kHeldElsewhere (the whole experts' kernels skip it, the takes find it).  One warp.
// (GPU 0's part slots over the prompts' ring: a prompt that wrote there freed the pool's whole tags - guard no longer
//  kPartGuard - so its part tags are cleared before the plan looks; the whole warp)
__device__ void part_guard(const OffStage& st, int* guard) {
    if (!guard) return;
    const int g = *guard;
    __syncwarp();
    if (g == kPartGuard) return;
    for (int s = threadIdx.x; s < st.n; s += 32) st.tag[s] = -1;
    __syncwarp();
    if (threadIdx.x == 0) *guard = kPartGuard;
    __syncwarp();
}

__global__ void off_part_plan_kernel(const uint8_t** blob, const int* __restrict__ top, int K, int key0,
                                     const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, OffCount* cnt,
                                     const uint8_t* mark, const uint8_t** pblob, size_t pbytes, int* guard) {
    const int lane = threadIdx.x;
    part_guard(st, guard);
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    int n_fetch = 0, n_stage = 0, n_mine = 0;
    for (int i = 0; i < K; ++i) {
        if (blob[i] != mark) {
            if (lane == 0) pblob[i] = nullptr;
            __syncwarp();
            continue;
        }
        ++n_mine;
        const int f = stage_find(st, key0 + top[i]);
        if (lane == 0) {
            int s = f;
            if (f >= 0) {
                st.used[f] = seq;
                ++n_stage;
            } else {
                s = stage_take(st, key0 + top[i], seq);
                fl->src[n_fetch] = off_src(host, hstride, top[i]);
                fl->dst[n_fetch] = st.data + (size_t) s * st.sb;
                ++n_fetch;
            }
            pblob[i] = st.data + (size_t) s * st.sb;
            blob[i] = (const uint8_t*) (uintptr_t) 1;   // (k::kHeldElsewhere, ik2_kernels.cuh)
        }
        __syncwarp();
    }
    if (lane == 0) {
        fl->n = n_fetch;
        cnt->picks += (unsigned long long) n_mine;
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_fetch;
        cnt->bytes += (unsigned long long) n_fetch * pbytes;
    }
}

// off_part_plan for a verify window's groups: the first cap groups whose block is mark in parts (their slots in
// pblob, blob kHeldElsewhere), the later ones a null blob (GPU 0 fetches those whole), the others' pblob null
__global__ void off_part_plan_win_kernel(const uint8_t** blob, const int* __restrict__ n, const int* __restrict__ row,
                                         int GM, const int* __restrict__ top, int S, int key0, const uint8_t* host,
                                         size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                                         const uint8_t* mark, const uint8_t** pblob, size_t pbytes, int cap,
                                         int* guard) {
    const int lane = threadIdx.x;
    part_guard(st, guard);
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    int n_fetch = 0, n_stage = 0, n_mine = 0, n_part = 0;
    for (int g = 0; g < S; ++g) {
        const int ng = n[g];
        if (ng == 0) break;   // (past the last group)
        const bool mine = blob[g] == mark;
        __syncwarp();
        if (!mine || n_part >= cap) {
            if (lane == 0) {
                pblob[g] = nullptr;
                if (mine) blob[g] = nullptr;   // (past the part slots a window takes: whole on GPU 0)
            }
            __syncwarp();
            continue;
        }
        ++n_part, n_mine += ng;
        const int e = top[row[g * GM]];
        const int f = stage_find(st, key0 + e);
        if (lane == 0) {
            int s = f;
            if (f >= 0) {
                st.used[f] = seq;
                n_stage += ng;
            } else {
                s = stage_take(st, key0 + e, seq);
                if (n_fetch < n_fl * kOffMaxK) {
                    fl[n_fetch / kOffMaxK].src[n_fetch % kOffMaxK] = off_src(host, hstride, e);
                    fl[n_fetch / kOffMaxK].dst[n_fetch % kOffMaxK] = st.data + (size_t) s * st.sb;
                }
                ++n_fetch;
            }
            pblob[g] = st.data + (size_t) s * st.sb;
            blob[g] = (const uint8_t*) (uintptr_t) 1;   // (k::kHeldElsewhere)
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (int j = 0; j < n_fl; ++j) {
            const int left = n_fetch - j * kOffMaxK;
            fl[j].n = left < 0 ? 0 : left > kOffMaxK ? kOffMaxK : left;
        }
        cnt->picks += (unsigned long long) n_mine;
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_fetch;
        cnt->bytes += (unsigned long long) n_fetch * pbytes;
    }
}

__global__ void off_fetch_copy_part_kernel(const OffFetch* __restrict__ fl, OffPart p, int n_fl) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t t0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (int q = 0; q < n_fl; ++q) {
        const OffFetch* L = fl + q;
        const int n = L->n;
        for (int j = 0; j < n; ++j)
            for (int r = 0; r < 3; ++r) {
                const uint4* src = (const uint4*) (L->src[j] + p.so[r]);
                uint4* dst = (uint4*) (L->dst[j] + p.doff[r]);
                const size_t n16 = p.n16[r];
                size_t i = t0;
                for (; i + 3 * stride < n16; i += 4 * stride) {
                    const uint4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
                    dst[i] = a, dst[i + stride] = b, dst[i + 2 * stride] = c, dst[i + 3 * stride] = d;
                }
                for (; i < n16; i += stride) dst[i] = src[i];
            }
    }
}

// every GPU's part of h [K][Fd] (src[j], read where it is: peer pointers) into h [K][F] at column j Fd
__global__ void part_gather_h_kernel(OffPtrs src, int nf, int Fd, int F, uint16_t* __restrict__ h) {
    const int k = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nf * Fd; i += gridDim.x * blockDim.x) {
        const int j = i / Fd, f = i - j * Fd;
        h[(size_t) k * F + i] = ((const uint16_t*) src.p[j])[(size_t) k * Fd + f];
    }
}
// the rows other GPUs made (blob kHeldElsewhere): a part pick's (hold mark) from every GPU's part of y [K][Cd]
// (src[j]) at column j Cd, a whole pick's (hold 1 + p) from peer p's rows [K][C] (whole.p[p])
__global__ void part_take_y_kernel(OffPtrs src, OffPtrs whole, int nf, int Cd, int C, const uint8_t* const* blob,
                                   const int* top, const uint8_t* hold, int mark, float* __restrict__ y) {
    const int s = blockIdx.y;
    if ((uintptr_t) blob[s] != 1u) return;
    const int h = hold[top[s]];
    if (h == mark) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x) {
            const int j = i / Cd, c = i - j * Cd;
            y[(size_t) s * C + i] = ((const float*) src.p[j])[(size_t) s * Cd + c];
        }
    } else if (h >= 1 && h < nf) {
        const float* w = (const float*) whole.p[h - 1];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x)
            y[(size_t) s * C + i] = w[(size_t) s * C + i];
    }
}
// the window's: a part group's members' rows of h [S][F] (pblob [g] set) from every GPU's part [S][Fd]
__global__ void part_gather_h_win_kernel(OffPtrs src, int nf, int Fd, int F, const uint8_t* const* pblob,
                                         const int* __restrict__ n, const int* __restrict__ row, int GM,
                                         uint16_t* __restrict__ h) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0 || !pblob[g]) return;
    for (int m = 0; m < ng; ++m) {
        const size_t r = (size_t) row[g * GM + m];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nf * Fd; i += gridDim.x * blockDim.x) {
            const int j = i / Fd, f = i - j * Fd;
            h[r * F + i] = ((const uint16_t*) src.p[j])[r * Fd + f];
        }
    }
}
// a window's groups a pick at a time: each member's pick gets its group's block and its token
__global__ void group_picks_kernel(const uint8_t* const* blob, const int* __restrict__ n, const int* __restrict__ tok,
                                   const int* __restrict__ row, int GM, int S, const uint8_t** pblob, int* ptok) {
    for (int g = threadIdx.x; g < S; g += blockDim.x) {
        const int ng = n[g];
        for (int m = 0; m < ng; ++m) {
            const int r = row[g * GM + m];
            pblob[r] = blob[g], ptok[r] = tok ? tok[g * GM + m] : 0;   // (tok null: down only)
        }
    }
}
// the window's take (GPU 0's groups): a kHeldElsewhere group's members' rows - in parts (hold mark) from every GPU's
// part of y [S][Cd], held by peer p (hold 1 + p) from its rows [S][C]
__global__ void part_take_win_kernel(OffPtrs src, OffPtrs whole, int nf, int Cd, int C, const uint8_t* const* blob,
                                     const int* __restrict__ n, const int* __restrict__ row, int GM,
                                     const int* __restrict__ top, const uint8_t* hold, int mark,
                                     float* __restrict__ y) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0 || (uintptr_t) blob[g] != 1u) return;
    const int h = hold[top[row[g * GM]]];
    if (h != mark && (h < 1 || h >= nf)) return;
    for (int m = 0; m < ng; ++m) {
        const size_t s = (size_t) row[g * GM + m];
        if (h == mark) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x) {
                const int j = i / Cd, c = i - j * Cd;
                y[s * C + i] = ((const float*) src.p[j])[s * Cd + c];
            }
        } else {
            const float* w = (const float*) whole.p[h - 1];
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x)
                y[s * C + i] = w[s * C + i];
        }
    }
}

// The look-ahead (IK2_AHEAD): the next visit's likely picks (pred [n], its router on this visit's MoE input) whose
// table entry is `mark` (the experts this GPU fetches) copied into staging before that visit's plan runs - so its
// plan finds them there by tag.  The bytes and the kernels stay the same (an expert's row does not depend on its
// slot): only when the copy happens moves.  The visit counter is read, not moved: the slots it takes or finds are
// marked with the NEXT visit's number, so that visit's plan never hands them to another pick, and the clock here
// skips this visit's slots (its kernels may still read them) and the ones already marked.  At most `cap` slots
// (2 cap + K <= st.n keeps both plans' clocks a free slot).  One warp, after this visit's plan in stream order.
__global__ void off_ahead_plan_kernel(const uint8_t* const* tab, const uint8_t* mark, const int* __restrict__ pred,
                                      int n, int key0, const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl,
                                      OffCount* cnt, int cap) {
    const int lane = threadIdx.x;
    const uint32_t seq = cnt->seq, nxt = seq + 1;
    int n_fetch = 0, n_mark = 0;
    for (int i = 0; i < n && n_mark < cap; ++i) {
        const int e = pred[i];
        if (e < 0 || tab[e] != mark) continue;
        const int f = stage_find(st, key0 + e);
        if (lane == 0) {
            if (f >= 0) {
                st.used[f] = nxt;
            } else {
                int h = *st.hand, s = h;
                for (int t = 0; t < st.n; ++t) {
                    s = h;
                    h = h + 1 == st.n ? 0 : h + 1;
                    if (st.used[s] != seq && st.used[s] != nxt) break;
                }
                *st.hand = h;
                st.tag[s] = key0 + e;
                st.used[s] = nxt;
                fl->src[n_fetch] = off_src(host, hstride, e);
                fl->dst[n_fetch] = st.data + (size_t) s * st.sb;
                ++n_fetch;
            }
        }
        ++n_mark;
        __syncwarp();
    }
    if (lane == 0) {
        fl->n = n_fetch;
        cnt->ahead += (unsigned long long) n_fetch;
    }
}

// (SPLIT: lane parity on the split - a pick whose block is kHeldElsewhere (1) runs on another GPU: no work of GPU 0's,
//  cls 2 so the exact kernels leave it; the old kernel built as before without it)
template <bool SPLIT>
__global__ void off_lane_plan_kernel(const uint8_t** blob, const int* __restrict__ top, int K, int key0,
                                     const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, OffCount* cnt,
                                     uint32_t* heat, const LaneCost* __restrict__ cost, int fmt,
                                     const float* __restrict__ xin, int C, const float* __restrict__ sg,
                                     const float* __restrict__ su, int layer, LaneJob* job, LaneState* ls, int* cls) {
    const int lane = threadIdx.x;
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    if (heat && lane < K) atomicAdd(heat + key0 + top[lane], 1u);
    int miss[kOffMaxK], nm = 0, n_gpu = 0, n_stage = 0;
    for (int i = 0; i < K; ++i) {
        if (blob[i]) {   // in the tier
            if (!SPLIT || (uintptr_t) blob[i] != 1) ++n_gpu;
            continue;
        }
        const int f = stage_find(st, key0 + top[i]);
        if (f >= 0) {    // in staging from an earlier visit
            if (lane == 0) st.used[f] = seq, blob[i] = st.data + (size_t) f * st.sb;
            ++n_gpu, ++n_stage;
        } else {
            miss[nm++] = i;
        }
        __syncwarp();
    }
    // the split: n_cpu of the nm misses on the lane, the rest fetched - the one whose slower side ends first
    const LaneCost cs = *cost;
    int n_cpu = 0;
    if (cs.force == 1) {
        n_cpu = 0;
    } else if (cs.force == 2) {
        n_cpu = nm;
    } else {
        float best = 3.4e38f;
        for (int n = 0; n <= nm; ++n) {
            const float tc = n ? cs.lat + n * cs.cpu[fmt] : 0.0f;
            const float tg = (n_gpu + nm - n) * cs.gpu[fmt] + (nm - n) * cs.fetch[fmt];
            const float t = fmaxf(tc, tg);
            if (t < best) best = t, n_cpu = n;
        }
    }
    if (lane == 0) {
        for (int i = 0; i < K; ++i) cls[i] = SPLIT && (uintptr_t) blob[i] == 1 ? 2 : 0;
        int n_fetch = 0;
        for (int m = 0; m < nm - n_cpu; ++m) {
            const int i = miss[m];
            const int s = stage_take(st, key0 + top[i], seq);
            uint8_t* dst = st.data + (size_t) s * st.sb;
            blob[i] = dst;
            fl->src[n_fetch] = off_src(host, hstride, top[i]);
            fl->dst[n_fetch] = dst;
            ++n_fetch;
        }
        fl->n = n_fetch;
        for (int k = 0; k < n_cpu; ++k) {
            const int i = miss[nm - n_cpu + k];
            cls[i] = 1;
            job->slot[k] = i, job->e[k] = top[i], job->sg[k] = sg[i], job->su[k] = su[i];
            ls->slot[k] = i;
        }
        job->n = (uint32_t) n_cpu;
        job->layer = layer;
        ls->n = n_cpu;
        ls->seq = seq;
        cnt->picks += (unsigned long long) K;
        cnt->tier += (unsigned long long) (n_gpu - n_stage);
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_fetch;
        cnt->bytes += (unsigned long long) n_fetch * hstride;
        cnt->cpu += (unsigned long long) n_cpu;
    }
    if (n_cpu > 0) {   // the input beside the job, then the flag the lane waits for
        float* jx = (float*) ((uint8_t*) job + kLaneJobX);
        for (int i = lane; i < C; i += 32) jx[i] = xin[i];
        __threadfence_system();
        __syncwarp();
#ifdef MAYA_USE_HIP   // (AMD: a system-scope release of the flag in fine-grained host memory)
        if (lane == 0) __hip_atomic_store(&job->seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        if (lane == 0) *(volatile uint32_t*) &job->seq = seq;
#endif
    }
}

// an NVFP4 code's value (ik2_exact.h's table: 0 1 2 3 4 6 8 12, bit 3 the sign) without a table in local memory
__device__ __forceinline__ float kv4(uint32_t mags, uint32_t code) {
    const float m = (float) ((mags >> (4 * (code & 7u))) & 0xFu);
    return (code & 8u) ? -m : m;
}
// 16 exact weights of sub-block s of a row (ik2_exact.h's sub_weights, with wider loads on the device)
__device__ __forceinline__ void sub_w(int ty, const uint8_t* row, int s, float* w) {
    if (ty == x::kNVFP4) {   // (a 36-byte block at a multiple of 4: its scales, then the four sub-blocks' 8 bytes)
        const uint8_t* b = row + (size_t) (s >> 2) * 36;
        const int c = s & 3;
        const uint32_t sc = *(const uint32_t*) b;
        const float d = x::ue4m3((uint8_t) (sc >> (8 * c)));
        const uint32_t q0 = *(const uint32_t*) (b + 4 + 8 * c), q1 = *(const uint32_t*) (b + 8 + 8 * c);
        const uint32_t mags = 0xC8643210u;   // (a code's magnitude by its low 3 bits, a nibble each; bit 3: the sign)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t by = ((j < 4 ? q0 : q1) >> (8 * (j & 3))) & 0xFFu;
            w[j] = x::mul(kv4(mags, by & 0xF), d);
            w[j + 8] = x::mul(kv4(mags, by >> 4), d);
        }
    } else {                 // (Q8_0: 34-byte blocks, at a multiple of 2)
        const uint8_t* b = row + (size_t) (s >> 1) * 34;
        const float d = x::h2f(*(const uint16_t*) b);
        const uint16_t* q = (const uint16_t*) (b + 2 + (s & 1) * 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t v = q[j];
            w[2 * j] = x::mul((float) (int8_t) (v & 0xFF), d);
            w[2 * j + 1] = x::mul((float) (int8_t) (v >> 8), d);
        }
    }
}
// chain c (0 .. 3) of a row's dot: sub-blocks c, c + 4, .. into acc [16] (IQ: the IQ types' kernels - NVFP4's and
// Q8_0's built as before)
template <bool IQ>
__device__ __forceinline__ void chain_dot(int ty, const uint8_t* row, int K, const float* xs, int c, float* acc) {
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    for (int s = c; s < K / 16; s += 4) {
        float w[16];
        if constexpr (IQ)
            x::iq_sub_weights(ty, row, s, w);
        else
            sub_w(ty, row, s, w);
        const float* xp = xs + 16 * s;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = x::fma(xp[j], w[j], acc[j]);
    }
}
// a row's bytes (NVFP4 / Q8_0: the two types' own sum, the kernels as built before the IQ types)
template <bool IQ>
__device__ __forceinline__ size_t row_b(int ty, int K) {
    if constexpr (IQ)
        return x::row_bytes(ty, K);
    else
        return ty == x::kNVFP4 ? (size_t) K / 64 * 36 : (size_t) K / 32 * 34;
}
// the four chains' threads (lanes t, t^1, t^2, t^3) to the row's sum: (c0 + c1) + (c2 + c3), then the tree
__device__ __forceinline__ float chains_sum(float* acc) {
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = x::add(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 1));
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = x::add(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 2));
    return x::tree16(acc);
}

// a block: 32 rows of gate and up, 8 threads a row (4 chains of gate, 4 of up)
template <bool IQ>
__global__ void __launch_bounds__(256) off_gate_up_x_kernel(const uint8_t* const* blob, const int* cls, int ty,
                                                             size_t eb0, const float* __restrict__ xin, int C, int F,
                                                             const float* __restrict__ sg, const float* __restrict__ su,
                                                             float gcap, float ucap, float* __restrict__ h) {
    const int slot = blockIdx.y;
    const uint8_t* base = blob[slot];
    if (cls[slot] || !base) return;
    MAYA_SHARED_DYN(float, xs);
    for (int i = threadIdx.x; i < C; i += blockDim.x) xs[i] = xin[i];
    __syncthreads();
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
    const uint8_t* row = base + (t >= 4 ? eb0 : 0) + (size_t) r * row_b<IQ>(ty, C);
    float acc[16];
    chain_dot<IQ>(ty, row, C, xs, t & 3, acc);
    const float d = chains_sum(acc);
    const float du = __shfl_down_sync(0xffffffffu, d, 4);
    if (t == 0 && r < F) h[(size_t) slot * F + r] = x::swiglu(x::mul(d, sg[slot]), x::mul(du, su[slot]), gcap, ucap);
}

// a block: 64 rows of down, 4 threads (chains) a row
template <bool IQ>
__global__ void __launch_bounds__(256) off_down_x_kernel(const uint8_t* const* blob, const int* cls, int ty,
                                                          size_t off_down, const float* __restrict__ h, int C, int F,
                                                          float* __restrict__ y) {
    const int slot = blockIdx.y;
    const uint8_t* base = blob[slot];
    if (cls[slot] || !base) return;
    MAYA_SHARED_DYN(float, xs);
    for (int i = threadIdx.x; i < F; i += blockDim.x) xs[i] = h[(size_t) slot * F + i];
    __syncthreads();
    const int r = blockIdx.x * 64 + (threadIdx.x >> 2);
    const uint8_t* row = base + off_down + (size_t) r * row_b<IQ>(ty, F);
    float acc[16];
    chain_dot<IQ>(ty, row, F, xs, threadIdx.x & 3, acc);
    const float d = chains_sum(acc);
    if ((threadIdx.x & 3) == 0 && r < C) y[(size_t) slot * C + r] = d;
}

#ifdef IK2_EXL3   // (an EXL3 pack's experts: the NVIDIA builds that have its kernels)
// ---- EXL3 experts in the exact lane's arithmetic (ik2_exact_x3.h).  A block: 128 outputs of NR matrices of one slot
// (gate and up: NR 2, then the SwiGLU; down: NR 1), four threads an output - thread (g, j, t): matrix g, chain j, output
// t, its chain the tile rows kt = j mod 4 in order - the four tile rows of a step staged in shared memory (the next
// step's words already in the threads' registers), the chains added (c0 + c1) + (c2 + c3), and each matrix's two
// transforms by its group's warps (128 values a warp, 4 a lane).  The header's sums, bit for bit.
// the 128-point transform of the 128 values a warp holds (value 4 lane + j in v[j]), each stage's pairs made as
// fwht128's: h = 1, 2 in the lane's registers, 4 .. 64 with lane ^ (h / 4)
__device__ __forceinline__ void x3_fwht_warp(float (&v)[4], int lane) {
    float a = v[0], b = v[1], c = v[2], d = v[3];
    const float s0 = x::add(a, b), d0 = x::sub(a, b), s1 = x::add(c, d), d1 = x::sub(c, d);
    v[0] = x::add(s0, s1), v[1] = x::add(d0, d1), v[2] = x::sub(s0, s1), v[3] = x::sub(d0, d1);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = hi ? x::sub(o, v[j]) : x::add(v[j], o);
        }
    }
}
// a state's weight (x3x::wt): the byte sum one dp4a on NVIDIA (the same integer)
__device__ __forceinline__ float x3_wt(uint32_t st) {
#if defined(__CUDA_ARCH__)
    const int q = (int) __dp4a(st * x3x::kMul1, 0x01010101u, 1024u);
    return x3x::round_h(x::fma((float) q, x3x::kKInv, x3x::kKBias));
#else
    return x3x::wt(st);
#endif
}
constexpr int kX3Words = 4 * 8 * 64;   // a step's staged words a matrix at most (4 tile rows of 8 tiles, K2 <= 16)
template <int NR>
__global__ void __launch_bounds__(512 * NR) off_x3_kernel(const uint8_t* const* blob, const int* cls, OffX3 lay, int r0,
                                                         const float* __restrict__ xin, size_t x_stride, int k, int n,
                                                         const float* __restrict__ sg, const float* __restrict__ su,
                                                         float gcap, float ucap, float* __restrict__ out) {
    const int slot = blockIdx.y;
    const uint8_t* base = blob[slot];
    if (cls[slot] || (uintptr_t) base <= 1u) return;
    const int g = threadIdx.x >> 9, gt = threadIdx.x & 511, j = gt >> 7, t = gt & 127, lane = threadIdx.x & 31;
    const int gw = gt >> 5;   // (the group's warp, 0 .. 15)
    const int role = r0 + g, K2 = lay.k2[role], nw = 4 * K2;
    MAYA_SHARED_DYN(float, sm);
    float* xr = sm + (size_t) g * k;                                     // [NR][k] the rotated input
    float* zp = sm + (size_t) NR * k + (size_t) g * 512;                  // [NR][4][128] the chains' sums
    uint32_t* tw = (uint32_t*) (sm + (size_t) NR * (k + 512)) + (size_t) g * kX3Words;   // [NR][4 rows][8][nw]
    const float* xv = xin + (size_t) slot * x_stride;
    const uint16_t* suh = (const uint16_t*) (base + lay.suh[role]);
    for (int b = gw; b < k / 128; b += 16) {   // the input rotation, a block of 128 a warp
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = x::mul(xv[b * 128 + 4 * lane + i], x::h2f(suh[b * 128 + 4 * lane + i]));
        x3_fwht_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) xr[b * 128 + 4 * lane + i] = x::mul(v[i], x3x::kRScale);
    }
    // the thread's 16 windows (rows r of its column): word wi, the next word, the shift - packed, loop-invariant
    const int c = t & 15, tc = t >> 4, R = 128 * K2;
    uint32_t pk[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        int b0 = x3x::ring_end(K2, x3x::tile_pos(r, c)) - 16;
        if (b0 < 0) b0 += R;
        const int wi = b0 >> 5, wn = wi + 1 == nw ? 0 : wi + 1;
        pk[r] = (uint32_t) wi | ((uint32_t) wn << 8) | ((uint32_t) (48 - (b0 & 31)) << 16);
    }
    const uint32_t* tr = (const uint32_t*) (base + lay.tr[role]) + (size_t) blockIdx.x * 8 * nw;
    const size_t row_w = (size_t) (n / 16) * nw;
    const int sw = 8 * nw;   // (a tile row's words in the block's 8 columns)
    const int kts = k / 16;
    // the step's words a thread loads: 4 rows x sw words over the group's 512 threads (at most 4 each)
    uint32_t nxt0, nxt1, nxt2, nxt3;   // (named, not an array a lambda takes by reference: in registers)
#define X3_FETCH(kt0_)                                                                                                   \
    do {                                                                                                               \
        const int i0 = gt, i1 = gt + 512, i2 = gt + 1024, i3 = gt + 1536;                                              \
        nxt0 = i0 < 4 * sw && (kt0_) + i0 / sw < kts ? tr[(size_t) ((kt0_) + i0 / sw) * row_w + i0 % sw] : 0u;          \
        nxt1 = i1 < 4 * sw && (kt0_) + i1 / sw < kts ? tr[(size_t) ((kt0_) + i1 / sw) * row_w + i1 % sw] : 0u;          \
        nxt2 = i2 < 4 * sw && (kt0_) + i2 / sw < kts ? tr[(size_t) ((kt0_) + i2 / sw) * row_w + i2 % sw] : 0u;          \
        nxt3 = i3 < 4 * sw && (kt0_) + i3 / sw < kts ? tr[(size_t) ((kt0_) + i3 / sw) * row_w + i3 % sw] : 0u;          \
    } while (0)
    float acc = 0.0f;
    if (lay.k2[r0] == 8 && (NR == 1 || lay.k2[r0 + 1] == 8)) {   // (block-uniform: barriers in both branches) (4-bit tiles: the thread's 16 states come from words 4 (c & 7) - 1 .. 4 (c & 7) + 3 of its tile -
                     //  ring lanes 4 (c & 7) .. + 3 hold its column - read into registers, each state cut out by shifts
                     //  its row fixes; the chain's next tile row loaded while this one is summed.  The same states.)
        __syncthreads();   // (xr written)
        const int wb = 4 * (c & 7), hi = c >> 3;
        const uint32_t* tp = tr + (size_t) tc * 32;
        uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t qm = 0u;
        int kt = j;
        if (kt < kts) {
            const uint32_t* w = tp + (size_t) kt * row_w;
            q4 = *(const uint4*) (w + wb);
            qm = w[(wb + 31) & 31];
        }
        for (; kt < kts; kt += 4) {
            const uint32_t W0 = qm, W1 = q4.x, W2 = q4.y, W3 = q4.z, W4 = q4.w;
            if (kt + 4 < kts) {
                const uint32_t* w = tp + (size_t) (kt + 4) * row_w;
                q4 = *(const uint4*) (w + wb);
                qm = w[(wb + 31) & 31];
            }
            const float4* xk4 = (const float4*) (xr + 16 * kt);
#pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                const float4 xv4 = xk4[r4];
                const float xs[4] = {xv4.x, xv4.y, xv4.z, xv4.w};
#pragma unroll
                for (int rq = 0; rq < 4; ++rq) {
                    const int r = r4 * 4 + rq, d = (r & 7) >> 1;
                    const uint32_t Wa = d == 0 ? W0 : d == 1 ? W1 : d == 2 ? W2 : W3;   // (word t - 1)
                    const uint32_t Wb = d == 0 ? W1 : d == 1 ? W2 : d == 2 ? W3 : W4;   // (word t, t = wb + d)
                    const int jl = (r & 1) | ((r >> 3) << 1);   // (the position's step in its ring lane, c < 8; + 4 else)
                    const uint32_t s_lo = jl >= 3 ? (Wb >> (28 - 4 * jl))
                                                  : (uint32_t) ((((uint64_t) Wa << 32) | Wb) >> (28 - 4 * jl));
                    const uint32_t s_hi = Wb >> (12 - 4 * jl);
                    acc = x::fma(x3_wt((hi ? s_hi : s_lo) & 0xffffu), xs[rq], acc);
                }
            }
        }
    } else {
    X3_FETCH(0);
    for (int kt0 = 0; kt0 < kts; kt0 += 4) {
        __syncthreads();   // (the step before read its tiles; the rotation's xr written)
        if (gt < 4 * sw) tw[(gt / sw) * 512 + gt % sw] = nxt0;
        if (gt + 512 < 4 * sw) tw[((gt + 512) / sw) * 512 + (gt + 512) % sw] = nxt1;
        if (gt + 1024 < 4 * sw) tw[((gt + 1024) / sw) * 512 + (gt + 1024) % sw] = nxt2;
        if (gt + 1536 < 4 * sw) tw[((gt + 1536) / sw) * 512 + (gt + 1536) % sw] = nxt3;
        __syncthreads();
        if (kt0 + 4 < kts) X3_FETCH(kt0 + 4);
        const int kt = kt0 + j;
        if (kt < kts) {
            const uint32_t* w = tw + j * 512 + tc * nw;
            const float* xk = xr + 16 * kt;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint64_t v = ((uint64_t) w[pk[r] & 0xffu] << 32) | w[(pk[r] >> 8) & 0xffu];
                const uint32_t st = (uint32_t) (v >> (pk[r] >> 16)) & 0xffffu;
                acc = x::fma(x3_wt(st), xk[r], acc);
            }
        }
    }
    }
#undef X3_FETCH
    zp[j * 128 + t] = acc;
    __syncthreads();
    float* zs = zp;   // (z in chain 0's row: (c0 + c1) + (c2 + c3))
    if (j == 0) zs[t] = x::add(x::add(zp[t], zp[128 + t]), x::add(zp[256 + t], zp[384 + t]));
    __syncthreads();
    const int n0 = blockIdx.x * 128;
    if (gw == 0) {   // (the output transform: its group's first warp)
        const uint16_t* svh = (const uint16_t*) (base + lay.svh[role]);
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = zs[4 * lane + i];
        x3_fwht_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = x::mul(x::mul(v[i], x3x::kRScale), x::h2f(svh[n0 + 4 * lane + i]));
            if constexpr (NR == 1) out[(size_t) slot * n + n0 + 4 * lane + i] = y;
            else zs[4 * lane + i] = y;
        }
    }
    if constexpr (NR == 2) {   // (gate's and up's outputs: the SwiGLU, as the GGUF experts' exact kernel)
        __syncthreads();
        if (g == 0 && j == 0) {
            const float* zu = sm + (size_t) NR * k + 512;
            out[(size_t) slot * n + n0 + t] = x::swiglu(x::mul(zs[t], sg[slot]), x::mul(zu[t], su[slot]), gcap, ucap);
        }
    }
}

#endif

// nanoseconds, for the lane's 20 s guard
__device__ __forceinline__ unsigned long long globaltimer() {
#ifdef MAYA_USE_HIP   // (AMD: no PTX timer - the constant 100 MHz wall clock of RDNA 3 / 4, 10 ns a tick)
    return (unsigned long long) wall_clock64() * 10ull;
#elif defined(MAYA_USE_SYCL)   // (Intel: no clock a kernel can read - the wait has no time limit there)
    return 0ull;
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}
__global__ void off_lane_wait_kernel(LaneState* ls, const LaneDone* done, int C, float* __restrict__ y) {
    MAYA_SHARED_VAR(int, n);
    if (threadIdx.x == 0) {
        n = ls->n;
        if (n > 0) {
            const uint32_t seq = ls->seq;
            const unsigned long long t0 = globaltimer();
#ifdef MAYA_USE_HIP   // (AMD: a system-scope read of the lane's word - fine-grained host memory, past every cache)
            while (__hip_atomic_load(&done->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
#else
            while (*(const volatile uint32_t*) &done->seq != seq) {
#endif
                __nanosleep(256);
                if (globaltimer() - t0 > 20000000000ull) {   // (20 s: the lane is gone - the engine reports it)
                    ls->err = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (n <= 0) return;
    __threadfence();
    const float* yd = (const float*) ((const uint8_t*) done + kLaneDoneY);
    for (int k = 0; k < n; ++k) {
        const int slot = ls->slot[k];
#ifdef MAYA_USE_HIP   // (AMD: no __ldcv - a volatile read of the host's rows, after the acquire above)
        for (int r = threadIdx.x; r < C; r += blockDim.x)
            y[(size_t) slot * C + r] = *(const volatile float*) (yd + (size_t) k * C + r);
#else
        for (int r = threadIdx.x; r < C; r += blockDim.x) y[(size_t) slot * C + r] = __ldcv(yd + (size_t) k * C + r);
#endif
    }
}

}  // namespace

void off_fetch_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                    OffStage st, OffFetch* fl, OffCount* cnt, uint32_t* heat, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_fetch_plan_kernel)(blob, top, K, key0, host, hstride, st, fl, cnt, heat);
}

void off_peer_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, const uint8_t* mark, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_peer_plan_kernel)(blob, top, K, key0, host, hstride, st, fl, cnt, mark);
}

void off_ahead_plan(const uint8_t* const* tab, const uint8_t* mark, const int* pred, int n, int key0,
                    const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, OffCount* cnt, int cap,
                    cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_ahead_plan_kernel)(tab, mark, pred, n, key0, host, hstride, st, fl, cnt, cap);
}

void off_fetch_plan_win(const uint8_t** blob, const int* n, const int* row, int GM, const int* top, int S, int key0,
                        const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                        uint32_t* heat, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_fetch_plan_win_kernel)(blob, n, row, GM, top, S, key0, host, hstride, st, fl, n_fl, cnt, heat);
}

void off_fetch_copy(const OffFetch* fl, size_t bytes, int blocks, cudaStream_t s) {
    MAYA_LAUNCH(blocks, 256, s, off_fetch_copy_kernel)(fl, bytes / 16);
}
#ifdef MAYA_USE_SYCL
void off_fetch_split(const uint8_t* const* blob, int K, const OffFetch* fl, const uint8_t** held, const uint8_t** got,
                     OffFetch* hl, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_fetch_split_kernel)(blob, K, fl, held, got, hl);
}
#endif

void off_part_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, const uint8_t* mark, const uint8_t** pblob,
                   size_t pbytes, cudaStream_t s, int* guard) {
    MAYA_LAUNCH(1, 32, s, off_part_plan_kernel)(blob, top, K, key0, host, hstride, st, fl, cnt, mark, pblob, pbytes, guard);
}

void off_part_plan_win(const uint8_t** blob, const int* n, const int* row, int GM, const int* top, int S, int key0,
                       const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                       const uint8_t* mark, const uint8_t** pblob, size_t pbytes, int cap, int* guard, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_part_plan_win_kernel)(blob, n, row, GM, top, S, key0, host, hstride, st, fl, n_fl, cnt, mark,
                                              pblob, pbytes, cap, guard);
}

void off_fetch_copy_part(const OffFetch* fl, const OffPart& p, int blocks, cudaStream_t s, int n_fl) {
    MAYA_LAUNCH(blocks, 256, s, off_fetch_copy_part_kernel)(fl, p, n_fl);
}

void part_gather_h(const OffPtrs& src, int nf, int K, int Fd, int F, uint16_t* h, cudaStream_t s) {
    MAYA_LAUNCH(dim3((unsigned) ((nf * Fd + 255) / 256), (unsigned) K), 256, s, part_gather_h_kernel)(src, nf, Fd, F, h);
}

void part_gather_h_win(const OffPtrs& src, int nf, int S, int Fd, int F, const uint8_t* const* pblob, const int* n,
                       const int* row, int GM, uint16_t* h, cudaStream_t s) {
    MAYA_LAUNCH(dim3((unsigned) ((nf * Fd + 255) / 256), (unsigned) S), 256, s, part_gather_h_win_kernel)(src, nf, Fd, F,
                                                                                                   pblob, n, row, GM, h);
}

void group_picks(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int GM, int S,
                 const uint8_t** pblob, int* ptok, cudaStream_t s) {
    MAYA_LAUNCH(1, 64, s, group_picks_kernel)(blob, n, tok, row, GM, S, pblob, ptok);
}

void part_take_win(const OffPtrs& src, const OffPtrs& whole, int nf, int S, int Cd, int C, const uint8_t* const* blob,
                   const int* n, const int* row, int GM, const int* top, const uint8_t* hold, int mark, float* y,
                   cudaStream_t s) {
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) S), 256, s, part_take_win_kernel)(src, whole, nf, Cd, C, blob, n,
                                                                                           row, GM, top, hold, mark, y);
}

void part_take_y(const OffPtrs& src, const OffPtrs& whole, int nf, int K, int Cd, int C, const uint8_t* const* blob,
                 const int* top, const uint8_t* hold, int mark, float* y, cudaStream_t s) {
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) K), 256, s, part_take_y_kernel)(src, whole, nf, Cd, C, blob, top,
                                                                                         hold, mark, y);
}

void off_lane_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, uint32_t* heat, const LaneCost* cost, int fmt,
                   const float* x, int C, const float* sg, const float* su, int layer, LaneJob* job, LaneState* ls,
                   int* cls, cudaStream_t s, bool split) {
    if (split)
        MAYA_LAUNCH(1, 32, s, off_lane_plan_kernel<true>)(blob, top, K, key0, host, hstride, st, fl, cnt, heat, cost, fmt, x, C,
                                                    sg, su, layer, job, ls, cls);
    else
        MAYA_LAUNCH(1, 32, s, off_lane_plan_kernel<false>)(blob, top, K, key0, host, hstride, st, fl, cnt, heat, cost, fmt, x,
                                                     C, sg, su, layer, job, ls, cls);
}

void off_gate_up_x(const uint8_t* const* blob, const int* cls, int K, int ty, size_t eb0, const float* x, int C, int F,
                   const float* sg, const float* su, float gcap, float ucap, float* h, cudaStream_t s) {
    const dim3 g((F + 31) / 32, K);
    if (x::iq_type(ty))
        MAYA_LAUNCH_DYN(g, 256, (size_t) C * 4, s, off_gate_up_x_kernel<true>)(blob, cls, ty, eb0, x, C, F, sg, su, gcap, ucap, h);
    else
        MAYA_LAUNCH_DYN(g, 256, (size_t) C * 4, s, off_gate_up_x_kernel<false>)(blob, cls, ty, eb0, x, C, F, sg, su, gcap, ucap, h);
}

void off_down_x(const uint8_t* const* blob, const int* cls, int K, int ty, size_t off_down, const float* h, int C,
                int F, float* y, cudaStream_t s) {
    const dim3 g((C + 63) / 64, K);
    if (x::iq_type(ty))
        MAYA_LAUNCH_DYN(g, 256, (size_t) F * 4, s, off_down_x_kernel<true>)(blob, cls, ty, off_down, h, C, F, y);
    else
        MAYA_LAUNCH_DYN(g, 256, (size_t) F * 4, s, off_down_x_kernel<false>)(blob, cls, ty, off_down, h, C, F, y);
}

#ifdef IK2_EXL3
void off_gate_up_x3(const uint8_t* const* blob, const int* cls, int K, const OffX3& lay, const float* x, int C, int F,
                    const float* sg, const float* su, float gcap, float ucap, float* h, cudaStream_t s) {
    const size_t sm = ((size_t) 2 * (C + 512) + (size_t) 2 * kX3Words) * 4;
    if (sm > 48 * 1024)   // (a model wider than Mini's: the device's room asked for, on the current GPU)
        cudaFuncSetAttribute(off_x3_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
    MAYA_LAUNCH_DYN(dim3(F / 128, K), 1024, sm, s, off_x3_kernel<2>)(blob, cls, lay, 0, x, 0, C, F, sg, su, gcap, ucap, h);
}
void off_down_x3(const uint8_t* const* blob, const int* cls, int K, const OffX3& lay, const float* h, int C, int F,
                 float* y, cudaStream_t s) {
    const size_t sm = ((size_t) (F + 512) + (size_t) kX3Words) * 4;
    if (sm > 48 * 1024)   // (a model wider than Mini's, as off_gate_up_x3)
        cudaFuncSetAttribute(off_x3_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
    MAYA_LAUNCH_DYN(dim3(C / 128, K), 512, sm, s, off_x3_kernel<1>)(blob, cls, lay, 2, h, (size_t) F, F, C, nullptr,
                                                                    nullptr, 0.0f, 0.0f, y);
}
#endif

void off_lane_wait(LaneState* ls, const LaneDone* done, int C, float* y, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, off_lane_wait_kernel)(ls, done, C, y);
}

}  // namespace ik2::k
