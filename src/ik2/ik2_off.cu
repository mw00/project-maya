// src/ik2/ik2_off.cu - maya-ik2's offload token path (ik2_off.cuh): the GPU fetch of a token's missing experts.
#include "ik2_off.cuh"

#include "ik2_exact.h"
#ifdef MAYA_USE_HIP
#include <hip/hip_fp16.h>
#endif
#ifdef IK2_EXL3
#include "ik2_exact_x3.h"
#endif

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

// Intel SYCL fused plan + split: replaces off_fetch_plan + off_fetch_split in a single launch.
__global__ void off_hfetch_plan_kernel(const uint8_t** blob, const int* __restrict__ top, int K, int key0,
                                       const uint8_t* host, size_t hstride, OffStage st, OffCount* cnt,
                                       uint32_t* heat, const uint8_t** held, const uint8_t** got, OffFetch* hl) {
    const int lane = threadIdx.x;
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    if (heat && lane < K) atomicAdd(heat + key0 + top[lane], 1u);
    int n_copy = 0, n_tier = 0, n_stage = 0;
    for (int i = 0; i < K; ++i) {
        if (blob[i]) {
            if (lane == 0) held[i] = blob[i], got[i] = nullptr, ++n_tier;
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
            if (found >= 0) {
                st.used[found] = seq;
                const uint8_t* p = st.data + (size_t) found * st.sb;
                blob[i] = p;
                held[i] = p;
                got[i] = nullptr;
                ++n_stage;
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
                blob[i] = dst;
                held[i] = nullptr;
                got[i] = dst;
                hl->src[n_copy] = off_src(host, hstride, top[i]);
                hl->dst[n_copy] = dst;
                ++n_copy;
            }
        }
        __syncwarp();
    }
    if (lane == 0) {
        hl->n = n_copy;
        cnt->picks += (unsigned long long) K;
        cnt->tier += (unsigned long long) n_tier;
        cnt->stage += (unsigned long long) n_stage;
        cnt->fetched += (unsigned long long) n_copy;
        cnt->bytes += (unsigned long long) n_copy * hstride;
    }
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
                                     const uint8_t* mark, const uint8_t** pblob, size_t pbytes, int* guard,
                                     bool resident) {
    const int lane = threadIdx.x;
    part_guard(st, guard);
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    int n_fetch = 0, n_stage = 0, n_mine = 0;
    for (int i = 0; i < K; ++i) {
        const uint8_t* b = blob[i];
        __syncwarp();
        if (b != mark) {
            if (lane == 0) {
                const bool own = resident && (uintptr_t) b > 2u;   // (its own part: no mark, kHeldElsewhere, null)
                pblob[i] = own ? b : nullptr;
                if (own) blob[i] = (const uint8_t*) (uintptr_t) 1;   // (k::kHeldElsewhere)
            }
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
                                         int* guard, bool resident) {
    const int lane = threadIdx.x;
    part_guard(st, guard);
    uint32_t seq = 0;
    if (lane == 0) seq = ++cnt->seq;
    seq = __shfl_sync(0xffffffffu, seq, 0);
    int n_fetch = 0, n_stage = 0, n_mine = 0, n_part = 0;
    for (int g = 0; g < S; ++g) {
        const int ng = n[g];
        if (ng == 0) break;   // (past the last group)
        const uint8_t* b = blob[g];
        const bool mine = b == mark;
        __syncwarp();
        if (!mine && resident && (uintptr_t) b > 2u) {   // (its own part, resident: no slot taken)
            if (lane == 0) pblob[g] = b, blob[g] = (const uint8_t*) (uintptr_t) 1;   // (k::kHeldElsewhere)
            __syncwarp();
            continue;
        }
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

// column i of a whole row: its part j (src.o[j] <= i < src.o[j + 1]), the column in that part, the part's width
__device__ __forceinline__ int part_of(const OffPtrs& src, int nf, int i, int& col, int& w) {
    int j = 0;
    while (j + 1 < nf && i >= src.o[j + 1]) ++j;
    col = i - src.o[j], w = src.o[j + 1] - src.o[j];
    return j;
}
// every GPU's part of h [K][Fd_j] (src[j], read where it is) into h [K][F] at its columns
__global__ void part_gather_h_kernel(OffPtrs src, int nf, int F, uint16_t* __restrict__ h) {
    const int k = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < F; i += gridDim.x * blockDim.x) {
        int f, w;
        const int j = part_of(src, nf, i, f, w);
        h[(size_t) k * F + i] = ((const uint16_t*) src.p[j])[(size_t) k * w + f];
    }
}
__global__ void part_gather_h_v8_kernel(OffPtrs src, int nf, int F, uint16_t* __restrict__ h) {
    const int k = blockIdx.y;
    const int n8 = F >> 3;
    uint4* dst = (uint4*) (h + (size_t) k * F);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        int f, w;
        const int j = part_of(src, nf, i << 3, f, w);
        const uint4* sp = (const uint4*) ((const uint16_t*) src.p[j] + (size_t) k * w);
        dst[i] = sp[f >> 3];
    }
}
// the rows other GPUs made (blob kHeldElsewhere, or blob == nullptr when all picks are parts): a part pick's
// (hold mark) from every GPU's part of y [K][Cd_j] (src[j]) at its columns, a whole pick's (hold 1 + p) from peer p's
// rows [K][C] (whole.p[p])
__global__ void part_take_y_kernel(OffPtrs src, OffPtrs whole, int nf, int C, const uint8_t* const* blob,
                                   const int* top, const uint8_t* hold, int mark, float* __restrict__ y) {
    const int s = blockIdx.y;
    if (blob && (uintptr_t) blob[s] != 1u) return;
    const int h = blob ? hold[top[s]] : mark;
    if (h == mark) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x) {
            int c, w;
            const int j = part_of(src, nf, i, c, w);
            y[(size_t) s * C + i] = ((const float*) src.p[j])[(size_t) s * w + c];
        }
    } else if (h >= 1 && h < nf) {
        const float* w = (const float*) whole.p[h - 1];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x)
            y[(size_t) s * C + i] = w[(size_t) s * C + i];
    }
}
__global__ void part_take_y_v4_kernel(OffPtrs src, OffPtrs whole, int nf, int C, const uint8_t* const* blob,
                                      const int* top, const uint8_t* hold, int mark, float* __restrict__ y) {
    const int s = blockIdx.y;
    if (blob && (uintptr_t) blob[s] != 1u) return;
    const int h = blob ? hold[top[s]] : mark;
    const int n4 = C >> 2;
    float4* dst = (float4*) (y + (size_t) s * C);
    if (h == mark) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
            int c, w;
            const int j = part_of(src, nf, i << 2, c, w);
            const float4* sp = (const float4*) ((const float*) src.p[j] + (size_t) s * w);
            dst[i] = sp[c >> 2];
        }
    } else if (h >= 1 && h < nf) {
        const float4* wp = (const float4*) ((const float*) whole.p[h - 1] + (size_t) s * C);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) dst[i] = wp[i];
    }
}
// the window's: a part group's members' rows of h [S][F] (pblob [g] set) from every GPU's part [S][Fd_j]
__global__ void part_gather_h_win_kernel(OffPtrs src, int nf, int F, const uint8_t* const* pblob,
                                         const int* __restrict__ n, const int* __restrict__ row, int GM,
                                         uint16_t* __restrict__ h) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0 || !pblob[g]) return;
    for (int m = 0; m < ng; ++m) {
        const size_t r = (size_t) row[g * GM + m];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < F; i += gridDim.x * blockDim.x) {
            int f, w;
            const int j = part_of(src, nf, i, f, w);
            h[r * F + i] = ((const uint16_t*) src.p[j])[r * w + f];
        }
    }
}
__global__ void part_gather_h_win_v8_kernel(OffPtrs src, int nf, int F, const uint8_t* const* pblob,
                                            const int* __restrict__ n, const int* __restrict__ row, int GM,
                                            uint16_t* __restrict__ h) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0 || !pblob[g]) return;
    const int n8 = F >> 3;
    for (int m = 0; m < ng; ++m) {
        const size_t r = (size_t) row[g * GM + m];
        uint4* dst = (uint4*) (h + r * F);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
            int f, w;
            const int j = part_of(src, nf, i << 3, f, w);
            const uint4* sp = (const uint4*) ((const uint16_t*) src.p[j] + r * w);
            dst[i] = sp[f >> 3];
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
// the window's take (GPU 0's groups): a kHeldElsewhere group's members' rows (or all non-empty groups when blob is null)
// - in parts (hold mark) from every GPU's part of y [S][Cd], held by peer p (hold 1 + p) from its rows [S][C]
__global__ void part_take_win_kernel(OffPtrs src, OffPtrs whole, int nf, int C, const uint8_t* const* blob,
                                     const int* __restrict__ n, const int* __restrict__ row, int GM,
                                     const int* __restrict__ top, const uint8_t* hold, int mark,
                                     float* __restrict__ y) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0 || (blob && (uintptr_t) blob[g] != 1u)) return;
    const int h = blob ? hold[top[row[g * GM]]] : mark;
    if (h != mark && (h < 1 || h >= nf)) return;
    for (int m = 0; m < ng; ++m) {
        const size_t s = (size_t) row[g * GM + m];
        if (h == mark) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x) {
                int c, w;
                const int j = part_of(src, nf, i, c, w);
                y[s * C + i] = ((const float*) src.p[j])[s * w + c];
            }
        } else {
            const float* w = (const float*) whole.p[h - 1];
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < C; i += gridDim.x * blockDim.x)
                y[s * C + i] = w[s * C + i];
        }
    }
}
__global__ void part_take_win_v4_kernel(OffPtrs src, OffPtrs whole, int nf, int C, const uint8_t* const* blob,
                                        const int* __restrict__ n, const int* __restrict__ row, int GM,
                                        const int* __restrict__ top, const uint8_t* hold, int mark,
                                        float* __restrict__ y) {
    const int g = blockIdx.y, ng = n[g];
    if (ng <= 0 || (blob && (uintptr_t) blob[g] != 1u)) return;
    const int h = blob ? hold[top[row[g * GM]]] : mark;
    if (h != mark && (h < 1 || h >= nf)) return;
    const int n4 = C >> 2;
    for (int m = 0; m < ng; ++m) {
        const size_t s = (size_t) row[g * GM + m];
        float4* dst = (float4*) (y + s * C);
        if (h == mark) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
                int c, w;
                const int j = part_of(src, nf, i << 2, c, w);
                const float4* sp = (const float4*) ((const float*) src.p[j] + s * w);
                dst[i] = sp[c >> 2];
            }
        } else {
            const float4* wp = (const float4*) ((const float*) whole.p[h - 1] + s * C);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) dst[i] = wp[i];
        }
    }
}
// Reassemble one whole expert into dst from nf GPUs' resident VRAM parts (inverse of off_fetch_copy_part).
__global__ void part_reassemble_kernel(OffPtrs src, OffParts parts, int nf, uint8_t* __restrict__ dst) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t t0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (int d = 0; d < nf; ++d) {
        const uint8_t* sp = (const uint8_t*) src.p[d];
        const OffPart& p = parts.p[d];
        for (int r = 0; r < 3; ++r) {
            const uint4* s = (const uint4*) (sp + p.doff[r]);
            uint4* o = (uint4*) (dst + p.so[r]);
            const size_t n16 = p.n16[r];
            size_t i = t0;
            for (; i + 3 * stride < n16; i += 4 * stride) {
                const uint4 a = s[i], b = s[i + stride], c = s[i + 2 * stride], q = s[i + 3 * stride];
                o[i] = a, o[i + stride] = b, o[i + 2 * stride] = c, o[i + 3 * stride] = q;
            }
            for (; i < n16; i += stride) o[i] = s[i];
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
    if (cls[slot] || (uintptr_t) base <= 1u) return;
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
    if (cls[slot] || (uintptr_t) base <= 1u) return;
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
void off_hfetch_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                     OffStage st, OffCount* cnt, uint32_t* heat, const uint8_t** held, const uint8_t** got,
                     OffFetch* hl, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, off_hfetch_plan_kernel)(blob, top, K, key0, host, hstride, st, cnt, heat, held, got, hl);
}
#endif

void off_part_plan(const uint8_t** blob, const int* top, int K, int key0, const uint8_t* host, size_t hstride,
                   OffStage st, OffFetch* fl, OffCount* cnt, const uint8_t* mark, const uint8_t** pblob,
                   size_t pbytes, cudaStream_t s, int* guard, bool resident) {
    MAYA_LAUNCH(1, 32, s, off_part_plan_kernel)(blob, top, K, key0, host, hstride, st, fl, cnt, mark, pblob, pbytes, guard,
                                                resident);
}

void off_part_plan_win(const uint8_t** blob, const int* n, const int* row, int GM, const int* top, int S, int key0,
                       const uint8_t* host, size_t hstride, OffStage st, OffFetch* fl, int n_fl, OffCount* cnt,
                       const uint8_t* mark, const uint8_t** pblob, size_t pbytes, int cap, int* guard, cudaStream_t s,
                       bool resident) {
    MAYA_LAUNCH(1, 32, s, off_part_plan_win_kernel)(blob, n, row, GM, top, S, key0, host, hstride, st, fl, n_fl, cnt, mark,
                                                    pblob, pbytes, cap, guard, resident);
}

void off_fetch_copy_part(const OffFetch* fl, const OffPart& p, int blocks, cudaStream_t s, int n_fl) {
    MAYA_LAUNCH(blocks, 256, s, off_fetch_copy_part_kernel)(fl, p, n_fl);
}

static bool ptrs_aligned16(const OffPtrs& src, int nf, int step) {
    for (int j = 0; j <= nf; ++j)
        if (src.o[j] % step) return false;
    for (int j = 0; j < nf; ++j)
        if (((uintptr_t) src.p[j]) & 15u) return false;
    return true;
}
static bool whole_aligned16(const OffPtrs& whole, int nf) {
    for (int p = 0; p + 1 < nf; ++p)
        if (whole.p[p] && (((uintptr_t) whole.p[p]) & 15u)) return false;
    return true;
}

void part_gather_h(const OffPtrs& src, int nf, int K, int F, uint16_t* h, cudaStream_t s) {
    if ((F & 7) == 0 && (((uintptr_t) h) & 15u) == 0 && ptrs_aligned16(src, nf, 8)) {
        const int n8 = F >> 3;
        MAYA_LAUNCH(dim3((unsigned) ((n8 + 255) / 256), (unsigned) K), 256, s, part_gather_h_v8_kernel)(src, nf, F, h);
    } else {
        MAYA_LAUNCH(dim3((unsigned) ((F + 255) / 256), (unsigned) K), 256, s, part_gather_h_kernel)(src, nf, F, h);
    }
}

void part_gather_h_win(const OffPtrs& src, int nf, int S, int F, const uint8_t* const* pblob, const int* n,
                       const int* row, int GM, uint16_t* h, cudaStream_t s) {
    if ((F & 7) == 0 && (((uintptr_t) h) & 15u) == 0 && ptrs_aligned16(src, nf, 8)) {
        const int n8 = F >> 3;
        MAYA_LAUNCH(dim3((unsigned) ((n8 + 255) / 256), (unsigned) S), 256, s, part_gather_h_win_v8_kernel)(
            src, nf, F, pblob, n, row, GM, h);
    } else {
        MAYA_LAUNCH(dim3((unsigned) ((F + 255) / 256), (unsigned) S), 256, s, part_gather_h_win_kernel)(
            src, nf, F, pblob, n, row, GM, h);
    }
}

__global__ void part_push_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
void part_push(const void* src, void* dst, size_t n16, cudaStream_t s) {
    if (n16 == 0) return;
    const unsigned g = (unsigned) std::min<size_t>(64, (n16 + 255) / 256);
    MAYA_LAUNCH(g, 256, s, part_push_kernel)((const uint4*) src, (uint4*) dst, n16);
}
void part_reassemble(const OffPtrs& src, const OffParts& parts, int nf, uint8_t* dst, int blocks, cudaStream_t s) {
    if (nf <= 0 || blocks <= 0) return;
    MAYA_LAUNCH(blocks, 256, s, part_reassemble_kernel)(src, parts, nf, dst);
}

void group_picks(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int GM, int S,
                 const uint8_t** pblob, int* ptok, cudaStream_t s) {
    MAYA_LAUNCH(1, 64, s, group_picks_kernel)(blob, n, tok, row, GM, S, pblob, ptok);
}

void part_take_win(const OffPtrs& src, const OffPtrs& whole, int nf, int S, int C, const uint8_t* const* blob,
                   const int* n, const int* row, int GM, const int* top, const uint8_t* hold, int mark, float* y,
                   cudaStream_t s) {
    if ((C & 3) == 0 && (((uintptr_t) y) & 15u) == 0 && ptrs_aligned16(src, nf, 4) &&
        (!blob || whole_aligned16(whole, nf))) {
        const int n4 = C >> 2;
        MAYA_LAUNCH(dim3((unsigned) ((n4 + 255) / 256), (unsigned) S), 256, s, part_take_win_v4_kernel)(
            src, whole, nf, C, blob, n, row, GM, top, hold, mark, y);
    } else {
        MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) S), 256, s, part_take_win_kernel)(
            src, whole, nf, C, blob, n, row, GM, top, hold, mark, y);
    }
}

void part_take_y(const OffPtrs& src, const OffPtrs& whole, int nf, int K, int C, const uint8_t* const* blob,
                 const int* top, const uint8_t* hold, int mark, float* y, cudaStream_t s) {
    if ((C & 3) == 0 && (((uintptr_t) y) & 15u) == 0 && ptrs_aligned16(src, nf, 4) &&
        (!blob || whole_aligned16(whole, nf))) {
        const int n4 = C >> 2;
        MAYA_LAUNCH(dim3((unsigned) ((n4 + 255) / 256), (unsigned) K), 256, s, part_take_y_v4_kernel)(
            src, whole, nf, C, blob, top, hold, mark, y);
    } else {
        MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) K), 256, s, part_take_y_kernel)(
            src, whole, nf, C, blob, top, hold, mark, y);
    }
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

#ifdef MAYA_USE_HIP
namespace {

constexpr uintptr_t kHipHeldElsewhere = 1;
constexpr uint64_t kHipMailTimeoutTicks = 2000000000ULL;   // ~20-25 s on RDNA wall_clock64 (~80-100 MHz)

__device__ __forceinline__ bool hip_mail_wait_word(const uint32_t* word, const uint32_t* gen_d, uint32_t* err_d) {
    __shared__ int ok_sh;
    if (threadIdx.x == 0) {
        const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = wall_clock64();
        int ok = 1;
        while (__hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != g) {
            if (wall_clock64() - t0 > kHipMailTimeoutTicks) {
                __hip_atomic_store(err_d, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                ok = 0;
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }
        ok_sh = ok;
    }
    __syncthreads();
    return ok_sh != 0;
}

__device__ __forceinline__ void hip_mail_signal_word(uint32_t* word, const uint32_t* gen_d) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(word, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ void copy_f32_blk(const float* __restrict__ src, float* __restrict__ dst, int n) {
    if ((n & 3) == 0 && (((uintptr_t) src & 15u) == 0) && (((uintptr_t) dst & 15u) == 0)) {
        const float4* s4 = (const float4*) src;
        float4* d4 = (float4*) dst;
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_f32_grid(const float* __restrict__ src, float* __restrict__ dst, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if ((n & 3) == 0 && (((uintptr_t) src & 15u) == 0) && (((uintptr_t) dst & 15u) == 0)) {
        const float4* s4 = (const float4*) src;
        float4* d4 = (float4*) dst;
        const int n4 = n >> 2;
        for (int i = tid; i < n4; i += stride) d4[i] = s4[i];
    } else {
        for (int i = tid; i < n; i += stride) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(32)
hip_mail_signal_kernel(uint32_t* word, const uint32_t* gen_d) {
    hip_mail_signal_word(word, gen_d);
}

__global__ void __launch_bounds__(32)
hip_mail_wait_kernel(const uint32_t* word, const uint32_t* gen_d, uint32_t* err_d) {
    hip_mail_wait_word(word, gen_d, err_d);
}

__global__ void __launch_bounds__(256)
hip_mail_send_copy_kernel(const float* __restrict__ x, const float* __restrict__ aux, int n_x, int n_aux,
                          float* __restrict__ slot_x, float* __restrict__ slot_aux) {
    copy_f32_grid(x, slot_x, n_x);
    if (blockIdx.x == 0) copy_f32_blk(aux, slot_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_recv_copy_kernel(const float* __restrict__ slot_x, const float* __restrict__ slot_aux, int n_x, int n_aux,
                          float* __restrict__ dst_x, float* __restrict__ dst_aux) {
    copy_f32_grid(slot_x, dst_x, n_x);
    if (blockIdx.x == 0) copy_f32_blk(slot_aux, dst_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_send_kernel(const float* __restrict__ x, const float* __restrict__ aux, int n_x, int n_aux,
                     float* __restrict__ slot_x, float* __restrict__ slot_aux, uint32_t* x_word,
                     const uint32_t* gen_d) {
    copy_f32_blk(x, slot_x, n_x);
    copy_f32_blk(aux, slot_aux, n_aux);
    hip_mail_signal_word(x_word, gen_d);
}


__global__ void __launch_bounds__(256)
hip_mail_recv_kernel(const float* __restrict__ slot_x, const float* __restrict__ slot_aux, const uint32_t* x_word,
                     const uint32_t* gen_d, uint32_t* err_d, int n_x, int n_aux, float* __restrict__ dst_x,
                     float* __restrict__ dst_aux) {
    if (!hip_mail_wait_word(x_word, gen_d, err_d)) return;
    copy_f32_blk(slot_x, dst_x, n_x);
    copy_f32_blk(slot_aux, dst_aux, n_aux);
}

#if !defined(MAYA_HIP_WAVE64)
__device__ __forceinline__ void hip_route_inline_512(const float* __restrict__ logits, const float* __restrict__ bias,
                                                     int E, int K, float scale, const uint8_t* const* __restrict__ tab,
                                                     const float* __restrict__ sg_t, const float* __restrict__ su_t,
                                                     const float* __restrict__ sd_t, int* top, float* w,
                                                     const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                                                     float* wt, uint32_t* heat, int heat_off) {
    __shared__ float val[512];
    __shared__ uint32_t picked[16];
    __shared__ float sig[kOffMaxK + 1];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const float sl = e < E ? 1.0f / (1.0f + expf(-__ldg(logits + e))) : 0.0f;
    const float v = e < E ? sl + __ldg(bias + e) : -INFINITY;
    if (e < E) val[e] = v;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < E; ++j) {
        const float o = val[j];
        rank += (o > v || (o == v && j < e)) ? 1 : 0;
    }
    const bool pick = e < E && rank < K;
    const uint32_t mine = __ballot_sync(0xffffffffu, pick);
    if (lane == 0) picked[warp] = mine;
    __syncthreads();
    int pos = __popc(mine & ((1u << lane) - 1u));
    for (int ww = 0; ww < warp; ++ww) pos += __popc(picked[ww]);
    if (pick) sig[pos] = sl;
    __syncthreads();
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sig[k];
        sig[K] = sum;
    }
    __syncthreads();
    if (pick) {
        const float wk = sl / (sig[K] + 1e-20f) * scale;
        top[pos] = e;
        w[pos] = wk;
        blob[pos] = tab[e];
        tok[pos] = 0;
        inv[pos] = pos;
        sg[pos] = sg_t ? sg_t[e] : 1.0f;
        su[pos] = su_t ? su_t[e] : 1.0f;
        wt[pos] = wk * (sd_t ? sd_t[e] : 1.0f);
        if (heat) atomicAdd(heat + heat_off + e, 1u);
    }
}

__global__ void __launch_bounds__(512)
hip_mail_send_route_kernel(const float* __restrict__ x, const float* __restrict__ logits,
                           const float* __restrict__ bias, int C, int E, int K, float scale,
                           const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                           const float* __restrict__ su_t, const float* __restrict__ sd_t, int* top, float* w,
                           const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt, uint32_t* heat,
                           int heat_off, float* __restrict__ slot_x, float* __restrict__ slot_aux, uint32_t* x_word,
                           const uint32_t* gen_d) {
    copy_f32_blk(x, slot_x, C);
    copy_f32_blk(logits, slot_aux, E);
    hip_mail_signal_word(x_word, gen_d);
    hip_route_inline_512(logits, bias, E, K, scale, tab, sg_t, su_t, sd_t, top, w, blob, tok, inv, sg, su, wt, heat,
                         heat_off);
}

__global__ void __launch_bounds__(512)
hip_mail_recv_route_kernel(const float* __restrict__ slot_x, const float* __restrict__ slot_aux,
                           const uint32_t* x_word, const uint32_t* gen_d, uint32_t* err_d, int C, int E, int K,
                           float scale, const float* __restrict__ bias, const uint8_t* const* __restrict__ tab,
                           const float* __restrict__ sg_t, const float* __restrict__ su_t,
                           const float* __restrict__ sd_t, float* __restrict__ dst_x, int* top, float* w,
                           const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt) {
    if (!hip_mail_wait_word(x_word, gen_d, err_d)) return;
    copy_f32_blk(slot_x, dst_x, C);
    hip_route_inline_512(slot_aux, bias, E, K, scale, tab, sg_t, su_t, sd_t, top, w, blob, tok, inv, sg, su, wt,
                         nullptr, 0);
}

// Layout-identical to RqQx32 in ik2_rdna_iq.inc (48 bytes = 3 x uint4 per 32-element sub-block).
struct alignas(16) MailQx32 {
    uint4 q0;
    uint4 q1;
    float sc;
    float xsum;
    float pad0;
    float pad1;
};
static_assert(sizeof(MailQx32) == 48, "MailQx32 must match RqQx32");

__device__ __forceinline__ MailQx32 mail_pack_f32_32(const float* xp) {
    float4 fv[8];
    float am = 0.0f, s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        __builtin_memcpy(&fv[k], xp + 4 * k, 16);
        s += (fv[k].x + fv[k].y) + (fv[k].z + fv[k].w);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(fv[k].x), fabsf(fv[k].y)), fmaxf(fabsf(fv[k].z), fabsf(fv[k].w))));
    }
    const float sc = am * (1.0f / 127.0f);
    const float inv = sc > 0.0f ? (127.0f / am) : 0.0f;
    uint32_t q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i0 = __float2int_rn(fv[k].x * inv) & 0xFF;
        const int i1 = __float2int_rn(fv[k].y * inv) & 0xFF;
        const int i2 = __float2int_rn(fv[k].z * inv) & 0xFF;
        const int i3 = __float2int_rn(fv[k].w * inv) & 0xFF;
        q[k] = (uint32_t) (i0 | (i1 << 8) | (i2 << 16) | (i3 << 24));
    }
    MailQx32 out;
    out.q0 = make_uint4(q[0], q[1], q[2], q[3]);
    out.q1 = make_uint4(q[4], q[5], q[6], q[7]);
    out.sc = sc, out.xsum = s, out.pad0 = 0.0f, out.pad1 = 0.0f;
    return out;
}

__global__ void __launch_bounds__(512)
hip_mail_send_route_q_kernel(const float* __restrict__ x, const float* __restrict__ logits,
                             const float* __restrict__ bias, int C, int E, int K, float scale,
                             const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                             const float* __restrict__ su_t, const float* __restrict__ sd_t, int* top, float* w,
                             const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt, uint32_t* heat,
                             int heat_off, MailQx32* __restrict__ qx_dst, MailQx32* __restrict__ slot_qx,
                             int* __restrict__ slot_aux, uint32_t* x_word, const uint32_t* gen_d) {
    __shared__ uint4 sh_qx[768];
    __shared__ float sh_wmax[16];
    __shared__ int sh_widx[16];
    __shared__ float sh_sig[kOffMaxK + 1];
    __shared__ int sh_top[kOffMaxK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nsub = C >> 5;
    MailQx32* sh_m = (MailQx32*) sh_qx;
    for (int sb = tid; sb < nsub; sb += 512) sh_m[sb] = mail_pack_f32_32(x + (size_t) sb * 32);
    __syncthreads();
    const int n4 = nsub * 3;
    uint4* qx_dst4 = (uint4*) qx_dst;
    uint4* slot_qx4 = (uint4*) slot_qx;
    for (int i = tid; i < n4; i += 512) {
        const uint4 v4 = sh_qx[i];
        qx_dst4[i] = v4;
        slot_qx4[i] = v4;
    }

    // Fast K-step parallel top-K (exact tie-breaking: larger val, or equal val & smaller index)
    const int e = tid;
    const float sl = e < E ? 1.0f / (1.0f + expf(-__ldg(logits + e))) : 0.0f;
    float v = e < E ? sl + __ldg(bias + e) : -INFINITY;
    for (int k = 0; k < K; ++k) {
        float bv = v;
        int bi = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sh_wmax[warp] = bv, sh_widx[warp] = bi;
        __syncthreads();
        if (warp == 0) {
            float gv = lane < 16 ? sh_wmax[lane] : -INFINITY;
            int gi = lane < 16 ? sh_widx[lane] : 1 << 30;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (ov > gv || (ov == gv && oi < gi)) gv = ov, gi = oi;
            }
            if (lane == 0) sh_top[k] = gi;
        }
        __syncthreads();
        if (e == sh_top[k]) v = -INFINITY;
    }
    // Sort sh_top[0..K-1] into ascending expert-index order (matches hip_route_inline_512 order bit-exact!)
    if (tid == 0) {
        for (int i = 1; i < K; ++i) {
            const int key = sh_top[i];
            int j = i - 1;
            while (j >= 0 && sh_top[j] > key) sh_top[j + 1] = sh_top[j], --j;
            sh_top[j + 1] = key;
        }
    }
    __syncthreads();
    if (tid < K) {
        const int ek = sh_top[tid];
        sh_sig[tid] = 1.0f / (1.0f + expf(-__ldg(logits + ek)));
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sh_sig[k];
        sh_sig[K] = sum;
    }
    __syncthreads();
    if (tid < K) {
        const int ek = sh_top[tid];
        const float wk = sh_sig[tid] / (sh_sig[K] + 1e-20f) * scale;
        top[tid] = ek;
        w[tid] = wk;
        slot_aux[tid] = ek;
        ((float*) (slot_aux + K))[tid] = wk;
        blob[tid] = tab[ek];
        tok[tid] = 0;
        inv[tid] = tid;
        sg[tid] = sg_t ? sg_t[ek] : 1.0f;
        su[tid] = su_t ? su_t[ek] : 1.0f;
        wt[tid] = wk * (sd_t ? sd_t[ek] : 1.0f);
        if (heat) atomicAdd(heat + heat_off + ek, 1u);
    }
    hip_mail_signal_word(x_word, gen_d);
}


__global__ void __launch_bounds__(512)
hip_mail_recv_route_q_kernel(const uint4* __restrict__ slot_qx4, const int* __restrict__ slot_aux,
                             const uint32_t* x_word, const uint32_t* gen_d, uint32_t* err_d, int C, int K,
                             const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                             const float* __restrict__ su_t, const float* __restrict__ sd_t,
                             uint4* __restrict__ qx_dst4, int* top, float* w, const uint8_t** blob, int* tok, int* inv,
                             float* sg, float* su, float* wt) {
    if (!hip_mail_wait_word(x_word, gen_d, err_d)) return;
    const int tid = threadIdx.x;
    if ((tid & 31) == 0)
        (void) __hip_atomic_load(const_cast<uint32_t*>(x_word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const int n4 = (C >> 5) * 3;
    for (int i = tid; i < n4; i += 512) qx_dst4[i] = slot_qx4[i];
    if (tid < K) {
        const int e = slot_aux[tid];
        const float wk = ((const float*) (slot_aux + K))[tid];
        top[tid] = e;
        w[tid] = wk;
        blob[tid] = tab[e];
        tok[tid] = 0;
        inv[tid] = tid;
        sg[tid] = sg_t ? sg_t[e] : 1.0f;
        su[tid] = su_t ? su_t[e] : 1.0f;
        wt[tid] = wk * (sd_t ? sd_t[e] : 1.0f);
    }
}
#endif

__global__ void __launch_bounds__(256)
hip_mail_pub_tok_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y, int K, int C,
                        float* __restrict__ slot_rows, uint32_t* y_word, const uint32_t* gen_d) {
    for (int s = 0; s < K; ++s) {
        const uint8_t* bp = blob[s];
        if (!bp || (uintptr_t) bp == kHipHeldElsewhere) continue;
        copy_f32_blk(y + (size_t) s * C, slot_rows + (size_t) s * C, C);
    }
    hip_mail_signal_word(y_word, gen_d);
}

__global__ void __launch_bounds__(256)
hip_mail_pub_tok_sum_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ wt,
                            const float* __restrict__ y, int K, int C, float* __restrict__ slot_rows,
                            uint32_t* y_word, const uint32_t* gen_d) {
    __shared__ int own_idx[kOffMaxK];
    __shared__ float own_wt[kOffMaxK];
    __shared__ int n_own;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int s = 0; s < K && s < kOffMaxK; ++s) {
            const uint8_t* bp = blob[s];
            if (bp && (uintptr_t) bp != kHipHeldElsewhere) {
                own_idx[n] = s;
                own_wt[n] = wt[s];
                ++n;
            }
        }
        n_own = n;
    }
    __syncthreads();
    const int n = n_own;
    if (n > 0) {
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += own_wt[j] * y[(size_t) own_idx[j] * C + c];
            slot_rows[c] = a;
        }
    }
    hip_mail_signal_word(y_word, gen_d);
}

__global__ void __launch_bounds__(256)
hip_mail_take_tok_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ slot_rows,
                         const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d, int K, int C,
                         float* __restrict__ y) {
    __shared__ int any_peer;
    if (threadIdx.x == 0) {
        int a = 0;
        for (int s = 0; s < K; ++s)
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) { a = 1; break; }
        any_peer = a;
    }
    __syncthreads();
    if (!any_peer) return;
    if (!hip_mail_wait_word(y_word, gen_d, err_d)) return;
    for (int s = 0; s < K; ++s) {
        if ((uintptr_t) blob[s] != kHipHeldElsewhere) continue;
        copy_f32_blk(slot_rows + (size_t) s * C, y + (size_t) s * C, C);
    }
}

__global__ void __launch_bounds__(32)
hip_mail_wait_tok_kernel(const uint8_t* const* __restrict__ blob, const uint32_t* y_word, const uint32_t* gen_d,
                         uint32_t* err_d, int K) {
    int any = 0;
    for (int s = 0; s < K; ++s)
        if ((uintptr_t) blob[s] == kHipHeldElsewhere) { any = 1; break; }
    if (!any) return;
    hip_mail_wait_word(y_word, gen_d, err_d);
}

__global__ void __launch_bounds__(128)
hip_mail_combine_conv_sum_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y,
                                 const int* __restrict__ inv, const float* __restrict__ wt,
                                 const float* __restrict__ slot_rows, int K, int C, float* __restrict__ hist,
                                 const float* __restrict__ w, const float* __restrict__ res, float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, any_peer;
    if (threadIdx.x == 0) {
        int ln = 0, a = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[k];
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) a = 1;
            else { loc_s[ln] = s; loc_w[ln] = wt[k]; ++ln; }
        }
        loc_n = ln;
        any_peer = a;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) a += loc_w[j] * y[(size_t) loc_s[j] * C + c];
    if (any_peer) a += slot_rows[c];
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    float b = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
    if (res) b += res[c];
    out[c] = b;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}

__global__ void __launch_bounds__(256)
hip_mail_pub_win_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                        const int* __restrict__ row_g, int GM, const float* __restrict__ y, int G, int C,
                        float* __restrict__ slot_rows, uint32_t* y_word, const uint32_t* gen_d) {
    for (int grp = 0; grp < G; ++grp) {
        const int n = n_g[grp];
        if (n <= 0) break;
        const uint8_t* bp = blob[grp];
        if (!bp || (uintptr_t) bp == kHipHeldElsewhere) continue;
        for (int m = 0; m < n; ++m) {
            const size_t s = (size_t) row_g[grp * GM + m];
            copy_f32_blk(y + s * C, slot_rows + s * C, C);
        }
    }
    hip_mail_signal_word(y_word, gen_d);
}

__global__ void __launch_bounds__(256)
hip_mail_pub_win_sum_mt_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                               const int* __restrict__ row_g, int GM, const int* __restrict__ inv,
                               const float* __restrict__ wt, const float* __restrict__ y, int T, int K, int C,
                               float* __restrict__ slot_rows) {
    __shared__ int tok_s[kOffMaxK];
    __shared__ float tok_w[kOffMaxK];
    __shared__ int tok_n;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        uint64_t msk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            const uint8_t* bp = blob[grp];
            if (!bp || (uintptr_t) bp == kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) msk |= (1ULL << s);
            }
        }
        int n = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (msk & (1ULL << s))) {
                tok_s[n] = s;
                tok_w[n] = wt[t * K + k];
                ++n;
            }
        }
        tok_n = n;
    }
    __syncthreads();
    const int n = tok_n;
    if (n > 0) {
        float* dst = slot_rows + (size_t) t * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += tok_w[j] * y[(size_t) tok_s[j] * C + c];
            dst[c] = a;
        }
    }
}

__global__ void __launch_bounds__(256)
hip_mail_take_win_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                         const int* __restrict__ row_g, int GM, const float* __restrict__ slot_rows,
                         const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d, int G, int C,
                         float* __restrict__ y) {
    __shared__ int any_peer;
    if (threadIdx.x == 0) {
        int a = 0;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            if ((uintptr_t) blob[grp] == kHipHeldElsewhere) { a = 1; break; }
        }
        any_peer = a;
    }
    __syncthreads();
    if (!any_peer) return;
    if (!hip_mail_wait_word(y_word, gen_d, err_d)) return;
    for (int grp = 0; grp < G; ++grp) {
        const int n = n_g[grp];
        if (n <= 0) break;
        if ((uintptr_t) blob[grp] != kHipHeldElsewhere) continue;
        for (int m = 0; m < n; ++m) {
            const size_t s = (size_t) row_g[grp * GM + m];
            copy_f32_blk(slot_rows + s * C, y + s * C, C);
        }
    }
}

__global__ void __launch_bounds__(32)
hip_mail_wait_win_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, int G,
                         const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d) {
    int any = 0;
    for (int grp = 0; grp < G; ++grp) {
        if (n_g[grp] <= 0) break;
        if ((uintptr_t) blob[grp] == kHipHeldElsewhere) { any = 1; break; }
    }
    if (!any) return;
    hip_mail_wait_word(y_word, gen_d, err_d);
}

__global__ void __launch_bounds__(256)
hip_mail_combine_win_sum_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                const int* __restrict__ row_g, int GM, const float* __restrict__ y,
                                const int* __restrict__ inv, const float* __restrict__ wt,
                                const float* __restrict__ slot_rows, int T, int K, int C, float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, has_peer;
    const int t = blockIdx.y;
    if (threadIdx.x == 0) {
        uint64_t pmsk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            if ((uintptr_t) blob[grp] != kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) pmsk |= (1ULL << s);
            }
        }
        int ln = 0, hp = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (pmsk & (1ULL << s))) {
                hp = 1;
            } else {
                loc_s[ln] = s;
                loc_w[ln] = wt[t * K + k];
                ++ln;
            }
        }
        loc_n = ln;
        has_peer = hp;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) a += loc_w[j] * y[(size_t) loc_s[j] * C + c];
    if (has_peer) a += slot_rows[(size_t) t * C + c];
    out[(size_t) t * C + c] = a;
}

}  // namespace

HipMailLayout hip_mail_layout(int n_slots, int C, int E, int K, int max_t) {
    const size_t line = 128;
    const auto up = [line](size_t b) { return (b + line - 1) / line * line; };
    HipMailLayout m;
    m.err = line;
    m.slots_off = 2 * line;
    m.x_word = 0;
    m.y_word = line;
    m.x = 2 * line;
    m.aux = up(m.x + (size_t) max_t * C * 4);
    const size_t aux_b = std::max((size_t) E, (size_t) 2 * max_t * K) * 4;
    m.rows = up(m.aux + aux_b);
    m.slot = up(m.rows + (size_t) max_t * K * C * 4);
    m.trace = m.slots_off + m.slot * (size_t) n_slots;
    m.total = m.trace + up((size_t) (n_slots * 8 + 2) * sizeof(uint64_t));
    return m;
}

void hip_mail_send(const float* x, const float* aux, int n_x, int n_aux, float* slot_x, float* slot_aux,
                   uint32_t* x_word, const uint32_t* gen_d, cudaStream_t s) {
    if (n_x > 4608) {
        const unsigned nb = (unsigned) std::min(8, std::max(2, n_x / 4096));
        MAYA_LAUNCH(nb, 256, s, hip_mail_send_copy_kernel)(x, aux, n_x, n_aux, slot_x, slot_aux);
        MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(x_word, gen_d);
        return;
    }
    MAYA_LAUNCH(1, 256, s, hip_mail_send_kernel)(x, aux, n_x, n_aux, slot_x, slot_aux, x_word, gen_d);
}

void hip_mail_recv(const float* slot_x, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                   uint32_t* err_d, int n_x, int n_aux, float* dst_x, float* dst_aux, cudaStream_t s) {
    if (n_x > 4608) {
        const unsigned nb = (unsigned) std::min(8, std::max(2, n_x / 4096));
        MAYA_LAUNCH(1, 32, s, hip_mail_wait_kernel)(x_word, gen_d, err_d);
        MAYA_LAUNCH(nb, 256, s, hip_mail_recv_copy_kernel)(slot_x, slot_aux, n_x, n_aux, dst_x, dst_aux);
        return;
    }
    MAYA_LAUNCH(1, 256, s, hip_mail_recv_kernel)(slot_x, slot_aux, x_word, gen_d, err_d, n_x, n_aux, dst_x, dst_aux);
}

void hip_mail_send_route(const float* x, const float* logits, const float* bias, int C, int E, int K, float scale,
                         const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t, int* top,
                         float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt,
                         uint32_t* heat, int heat_off, float* slot_x, float* slot_aux, uint32_t* x_word,
                         const uint32_t* gen_d, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    MAYA_LAUNCH(1, 512, s, hip_mail_send_route_kernel)(x, logits, bias, C, E, K, scale, tab, sg_t, su_t, sd_t, top, w,
                                                       blob, tok, inv, sg, su, wt, heat, heat_off, slot_x, slot_aux,
                                                       x_word, gen_d);
#else
    (void) bias; (void) K; (void) scale; (void) tab; (void) sg_t; (void) su_t; (void) sd_t; (void) top; (void) w;
    (void) blob; (void) tok; (void) inv; (void) sg; (void) su; (void) wt; (void) heat; (void) heat_off;
    hip_mail_send(x, logits, C, E, slot_x, slot_aux, x_word, gen_d, s);
#endif
}

void hip_mail_recv_route(const float* slot_x, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                         uint32_t* err_d, int C, int E, int K, float scale, const float* bias,
                         const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                         float* dst_x, int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg,
                         float* su, float* wt, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    MAYA_LAUNCH(1, 512, s, hip_mail_recv_route_kernel)(slot_x, slot_aux, x_word, gen_d, err_d, C, E, K, scale, bias,
                                                       tab, sg_t, su_t, sd_t, dst_x, top, w, blob, tok, inv, sg, su, wt);
#else
    (void) K; (void) scale; (void) bias; (void) tab; (void) sg_t; (void) su_t; (void) sd_t; (void) top; (void) w;
    (void) blob; (void) tok; (void) inv; (void) sg; (void) su; (void) wt;
    hip_mail_recv(slot_x, slot_aux, x_word, gen_d, err_d, C, E, dst_x, nullptr, s);
#endif
}

void hip_mail_send_route_q(const float* x, const float* logits, const float* bias, int C, int E, int K, float scale,
                           const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                           int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                           float* wt, uint32_t* heat, int heat_off, void* qx_dst, void* slot_x, void* slot_aux,
                           uint32_t* x_word, const uint32_t* gen_d, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    MAYA_LAUNCH(1, 512, s, hip_mail_send_route_q_kernel)(
        x, logits, bias, C, E, K, scale, tab, sg_t, su_t, sd_t, top, w, blob, tok, inv, sg, su, wt, heat, heat_off,
        (MailQx32*) qx_dst, (MailQx32*) slot_x, (int*) slot_aux, x_word, gen_d);
#else
    (void) x; (void) logits; (void) bias; (void) C; (void) E; (void) K; (void) scale; (void) tab; (void) sg_t;
    (void) su_t; (void) sd_t; (void) top; (void) w; (void) blob; (void) tok; (void) inv; (void) sg; (void) su;
    (void) wt; (void) heat; (void) heat_off; (void) qx_dst; (void) slot_x; (void) slot_aux; (void) x_word;
    (void) gen_d; (void) s;
#endif
}

void hip_mail_recv_route_q(const void* slot_x, const void* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                           uint32_t* err_d, int C, int K, const uint8_t* const* tab, const float* sg_t,
                           const float* su_t, const float* sd_t, void* qx_dst, int* top, float* w,
                           const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    MAYA_LAUNCH(1, 512, s, hip_mail_recv_route_q_kernel)(
        (const uint4*) slot_x, (const int*) slot_aux, x_word, gen_d, err_d, C, K, tab, sg_t, su_t, sd_t,
        (uint4*) qx_dst, top, w, blob, tok, inv, sg, su, wt);
#else
    (void) slot_x; (void) slot_aux; (void) x_word; (void) gen_d; (void) err_d; (void) C; (void) K; (void) tab;
    (void) sg_t; (void) su_t; (void) sd_t; (void) qx_dst; (void) top; (void) w; (void) blob; (void) tok; (void) inv;
    (void) sg; (void) su; (void) wt; (void) s;
#endif
}

void hip_mail_pub_tok(const uint8_t* const* blob, const float* y, int K, int C, float* slot_rows, uint32_t* y_word,
                      const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_pub_tok_kernel)(blob, y, K, C, slot_rows, y_word, gen_d);
}

void hip_mail_pub_tok_sum(const uint8_t* const* blob, const float* wt, const float* y, int K, int C, float* slot_rows,
                          uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_pub_tok_sum_kernel)(blob, wt, y, K, C, slot_rows, y_word, gen_d);
}

void hip_mail_take_tok(const uint8_t* const* blob, const float* slot_rows, const uint32_t* y_word,
                       const uint32_t* gen_d, uint32_t* err_d, int K, int C, float* y, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_take_tok_kernel)(blob, slot_rows, y_word, gen_d, err_d, K, C, y);
}

void hip_mail_combine_conv_sum(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                               const float* slot_rows, const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d,
                               int K, int C, float* hist, const float* w, const float* res, float* out,
                               cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_tok_kernel)(blob, y_word, gen_d, err_d, K);
    MAYA_LAUNCH((unsigned) ((C + 127) / 128), 128, s, hip_mail_combine_conv_sum_kernel)(
        blob, y, inv, wt, slot_rows, K, C, hist, w, res, out);
}

void hip_mail_pub_win(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y, int G,
                      int C, float* slot_rows, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_pub_win_kernel)(blob, n_g, row_g, GM, y, G, C, slot_rows, y_word, gen_d);
}

void hip_mail_pub_win_sum(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                          const float* wt, const float* y, int T, int K, int C, float* slot_rows, uint32_t* y_word,
                          const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH((unsigned) T, 256, s, hip_mail_pub_win_sum_mt_kernel)(blob, n_g, row_g, GM, inv, wt, y, T, K, C,
                                                                       slot_rows);
    MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(y_word, gen_d);
}

void hip_mail_take_win(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* slot_rows,
                       const uint32_t* y_word, const uint32_t* gen_d, uint32_t* err_d, int G, int C, float* y,
                       cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_take_win_kernel)(blob, n_g, row_g, GM, slot_rows, y_word, gen_d, err_d, G, C, y);
}

void hip_mail_combine_win_sum(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                              const int* inv, const float* wt, const float* slot_rows, const uint32_t* y_word,
                              const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_win_kernel)(blob, n_g, T * K, y_word, gen_d, err_d);
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, s, hip_mail_combine_win_sum_kernel)(
        blob, n_g, row_g, GM, y, inv, wt, slot_rows, T, K, C, out);
}

namespace {

__device__ __forceinline__ void copy_f32_to_f16_grid(float* __restrict__ src, uint16_t* __restrict__ dst, int n,
                                                     bool round_src) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if ((n & 3) == 0 && (((uintptr_t) src & 15u) == 0) && (((uintptr_t) dst & 7u) == 0)) {
        float4* s4 = (float4*) src;
        uint2* d2 = (uint2*) dst;
        const int n4 = n >> 2;
        for (int i = tid; i < n4; i += stride) {
            const float4 v = s4[i];
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            __builtin_memcpy(&u.x, &h0, 4);
            __builtin_memcpy(&u.y, &h1, 4);
            d2[i] = u;
            if (round_src) {
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                s4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        }
    } else {
        for (int i = tid; i < n; i += stride) {
            const __half h = __float2half_rn(src[i]);
            dst[i] = __half_as_ushort(h);
            if (round_src) src[i] = __half2float(h);
        }
    }
}

__device__ __forceinline__ void copy_f16_to_f32_grid(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if ((n & 3) == 0 && (((uintptr_t) dst & 15u) == 0) && (((uintptr_t) src & 7u) == 0)) {
        const uint2* s2 = (const uint2*) src;
        float4* d4 = (float4*) dst;
        const int n4 = n >> 2;
        for (int i = tid; i < n4; i += stride) {
            const uint2 u = s2[i];
            __half2 h0, h1;
            __builtin_memcpy(&h0, &u.x, 4);
            __builtin_memcpy(&h1, &u.y, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            d4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    } else {
        for (int i = tid; i < n; i += stride) dst[i] = __half2float(__ushort_as_half(src[i]));
    }
}

__global__ void __launch_bounds__(256)
hip_mail_send_f16_copy_kernel(float* __restrict__ x, const float* __restrict__ aux, int n_x, int n_aux,
                              uint16_t* __restrict__ slot_x16, float* __restrict__ slot_aux, int round_x) {
    copy_f32_to_f16_grid(x, slot_x16, n_x, round_x != 0);
    if (blockIdx.x == 0) copy_f32_blk(aux, slot_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_recv_f16_copy_kernel(const uint16_t* __restrict__ slot_x16, const float* __restrict__ slot_aux, int n_x,
                              int n_aux, float* __restrict__ dst_x, float* __restrict__ dst_aux) {
    copy_f16_to_f32_grid(slot_x16, dst_x, n_x);
    if (blockIdx.x == 0) copy_f32_blk(slot_aux, dst_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_send_f16_kernel(float* __restrict__ x, const float* __restrict__ aux, int n_x, int n_aux,
                         uint16_t* __restrict__ slot_x16, float* __restrict__ slot_aux, uint32_t* x_word,
                         const uint32_t* gen_d, int round_x) {
    copy_f32_to_f16_grid(x, slot_x16, n_x, round_x != 0);
    copy_f32_blk(aux, slot_aux, n_aux);
    hip_mail_signal_word(x_word, gen_d);
}


__global__ void __launch_bounds__(256)
hip_mail_recv_f16_kernel(const uint16_t* __restrict__ slot_x16, const float* __restrict__ slot_aux,
                         const uint32_t* x_word, const uint32_t* gen_d, uint32_t* err_d, int n_x, int n_aux,
                         float* __restrict__ dst_x, float* __restrict__ dst_aux) {
    if (!hip_mail_wait_word(x_word, gen_d, err_d)) return;
    copy_f16_to_f32_grid(slot_x16, dst_x, n_x);
    copy_f32_blk(slot_aux, dst_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_pub_tok_sum_f16_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ wt,
                                const float* __restrict__ y, int K, int C, uint16_t* __restrict__ slot_rows16,
                                uint32_t* y_word, const uint32_t* gen_d) {
    __shared__ int own_idx[kOffMaxK];
    __shared__ float own_wt[kOffMaxK];
    __shared__ int n_own;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int s = 0; s < K && s < kOffMaxK; ++s) {
            const uint8_t* bp = blob[s];
            if (bp && (uintptr_t) bp != kHipHeldElsewhere) {
                own_idx[n] = s;
                own_wt[n] = wt[s];
                ++n;
            }
        }
        n_own = n;
    }
    __syncthreads();
    const int n = n_own;
    if (n > 0) {
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += own_wt[j] * y[(size_t) own_idx[j] * C + c];
            slot_rows16[c] = __half_as_ushort(__float2half_rn(a));
        }
    }
    hip_mail_signal_word(y_word, gen_d);
}

__global__ void __launch_bounds__(128)
hip_mail_combine_conv_sum_f16_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y,
                                     const int* __restrict__ inv, const float* __restrict__ wt,
                                     const uint16_t* __restrict__ slot_rows16, int K, int C, float* __restrict__ hist,
                                     const float* __restrict__ w, const float* __restrict__ res,
                                     float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, any_peer;
    if (threadIdx.x == 0) {
        int ln = 0, a = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[k];
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) a = 1;
            else { loc_s[ln] = s; loc_w[ln] = wt[k]; ++ln; }
        }
        loc_n = ln;
        any_peer = a;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) a += loc_w[j] * y[(size_t) loc_s[j] * C + c];
    if (any_peer) a += __half2float(__ushort_as_half(slot_rows16[c]));
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    float b = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
    if (res) b += res[c];
    out[c] = b;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}

__global__ void __launch_bounds__(256)
hip_mail_pub_win_sum_f16_mt_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                   const int* __restrict__ row_g, int GM, const int* __restrict__ inv,
                                   const float* __restrict__ wt, const float* __restrict__ y, int T, int K, int C,
                                   uint16_t* __restrict__ slot_rows16) {
    __shared__ int tok_s[kOffMaxK];
    __shared__ float tok_w[kOffMaxK];
    __shared__ int tok_n;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        uint64_t msk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            const uint8_t* bp = blob[grp];
            if (!bp || (uintptr_t) bp == kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) msk |= (1ULL << s);
            }
        }
        int n = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (msk & (1ULL << s))) {
                tok_s[n] = s;
                tok_w[n] = wt[t * K + k];
                ++n;
            }
        }
        tok_n = n;
    }
    __syncthreads();
    const int n = tok_n;
    if (n > 0) {
        uint16_t* dst = slot_rows16 + (size_t) t * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += tok_w[j] * y[(size_t) tok_s[j] * C + c];
            dst[c] = __half_as_ushort(__float2half_rn(a));
        }
    }
}

__global__ void __launch_bounds__(256)
hip_mail_combine_win_sum_f16_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                    const int* __restrict__ row_g, int GM, const float* __restrict__ y,
                                    const int* __restrict__ inv, const float* __restrict__ wt,
                                    const uint16_t* __restrict__ slot_rows16, int T, int K, int C,
                                    float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, has_peer;
    const int t = blockIdx.y;
    if (threadIdx.x == 0) {
        uint64_t pmsk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            if ((uintptr_t) blob[grp] != kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) pmsk |= (1ULL << s);
            }
        }
        int ln = 0, hp = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (pmsk & (1ULL << s))) {
                hp = 1;
            } else {
                loc_s[ln] = s;
                loc_w[ln] = wt[t * K + k];
                ++ln;
            }
        }
        loc_n = ln;
        has_peer = hp;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) a += loc_w[j] * y[(size_t) loc_s[j] * C + c];
    if (has_peer) a += __half2float(__ushort_as_half(slot_rows16[(size_t) t * C + c]));
    out[(size_t) t * C + c] = a;
}

__global__ void __launch_bounds__(256)
quant_f16_to_q8p_kernel(const uint16_t* __restrict__ x16, size_t n_blk, int8_t* __restrict__ q,
                        uint16_t* __restrict__ d) {
    const size_t blk = (size_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= n_blk) return;
    const int lane = threadIdx.x & 31;
    const float v = __half2float(__ushort_as_half(x16[blk * 32 + lane]));
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    q[blk * 32 + lane] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv)));
    if (lane == 0) d[blk] = __half_as_ushort(__float2half_rn(sc));
}

__global__ void __launch_bounds__(256)
dequant_q8p_to_f16_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, size_t n_blk,
                          uint16_t* __restrict__ out_x16) {
    const size_t blk = (size_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= n_blk) return;
    const int lane = threadIdx.x & 31;
    const float sc = __half2float(__ushort_as_half(d[blk]));
    out_x16[blk * 32 + lane] = __half_as_ushort(__float2half_rn(sc * (float) q[blk * 32 + lane]));
}

__global__ void __launch_bounds__(256)
moe_rows_combine_masked_q8p_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                   const float* __restrict__ wtr, int K, int C, int8_t* __restrict__ q,
                                   uint16_t* __restrict__ d) {
    const int t = blockIdx.y;
    const int blk_in_row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_blk_row = C >> 5;
    if (blk_in_row >= n_blk_row) return;
    const int lane = threadIdx.x & 31;
    const int c = blk_in_row * 32 + lane;
    int r[16];
    int m = 0;
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[t * K + k];
        if (v < 0) continue;
        int j = m++;
        while (j > 0 && r[j - 1] > v) r[j] = r[j - 1], --j;
        r[j] = v;
    }
    float a = 0.0f;
    for (int k = 0; k < m; ++k) a += wtr[r[k]] * y[(size_t) r[k] * C + c];
    float am = fabsf(a);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv_sc = am > 0.0f ? 127.0f / am : 0.0f;
    const size_t gblk = (size_t) t * n_blk_row + blk_in_row;
    q[gblk * 32 + lane] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, a * inv_sc)));
    if (lane == 0) d[gblk] = __half_as_ushort(__float2half_rn(sc));
}

__global__ void __launch_bounds__(256)
moe_rows_combine_masked_f16_q8p_kernel(const uint16_t* __restrict__ y16, const int* __restrict__ inv,
                                       const float* __restrict__ wtr, int K, int C, int8_t* __restrict__ q,
                                       uint16_t* __restrict__ d) {
    const int t = blockIdx.y;
    const int blk_in_row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_blk_row = C >> 5;
    if (blk_in_row >= n_blk_row) return;
    const int lane = threadIdx.x & 31;
    const int c = blk_in_row * 32 + lane;
    int r[16];
    int m = 0;
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[t * K + k];
        if (v < 0) continue;
        int j = m++;
        while (j > 0 && r[j - 1] > v) r[j] = r[j - 1], --j;
        r[j] = v;
    }
    float a = 0.0f;
    for (int k = 0; k < m; ++k) a += wtr[r[k]] * __half2float(__ushort_as_half(y16[(size_t) r[k] * C + c]));
    float am = fabsf(a);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv_sc = am > 0.0f ? 127.0f / am : 0.0f;
    const size_t gblk = (size_t) t * n_blk_row + blk_in_row;
    q[gblk * 32 + lane] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, a * inv_sc)));
    if (lane == 0) d[gblk] = __half_as_ushort(__float2half_rn(sc));
}

__global__ void __launch_bounds__(256)
add_q8p_to_f32_kernel(float* __restrict__ dst, const int8_t* __restrict__ q, const uint16_t* __restrict__ d,
                      size_t n_blk) {
    const size_t blk = (size_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= n_blk) return;
    const int lane = threadIdx.x & 31;
    const float sc = __half2float(__ushort_as_half(d[blk]));
    dst[blk * 32 + lane] += sc * (float) q[blk * 32 + lane];
}

constexpr float kHipFixScale = 16384.0f;
constexpr float kHipFixInv = 1.0f / 16384.0f;

__device__ __forceinline__ int32_t hip_f32_to_i32(float v) {
    return __float2int_rn(fmaxf(-2.0e9f, fminf(2.0e9f, v * kHipFixScale)));
}

__global__ void __launch_bounds__(512)
hip_mail_pub_tok_sum_i32_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ wt,
                                const float* __restrict__ y, int K, int C, int32_t* __restrict__ slot_rows,
                                uint32_t* y_word, const uint32_t* gen_d) {
    __shared__ int own_idx[kOffMaxK];
    __shared__ float own_wt[kOffMaxK];
    __shared__ int n_own;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int s = 0; s < K && s < kOffMaxK; ++s) {
            const uint8_t* bp = blob[s];
            if (bp && (uintptr_t) bp != kHipHeldElsewhere) {
                own_idx[n] = s;
                own_wt[n] = wt[s];
                ++n;
            }
        }
        n_own = n;
    }
    __syncthreads();
    const int n = n_own;
    if (n > 0) {
        if ((C & 3) == 0 && (((uintptr_t) y & 15u) == 0) && (((uintptr_t) slot_rows & 15u) == 0)) {
            const int C4 = C >> 2;
            const float4* y4 = (const float4*) y;
            int4* d4 = (int4*) slot_rows;
            for (int c4 = threadIdx.x; c4 < C4; c4 += blockDim.x) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int j = 0; j < n; ++j) {
                    const float wj = own_wt[j];
                    const float4 v = y4[(size_t) own_idx[j] * C4 + c4];
                    a0 += hip_f32_to_i32(wj * v.x);
                    a1 += hip_f32_to_i32(wj * v.y);
                    a2 += hip_f32_to_i32(wj * v.z);
                    a3 += hip_f32_to_i32(wj * v.w);
                }
                d4[c4] = make_int4(a0, a1, a2, a3);
            }
        } else {
            for (int c = threadIdx.x; c < C; c += blockDim.x) {
                int32_t a = 0;
                for (int j = 0; j < n; ++j) a += hip_f32_to_i32(own_wt[j] * y[(size_t) own_idx[j] * C + c]);
                slot_rows[c] = a;
            }
        }
    }
    hip_mail_signal_word(y_word, gen_d);
}

__global__ void __launch_bounds__(128)
hip_mail_combine_conv_sum_i32_vec_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y,
                                         const int* __restrict__ inv, const float* __restrict__ wt,
                                         const int32_t* __restrict__ slot_rows, int K, int C,
                                         float* __restrict__ hist, const float* __restrict__ w,
                                         const float* __restrict__ res, float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, any_peer;
    if (threadIdx.x == 0) {
        int ln = 0, a = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[k];
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) a = 1;
            else { loc_s[ln] = s; loc_w[ln] = wt[k]; ++ln; }
        }
        loc_n = ln;
        any_peer = a;
    }
    __syncthreads();
    const int C4 = C >> 2;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= C4) return;
    const int ln = loc_n;
    const int ap = any_peer;
    const float4* y4 = (const float4*) y;
    const int4* sr4 = (const int4*) slot_rows;
    float4* h4 = (float4*) hist;
    const float4* w4 = (const float4*) w;
    const float4* res4 = (const float4*) res;
    float4* out4 = (float4*) out;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int j = 0; j < ln; ++j) {
        const float wj = loc_w[j];
        const float4 v = y4[(size_t) loc_s[j] * C4 + c4];
        a0 += hip_f32_to_i32(wj * v.x);
        a1 += hip_f32_to_i32(wj * v.y);
        a2 += hip_f32_to_i32(wj * v.z);
        a3 += hip_f32_to_i32(wj * v.w);
    }
    if (ap) {
        const int4 p = sr4[c4];
        a0 += p.x; a1 += p.y; a2 += p.z; a3 += p.w;
    }
    const float4 af = make_float4((float) a0 * kHipFixInv, (float) a1 * kHipFixInv,
                                  (float) a2 * kHipFixInv, (float) a3 * kHipFixInv);
    const float4 h0 = h4[c4];
    const float4 h1 = h4[(size_t) C4 + c4];
    const float4 h2 = h4[(size_t) 2 * C4 + c4];
    const float4 wc0 = w4[(size_t) c4 * 4 + 0];
    const float4 wc1 = w4[(size_t) c4 * 4 + 1];
    const float4 wc2 = w4[(size_t) c4 * 4 + 2];
    const float4 wc3 = w4[(size_t) c4 * 4 + 3];
    float b0 = wc0.x * h0.x + wc0.y * h1.x + wc0.z * h2.x + wc0.w * af.x;
    float b1 = wc1.x * h0.y + wc1.y * h1.y + wc1.z * h2.y + wc1.w * af.y;
    float b2 = wc2.x * h0.z + wc2.y * h1.z + wc2.z * h2.z + wc2.w * af.z;
    float b3 = wc3.x * h0.w + wc3.y * h1.w + wc3.z * h2.w + wc3.w * af.w;
    if (res4) {
        const float4 rv = res4[c4];
        b0 += rv.x; b1 += rv.y; b2 += rv.z; b3 += rv.w;
    }
    out4[c4] = make_float4(b0, b1, b2, b3);
    h4[c4] = h1;
    h4[(size_t) C4 + c4] = h2;
    h4[(size_t) 2 * C4 + c4] = af;
}

#if !defined(MAYA_HIP_WAVE64)
__device__ __forceinline__ float mail_wsum(float a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
__device__ __forceinline__ float mail_wmax(float a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}

// Single-block fused wait + associative-i32 combine + conv4 + residual + next-layer attn_res_rms (T=1, C <= 4608).
// Eliminates 96 kernel launches/tok on XTX (48 combine + 48 attn_res_vec4) and keeps W.h in registers.
__global__ void __launch_bounds__(576)
hip_mail_wait_combine_res_rms_i32_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y,
                                         const int* __restrict__ inv, const float* __restrict__ wt,
                                         const int32_t* __restrict__ slot_rows, const uint32_t* y_word,
                                         const uint32_t* gen_d, uint32_t* err_d, int K, int C,
                                         float* __restrict__ hist, const float* __restrict__ w,
                                         const float* __restrict__ res, float* __restrict__ out, ResStates st,
                                         int n_prev, const float* __restrict__ q, int nq, float res_eps, float rms_eps,
                                         RmsOuts outs, float* __restrict__ save_blk) {
    constexpr int BT = 576;
    constexpr int NW = BT / 32;   // 18
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, any_peer;
    __shared__ float sh_red[NW][kResMax * 4];
    __shared__ float sc[3][kResMax];
    __shared__ float rs_rms[3];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (tid == 0) {
        int ln = 0, a = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[k];
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) a = 1;
            else { loc_s[ln] = s; loc_w[ln] = wt[k]; ++ln; }
        }
        loc_n = ln;
        any_peer = a;
    }
    __syncthreads();

    const int C4 = C >> 2, d4_0 = tid, d4_1 = tid + BT;
    const bool in0 = d4_0 < C4, in1 = d4_1 < C4;
    const int ln = loc_n, ap = any_peer;
    const float4* y4 = (const float4*) y;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Pre-wait work (100% hidden while Halo computes its experts!):
    // (1) XTX local expert int32 sums; (2) q0/q1 loads; (3) previous states st[0..n_prev-1] dots.
    int32_t loc_a0[4] = {}, loc_a1[4] = {};
    if (in0) {
        for (int j = 0; j < ln; ++j) {
            const float wj = loc_w[j];
            const float4 v = y4[(size_t) loc_s[j] * C4 + d4_0];
            loc_a0[0] += hip_f32_to_i32(wj * v.x);
            loc_a0[1] += hip_f32_to_i32(wj * v.y);
            loc_a0[2] += hip_f32_to_i32(wj * v.z);
            loc_a0[3] += hip_f32_to_i32(wj * v.w);
        }
    }
    if (in1) {
        for (int j = 0; j < ln; ++j) {
            const float wj = loc_w[j];
            const float4 v = y4[(size_t) loc_s[j] * C4 + d4_1];
            loc_a1[0] += hip_f32_to_i32(wj * v.x);
            loc_a1[1] += hip_f32_to_i32(wj * v.y);
            loc_a1[2] += hip_f32_to_i32(wj * v.z);
            loc_a1[3] += hip_f32_to_i32(wj * v.w);
        }
    }
    const int n = n_prev + 1;
    float4 q0[3] = {}, q1[3] = {};
    if (in0) {
        q0[0] = __ldg((const float4*) q + d4_0);
        if (nq > 1) q0[1] = __ldg((const float4*) (q + C) + d4_0);
        if (nq > 2) q0[2] = __ldg((const float4*) (q + 2 * C) + d4_0);
    }
    if (in1) {
        q1[0] = __ldg((const float4*) q + d4_1);
        if (nq > 1) q1[1] = __ldg((const float4*) (q + C) + d4_1);
        if (nq > 2) q1[2] = __ldg((const float4*) (q + 2 * C) + d4_1);
    }
    for (int i0 = 0; i0 < n_prev; i0 += 4) {
        float4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = min(i0 + j, n_prev - 1);
            const float4* x4 = (const float4*) st.st[idx];
            xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
            xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + j;
            if (i >= n_prev) break;
            float sum_sq = 0.0f, qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f;
            if (in0) {
                const float4 xv0 = xa[j];
                sum_sq += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
                qd0 += xv0.x * q0[0].x + xv0.y * q0[0].y + xv0.z * q0[0].z + xv0.w * q0[0].w;
                if (nq > 1) qd1 += xv0.x * q0[1].x + xv0.y * q0[1].y + xv0.z * q0[1].z + xv0.w * q0[1].w;
                if (nq > 2) qd2 += xv0.x * q0[2].x + xv0.y * q0[2].y + xv0.z * q0[2].z + xv0.w * q0[2].w;
            }
            if (in1) {
                const float4 xv1 = xb[j];
                sum_sq += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
                qd0 += xv1.x * q1[0].x + xv1.y * q1[0].y + xv1.z * q1[0].z + xv1.w * q1[0].w;
                if (nq > 1) qd1 += xv1.x * q1[1].x + xv1.y * q1[1].y + xv1.z * q1[1].z + xv1.w * q1[1].w;
                if (nq > 2) qd2 += xv1.x * q1[2].x + xv1.y * q1[2].y + xv1.z * q1[2].z + xv1.w * q1[2].w;
            }
            sum_sq = mail_wsum(sum_sq);
            qd0 = mail_wsum(qd0);
            if (nq > 1) qd1 = mail_wsum(qd1);
            if (nq > 2) qd2 = mail_wsum(qd2);
            if (lane == 0) {
                sh_red[warp][i * 4 + 0] = sum_sq;
                sh_red[warp][i * 4 + 1] = qd0;
                sh_red[warp][i * 4 + 2] = qd1;
                sh_red[warp][i * 4 + 3] = qd2;
            }
        }
    }

    // Now wait for Halo y_word (all local XTX work above is already finished!)
    if (ap) {
        if (tid == 0) {
            const uint32_t want = __hip_atomic_load(gen_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            uint64_t spins = 0;
            while (__hip_atomic_load(y_word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                if (++spins > 50000000ull) {
                    __hip_atomic_store(err_d, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
                }
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        if (lane == 0)
            (void) __hip_atomic_load(const_cast<uint32_t*>(y_word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    const int4* sr4 = (const int4*) slot_rows;
    float4* h4 = (float4*) hist;
    const float4* w4 = (const float4*) w;
    const float4* res4 = (const float4*) res;
    float4* out4 = (float4*) out;

    auto finish_comb = [&](int c4, const int32_t loc_a[4]) -> float4 {
        int32_t a0 = loc_a[0], a1 = loc_a[1], a2 = loc_a[2], a3 = loc_a[3];
        if (ap) {
            using v4i32 = int __attribute__((ext_vector_type(4)));
            const v4i32 sv = __builtin_nontemporal_load((const v4i32*) (sr4 + c4));
            a0 += sv[0]; a1 += sv[1]; a2 += sv[2]; a3 += sv[3];
        }
        const float4 af = make_float4((float) a0 * kHipFixInv, (float) a1 * kHipFixInv,
                                      (float) a2 * kHipFixInv, (float) a3 * kHipFixInv);
        const float4 h0 = h4[c4];
        const float4 h1 = h4[(size_t) C4 + c4];
        const float4 h2 = h4[(size_t) 2 * C4 + c4];
        const float4 wc0 = w4[(size_t) c4 * 4 + 0];
        const float4 wc1 = w4[(size_t) c4 * 4 + 1];
        const float4 wc2 = w4[(size_t) c4 * 4 + 2];
        const float4 wc3 = w4[(size_t) c4 * 4 + 3];
        float b0 = wc0.x * h0.x + wc0.y * h1.x + wc0.z * h2.x + wc0.w * af.x;
        float b1 = wc1.x * h0.y + wc1.y * h1.y + wc1.z * h2.y + wc1.w * af.y;
        float b2 = wc2.x * h0.z + wc2.y * h1.z + wc2.z * h2.z + wc2.w * af.z;
        float b3 = wc3.x * h0.w + wc3.y * h1.w + wc3.z * h2.w + wc3.w * af.w;
        if (res4) {
            const float4 rv = res4[c4];
            b0 += rv.x; b1 += rv.y; b2 += rv.z; b3 += rv.w;
        }
        const float4 bv = make_float4(b0, b1, b2, b3);
        out4[c4] = bv;
        if (save_blk) ((float4*) save_blk)[c4] = bv;
        h4[c4] = h1;
        h4[(size_t) C4 + c4] = h2;
        h4[(size_t) 2 * C4 + c4] = af;
        return bv;
    };

    const float4 new_h0 = in0 ? finish_comb(d4_0, loc_a0) : zero4;
    const float4 new_h1 = in1 ? finish_comb(d4_1, loc_a1) : zero4;

    // Only the new state (i = n_prev) needs its dot products now!
    {
        float sum_sq = 0.0f, qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f;
        if (in0) {
            sum_sq += new_h0.x * new_h0.x + new_h0.y * new_h0.y + new_h0.z * new_h0.z + new_h0.w * new_h0.w;
            qd0 += new_h0.x * q0[0].x + new_h0.y * q0[0].y + new_h0.z * q0[0].z + new_h0.w * q0[0].w;
            if (nq > 1) qd1 += new_h0.x * q0[1].x + new_h0.y * q0[1].y + new_h0.z * q0[1].z + new_h0.w * q0[1].w;
            if (nq > 2) qd2 += new_h0.x * q0[2].x + new_h0.y * q0[2].y + new_h0.z * q0[2].z + new_h0.w * q0[2].w;
        }
        if (in1) {
            sum_sq += new_h1.x * new_h1.x + new_h1.y * new_h1.y + new_h1.z * new_h1.z + new_h1.w * new_h1.w;
            qd0 += new_h1.x * q1[0].x + new_h1.y * q1[0].y + new_h1.z * q1[0].z + new_h1.w * q1[0].w;
            if (nq > 1) qd1 += new_h1.x * q1[1].x + new_h1.y * q1[1].y + new_h1.z * q1[1].z + new_h1.w * q1[1].w;
            if (nq > 2) qd2 += new_h1.x * q1[2].x + new_h1.y * q1[2].y + new_h1.z * q1[2].z + new_h1.w * q1[2].w;
        }
        sum_sq = mail_wsum(sum_sq);
        qd0 = mail_wsum(qd0);
        if (nq > 1) qd1 = mail_wsum(qd1);
        if (nq > 2) qd2 = mail_wsum(qd2);
        if (lane == 0) {
            sh_red[warp][n_prev * 4 + 0] = sum_sq;
            sh_red[warp][n_prev * 4 + 1] = qd0;
            sh_red[warp][n_prev * 4 + 2] = qd1;
            sh_red[warp][n_prev * 4 + 3] = qd2;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        if (lane < n) {
#pragma unroll
            for (int ww = 0; ww < NW; ++ww) {
                ss += sh_red[ww][lane * 4 + 0];
                d0 += sh_red[ww][lane * 4 + 1];
                d1 += sh_red[ww][lane * 4 + 2];
                d2 += sh_red[ww][lane * 4 + 3];
            }
        }
        const float r = (lane < n) ? rsqrtf(ss / (float) C + res_eps) : 0.0f;
        const float inv_sqrt_c = rsqrtf((float) C);
        const float raw[3] = {d0 * r * inv_sqrt_c, d1 * r * inv_sqrt_c, d2 * r * inv_sqrt_c};
#pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi >= nq) break;
            const float s_i = (lane < n) ? raw[qi] : -INFINITY;
            const float m = mail_wmax(s_i);
            const float e_i = (lane < n) ? expf(s_i - m) : 0.0f;
            const float sum = mail_wsum(e_i);
            if (lane < n) sc[qi][lane] = (e_i / sum) * r;
        }
    }
    __syncthreads();

    float4 o0[3] = {}, o1[3] = {};
    for (int i0 = 0; i0 < n; i0 += 4) {
        float4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = min(i0 + j, n - 1);
            if (idx == n_prev) {
                xa[j] = new_h0;
                xb[j] = new_h1;
            } else {
                const float4* x4 = (const float4*) st.st[idx];
                xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
                xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + j;
            if (i >= n) break;
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi >= nq) break;
                const float w_qi = sc[qi][i];
                if (in0) {
                    o0[qi].x += w_qi * xa[j].x; o0[qi].y += w_qi * xa[j].y;
                    o0[qi].z += w_qi * xa[j].z; o0[qi].w += w_qi * xa[j].w;
                }
                if (in1) {
                    o1[qi].x += w_qi * xb[j].x; o1[qi].y += w_qi * xb[j].y;
                    o1[qi].z += w_qi * xb[j].z; o1[qi].w += w_qi * xb[j].w;
                }
            }
        }
    }
#pragma unroll
    for (int qi = 0; qi < 3; ++qi) {
        if (qi >= nq) break;
        float sq = 0.0f;
        if (in0) sq += o0[qi].x * o0[qi].x + o0[qi].y * o0[qi].y + o0[qi].z * o0[qi].z + o0[qi].w * o0[qi].w;
        if (in1) sq += o1[qi].x * o1[qi].x + o1[qi].y * o1[qi].y + o1[qi].z * o1[qi].z + o1[qi].w * o1[qi].w;
        sq = mail_wsum(sq);
        if (lane == 0) sh_red[warp][qi] = sq;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi >= nq) break;
            float s_tot = (lane < NW) ? sh_red[lane][qi] : 0.0f;
            s_tot = mail_wsum(s_tot);
            if (lane == 0) rs_rms[qi] = rsqrtf(s_tot / (float) C + rms_eps);
        }
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < 3; ++qi) {
        if (qi >= nq) break;
        const float rs = rs_rms[qi];
        const float4* nw4 = (const float4*) outs.w[qi];
        float4* y32_4 = (float4*) outs.y32[qi];
        if (in0 && y32_4) {
            const float4 ww = nw4 ? __ldg(nw4 + d4_0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            y32_4[d4_0] = make_float4(o0[qi].x * rs * ww.x, o0[qi].y * rs * ww.y,
                                      o0[qi].z * rs * ww.z, o0[qi].w * rs * ww.w);
        }
        if (in1 && y32_4) {
            const float4 ww = nw4 ? __ldg(nw4 + d4_1) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            y32_4[d4_1] = make_float4(o1[qi].x * rs * ww.x, o1[qi].y * rs * ww.y,
                                      o1[qi].z * rs * ww.z, o1[qi].w * rs * ww.w);
        }
    }
}
#endif

#if !defined(MAYA_HIP_WAVE64)
static __device__ __forceinline__ float2 mail_u32_to_f2(uint32_t u) {
    __half2 h;
    __builtin_memcpy(&h, &u, 4);
    return __half22float2(h);
}

__global__ void __launch_bounds__(576)
hip_attn_res_rms_mailq_kernel(ResStates st, int n, const float* __restrict__ q, float res_eps, float rms_eps,
                              const float* __restrict__ nw, int C, float* __restrict__ out_xq,
                              MailQx32* __restrict__ qx_dst, MailQx32* __restrict__ slot_qx) {
    constexpr int NW = 18;
    __shared__ float sh_red[NW][kResMax * 2];
    __shared__ float sc[kResMax];
    __shared__ float rs_rms;
    __shared__ float4 sh_x4[1152];
    __shared__ uint4 sh_qx[768];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int C4 = C >> 2;
    const int d4_0 = tid;
    const int d4_1 = tid + 576;
    const bool in0 = d4_0 < C4;
    const bool in1 = d4_1 < C4;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 q0 = in0 ? __ldg((const float4*) q + d4_0) : zero4;
    const float4 q1 = in1 ? __ldg((const float4*) q + d4_1) : zero4;
    for (int i0 = 0; i0 < n; i0 += 4) {
        float4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = min(i0 + j, n - 1);
            const float4* x4 = (const float4*) st.st[idx];
            xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
            xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + j;
            if (i >= n) break;
            float sum_sq = 0.0f, qd0 = 0.0f;
            if (in0) {
                const float4 xv0 = xa[j];
                sum_sq += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
                qd0 += xv0.x * q0.x + xv0.y * q0.y + xv0.z * q0.z + xv0.w * q0.w;
            }
            if (in1) {
                const float4 xv1 = xb[j];
                sum_sq += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
                qd0 += xv1.x * q1.x + xv1.y * q1.y + xv1.z * q1.z + xv1.w * q1.w;
            }
            sum_sq = mail_wsum(sum_sq);
            qd0 = mail_wsum(qd0);
            if (lane == 0) {
                sh_red[warp][i * 2 + 0] = sum_sq;
                sh_red[warp][i * 2 + 1] = qd0;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f, d0 = 0.0f;
        if (lane < n) {
#pragma unroll
            for (int ww = 0; ww < NW; ++ww) {
                ss += sh_red[ww][lane * 2 + 0];
                d0 += sh_red[ww][lane * 2 + 1];
            }
        }
        const float r = (lane < n) ? rsqrtf(ss / (float) C + res_eps) : 0.0f;
        const float raw = d0 * r * rsqrtf((float) C);
        const float s_i = (lane < n) ? raw : -INFINITY;
        const float m = mail_wmax(s_i);
        const float e_i = (lane < n) ? expf(s_i - m) : 0.0f;
        const float sum = mail_wsum(e_i);
        if (lane < n) sc[lane] = (e_i / sum) * r;
    }
    __syncthreads();
    float4 o0 = zero4, o1 = zero4;
    for (int i0 = 0; i0 < n; i0 += 4) {
        float4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = min(i0 + j, n - 1);
            const float4* x4 = (const float4*) st.st[idx];
            xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
            xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + j;
            if (i >= n) break;
            const float w_i = sc[i];
            if (in0) {
                o0.x += w_i * xa[j].x; o0.y += w_i * xa[j].y;
                o0.z += w_i * xa[j].z; o0.w += w_i * xa[j].w;
            }
            if (in1) {
                o1.x += w_i * xb[j].x; o1.y += w_i * xb[j].y;
                o1.z += w_i * xb[j].z; o1.w += w_i * xb[j].w;
            }
        }
    }
    float sq = 0.0f;
    if (in0) sq += o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
    if (in1) sq += o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
    sq = mail_wsum(sq);
    if (lane == 0) sh_red[warp][0] = sq;
    __syncthreads();
    if (warp == 0) {
        float s_tot = (lane < NW) ? sh_red[lane][0] : 0.0f;
        s_tot = mail_wsum(s_tot);
        if (lane == 0) rs_rms = rsqrtf(s_tot / (float) C + rms_eps);
    }
    __syncthreads();
    const float rs = rs_rms;
    const float4* nw4 = (const float4*) nw;
    float4* y32_4 = (float4*) out_xq;
    if (in0) {
        const float4 ww = nw4 ? __ldg(nw4 + d4_0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 yv = make_float4(o0.x * rs * ww.x, o0.y * rs * ww.y, o0.z * rs * ww.z, o0.w * rs * ww.w);
        y32_4[d4_0] = yv;
        sh_x4[d4_0] = yv;
    }
    if (in1) {
        const float4 ww = nw4 ? __ldg(nw4 + d4_1) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 yv = make_float4(o1.x * rs * ww.x, o1.y * rs * ww.y, o1.z * rs * ww.z, o1.w * rs * ww.w);
        y32_4[d4_1] = yv;
        sh_x4[d4_1] = yv;
    }
    __syncthreads();
    const int nsub = C >> 5;
    MailQx32* sh_m = (MailQx32*) sh_qx;
    const float* sh_x = (const float*) sh_x4;
    if (tid < nsub) sh_m[tid] = mail_pack_f32_32(sh_x + (size_t) tid * 32);
    __syncthreads();
    const int n4 = nsub * 3;
    uint4* qx_dst4 = (uint4*) qx_dst;
    uint4* slot_qx4 = (uint4*) slot_qx;
    for (int i = tid; i < n4; i += 576) {
        const uint4 v4 = sh_qx[i];
        qx_dst4[i] = v4;
        slot_qx4[i] = v4;
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(512)
hip_router_send_route_q_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ logits,
                               const float* __restrict__ bias, int C, int E, int K, float scale,
                               const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                               const float* __restrict__ su_t, const float* __restrict__ sd_t, int* top, float* w,
                               const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt,
                               uint32_t* heat, int heat_off, int* __restrict__ slot_aux, uint32_t* x_word,
                               const uint32_t* gen_d, uint32_t* __restrict__ done_cnt) {
    const int tid = threadIdx.x;
    const int g = tid >> 7;        // 0..3 (4 rows per 512-thread block!)
    const int stid = tid & 127;    // 0..127 (4 warps per row, bit-exact with mv_f16_rdna_t1_4w_kernel)
    const int swarp = stid >> 5;   // 0..3
    const int lane = stid & 31;
    const int row = blockIdx.x * 4 + g;
    __shared__ float ws[4][4];
    __shared__ int sh_last;
    if (row < E) {
        const uint4* w8 = (const uint4*) (W + (size_t) row * C);
        const float4* x4 = (const float4*) x;
        const int n8 = C >> 3;
        float a = 0.0f;
        for (int i = stid; i < n8; i += 128) {
            const uint4 wv = __ldg(w8 + i);
            const float4 xa = __ldg(x4 + i * 2);
            const float4 xb = __ldg(x4 + i * 2 + 1);
            const float2 f0 = mail_u32_to_f2(wv.x), f1 = mail_u32_to_f2(wv.y);
            const float2 f2 = mail_u32_to_f2(wv.z), f3 = mail_u32_to_f2(wv.w);
            a = fmaf(f0.x, xa.x, a); a = fmaf(f0.y, xa.y, a);
            a = fmaf(f1.x, xa.z, a); a = fmaf(f1.y, xa.w, a);
            a = fmaf(f2.x, xb.x, a); a = fmaf(f2.y, xb.y, a);
            a = fmaf(f3.x, xb.z, a); a = fmaf(f3.y, xb.w, a);
        }
        a = mail_wsum(a);
        if (lane == 0) ws[g][swarp] = a;
    }
    __syncthreads();
    if (stid == 0 && row < E) {
        const float yv = (ws[g][0] + ws[g][1]) + (ws[g][2] + ws[g][3]);
        __hip_atomic_store(logits + row, yv, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (uint32_t) gridDim.x) {
            *done_cnt = 0u;
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;

    __shared__ float sh_wmax[16];
    __shared__ int sh_widx[16];
    __shared__ float sh_sig[kOffMaxK + 1];
    __shared__ int sh_top[kOffMaxK];
    const int warp = tid >> 5;
    const int e = tid;
    const float lg = e < E ? __hip_atomic_load(logits + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
    const float sl = e < E ? 1.0f / (1.0f + expf(-lg)) : 0.0f;
    float v = e < E ? sl + __ldg(bias + e) : -INFINITY;
    for (int k = 0; k < K; ++k) {
        float bv = v;
        int bi = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sh_wmax[warp] = bv, sh_widx[warp] = bi;
        __syncthreads();
        if (warp == 0) {
            float gv = lane < 16 ? sh_wmax[lane] : -INFINITY;
            int gi = lane < 16 ? sh_widx[lane] : (1 << 30);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (ov > gv || (ov == gv && oi < gi)) gv = ov, gi = oi;
            }
            if (lane == 0) sh_top[k] = gi;
        }
        __syncthreads();
        if (e == sh_top[k]) v = -INFINITY;
    }
    if (tid == 0) {
        for (int i = 1; i < K; ++i) {
            const int key = sh_top[i];
            int j = i - 1;
            while (j >= 0 && sh_top[j] > key) sh_top[j + 1] = sh_top[j], --j;
            sh_top[j + 1] = key;
        }
    }
    __syncthreads();
    if (tid < K) {
        const int ek = sh_top[tid];
        const float lg = __hip_atomic_load(logits + ek, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        sh_sig[tid] = 1.0f / (1.0f + expf(-lg));
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sh_sig[k];
        sh_sig[K] = sum;
    }
    __syncthreads();
    if (tid < K) {
        const int ek = sh_top[tid];
        const float wk = sh_sig[tid] / (sh_sig[K] + 1e-20f) * scale;
        top[tid] = ek;
        w[tid] = wk;
        slot_aux[tid] = ek;
        ((float*) (slot_aux + K))[tid] = wk;
        blob[tid] = tab[ek];
        tok[tid] = 0;
        inv[tid] = tid;
        sg[tid] = sg_t ? sg_t[ek] : 1.0f;
        su[tid] = su_t ? su_t[ek] : 1.0f;
        wt[tid] = wk * (sd_t ? sd_t[ek] : 1.0f);
        if (heat) atomicAdd(heat + heat_off + ek, 1u);
    }
    hip_mail_signal_word(x_word, gen_d);
}

__global__ void __launch_bounds__(576)
hip_attn_res_rms_router_send_q_kernel(ResStates st, int n, const float* __restrict__ q, float res_eps, float rms_eps,
                                      const float* __restrict__ nw, const uint16_t* __restrict__ W,
                                      float* __restrict__ out_xq, MailQx32* __restrict__ qx_dst,
                                      MailQx32* __restrict__ slot_qx, float* __restrict__ logits,
                                      const float* __restrict__ bias, int C, int E, int K, float scale,
                                      const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                                      const float* __restrict__ su_t, const float* __restrict__ sd_t, int* top,
                                      float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                                      float* wt, uint32_t* heat, int heat_off, int* __restrict__ slot_aux,
                                      uint32_t* x_word, const uint32_t* gen_d, uint32_t* __restrict__ sync2) {
    constexpr int NW = 18;
    __shared__ float sh_red[NW][kResMax * 2];
    __shared__ float sc[kResMax];
    __shared__ float rs_rms;
    __shared__ float4 sh_x4[1152];
    __shared__ uint4 sh_qx[768];
    __shared__ float ws[4][4];
    __shared__ int sh_last;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* ready_gen_p = sync2 + 0;
    uint32_t* done_cnt = sync2 + 1;

    if (blockIdx.x == 0) {
        const int C4 = C >> 2;
        const int d4_0 = tid;
        const int d4_1 = tid + 576;
        const bool in0 = d4_0 < C4;
        const bool in1 = d4_1 < C4;
        const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 q0 = in0 ? __ldg((const float4*) q + d4_0) : zero4;
        const float4 q1 = in1 ? __ldg((const float4*) q + d4_1) : zero4;
        for (int i0 = 0; i0 < n; i0 += 4) {
            float4 xa[4], xb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = min(i0 + j, n - 1);
                const float4* x4 = (const float4*) st.st[idx];
                xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
                xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = i0 + j;
                if (i >= n) break;
                float sum_sq = 0.0f, qd0 = 0.0f;
                if (in0) {
                    const float4 xv0 = xa[j];
                    sum_sq += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
                    qd0 += xv0.x * q0.x + xv0.y * q0.y + xv0.z * q0.z + xv0.w * q0.w;
                }
                if (in1) {
                    const float4 xv1 = xb[j];
                    sum_sq += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
                    qd0 += xv1.x * q1.x + xv1.y * q1.y + xv1.z * q1.z + xv1.w * q1.w;
                }
                sum_sq = mail_wsum(sum_sq);
                qd0 = mail_wsum(qd0);
                if (lane == 0) {
                    sh_red[warp][i * 2 + 0] = sum_sq;
                    sh_red[warp][i * 2 + 1] = qd0;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            float ss = 0.0f, d0 = 0.0f;
            if (lane < n) {
#pragma unroll
                for (int ww = 0; ww < NW; ++ww) {
                    ss += sh_red[ww][lane * 2 + 0];
                    d0 += sh_red[ww][lane * 2 + 1];
                }
            }
            const float r = (lane < n) ? rsqrtf(ss / (float) C + res_eps) : 0.0f;
            const float raw = d0 * r * rsqrtf((float) C);
            const float s_i = (lane < n) ? raw : -INFINITY;
            const float m = mail_wmax(s_i);
            const float e_i = (lane < n) ? expf(s_i - m) : 0.0f;
            const float sum = mail_wsum(e_i);
            if (lane < n) sc[lane] = (e_i / sum) * r;
        }
        __syncthreads();
        float4 o0 = zero4, o1 = zero4;
        for (int i0 = 0; i0 < n; i0 += 4) {
            float4 xa[4], xb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = min(i0 + j, n - 1);
                const float4* x4 = (const float4*) st.st[idx];
                xa[j] = in0 ? __ldg(x4 + d4_0) : zero4;
                xb[j] = in1 ? __ldg(x4 + d4_1) : zero4;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = i0 + j;
                if (i >= n) break;
                const float w_i = sc[i];
                if (in0) {
                    o0.x += w_i * xa[j].x; o0.y += w_i * xa[j].y;
                    o0.z += w_i * xa[j].z; o0.w += w_i * xa[j].w;
                }
                if (in1) {
                    o1.x += w_i * xb[j].x; o1.y += w_i * xb[j].y;
                    o1.z += w_i * xb[j].z; o1.w += w_i * xb[j].w;
                }
            }
        }
        float sq = 0.0f;
        if (in0) sq += o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
        if (in1) sq += o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
        sq = mail_wsum(sq);
        if (lane == 0) sh_red[warp][0] = sq;
        __syncthreads();
        if (warp == 0) {
            float s_tot = (lane < NW) ? sh_red[lane][0] : 0.0f;
            s_tot = mail_wsum(s_tot);
            if (lane == 0) rs_rms = rsqrtf(s_tot / (float) C + rms_eps);
        }
        __syncthreads();
        const float rs = rs_rms;
        const float4* nw4 = (const float4*) nw;
        float4* y32_4 = (float4*) out_xq;
        if (in0) {
            const float4 ww = nw4 ? __ldg(nw4 + d4_0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 yv = make_float4(o0.x * rs * ww.x, o0.y * rs * ww.y, o0.z * rs * ww.z, o0.w * rs * ww.w);
            y32_4[d4_0] = yv;
            sh_x4[d4_0] = yv;
        }
        if (in1) {
            const float4 ww = nw4 ? __ldg(nw4 + d4_1) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 yv = make_float4(o1.x * rs * ww.x, o1.y * rs * ww.y, o1.z * rs * ww.z, o1.w * rs * ww.w);
            y32_4[d4_1] = yv;
            sh_x4[d4_1] = yv;
        }
        __syncthreads();
        const int nsub = C >> 5;
        MailQx32* sh_m = (MailQx32*) sh_qx;
        const float* sh_x = (const float*) sh_x4;
        if (tid < nsub) sh_m[tid] = mail_pack_f32_32(sh_x + (size_t) tid * 32);
        __syncthreads();
        const int n4 = nsub * 3;
        uint4* qx_dst4 = (uint4*) qx_dst;
        uint4* slot_qx4 = (uint4*) slot_qx;
        for (int i = tid; i < n4; i += 576) {
            const uint4 v4 = sh_qx[i];
            qx_dst4[i] = v4;
            slot_qx4[i] = v4;
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(ready_gen_p, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(ready_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != g) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        if (lane == 0)
            (void) __hip_atomic_load(ready_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const int C4 = C >> 2;
        const float4* x4_g = (const float4*) out_xq;
        if (tid < C4) sh_x4[tid] = x4_g[tid];
        if (tid + 576 < C4) sh_x4[tid + 576] = x4_g[tid + 576];
        __syncthreads();
    }

    const int n8 = C >> 3;
    const int g = tid >> 7;
    const int stid = tid & 127;
    const int swarp = stid >> 5;
    for (int base = blockIdx.x * 4; base < E; base += gridDim.x * 4) {
        const int row = base + g;
        if (tid < 512 && row < E) {
            const uint4* w8 = (const uint4*) (W + (size_t) row * C);
            float a = 0.0f;
            for (int i = stid; i < n8; i += 128) {
                const uint4 wv = __ldg(w8 + i);
                const float4 xa = sh_x4[i * 2];
                const float4 xb = sh_x4[i * 2 + 1];
                const float2 f0 = mail_u32_to_f2(wv.x), f1 = mail_u32_to_f2(wv.y);
                const float2 f2 = mail_u32_to_f2(wv.z), f3 = mail_u32_to_f2(wv.w);
                a = fmaf(f0.x, xa.x, a); a = fmaf(f0.y, xa.y, a);
                a = fmaf(f1.x, xa.z, a); a = fmaf(f1.y, xa.w, a);
                a = fmaf(f2.x, xb.x, a); a = fmaf(f2.y, xb.y, a);
                a = fmaf(f3.x, xb.z, a); a = fmaf(f3.y, xb.w, a);
            }
            a = mail_wsum(a);
            if (lane == 0) ws[g][swarp] = a;
        }
        __syncthreads();
        if (tid < 512 && stid == 0 && row < E) {
            const float yv = (ws[g][0] + ws[g][1]) + (ws[g][2] + ws[g][3]);
            __hip_atomic_store(logits + row, yv, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
    }
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (uint32_t) gridDim.x) {
            *done_cnt = 0u;
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;

    __shared__ float sh_wmax[16];
    __shared__ int sh_widx[16];
    __shared__ float sh_sig[kOffMaxK + 1];
    __shared__ int sh_top[kOffMaxK];
    const int e = tid;
    const float lg = e < E ? __hip_atomic_load(logits + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.0f;
    const float sl = e < E ? 1.0f / (1.0f + expf(-lg)) : 0.0f;
    float v = e < E ? sl + __ldg(bias + e) : -INFINITY;
    for (int k = 0; k < K; ++k) {
        if (tid < 512) {
            float bv = v;
            int bi = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
            }
            if (lane == 0) sh_wmax[warp] = bv, sh_widx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = lane < 16 ? sh_wmax[lane] : -INFINITY;
            int gi = lane < 16 ? sh_widx[lane] : (1 << 30);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (ov > gv || (ov == gv && oi < gi)) gv = ov, gi = oi;
            }
            if (lane == 0) sh_top[k] = gi;
        }
        __syncthreads();
        if (e == sh_top[k]) v = -INFINITY;
    }
    if (tid == 0) {
        for (int i = 1; i < K; ++i) {
            const int key = sh_top[i];
            int j = i - 1;
            while (j >= 0 && sh_top[j] > key) sh_top[j + 1] = sh_top[j], --j;
            sh_top[j + 1] = key;
        }
    }
    __syncthreads();
    if (tid < K) {
        const int ek = sh_top[tid];
        const float lgk = __hip_atomic_load(logits + ek, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        sh_sig[tid] = 1.0f / (1.0f + expf(-lgk));
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sh_sig[k];
        sh_sig[K] = sum;
    }
    __syncthreads();
    if (tid < K) {
        const int ek = sh_top[tid];
        const float wk = sh_sig[tid] / (sh_sig[K] + 1e-20f) * scale;
        top[tid] = ek;
        w[tid] = wk;
        slot_aux[tid] = ek;
        ((float*) (slot_aux + K))[tid] = wk;
        blob[tid] = tab[ek];
        tok[tid] = 0;
        inv[tid] = tid;
        sg[tid] = sg_t ? sg_t[ek] : 1.0f;
        su[tid] = su_t ? su_t[ek] : 1.0f;
        wt[tid] = wk * (sd_t ? sd_t[ek] : 1.0f);
        if (heat) atomicAdd(heat + heat_off + ek, 1u);
    }
    hip_mail_signal_word(x_word, gen_d);
}

#endif

__global__ void __launch_bounds__(128)
hip_mail_combine_conv_sum_i32_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y,
                                     const int* __restrict__ inv, const float* __restrict__ wt,
                                     const int32_t* __restrict__ slot_rows, int K, int C, float* __restrict__ hist,
                                     const float* __restrict__ w, const float* __restrict__ res,
                                     float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, any_peer;
    if (threadIdx.x == 0) {
        int ln = 0, a = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[k];
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) a = 1;
            else { loc_s[ln] = s; loc_w[ln] = wt[k]; ++ln; }
        }
        loc_n = ln;
        any_peer = a;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int32_t ai = 0;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) ai += hip_f32_to_i32(loc_w[j] * y[(size_t) loc_s[j] * C + c]);
    if (any_peer) ai += slot_rows[c];
    const float a = (float) ai * kHipFixInv;
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    float b = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
    if (res) b += res[c];
    out[c] = b;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}

__global__ void __launch_bounds__(512)
hip_mail_pub_win_sum_i32_mt_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                   const int* __restrict__ row_g, int GM, const int* __restrict__ inv,
                                   const float* __restrict__ wt, const float* __restrict__ y, int T, int K, int C,
                                   int32_t* __restrict__ slot_rows) {
    __shared__ int tok_s[kOffMaxK];
    __shared__ float tok_w[kOffMaxK];
    __shared__ int tok_n;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        uint64_t msk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            const uint8_t* bp = blob[grp];
            if (!bp || (uintptr_t) bp == kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) msk |= (1ULL << s);
            }
        }
        int n = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (msk & (1ULL << s))) {
                tok_s[n] = s;
                tok_w[n] = wt[t * K + k];
                ++n;
            }
        }
        tok_n = n;
    }
    __syncthreads();
    const int n = tok_n;
    if (n > 0) {
        int32_t* dst = slot_rows + (size_t) t * C;
        if ((C & 3) == 0 && (((uintptr_t) y & 15u) == 0) && (((uintptr_t) dst & 15u) == 0)) {
            const int C4 = C >> 2;
            const float4* y4 = (const float4*) y;
            int4* d4 = (int4*) dst;
            for (int c4 = threadIdx.x; c4 < C4; c4 += blockDim.x) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int j = 0; j < n; ++j) {
                    const float wj = tok_w[j];
                    const float4 v = y4[(size_t) tok_s[j] * C4 + c4];
                    a0 += hip_f32_to_i32(wj * v.x);
                    a1 += hip_f32_to_i32(wj * v.y);
                    a2 += hip_f32_to_i32(wj * v.z);
                    a3 += hip_f32_to_i32(wj * v.w);
                }
                d4[c4] = make_int4(a0, a1, a2, a3);
            }
        } else {
            for (int c = threadIdx.x; c < C; c += blockDim.x) {
                int32_t a = 0;
                for (int j = 0; j < n; ++j) a += hip_f32_to_i32(tok_w[j] * y[(size_t) tok_s[j] * C + c]);
                dst[c] = a;
            }
        }
    }
}

__global__ void __launch_bounds__(128)
hip_mail_combine_win_sum_i32_vec_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                        const int* __restrict__ row_g, int GM, const float* __restrict__ y,
                                        const int* __restrict__ inv, const float* __restrict__ wt,
                                        const int32_t* __restrict__ slot_rows, int T, int K, int C,
                                        float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, has_peer;
    const int t = blockIdx.y;
    if (threadIdx.x == 0) {
        uint64_t pmsk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            if ((uintptr_t) blob[grp] != kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) pmsk |= (1ULL << s);
            }
        }
        int ln = 0, hp = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (pmsk & (1ULL << s))) {
                hp = 1;
            } else {
                loc_s[ln] = s;
                loc_w[ln] = wt[t * K + k];
                ++ln;
            }
        }
        loc_n = ln;
        has_peer = hp;
    }
    __syncthreads();
    const int C4 = C >> 2;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= C4) return;
    const int ln = loc_n;
    const int hp = has_peer;
    const float4* y4 = (const float4*) y;
    const int4* sr4 = (const int4*) (slot_rows + (size_t) t * C);
    float4* out4 = (float4*) (out + (size_t) t * C);
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int j = 0; j < ln; ++j) {
        const float wj = loc_w[j];
        const float4 v = y4[(size_t) loc_s[j] * C4 + c4];
        a0 += hip_f32_to_i32(wj * v.x);
        a1 += hip_f32_to_i32(wj * v.y);
        a2 += hip_f32_to_i32(wj * v.z);
        a3 += hip_f32_to_i32(wj * v.w);
    }
    if (hp) {
        using v4i32 = int __attribute__((ext_vector_type(4)));
        const v4i32 p = __builtin_nontemporal_load((const v4i32*) (sr4 + c4));
        a0 += p[0]; a1 += p[1]; a2 += p[2]; a3 += p[3];
    }
    out4[c4] = make_float4((float) a0 * kHipFixInv, (float) a1 * kHipFixInv,
                           (float) a2 * kHipFixInv, (float) a3 * kHipFixInv);
}

__global__ void __launch_bounds__(256)
hip_mail_combine_win_sum_i32_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                    const int* __restrict__ row_g, int GM, const float* __restrict__ y,
                                    const int* __restrict__ inv, const float* __restrict__ wt,
                                    const int32_t* __restrict__ slot_rows, int T, int K, int C,
                                    float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, has_peer;
    const int t = blockIdx.y;
    if (threadIdx.x == 0) {
        uint64_t pmsk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            if ((uintptr_t) blob[grp] != kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) pmsk |= (1ULL << s);
            }
        }
        int ln = 0, hp = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (pmsk & (1ULL << s))) {
                hp = 1;
            } else {
                loc_s[ln] = s;
                loc_w[ln] = wt[t * K + k];
                ++ln;
            }
        }
        loc_n = ln;
        has_peer = hp;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int32_t ai = 0;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) ai += hip_f32_to_i32(loc_w[j] * y[(size_t) loc_s[j] * C + c]);
    if (has_peer) ai += slot_rows[(size_t) t * C + c];
    out[(size_t) t * C + c] = (float) ai * kHipFixInv;
}

__global__ void __launch_bounds__(256)
moe_rows_combine_masked_i32_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                   const float* __restrict__ wtr, int K, int C, int32_t* __restrict__ out) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int32_t a = 0;
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {
        const int r = inv[t * K + k];
        if (r >= 0) a += hip_f32_to_i32(wtr[r] * y[(size_t) r * C + c]);
    }
    out[(size_t) t * C + c] = a;
}

__global__ void __launch_bounds__(256)
moe_rows_combine_masked_i32_vec_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                       const float* __restrict__ wtr, int K, int C, int32_t* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    int nr = 0;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[(size_t) t * K + k];
        if (v >= 0) r[nr++] = v;
    }
    int4* dst = (int4*) (out + (size_t) t * C);
    for (int c4 = threadIdx.x; c4 < (C >> 2); c4 += blockDim.x) {
        int4 a = make_int4(0, 0, 0, 0);
        for (int k = 0; k < nr; ++k) {
            const float w = wtr[r[k]];
            const float4 v = ((const float4*) (y + (size_t) r[k] * C))[c4];
            a.x += hip_f32_to_i32(w * v.x);
            a.y += hip_f32_to_i32(w * v.y);
            a.z += hip_f32_to_i32(w * v.z);
            a.w += hip_f32_to_i32(w * v.w);
        }
        dst[c4] = a;
    }
}

__global__ void __launch_bounds__(256)
moe_rows_combine_masked_f16_i32_kernel(const uint16_t* __restrict__ y16, const int* __restrict__ inv,
                                       const float* __restrict__ wtr, int K, int C, int32_t* __restrict__ out) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int32_t a = 0;
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {
        const int r = inv[t * K + k];
        if (r >= 0) a += hip_f32_to_i32(wtr[r] * __half2float(__ushort_as_half(y16[(size_t) r * C + c])));
    }
    out[(size_t) t * C + c] = a;
}

__global__ void __launch_bounds__(256)
moe_rows_combine_masked_f16_i32_vec_kernel(const uint16_t* __restrict__ y16, const int* __restrict__ inv,
                                           const float* __restrict__ wtr, int K, int C, int32_t* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    int nr = 0;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[(size_t) t * K + k];
        if (v >= 0) r[nr++] = v;
    }
    int4* dst = (int4*) (out + (size_t) t * C);
    for (int c4 = threadIdx.x; c4 < (C >> 2); c4 += blockDim.x) {
        int4 a = make_int4(0, 0, 0, 0);
        for (int k = 0; k < nr; ++k) {
            const float w = wtr[r[k]];
            const uint2 h4 = ((const uint2*) (y16 + (size_t) r[k] * C))[c4];
            a.x += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x & 0xffffu))));
            a.y += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x >> 16))));
            a.z += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y & 0xffffu))));
            a.w += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y >> 16))));
        }
        dst[c4] = a;
    }
}

template <bool AddOut>
__global__ void __launch_bounds__(256)
moe_rows_combine_masked_i32_range_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                         const float* __restrict__ wtr, int K, int C, int row_lo, int row_hi,
                                         int32_t* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    int nr = 0;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[(size_t) t * K + k];
        if (v >= row_lo && v < row_hi) r[nr++] = v;
    }
    if constexpr (AddOut) {
        if (nr == 0) return;
    }
    int4* dst = (int4*) (out + (size_t) t * C);
    for (int c4 = threadIdx.x; c4 < (C >> 2); c4 += blockDim.x) {
        int4 a = AddOut ? dst[c4] : make_int4(0, 0, 0, 0);
        for (int k = 0; k < nr; ++k) {
            const float w = wtr[r[k]];
            const float4 v = ((const float4*) (y + (size_t) (r[k] - row_lo) * C))[c4];
            a.x += hip_f32_to_i32(w * v.x);
            a.y += hip_f32_to_i32(w * v.y);
            a.z += hip_f32_to_i32(w * v.z);
            a.w += hip_f32_to_i32(w * v.w);
        }
        dst[c4] = a;
    }
}

template <bool AddOut>
__global__ void __launch_bounds__(256)
moe_rows_combine_masked_f16_i32_range_kernel(const uint16_t* __restrict__ y16, const int* __restrict__ inv,
                                             const float* __restrict__ wtr, int K, int C, int row_lo, int row_hi,
                                             int32_t* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    int nr = 0;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[(size_t) t * K + k];
        if (v >= row_lo && v < row_hi) r[nr++] = v;
    }
    if constexpr (AddOut) {
        if (nr == 0) return;
    }
    int4* dst = (int4*) (out + (size_t) t * C);
    for (int c4 = threadIdx.x; c4 < (C >> 2); c4 += blockDim.x) {
        int4 a = AddOut ? dst[c4] : make_int4(0, 0, 0, 0);
        for (int k = 0; k < nr; ++k) {
            const float w = wtr[r[k]];
            const uint2 h4 = ((const uint2*) (y16 + (size_t) (r[k] - row_lo) * C))[c4];
            a.x += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x & 0xffffu))));
            a.y += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x >> 16))));
            a.z += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y & 0xffffu))));
            a.w += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y >> 16))));
        }
        dst[c4] = a;
    }
}

__global__ void __launch_bounds__(256)
scatter_add_rows_i32_kernel(const float* __restrict__ y, const int* __restrict__ idx, const float* __restrict__ wr,
                            int C, int32_t* __restrict__ out, int ld) {
    const int row = blockIdx.x;
    const float w = wr[row];
    const float4* src = (const float4*) (y + (size_t) row * C);
    int4* dst = (int4*) (out + (size_t) idx[row] * ld);
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) {
        const float4 a = src[i];
        int4 b = dst[i];
        b.x += hip_f32_to_i32(w * a.x);
        b.y += hip_f32_to_i32(w * a.y);
        b.z += hip_f32_to_i32(w * a.z);
        b.w += hip_f32_to_i32(w * a.w);
        dst[i] = b;
    }
}

__global__ void __launch_bounds__(256)
scatter_add_rows_f16_i32_kernel(const uint16_t* __restrict__ y16, const int* __restrict__ idx,
                                const float* __restrict__ wr, int C, int32_t* __restrict__ out, int ld) {
    const int row = blockIdx.x;
    const float w = wr[row];
    const uint2* src = (const uint2*) (y16 + (size_t) row * C);
    int4* dst = (int4*) (out + (size_t) idx[row] * ld);
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) {
        const uint2 h4 = src[i];
        int4 b = dst[i];
        b.x += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x & 0xffffu))));
        b.y += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x >> 16))));
        b.z += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y & 0xffffu))));
        b.w += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y >> 16))));
        dst[i] = b;
    }
}

__global__ void __launch_bounds__(256)
add_i32_to_f32_scale_kernel(float* __restrict__ dst_and_i32, const int32_t* __restrict__ peer_i32, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t a = ((const int32_t*) dst_and_i32)[i] + peer_i32[i];
    dst_and_i32[i] = (float) a * kHipFixInv;
}

__global__ void __launch_bounds__(256)
add_i32_to_f32_scale_vec_kernel(float* __restrict__ dst_and_i32, const int32_t* __restrict__ peer_i32, size_t n4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int4 a = ((const int4*) dst_and_i32)[i];
    const int4 b = ((const int4*) peer_i32)[i];
    ((float4*) dst_and_i32)[i] = make_float4((float) (a.x + b.x) * kHipFixInv, (float) (a.y + b.y) * kHipFixInv,
                                             (float) (a.z + b.z) * kHipFixInv, (float) (a.w + b.w) * kHipFixInv);
}

static constexpr int32_t kHipI24Sentinel = -8388608;
static constexpr uint32_t kHipI24MaxOvf = 510u;

__device__ __forceinline__ uint32_t hip_i24_enc(int32_t v, uint32_t idx, uint32_t* ovf) {
    if (v >= -8388607 && v <= 8388607) return (uint32_t) v & 0xFFFFFFu;
    const uint32_t k = atomicAdd(ovf, 1u);
    if (k < kHipI24MaxOvf) {
        ovf[2u + 2u * k] = idx;
        ovf[3u + 2u * k] = (uint32_t) v;
    }
    return 0x800000u;
}

__device__ __forceinline__ int32_t hip_i24_fix(int32_t v, uint32_t idx, const uint32_t* ovf) {
    if (v != kHipI24Sentinel) return v;
    const uint32_t cnt = min(ovf[0], kHipI24MaxOvf);
    for (uint32_t k = 0; k < cnt; ++k) {
        if (ovf[2u + 2u * k] == idx) return (int32_t) ovf[3u + 2u * k];
    }
    return v;
}

template <bool F16>
__global__ void __launch_bounds__(256)
moe_rows_combine_masked_i24_vec_kernel(const void* __restrict__ y_in, const int* __restrict__ inv,
                                       const float* __restrict__ wtr, int T, int K, int C, uint8_t* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    int nr = 0;
    for (int k = 0; k < kk; ++k) {
        const int v = inv[(size_t) t * K + k];
        if (v >= 0) r[nr++] = v;
    }
    uint32_t* dst3 = (uint32_t*) (out + (size_t) t * C * 3);
    uint32_t* ovf = (uint32_t*) (out + (size_t) T * C * 3);
    const uint32_t row_base = (uint32_t) ((size_t) t * C);
    for (int c4 = threadIdx.x; c4 < (C >> 2); c4 += blockDim.x) {
        int4 a = make_int4(0, 0, 0, 0);
        for (int k = 0; k < nr; ++k) {
            const float w = wtr[r[k]];
            if constexpr (F16) {
                const uint2 h4 = ((const uint2*) ((const uint16_t*) y_in + (size_t) r[k] * C))[c4];
                a.x += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x & 0xffffu))));
                a.y += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.x >> 16))));
                a.z += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y & 0xffffu))));
                a.w += hip_f32_to_i32(w * __half2float(__ushort_as_half((uint16_t) (h4.y >> 16))));
            } else {
                const float4 v = ((const float4*) ((const float*) y_in + (size_t) r[k] * C))[c4];
                a.x += hip_f32_to_i32(w * v.x);
                a.y += hip_f32_to_i32(w * v.y);
                a.z += hip_f32_to_i32(w * v.z);
                a.w += hip_f32_to_i32(w * v.w);
            }
        }
        const uint32_t idx0 = row_base + (uint32_t) (c4 << 2);
        const uint32_t p0 = hip_i24_enc(a.x, idx0 + 0u, ovf);
        const uint32_t p1 = hip_i24_enc(a.y, idx0 + 1u, ovf);
        const uint32_t p2 = hip_i24_enc(a.z, idx0 + 2u, ovf);
        const uint32_t p3 = hip_i24_enc(a.w, idx0 + 3u, ovf);
        dst3[3 * c4 + 0] = p0 | (p1 << 24);
        dst3[3 * c4 + 1] = (p1 >> 8) | (p2 << 16);
        dst3[3 * c4 + 2] = (p2 >> 16) | (p3 << 8);
    }
}

__global__ void __launch_bounds__(256)
add_i24_to_f32_scale_vec_kernel(float* __restrict__ dst_and_i32, const uint8_t* __restrict__ peer_i24, size_t n4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint32_t* src3 = (const uint32_t*) peer_i24;
    const uint32_t u0 = src3[3 * i + 0];
    const uint32_t u1 = src3[3 * i + 1];
    const uint32_t u2 = src3[3 * i + 2];
    int32_t b0 = ((int32_t) (u0 << 8)) >> 8;
    int32_t b1 = ((int32_t) (((u0 >> 24) | (u1 << 8)) << 8)) >> 8;
    int32_t b2 = ((int32_t) (((u1 >> 16) | (u2 << 16)) << 8)) >> 8;
    int32_t b3 = ((int32_t) u2) >> 8;
    if (b0 == kHipI24Sentinel || b1 == kHipI24Sentinel || b2 == kHipI24Sentinel || b3 == kHipI24Sentinel) {
        const uint32_t* ovf = (const uint32_t*) (peer_i24 + n4 * 12);
        const uint32_t idx0 = (uint32_t) (i << 2);
        b0 = hip_i24_fix(b0, idx0 + 0u, ovf);
        b1 = hip_i24_fix(b1, idx0 + 1u, ovf);
        b2 = hip_i24_fix(b2, idx0 + 2u, ovf);
        b3 = hip_i24_fix(b3, idx0 + 3u, ovf);
    }
    const int4 a = ((const int4*) dst_and_i32)[i];
    ((float4*) dst_and_i32)[i] = make_float4((float) (a.x + b0) * kHipFixInv, (float) (a.y + b1) * kHipFixInv,
                                             (float) (a.z + b2) * kHipFixInv, (float) (a.w + b3) * kHipFixInv);
}

__device__ __forceinline__ void copy_f32_to_q8_grid(float* __restrict__ src, uint8_t* __restrict__ dst_q8, int n,
                                                    bool round_src) {
    const int n_blk = n >> 5;
    int8_t* q = (int8_t*) dst_q8;
    uint16_t* d = (uint16_t*) (dst_q8 + n);
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);
    const int lane = threadIdx.x & 31;
    for (int blk = warp; blk < n_blk; blk += n_warps) {
        const int idx = blk * 32 + lane;
        const float v = src[idx];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = am > 0.0f ? am / 127.0f : 0.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const int8_t qi = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv)));
        const uint16_t ds = __half_as_ushort(__float2half_rn(sc));
        q[idx] = qi;
        if (lane == 0) d[blk] = ds;
        if (round_src) src[idx] = __half2float(__ushort_as_half(ds)) * (float) qi;
    }
}

__device__ __forceinline__ void copy_q8_to_f32_grid(const uint8_t* __restrict__ src_q8, float* __restrict__ dst, int n) {
    const int n_blk = n >> 5;
    const int8_t* q = (const int8_t*) src_q8;
    const uint16_t* d = (const uint16_t*) (src_q8 + n);
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);
    const int lane = threadIdx.x & 31;
    for (int blk = warp; blk < n_blk; blk += n_warps) {
        const float sc = __half2float(__ushort_as_half(d[blk]));
        dst[blk * 32 + lane] = sc * (float) q[blk * 32 + lane];
    }
}

__global__ void __launch_bounds__(256)
hip_mail_send_q8_copy_kernel(float* __restrict__ x, const float* __restrict__ aux, int n_x, int n_aux,
                             uint8_t* __restrict__ slot_xq8, float* __restrict__ slot_aux, int round_x) {
    copy_f32_to_q8_grid(x, slot_xq8, n_x, round_x != 0);
    if (blockIdx.x == 0) copy_f32_blk(aux, slot_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_send_q8_kernel(float* __restrict__ x, const float* __restrict__ aux, int n_x, int n_aux,
                        uint8_t* __restrict__ slot_xq8, float* __restrict__ slot_aux, uint32_t* x_word,
                        const uint32_t* gen_d, int round_x) {
    copy_f32_to_q8_grid(x, slot_xq8, n_x, round_x != 0);
    copy_f32_blk(aux, slot_aux, n_aux);
    hip_mail_signal_word(x_word, gen_d);
}


__global__ void __launch_bounds__(256)
hip_mail_recv_q8_copy_kernel(const uint8_t* __restrict__ slot_xq8, const float* __restrict__ slot_aux, int n_x,
                             int n_aux, float* __restrict__ dst_x, float* __restrict__ dst_aux) {
    copy_q8_to_f32_grid(slot_xq8, dst_x, n_x);
    if (blockIdx.x == 0) copy_f32_blk(slot_aux, dst_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_recv_q8_kernel(const uint8_t* __restrict__ slot_xq8, const float* __restrict__ slot_aux,
                        const uint32_t* x_word, const uint32_t* gen_d, uint32_t* err_d, int n_x, int n_aux,
                        float* __restrict__ dst_x, float* __restrict__ dst_aux) {
    if (!hip_mail_wait_word(x_word, gen_d, err_d)) return;
    copy_q8_to_f32_grid(slot_xq8, dst_x, n_x);
    copy_f32_blk(slot_aux, dst_aux, n_aux);
}

__global__ void __launch_bounds__(256)
hip_mail_pub_tok_sum_q8_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ wt,
                               const float* __restrict__ y, int K, int C, uint8_t* __restrict__ slot_rowsq8,
                               uint32_t* y_word, const uint32_t* gen_d) {
    __shared__ int own_idx[kOffMaxK];
    __shared__ float own_wt[kOffMaxK];
    __shared__ int n_own;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int s = 0; s < K && s < kOffMaxK; ++s) {
            const uint8_t* bp = blob[s];
            if (bp && (uintptr_t) bp != kHipHeldElsewhere) {
                own_idx[n] = s;
                own_wt[n] = wt[s];
                ++n;
            }
        }
        n_own = n;
    }
    __syncthreads();
    const int n = n_own;
    if (n > 0) {
        const int n_blk = C >> 5;
        int8_t* q = (int8_t*) slot_rowsq8;
        uint16_t* d = (uint16_t*) (slot_rowsq8 + C);
        const int warp = threadIdx.x >> 5;
        const int n_warps = blockDim.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int blk = warp; blk < n_blk; blk += n_warps) {
            const int c = blk * 32 + lane;
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += own_wt[j] * y[(size_t) own_idx[j] * C + c];
            float am = fabsf(a);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am > 0.0f ? am / 127.0f : 0.0f;
            const float inv = am > 0.0f ? 127.0f / am : 0.0f;
            q[c] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, a * inv)));
            if (lane == 0) d[blk] = __half_as_ushort(__float2half_rn(sc));
        }
    }
    hip_mail_signal_word(y_word, gen_d);
}

__global__ void __launch_bounds__(128)
hip_mail_combine_conv_sum_q8_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ y,
                                    const int* __restrict__ inv, const float* __restrict__ wt,
                                    const uint8_t* __restrict__ slot_rowsq8, int K, int C, float* __restrict__ hist,
                                    const float* __restrict__ w, const float* __restrict__ res,
                                    float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, any_peer;
    if (threadIdx.x == 0) {
        int ln = 0, a = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[k];
            if ((uintptr_t) blob[s] == kHipHeldElsewhere) a = 1;
            else { loc_s[ln] = s; loc_w[ln] = wt[k]; ++ln; }
        }
        loc_n = ln;
        any_peer = a;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) a += loc_w[j] * y[(size_t) loc_s[j] * C + c];
    if (any_peer) {
        const int8_t* q = (const int8_t*) slot_rowsq8;
        const uint16_t* d = (const uint16_t*) (slot_rowsq8 + C);
        a += __half2float(__ushort_as_half(d[c >> 5])) * (float) q[c];
    }
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    float b = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
    if (res) b += res[c];
    out[c] = b;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}

__global__ void __launch_bounds__(256)
hip_mail_pub_win_sum_q8_mt_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                  const int* __restrict__ row_g, int GM, const int* __restrict__ inv,
                                  const float* __restrict__ wt, const float* __restrict__ y, int T, int K, int C,
                                  uint8_t* __restrict__ slot_rowsq8) {
    __shared__ int tok_s[kOffMaxK];
    __shared__ float tok_w[kOffMaxK];
    __shared__ int tok_n;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        uint64_t msk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            const uint8_t* bp = blob[grp];
            if (!bp || (uintptr_t) bp == kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) msk |= (1ULL << s);
            }
        }
        int n = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (msk & (1ULL << s))) {
                tok_s[n] = s;
                tok_w[n] = wt[t * K + k];
                ++n;
            }
        }
        tok_n = n;
    }
    __syncthreads();
    const int n = tok_n;
    if (n > 0) {
        const int n_blk_row = C >> 5;
        int8_t* q = (int8_t*) slot_rowsq8 + (size_t) t * C;
        uint16_t* d = (uint16_t*) (slot_rowsq8 + (size_t) T * C) + (size_t) t * n_blk_row;
        const int warp = threadIdx.x >> 5;
        const int n_warps = blockDim.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int blk = warp; blk < n_blk_row; blk += n_warps) {
            const int c = blk * 32 + lane;
            float a = 0.0f;
            for (int j = 0; j < n; ++j) a += tok_w[j] * y[(size_t) tok_s[j] * C + c];
            float am = fabsf(a);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am > 0.0f ? am / 127.0f : 0.0f;
            const float inv_sc = am > 0.0f ? 127.0f / am : 0.0f;
            q[c] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, a * inv_sc)));
            if (lane == 0) d[blk] = __half_as_ushort(__float2half_rn(sc));
        }
    }
}

__global__ void __launch_bounds__(256)
hip_mail_combine_win_sum_q8_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                   const int* __restrict__ row_g, int GM, const float* __restrict__ y,
                                   const int* __restrict__ inv, const float* __restrict__ wt,
                                   const uint8_t* __restrict__ slot_rowsq8, int T, int K, int C,
                                   float* __restrict__ out) {
    __shared__ int loc_s[kOffMaxK];
    __shared__ float loc_w[kOffMaxK];
    __shared__ int loc_n, has_peer;
    const int t = blockIdx.y;
    if (threadIdx.x == 0) {
        uint64_t pmsk = 0;
        const int G = T * K;
        for (int grp = 0; grp < G; ++grp) {
            const int n = n_g[grp];
            if (n <= 0) break;
            if ((uintptr_t) blob[grp] != kHipHeldElsewhere) continue;
            for (int m = 0; m < n; ++m) {
                const int s = row_g[grp * GM + m];
                if (s >= 0 && s < 64) pmsk |= (1ULL << s);
            }
        }
        int ln = 0, hp = 0;
        for (int k = 0; k < K && k < kOffMaxK; ++k) {
            const int s = inv[t * K + k];
            if (s >= 0 && s < 64 && (pmsk & (1ULL << s))) {
                hp = 1;
            } else {
                loc_s[ln] = s;
                loc_w[ln] = wt[t * K + k];
                ++ln;
            }
        }
        loc_n = ln;
        has_peer = hp;
    }
    __syncthreads();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    const int ln = loc_n;
    for (int j = 0; j < ln; ++j) a += loc_w[j] * y[(size_t) loc_s[j] * C + c];
    if (has_peer) {
        const size_t idx = (size_t) t * C + c;
        const int8_t* q = (const int8_t*) slot_rowsq8;
        const uint16_t* d = (const uint16_t*) (slot_rowsq8 + (size_t) T * C);
        a += __half2float(__ushort_as_half(d[idx >> 5])) * (float) q[idx];
    }
    out[(size_t) t * C + c] = a;
}

__global__ void __launch_bounds__(32)
hip_mail_stamp_kernel(uint64_t* dst) {
    if (threadIdx.x == 0) *dst = wall_clock64();
}

}  // namespace

void hip_mail_send_f16(float* x, const float* aux, int n_x, int n_aux, uint16_t* slot_x16, float* slot_aux,
                       uint32_t* x_word, const uint32_t* gen_d, bool round_x, cudaStream_t s) {
    if (n_x > 4608) {
        const unsigned nb = (unsigned) std::min(8, std::max(2, n_x / 4096));
        MAYA_LAUNCH(nb, 256, s, hip_mail_send_f16_copy_kernel)(x, aux, n_x, n_aux, slot_x16, slot_aux, round_x ? 1 : 0);
        MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(x_word, gen_d);
        return;
    }
    MAYA_LAUNCH(1, 256, s, hip_mail_send_f16_kernel)(x, aux, n_x, n_aux, slot_x16, slot_aux, x_word, gen_d,
                                                     round_x ? 1 : 0);
}

void hip_mail_recv_f16(const uint16_t* slot_x16, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                       uint32_t* err_d, int n_x, int n_aux, float* dst_x, float* dst_aux, cudaStream_t s) {
    if (n_x > 4608) {
        const unsigned nb = (unsigned) std::min(8, std::max(2, n_x / 4096));
        MAYA_LAUNCH(1, 32, s, hip_mail_wait_kernel)(x_word, gen_d, err_d);
        MAYA_LAUNCH(nb, 256, s, hip_mail_recv_f16_copy_kernel)(slot_x16, slot_aux, n_x, n_aux, dst_x, dst_aux);
        return;
    }
    MAYA_LAUNCH(1, 256, s, hip_mail_recv_f16_kernel)(slot_x16, slot_aux, x_word, gen_d, err_d, n_x, n_aux, dst_x,
                                                     dst_aux);
}

void hip_mail_pub_tok_sum_f16(const uint8_t* const* blob, const float* wt, const float* y, int K, int C,
                              uint16_t* slot_rows16, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_pub_tok_sum_f16_kernel)(blob, wt, y, K, C, slot_rows16, y_word, gen_d);
}

void hip_mail_combine_conv_sum_f16(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                   const uint16_t* slot_rows16, const uint32_t* y_word, const uint32_t* gen_d,
                                   uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                   float* out, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_tok_kernel)(blob, y_word, gen_d, err_d, K);
    MAYA_LAUNCH((unsigned) ((C + 127) / 128), 128, s, hip_mail_combine_conv_sum_f16_kernel)(
        blob, y, inv, wt, slot_rows16, K, C, hist, w, res, out);
}

void hip_mail_pub_win_sum_f16(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                              const float* wt, const float* y, int T, int K, int C, uint16_t* slot_rows16,
                              uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH((unsigned) T, 256, s, hip_mail_pub_win_sum_f16_mt_kernel)(blob, n_g, row_g, GM, inv, wt, y, T, K, C,
                                                                           slot_rows16);
    MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(y_word, gen_d);
}

void hip_mail_combine_win_sum_f16(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                                  const int* inv, const float* wt, const uint16_t* slot_rows16, const uint32_t* y_word,
                                  const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out,
                                  cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_win_kernel)(blob, n_g, T * K, y_word, gen_d, err_d);
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, s, hip_mail_combine_win_sum_f16_kernel)(
        blob, n_g, row_g, GM, y, inv, wt, slot_rows16, T, K, C, out);
}

void quant_f16_to_q8p(const uint16_t* x16, size_t n, uint8_t* out_q8p, cudaStream_t s) {
    if (n == 0) return;
    const size_t n_blk = n >> 5;
    int8_t* q = (int8_t*) out_q8p;
    uint16_t* d = (uint16_t*) (out_q8p + n);
    MAYA_LAUNCH((unsigned) ((n_blk + 7) / 8), 256, s, quant_f16_to_q8p_kernel)(x16, n_blk, q, d);
}

void dequant_q8p_to_f16(const uint8_t* q8p, size_t n, uint16_t* out_x16, cudaStream_t s) {
    if (n == 0) return;
    const size_t n_blk = n >> 5;
    const int8_t* q = (const int8_t*) q8p;
    const uint16_t* d = (const uint16_t*) (q8p + n);
    MAYA_LAUNCH((unsigned) ((n_blk + 7) / 8), 256, s, dequant_q8p_to_f16_kernel)(q, d, n_blk, out_x16);
}

void moe_rows_combine_masked_q8p(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                 uint8_t* out_q8p, cudaStream_t s) {
    if (T <= 0) return;
    const int n_blk_row = C >> 5;
    int8_t* q = (int8_t*) out_q8p;
    uint16_t* d = (uint16_t*) (out_q8p + (size_t) T * C);
    MAYA_LAUNCH(dim3((unsigned) ((n_blk_row + 7) / 8), (unsigned) T), 256, s, moe_rows_combine_masked_q8p_kernel)(
        y, inv, wtr, K, C, q, d);
}

void moe_rows_combine_masked_f16_q8p(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                     uint8_t* out_q8p, cudaStream_t s) {
    if (T <= 0) return;
    const int n_blk_row = C >> 5;
    int8_t* q = (int8_t*) out_q8p;
    uint16_t* d = (uint16_t*) (out_q8p + (size_t) T * C);
    MAYA_LAUNCH(dim3((unsigned) ((n_blk_row + 7) / 8), (unsigned) T), 256, s, moe_rows_combine_masked_f16_q8p_kernel)(
        y16, inv, wtr, K, C, q, d);
}

void add_q8p_to_f32(float* dst, const uint8_t* q8p, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n_blk = n >> 5;
    const int8_t* q = (const int8_t*) q8p;
    const uint16_t* d = (const uint16_t*) (q8p + n);
    MAYA_LAUNCH((unsigned) ((n_blk + 7) / 8), 256, s, add_q8p_to_f32_kernel)(dst, q, d, n_blk);
}

void hip_mail_pub_tok_sum_i32(const uint8_t* const* blob, const float* wt, const float* y, int K, int C,
                              int32_t* slot_rows, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH(1, 512, s, hip_mail_pub_tok_sum_i32_kernel)(blob, wt, y, K, C, slot_rows, y_word, gen_d);
}

void hip_mail_combine_conv_sum_i32(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                   const int32_t* slot_rows, const uint32_t* y_word, const uint32_t* gen_d,
                                   uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                   float* out, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_tok_kernel)(blob, y_word, gen_d, err_d, K);
    if ((C & 3) == 0 && (((uintptr_t) y & 15u) == 0) && (((uintptr_t) slot_rows & 15u) == 0) &&
        (((uintptr_t) hist & 15u) == 0) && (((uintptr_t) w & 15u) == 0) && (((uintptr_t) out & 15u) == 0) &&
        (!res || (((uintptr_t) res & 15u) == 0))) {
        MAYA_LAUNCH((unsigned) (((C >> 2) + 127) / 128), 128, s, hip_mail_combine_conv_sum_i32_vec_kernel)(
            blob, y, inv, wt, slot_rows, K, C, hist, w, res, out);
        return;
    }
    MAYA_LAUNCH((unsigned) ((C + 127) / 128), 128, s, hip_mail_combine_conv_sum_i32_kernel)(
        blob, y, inv, wt, slot_rows, K, C, hist, w, res, out);
}

void hip_mail_wait_combine_res_rms_i32(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                       const int32_t* slot_rows, const uint32_t* y_word, const uint32_t* gen_d,
                                       uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                       float* out, const ResStates& st, int n_prev, const float* q, int nq,
                                       float res_eps, float rms_eps, const RmsOuts& outs, cudaStream_t s,
                                       float* save_blk) {
#if !defined(MAYA_HIP_WAVE64)
    MAYA_LAUNCH(1, 576, s, hip_mail_wait_combine_res_rms_i32_kernel)(
        blob, y, inv, wt, slot_rows, y_word, gen_d, err_d, K, C, hist, w, res, out, st, n_prev, q, nq, res_eps,
        rms_eps, outs, save_blk);
#else
    hip_mail_combine_conv_sum_i32(blob, y, inv, wt, slot_rows, y_word, gen_d, err_d, K, C, hist, w, res, out, s);
    if (save_blk) cudaMemcpyAsync(save_blk, out, (size_t) C * 4, cudaMemcpyDeviceToDevice, s);
    ResStates st2 = st;
    st2.st[n_prev] = out;
    attn_res_rms_f16(st2, n_prev + 1, q, nq, 1, C, res_eps, rms_eps, outs, s);
#endif
}

void hip_mail_pub_win_sum_i32(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                              const float* wt, const float* y, int T, int K, int C, int32_t* slot_rows,
                              uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH((unsigned) T, 512, s, hip_mail_pub_win_sum_i32_mt_kernel)(blob, n_g, row_g, GM, inv, wt, y, T, K, C,
                                                                           slot_rows);
    MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(y_word, gen_d);
}

void hip_mail_combine_win_sum_i32(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                                  const int* inv, const float* wt, const int32_t* slot_rows, const uint32_t* y_word,
                                  const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out,
                                  cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_win_kernel)(blob, n_g, T * K, y_word, gen_d, err_d);
    if ((C & 3) == 0 && (((uintptr_t) y & 15u) == 0) && (((uintptr_t) slot_rows & 15u) == 0) &&
        (((uintptr_t) out & 15u) == 0)) {
        MAYA_LAUNCH(dim3((unsigned) (((C >> 2) + 127) / 128), (unsigned) T), 128, s,
                    hip_mail_combine_win_sum_i32_vec_kernel)(blob, n_g, row_g, GM, y, inv, wt, slot_rows, T, K, C, out);
        return;
    }
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, s, hip_mail_combine_win_sum_i32_kernel)(
        blob, n_g, row_g, GM, y, inv, wt, slot_rows, T, K, C, out);
}

void moe_rows_combine_masked_i32(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                 int32_t* out_i32, cudaStream_t s) {
    if (T <= 0) return;
    if ((C & 3) == 0 && (((uintptr_t) y & 15u) == 0) && (((uintptr_t) out_i32 & 15u) == 0)) {
        MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_i32_vec_kernel)(y, inv, wtr, K, C, out_i32);
        return;
    }
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, s, moe_rows_combine_masked_i32_kernel)(
        y, inv, wtr, K, C, out_i32);
}

void moe_rows_combine_masked_f16_i32(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                     int32_t* out_i32, cudaStream_t s) {
    if (T <= 0) return;
    if ((C & 3) == 0 && (((uintptr_t) y16 & 7u) == 0) && (((uintptr_t) out_i32 & 15u) == 0)) {
        MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_f16_i32_vec_kernel)(y16, inv, wtr, K, C, out_i32);
        return;
    }
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, s, moe_rows_combine_masked_f16_i32_kernel)(
        y16, inv, wtr, K, C, out_i32);
}

void moe_rows_combine_masked_i32_range(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                       int row_lo, int row_hi, bool add_out, int32_t* out_i32, cudaStream_t s) {
    if (T <= 0) return;
    if (add_out)
        MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_i32_range_kernel<true>)(
            y, inv, wtr, K, C, row_lo, row_hi, out_i32);
    else
        MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_i32_range_kernel<false>)(
            y, inv, wtr, K, C, row_lo, row_hi, out_i32);
}

void moe_rows_combine_masked_f16_i32_range(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                           int row_lo, int row_hi, bool add_out, int32_t* out_i32, cudaStream_t s) {
    if (T <= 0) return;
    if (add_out)
        MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_f16_i32_range_kernel<true>)(
            y16, inv, wtr, K, C, row_lo, row_hi, out_i32);
    else
        MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_f16_i32_range_kernel<false>)(
            y16, inv, wtr, K, C, row_lo, row_hi, out_i32);
}

void scatter_add_rows_i32(const float* y, const int* idx, const float* wr, int n_rows, int C, int32_t* out_i32, int ld,
                          cudaStream_t s) {
    if (n_rows <= 0) return;
    MAYA_LAUNCH((unsigned) n_rows, 256, s, scatter_add_rows_i32_kernel)(y, idx, wr, C, out_i32, ld);
}

void scatter_add_rows_f16_i32(const uint16_t* y16, const int* idx, const float* wr, int n_rows, int C,
                              int32_t* out_i32, int ld, cudaStream_t s) {
    if (n_rows <= 0) return;
    MAYA_LAUNCH((unsigned) n_rows, 256, s, scatter_add_rows_f16_i32_kernel)(y16, idx, wr, C, out_i32, ld);
}

void add_i32_to_f32_scale(float* dst_and_i32, const int32_t* peer_i32, size_t n, cudaStream_t s) {
    if (n == 0) return;
    if ((n & 3u) == 0 && (((uintptr_t) dst_and_i32 & 15u) == 0) && (((uintptr_t) peer_i32 & 15u) == 0)) {
        const size_t n4 = n >> 2;
        MAYA_LAUNCH((unsigned) ((n4 + 255) / 256), 256, s, add_i32_to_f32_scale_vec_kernel)(dst_and_i32, peer_i32, n4);
        return;
    }
    MAYA_LAUNCH((unsigned) ((n + 255) / 256), 256, s, add_i32_to_f32_scale_kernel)(dst_and_i32, peer_i32, n);
}

void moe_rows_combine_masked_f16_i24(const uint16_t* y16, const int* inv, const float* wtr, int T, int K, int C,
                                     uint8_t* out_i24, cudaStream_t s) {
    if (T <= 0) return;
    (void) cudaMemsetAsync(out_i24 + (size_t) T * C * 3, 0, 4, s);
    MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_i24_vec_kernel<true>)(y16, inv, wtr, T, K, C, out_i24);
}

void moe_rows_combine_masked_i24(const float* y, const int* inv, const float* wtr, int T, int K, int C,
                                 uint8_t* out_i24, cudaStream_t s) {
    if (T <= 0) return;
    (void) cudaMemsetAsync(out_i24 + (size_t) T * C * 3, 0, 4, s);
    MAYA_LAUNCH((unsigned) T, 256, s, moe_rows_combine_masked_i24_vec_kernel<false>)(y, inv, wtr, T, K, C, out_i24);
}

void add_i24_to_f32_scale(float* dst_and_i32, const uint8_t* peer_i24, size_t n, cudaStream_t s) {
    if (n == 0) return;
    const size_t n4 = n >> 2;
    MAYA_LAUNCH((unsigned) ((n4 + 255) / 256), 256, s, add_i24_to_f32_scale_vec_kernel)(dst_and_i32, peer_i24, n4);
}

void hip_mail_send_q8(float* x, const float* aux, int n_x, int n_aux, uint8_t* slot_xq8, float* slot_aux,
                      uint32_t* x_word, const uint32_t* gen_d, bool round_x, cudaStream_t s) {
    if (n_x > 4608) {
        const unsigned nb = (unsigned) std::min(8, std::max(2, n_x / 4096));
        MAYA_LAUNCH(nb, 256, s, hip_mail_send_q8_copy_kernel)(x, aux, n_x, n_aux, slot_xq8, slot_aux, round_x ? 1 : 0);
        MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(x_word, gen_d);
        return;
    }
    MAYA_LAUNCH(1, 256, s, hip_mail_send_q8_kernel)(x, aux, n_x, n_aux, slot_xq8, slot_aux, x_word, gen_d,
                                                    round_x ? 1 : 0);
}

void hip_mail_recv_q8(const uint8_t* slot_xq8, const float* slot_aux, const uint32_t* x_word, const uint32_t* gen_d,
                      uint32_t* err_d, int n_x, int n_aux, float* dst_x, float* dst_aux, cudaStream_t s) {
    if (n_x > 4608) {
        const unsigned nb = (unsigned) std::min(8, std::max(2, n_x / 4096));
        MAYA_LAUNCH(1, 32, s, hip_mail_wait_kernel)(x_word, gen_d, err_d);
        MAYA_LAUNCH(nb, 256, s, hip_mail_recv_q8_copy_kernel)(slot_xq8, slot_aux, n_x, n_aux, dst_x, dst_aux);
        return;
    }
    MAYA_LAUNCH(1, 256, s, hip_mail_recv_q8_kernel)(slot_xq8, slot_aux, x_word, gen_d, err_d, n_x, n_aux, dst_x,
                                                    dst_aux);
}

void hip_mail_pub_tok_sum_q8(const uint8_t* const* blob, const float* wt, const float* y, int K, int C,
                             uint8_t* slot_rowsq8, uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH(1, 256, s, hip_mail_pub_tok_sum_q8_kernel)(blob, wt, y, K, C, slot_rowsq8, y_word, gen_d);
}

void hip_mail_combine_conv_sum_q8(const uint8_t* const* blob, const float* y, const int* inv, const float* wt,
                                  const uint8_t* slot_rowsq8, const uint32_t* y_word, const uint32_t* gen_d,
                                  uint32_t* err_d, int K, int C, float* hist, const float* w, const float* res,
                                  float* out, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_tok_kernel)(blob, y_word, gen_d, err_d, K);
    MAYA_LAUNCH((unsigned) ((C + 127) / 128), 128, s, hip_mail_combine_conv_sum_q8_kernel)(
        blob, y, inv, wt, slot_rowsq8, K, C, hist, w, res, out);
}

void hip_mail_pub_win_sum_q8(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const int* inv,
                             const float* wt, const float* y, int T, int K, int C, uint8_t* slot_rowsq8,
                             uint32_t* y_word, const uint32_t* gen_d, cudaStream_t s) {
    MAYA_LAUNCH((unsigned) T, 256, s, hip_mail_pub_win_sum_q8_mt_kernel)(blob, n_g, row_g, GM, inv, wt, y, T, K, C,
                                                                         slot_rowsq8);
    MAYA_LAUNCH(1, 32, s, hip_mail_signal_kernel)(y_word, gen_d);
}

void hip_mail_combine_win_sum_q8(const uint8_t* const* blob, const int* n_g, const int* row_g, int GM, const float* y,
                                 const int* inv, const float* wt, const uint8_t* slot_rowsq8, const uint32_t* y_word,
                                 const uint32_t* gen_d, uint32_t* err_d, int T, int K, int C, float* out,
                                 cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_wait_win_kernel)(blob, n_g, T * K, y_word, gen_d, err_d);
    MAYA_LAUNCH(dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, s, hip_mail_combine_win_sum_q8_kernel)(
        blob, n_g, row_g, GM, y, inv, wt, slot_rowsq8, T, K, C, out);
}

void hip_mail_stamp(uint64_t* dst, cudaStream_t s) {
    MAYA_LAUNCH(1, 32, s, hip_mail_stamp_kernel)(dst);
}

#if !defined(MAYA_HIP_WAVE64)
static uint32_t* g_hip_rs_cnt[16] = {};
static uint32_t* g_hip_rs_sync[16] = {};
static int g_hip_rs_wgp[16] = {};
static int g_hip_rs_maxb[16] = {};
static uint32_t* hip_rs_cnt_for(int vis) {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (!g_hip_rs_cnt[dev]) {
        if (cudaMalloc(&g_hip_rs_cnt[dev], 128 * sizeof(uint32_t)) == cudaSuccess)
            (void) cudaMemset(g_hip_rs_cnt[dev], 0, 128 * sizeof(uint32_t));
    }
    if (!g_hip_rs_sync[dev]) {
        if (cudaMalloc(&g_hip_rs_sync[dev], 128 * 2 * sizeof(uint32_t)) == cudaSuccess)
            (void) cudaMemset(g_hip_rs_sync[dev], 0, 128 * 2 * sizeof(uint32_t));
    }
    if (!g_hip_rs_wgp[dev]) {
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, dev) == cudaSuccess) g_hip_rs_wgp[dev] = std::max(1, dp.multiProcessorCount);
    }
    return g_hip_rs_cnt[dev] + (vis & 127);
}
#endif

void hip_mail_fuse_init() {
#if !defined(MAYA_HIP_WAVE64)
    (void) hip_rs_cnt_for(0);
#endif
}

bool hip_attn_res_rms_router_send_q(const ResStates& st, int n, const float* q, float res_eps, float rms_eps,
                                    const float* nw, const uint16_t* router16, float* out_xq, void* qx_dst,
                                    void* slot_qx, float* logits, const float* bias, int C, int E, int K, float scale,
                                    const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                                    int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                                    float* wt, uint32_t* heat, int heat_off, void* slot_aux, uint32_t* x_word,
                                    const uint32_t* gen_d, int vis, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    if (vis < 0 || vis >= 128 || E <= 0 || E > 512) return false;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    (void) hip_rs_cnt_for(vis);
    if (!g_hip_rs_sync[dev] || g_hip_rs_wgp[dev] <= 0) return false;
    int mb = g_hip_rs_maxb[dev];
    if (mb == 0) {
        int tmp = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&tmp, hip_attn_res_rms_router_send_q_kernel, 576, 0) !=
            hipSuccess)
            tmp = -1;
        g_hip_rs_maxb[dev] = tmp > 0 ? tmp : -1;
        mb = g_hip_rs_maxb[dev];
    }
    if (mb < 1) return false;
    const unsigned nblk = (unsigned) std::min(g_hip_rs_wgp[dev], (E + 3) / 4);
    MAYA_LAUNCH(nblk, 576, s, hip_attn_res_rms_router_send_q_kernel)(
        st, n, q, res_eps, rms_eps, nw, router16, out_xq, (MailQx32*) qx_dst, (MailQx32*) slot_qx, logits, bias, C, E,
        K, scale, tab, sg_t, su_t, sd_t, top, w, blob, tok, inv, sg, su, wt, heat, heat_off, (int*) slot_aux, x_word,
        gen_d, g_hip_rs_sync[dev] + vis * 2);
    return true;
#else
    (void) st; (void) n; (void) q; (void) res_eps; (void) rms_eps; (void) nw; (void) router16; (void) out_xq;
    (void) qx_dst; (void) slot_qx; (void) logits; (void) bias; (void) C; (void) E; (void) K; (void) scale;
    (void) tab; (void) sg_t; (void) su_t; (void) sd_t; (void) top; (void) w; (void) blob; (void) tok; (void) inv;
    (void) sg; (void) su; (void) wt; (void) heat; (void) heat_off; (void) slot_aux; (void) x_word; (void) gen_d;
    (void) vis; (void) s;
    return false;
#endif
}

void hip_attn_res_rms_mailq(const ResStates& st, int n, const float* q, float res_eps, float rms_eps, const float* nw,
                            int C, float* out_xq, void* qx_dst, void* slot_qx, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    MAYA_LAUNCH(1, 576, s, hip_attn_res_rms_mailq_kernel)(
        st, n, q, res_eps, rms_eps, nw, C, out_xq, (MailQx32*) qx_dst, (MailQx32*) slot_qx);
#else
    (void) st; (void) n; (void) q; (void) res_eps; (void) rms_eps; (void) nw;
    (void) C; (void) out_xq; (void) qx_dst; (void) slot_qx; (void) s;
#endif
}

void hip_router_send_route_q(const uint16_t* router16, const float* x, float* logits, const float* bias, int C, int E,
                             int K, float scale, const uint8_t* const* tab, const float* sg_t, const float* su_t,
                             const float* sd_t, int* top, float* w, const uint8_t** blob, int* tok, int* inv, float* sg,
                             float* su, float* wt, uint32_t* heat, int heat_off, void* slot_aux, uint32_t* x_word,
                             const uint32_t* gen_d, int vis, cudaStream_t s) {
#if !defined(MAYA_HIP_WAVE64)
    uint32_t* cnt = hip_rs_cnt_for(vis);
    MAYA_LAUNCH((unsigned) ((E + 3) / 4), 512, s, hip_router_send_route_q_kernel)(
        router16, x, logits, bias, C, E, K, scale, tab, sg_t, su_t, sd_t, top, w, blob, tok, inv, sg, su, wt, heat,
        heat_off, (int*) slot_aux, x_word, gen_d, cnt);
#else
    (void) router16; (void) x; (void) logits; (void) bias; (void) C; (void) E; (void) K; (void) scale;
    (void) tab; (void) sg_t; (void) su_t; (void) sd_t; (void) top; (void) w; (void) blob; (void) tok;
    (void) inv; (void) sg; (void) su; (void) wt; (void) heat; (void) heat_off; (void) slot_aux;
    (void) x_word; (void) gen_d; (void) vis; (void) s;
#endif
}
#endif

}  // namespace ik2::k
