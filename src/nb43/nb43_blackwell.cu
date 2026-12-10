// src/nb43/nb43_blackwell.cu - Blackwell (sm_120a) optimized GEMV, aligned Q6_K, MMA, and FP16 Tensor Core GEMM.
#include "nb43_blackwell.cuh"

#if !defined(MAYA_USE_HIP)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace maya::nb43::bw {
namespace {

struct BlkQ8_0 {
    __half d;
    int8_t qs[32];
};
struct BlkQ8_1 {
    __half2 ds;
    int8_t  qs[32];
};
struct BlkQ4_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlkQ5_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct BlkQ6_K_Raw {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    __half  d;
};
static_assert(sizeof(BlkQ8_1) == 36 && sizeof(BlkQ4_K) == 144 &&
              sizeof(BlkQ5_K) == 176 && sizeof(BlkQ6_K_Raw) == 210, "block sizes");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- Load-time Q6_K repack (210B -> 224B 16-byte aligned)
__global__ void __launch_bounds__(256) repack_q6k_kernel(
    const BlkQ6_K_Raw* __restrict__ src, BlkQ6K_Fast* __restrict__ dst, int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src + b);
    uint8_t* d = reinterpret_cast<uint8_t*>(dst + b);
#pragma unroll
    for (int i = lane; i < 210; i += 32) d[i] = s[i];
    if (lane < 14) d[210 + lane] = 0;
}

// ---------------------------------------------------------------- Fast B=1 Coalesced Streaming GEMV
// 256 threads = 8 warps/block, 1 row/warp, ZERO shared memory, ZERO __syncthreads().
// Each warp issues 100% contiguous 128-byte __ldcs streaming loads for weights and L1-cached __ldg loads for xq.
struct BwBatch {
    BwJob j[3];
    int blk_end[3];
    int n;
};

__global__ void __launch_bounds__(256) bw_gemv_q4k_kernel(const BwBatch b, const BlkQ8_1* __restrict__ xq) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * 8 + (threadIdx.x >> 5);
    if (row >= J.n_out) return;

    const int lane = threadIdx.x & 31;
    const int nb = J.n_in >> 8;
    const int p = lane >> 3;           // 0..3
    const int l7 = lane & 7;           // 0..7
    const int off = l7 << 2;           // 0,4,...,28
    const int is0 = 2 * p;
    const int is1 = 2 * p + 1;

    const BlkQ4_K* wr = reinterpret_cast<const BlkQ4_K*>(J.w) + (size_t) row * nb;
    float acc = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const BlkQ4_K* blk = wr + kb;
        const int q = __ldg(reinterpret_cast<const int*>(blk->qs) + lane);
        const float2 dm = __half22float2(blk->dm);
        int sc0, mn0, sc1, mn1;
        if (is0 < 4) {
            sc0 = (int) (blk->scales[is0] & 63u);
            mn0 = (int) (blk->scales[is0 + 4] & 63u);
            sc1 = (int) (blk->scales[is1] & 63u);
            mn1 = (int) (blk->scales[is1 + 4] & 63u);
        } else {
            sc0 = (int) ((blk->scales[is0 + 4] & 0xFu) | ((blk->scales[is0 - 4] >> 6) << 4));
            mn0 = (int) ((blk->scales[is0 + 4] >> 4)   | ((blk->scales[is0] >> 6) << 4));
            sc1 = (int) ((blk->scales[is1 + 4] & 0xFu) | ((blk->scales[is1 - 4] >> 6) << 4));
            mn1 = (int) ((blk->scales[is1 + 4] >> 4)   | ((blk->scales[is1] >> 6) << 4));
        }
        const BlkQ8_1* x0 = xq + kb * 8 + is0;
        const BlkQ8_1* x1 = xq + kb * 8 + is1;
        const int xv0 = __ldg(reinterpret_cast<const int*>(x0->qs + off));
        const int xv1 = __ldg(reinterpret_cast<const int*>(x1->qs + off));
        const float dx0 = __low2float(x0->ds);
        const float dx1 = __low2float(x1->ds);
        const int dot0 = __dp4a(q & 0x0f0f0f0f, xv0, 0);
        const int dot1 = __dp4a((q >> 4) & 0x0f0f0f0f, xv1, 0);
        const int sum0 = __dp4a(0x01010101, xv0, 0);
        const int sum1 = __dp4a(0x01010101, xv1, 0);
        acc += dm.x * (dx0 * (float) (sc0 * dot0) + dx1 * (float) (sc1 * dot1))
             - dm.y * (dx0 * (float) (mn0 * sum0) + dx1 * (float) (mn1 * sum1));
    }
    const float s = warp_sum(acc);
    if (lane == 0) J.y[row] = s;
}

__global__ void __launch_bounds__(256) bw_gemv_q5k_kernel(const BwBatch b, const BlkQ8_1* __restrict__ xq) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * 8 + (threadIdx.x >> 5);
    if (row >= J.n_out) return;

    const int lane = threadIdx.x & 31;
    const int nb = J.n_in >> 8;
    const int p = lane >> 3;
    const int l7 = lane & 7;
    const int off = l7 << 2;
    const int is0 = 2 * p;
    const int is1 = 2 * p + 1;

    const BlkQ5_K* wr = reinterpret_cast<const BlkQ5_K*>(J.w) + (size_t) row * nb;
    float acc = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const BlkQ5_K* blk = wr + kb;
        const int q = __ldg(reinterpret_cast<const int*>(blk->qs) + lane);
        const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(blk->qh) + l7);
        const float2 dm = __half22float2(blk->dm);
        int sc0, mn0, sc1, mn1;
        if (is0 < 4) {
            sc0 = (int) (blk->scales[is0] & 63u);
            mn0 = (int) (blk->scales[is0 + 4] & 63u);
            sc1 = (int) (blk->scales[is1] & 63u);
            mn1 = (int) (blk->scales[is1 + 4] & 63u);
        } else {
            sc0 = (int) ((blk->scales[is0 + 4] & 0xFu) | ((blk->scales[is0 - 4] >> 6) << 4));
            mn0 = (int) ((blk->scales[is0 + 4] >> 4)   | ((blk->scales[is0] >> 6) << 4));
            sc1 = (int) ((blk->scales[is1 + 4] & 0xFu) | ((blk->scales[is1 - 4] >> 6) << 4));
            mn1 = (int) ((blk->scales[is1 + 4] >> 4)   | ((blk->scales[is1] >> 6) << 4));
        }
        const BlkQ8_1* x0 = xq + kb * 8 + is0;
        const BlkQ8_1* x1 = xq + kb * 8 + is1;
        const int xv0 = __ldg(reinterpret_cast<const int*>(x0->qs + off));
        const int xv1 = __ldg(reinterpret_cast<const int*>(x1->qs + off));
        const float dx0 = __low2float(x0->ds);
        const float dx1 = __low2float(x1->ds);
        const int w0 = (q & 0x0f0f0f0f)        | (int) (((qh >> is0) << 4) & 0x10101010u);
        const int w1 = ((q >> 4) & 0x0f0f0f0f) | (int) (((qh >> is1) << 4) & 0x10101010u);
        const int dot0 = __dp4a(w0, xv0, 0);
        const int dot1 = __dp4a(w1, xv1, 0);
        const int sum0 = __dp4a(0x01010101, xv0, 0);
        const int sum1 = __dp4a(0x01010101, xv1, 0);
        acc += dm.x * (dx0 * (float) (sc0 * dot0) + dx1 * (float) (sc1 * dot1))
             - dm.y * (dx0 * (float) (mn0 * sum0) + dx1 * (float) (mn1 * sum1));
    }
    const float s = warp_sum(acc);
    if (lane == 0) J.y[row] = s;
}

__global__ void __launch_bounds__(256) bw_gemv_q6k_fast_kernel(const BwBatch b, const BlkQ8_1* __restrict__ xq) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * 8 + (threadIdx.x >> 5);
    if (row >= J.n_out) return;

    const int lane = threadIdx.x & 31;
    const int nb = J.n_in >> 8;
    const int h = lane >> 4;
    const int sub = (lane >> 3) & 1;
    const int l7 = lane & 7;
    const int off = l7 << 2;
    const int is_h = l7 >> 2;
    const int q_idx0 = 4 * h + sub;
    const int q_idx1 = 4 * h + 2 + sub;
    const int sc_idx0 = 8 * h + 2 * sub + is_h;
    const int sc_idx1 = 8 * h + 2 * (2 + sub) + is_h;
    const int hsh0 = 2 * sub;
    const int hsh1 = 4 + 2 * sub;

    const BlkQ6K_Fast* wr = reinterpret_cast<const BlkQ6K_Fast*>(J.w) + (size_t) row * nb;
    float acc = 0.0f;

    for (int kb = 0; kb < nb; ++kb) {
        const BlkQ6K_Fast* blk = wr + kb;
        const uint32_t ql_w = __ldcs(reinterpret_cast<const uint32_t*>(blk->ql) + lane);
        const uint32_t qh_w = __ldcs(reinterpret_cast<const uint32_t*>(blk->qh + 32 * h) + l7);
        const float d = __half2float(blk->d);
        const int sc0 = (int) blk->scales[sc_idx0];
        const int sc1 = (int) blk->scales[sc_idx1];
        const BlkQ8_1* x0 = xq + kb * 8 + q_idx0;
        const BlkQ8_1* x1 = xq + kb * 8 + q_idx1;
        const int xv0 = __ldg(reinterpret_cast<const int*>(x0->qs + off));
        const int xv1 = __ldg(reinterpret_cast<const int*>(x1->qs + off));
        const float dx0 = __low2float(x0->ds);
        const float dx1 = __low2float(x1->ds);
        const int w0 = __vsubss4((int) ((ql_w & 0x0f0f0f0fu) | (((qh_w >> hsh0) << 4) & 0x30303030u)), 0x20202020);
        const int w1 = __vsubss4((int) (((ql_w >> 4) & 0x0f0f0f0fu) | (((qh_w >> hsh1) << 4) & 0x30303030u)), 0x20202020);
        const int dot0 = __dp4a(w0, xv0, 0);
        const int dot1 = __dp4a(w1, xv1, 0);
        acc += d * (dx0 * (float) (sc0 * dot0) + dx1 * (float) (sc1 * dot1));
    }
    const float s = warp_sum(acc);
    if (lane == 0) J.y[row] = s;
}

// ---------------------------------------------------------------- Balanced-Warp Blackwell sm_120a MMA (B = 5..8)
// NW=4 for n_in=3072 (nb=12 -> 3 iters/warp), NW=8 for n_in=6144 (nb=24 -> 3 iters/warp), NW=6 for n_in=10752 (nb=42 -> 7 iters/warp).
// Uses precomputed BlkQ8_1::ds.y for the Q4_K/Q5_K min term (eliminating 48 __dp4a/__shfl instructions per super-block!).

template<int NW>
__global__ void __launch_bounds__(NW * 32) bw_mma_q4k_kernel(
    const BwBatch b, const uint8_t* __restrict__ xq, int64_t xq_cstride, int ncol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    __shared__ float red[NW][16][9];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int nb = J.n_in >> 8;
    const BlkQ4_K* wa = reinterpret_cast<const BlkQ4_K*>(J.w) + (size_t) min(row0 + g, J.n_out - 1) * nb;
    const BlkQ4_K* wb = reinterpret_cast<const BlkQ4_K*>(J.w) + (size_t) min(row0 + g + 8, J.n_out - 1) * nb;
    const BlkQ8_1* xg  = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(g, ncol - 1) * xq_cstride);
    const BlkQ8_1* xs0 = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(2 * tig, ncol - 1) * xq_cstride);
    const BlkQ8_1* xs1 = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(2 * tig + 1, ncol - 1) * xq_cstride);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb = warp; kb < nb; kb += NW) {
        int2 qa[4], qb[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            qa[p] = __ldg(reinterpret_cast<const int2*>(wa[kb].qs + 32 * p + 8 * tig));
            qb[p] = __ldg(reinterpret_cast<const int2*>(wb[kb].qs + 32 * p + 8 * tig));
        }
        const float2 dma = __half22float2(wa[kb].dm), dmb = __half22float2(wb[kb].dm);
        const int* sa = reinterpret_cast<const int*>(wa[kb].scales);
        const int* sb = reinterpret_cast<const int*>(wb[kb].scales);
        const int a0s = sa[0], a1s = sa[1], a2s = sa[2], b0s = sb[0], b1s = sb[1], b2s = sb[2];
        const int sc_a[2] = {a0s & 0x3f3f3f3f, (a2s & 0x0f0f0f0f) | ((a0s >> 2) & 0x30303030)};
        const int mn_a[2] = {a1s & 0x3f3f3f3f, ((a2s >> 4) & 0x0f0f0f0f) | ((a1s >> 2) & 0x30303030)};
        const int sc_b[2] = {b0s & 0x3f3f3f3f, (b2s & 0x0f0f0f0f) | ((b0s >> 2) & 0x30303030)};
        const int mn_b[2] = {b1s & 0x3f3f3f3f, ((b2s >> 4) & 0x0f0f0f0f) | ((b1s >> 2) & 0x30303030)};

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = j >> 1, sh = 4 * (j & 1), by = 8 * (j & 3);
            const int a0 = (qa[p].x >> sh) & 0x0f0f0f0f, a2 = (qa[p].y >> sh) & 0x0f0f0f0f;
            const int a1 = (qb[p].x >> sh) & 0x0f0f0f0f, a3 = (qb[p].y >> sh) & 0x0f0f0f0f;
            const float fa = dma.x * (float) ((sc_a[j >> 2] >> by) & 0xff), ma = dma.y * (float) ((mn_a[j >> 2] >> by) & 0xff);
            const float fb = dmb.x * (float) ((sc_b[j >> 2] >> by) & 0xff), mb = dmb.y * (float) ((mn_b[j >> 2] >> by) & 0xff);
            const BlkQ8_1* xb = xg + kb * 8 + j;
            const int b0 = reinterpret_cast<const int*>(xb->qs)[2 * tig];
            const int b1 = reinterpret_cast<const int*>(xb->qs)[2 * tig + 1];
            int sq_g = __dp4a(0x01010101, b0, __dp4a(0x01010101, b1, 0));
            sq_g += __shfl_xor_sync(0xffffffffu, sq_g, 1);
            sq_g += __shfl_xor_sync(0xffffffffu, sq_g, 2);
            const float sq0 = (float) __shfl_sync(0xffffffffu, sq_g, (2 * tig) * 4);
            const float sq1 = (float) __shfl_sync(0xffffffffu, sq_g, (2 * tig + 1) * 4);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const float dx0 = __low2float(xs0[kb * 8 + j].ds);
            const float dx1 = __low2float(xs1[kb * 8 + j].ds);
            acc0 += dx0 * (fa * (float) c0 - ma * sq0);
            acc1 += dx1 * (fa * (float) c1 - ma * sq1);
            acc2 += dx0 * (fb * (float) c2 - mb * sq0);
            acc3 += dx1 * (fb * (float) c3 - mb * sq1);
        }
    }
    red[warp][g][2 * tig]         = acc0;
    red[warp][g][2 * tig + 1]     = acc1;
    red[warp][g + 8][2 * tig]     = acc2;
    red[warp][g + 8][2 * tig + 1] = acc3;
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int rr = i >> 3, cc = i & 7;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[w][rr][cc];
        J.y[(size_t) cc * J.n_out + row0 + rr] = v;
    }
#endif
}

template<int NW>
__global__ void __launch_bounds__(NW * 32) bw_mma_q5k_kernel(
    const BwBatch b, const uint8_t* __restrict__ xq, int64_t xq_cstride, int ncol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    __shared__ float red[NW][16][9];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int nb = J.n_in >> 8;
    const BlkQ5_K* wa = reinterpret_cast<const BlkQ5_K*>(J.w) + (size_t) min(row0 + g, J.n_out - 1) * nb;
    const BlkQ5_K* wb = reinterpret_cast<const BlkQ5_K*>(J.w) + (size_t) min(row0 + g + 8, J.n_out - 1) * nb;
    const BlkQ8_1* xg  = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(g, ncol - 1) * xq_cstride);
    const BlkQ8_1* xs0 = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(2 * tig, ncol - 1) * xq_cstride);
    const BlkQ8_1* xs1 = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(2 * tig + 1, ncol - 1) * xq_cstride);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb = warp; kb < nb; kb += NW) {
        uint2 qa[4], qb[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            qa[p] = __ldg(reinterpret_cast<const uint2*>(wa[kb].qs + 32 * p + 8 * tig));
            qb[p] = __ldg(reinterpret_cast<const uint2*>(wb[kb].qs + 32 * p + 8 * tig));
        }
        const uint2 qha = __ldg(reinterpret_cast<const uint2*>(wa[kb].qh + 8 * tig));
        const uint2 qhb = __ldg(reinterpret_cast<const uint2*>(wb[kb].qh + 8 * tig));
        const float2 dma = __half22float2(wa[kb].dm), dmb = __half22float2(wb[kb].dm);
        const int* sa = reinterpret_cast<const int*>(wa[kb].scales);
        const int* sb = reinterpret_cast<const int*>(wb[kb].scales);
        const int a0s = sa[0], a1s = sa[1], a2s = sa[2], b0s = sb[0], b1s = sb[1], b2s = sb[2];
        const int sc_a[2] = {a0s & 0x3f3f3f3f, (a2s & 0x0f0f0f0f) | ((a0s >> 2) & 0x30303030)};
        const int mn_a[2] = {a1s & 0x3f3f3f3f, ((a2s >> 4) & 0x0f0f0f0f) | ((a1s >> 2) & 0x30303030)};
        const int sc_b[2] = {b0s & 0x3f3f3f3f, (b2s & 0x0f0f0f0f) | ((b0s >> 2) & 0x30303030)};
        const int mn_b[2] = {b1s & 0x3f3f3f3f, ((b2s >> 4) & 0x0f0f0f0f) | ((b1s >> 2) & 0x30303030)};

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = j >> 1, sh = 4 * (j & 1), by = 8 * (j & 3);
            const int a0 = (int) (((qa[p].x >> sh) & 0x0f0f0f0fu) | (((qha.x >> j) << 4) & 0x10101010u));
            const int a2 = (int) (((qa[p].y >> sh) & 0x0f0f0f0fu) | (((qha.y >> j) << 4) & 0x10101010u));
            const int a1 = (int) (((qb[p].x >> sh) & 0x0f0f0f0fu) | (((qhb.x >> j) << 4) & 0x10101010u));
            const int a3 = (int) (((qb[p].y >> sh) & 0x0f0f0f0fu) | (((qhb.y >> j) << 4) & 0x10101010u));
            const float fa = dma.x * (float) ((sc_a[j >> 2] >> by) & 0xff), ma = dma.y * (float) ((mn_a[j >> 2] >> by) & 0xff);
            const float fb = dmb.x * (float) ((sc_b[j >> 2] >> by) & 0xff), mb = dmb.y * (float) ((mn_b[j >> 2] >> by) & 0xff);
            const BlkQ8_1* xb = xg + kb * 8 + j;
            const int b0 = reinterpret_cast<const int*>(xb->qs)[2 * tig];
            const int b1 = reinterpret_cast<const int*>(xb->qs)[2 * tig + 1];
            int sq_g = __dp4a(0x01010101, b0, __dp4a(0x01010101, b1, 0));
            sq_g += __shfl_xor_sync(0xffffffffu, sq_g, 1);
            sq_g += __shfl_xor_sync(0xffffffffu, sq_g, 2);
            const float sq0 = (float) __shfl_sync(0xffffffffu, sq_g, (2 * tig) * 4);
            const float sq1 = (float) __shfl_sync(0xffffffffu, sq_g, (2 * tig + 1) * 4);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            const float dx0 = __low2float(xs0[kb * 8 + j].ds);
            const float dx1 = __low2float(xs1[kb * 8 + j].ds);
            acc0 += dx0 * (fa * (float) c0 - ma * sq0);
            acc1 += dx1 * (fa * (float) c1 - ma * sq1);
            acc2 += dx0 * (fb * (float) c2 - mb * sq0);
            acc3 += dx1 * (fb * (float) c3 - mb * sq1);
        }
    }
    red[warp][g][2 * tig]         = acc0;
    red[warp][g][2 * tig + 1]     = acc1;
    red[warp][g + 8][2 * tig]     = acc2;
    red[warp][g + 8][2 * tig + 1] = acc3;
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int rr = i >> 3, cc = i & 7;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[w][rr][cc];
        J.y[(size_t) cc * J.n_out + row0 + rr] = v;
    }
#endif
}

template<int NW>
__global__ void __launch_bounds__(NW * 32) bw_mma_q6k_fast_kernel(
    const BwBatch b, const uint8_t* __restrict__ xq, int64_t xq_cstride, int ncol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    __shared__ float red[NW][16][9];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int nb = J.n_in >> 8;
    const BlkQ6K_Fast* wa = reinterpret_cast<const BlkQ6K_Fast*>(J.w) + (size_t) min(row0 + g, J.n_out - 1) * nb;
    const BlkQ6K_Fast* wb = reinterpret_cast<const BlkQ6K_Fast*>(J.w) + (size_t) min(row0 + g + 8, J.n_out - 1) * nb;
    const BlkQ8_1* xg  = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(g, ncol - 1) * xq_cstride);
    const BlkQ8_1* xs0 = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(2 * tig, ncol - 1) * xq_cstride);
    const BlkQ8_1* xs1 = reinterpret_cast<const BlkQ8_1*>(xq + (int64_t) min(2 * tig + 1, ncol - 1) * xq_cstride);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb = warp; kb < nb; kb += NW) {
        const float da = __half2float(wa[kb].d), db = __half2float(wb[kb].d);
        const int4 sca_all = __ldcs(reinterpret_cast<const int4*>(wa[kb].scales));
        const int4 scb_all = __ldcs(reinterpret_cast<const int4*>(wb[kb].scales));
        const int8_t* sca_p = reinterpret_cast<const int8_t*>(&sca_all);
        const int8_t* scb_p = reinterpret_cast<const int8_t*>(&scb_all);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t* qla = reinterpret_cast<const uint32_t*>(wa[kb].ql + 64 * h);
            const uint32_t* qha = reinterpret_cast<const uint32_t*>(wa[kb].qh + 32 * h);
            const uint32_t* qlb = reinterpret_cast<const uint32_t*>(wb[kb].ql + 64 * h);
            const uint32_t* qhb = reinterpret_cast<const uint32_t*>(wb[kb].qh + 32 * h);
            const uint32_t la0 = __ldcs(qla + tig),      la1 = __ldcs(qla + 4 + tig);
            const uint32_t la2 = __ldcs(qla + 8 + tig),  la3 = __ldcs(qla + 12 + tig);
            const uint32_t ha0 = __ldcs(qha + tig),      ha1 = __ldcs(qha + 4 + tig);
            const uint32_t lb0 = __ldcs(qlb + tig),      lb1 = __ldcs(qlb + 4 + tig);
            const uint32_t lb2 = __ldcs(qlb + 8 + tig),  lb3 = __ldcs(qlb + 12 + tig);
            const uint32_t hb0 = __ldcs(qhb + tig),      hb1 = __ldcs(qhb + 4 + tig);
            const int8_t* sca = sca_p + 8 * h;
            const int8_t* scb = scb_p + 8 * h;
#pragma unroll
            for (int qt = 0; qt < 4; ++qt) {
                const int j = 4 * h + qt;
                const int nsh = qt >= 2 ? 4 : 0;
                const int hsh = 2 * qt;
                const uint32_t qla_lo = (qt & 1) ? la2 : la0, qla_hi = (qt & 1) ? la3 : la1;
                const uint32_t qlb_lo = (qt & 1) ? lb2 : lb0, qlb_hi = (qt & 1) ? lb3 : lb1;
                const int a0_lo = __vsubss4((int) (((qla_lo >> nsh) & 0x0f0f0f0fu) | (((ha0 >> hsh) << 4) & 0x30303030u)), 0x20202020);
                const int a1_lo = __vsubss4((int) (((qlb_lo >> nsh) & 0x0f0f0f0fu) | (((hb0 >> hsh) << 4) & 0x30303030u)), 0x20202020);
                const int a0_hi = __vsubss4((int) (((qla_hi >> nsh) & 0x0f0f0f0fu) | (((ha1 >> hsh) << 4) & 0x30303030u)), 0x20202020);
                const int a1_hi = __vsubss4((int) (((qlb_hi >> nsh) & 0x0f0f0f0fu) | (((hb1 >> hsh) << 4) & 0x30303030u)), 0x20202020);
                const float sa0 = da * (float) sca[2 * qt],     sa1 = da * (float) sca[2 * qt + 1];
                const float sb0 = db * (float) scb[2 * qt],     sb1 = db * (float) scb[2 * qt + 1];
                const BlkQ8_1* xb = xg + kb * 8 + j;
                const int b0 = reinterpret_cast<const int*>(xb->qs)[tig];
                const int b1 = reinterpret_cast<const int*>(xb->qs)[4 + tig];
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0_lo), "r"(a1_lo), "r"(b0));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+r"(e0), "+r"(e1), "+r"(e2), "+r"(e3) : "r"(a0_hi), "r"(a1_hi), "r"(b1));
                const float d0 = __low2float(xs0[kb * 8 + j].ds);
                const float d1 = __low2float(xs1[kb * 8 + j].ds);
                acc0 += d0 * (sa0 * (float) c0 + sa1 * (float) e0);
                acc1 += d1 * (sa0 * (float) c1 + sa1 * (float) e1);
                acc2 += d0 * (sb0 * (float) c2 + sb1 * (float) e2);
                acc3 += d1 * (sb0 * (float) c3 + sb1 * (float) e3);
            }
        }
    }
    red[warp][g][2 * tig]         = acc0;
    red[warp][g][2 * tig + 1]     = acc1;
    red[warp][g + 8][2 * tig]     = acc2;
    red[warp][g + 8][2 * tig + 1] = acc3;
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int rr = i >> 3, cc = i & 7;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[w][rr][cc];
        J.y[(size_t) cc * J.n_out + row0 + rr] = v;
    }
#endif
}

// Balanced-warp sm_80+/sm_120a Tensor Core MMA for raw GGUF BF16 weights (zero repack, 128-bit uint4 __ldcs loads).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with on-the-fly FP32->BF16 activation conversion.
template<int NW>
__global__ void __launch_bounds__(NW * 32) bw_mma_bf16_kernel(
    const BwBatch b, const float* __restrict__ xf, int ncol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    __shared__ float red[NW][16][9];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const BwJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int n_in = J.n_in;
    const int nb32 = n_in >> 5;
    const uint16_t* wa = reinterpret_cast<const uint16_t*>(J.w) + (size_t) min(row0 + g, J.n_out - 1) * n_in;
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(J.w) + (size_t) min(row0 + g + 8, J.n_out - 1) * n_in;
    const float* xg = xf + (size_t) min(g, ncol - 1) * n_in;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb = warp; kb < nb32; kb += NW) {
        const int k0 = kb * 32 + 8 * tig;
        const uint4 wa4 = __ldcs(reinterpret_cast<const uint4*>(wa + k0));
        const uint4 wb4 = __ldcs(reinterpret_cast<const uint4*>(wb + k0));
        const float4 x0 = *reinterpret_cast<const float4*>(xg + k0);
        const float4 x1 = *reinterpret_cast<const float4*>(xg + k0 + 4);
        const __nv_bfloat162 b0h = __floats2bfloat162_rn(x0.x, x0.y);
        const __nv_bfloat162 b1h = __floats2bfloat162_rn(x0.z, x0.w);
        const __nv_bfloat162 b2h = __floats2bfloat162_rn(x1.x, x1.y);
        const __nv_bfloat162 b3h = __floats2bfloat162_rn(x1.z, x1.w);
        const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&b0h);
        const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&b1h);
        const uint32_t xb2 = *reinterpret_cast<const uint32_t*>(&b2h);
        const uint32_t xb3 = *reinterpret_cast<const uint32_t*>(&b3h);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                     : "r"(wa4.x), "r"(wb4.x), "r"(wa4.y), "r"(wb4.y), "r"(xb0), "r"(xb1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                     : "r"(wa4.z), "r"(wb4.z), "r"(wa4.w), "r"(wb4.w), "r"(xb2), "r"(xb3));
    }
    red[warp][g][2 * tig]         = acc0;
    red[warp][g][2 * tig + 1]     = acc1;
    red[warp][g + 8][2 * tig]     = acc2;
    red[warp][g + 8][2 * tig + 1] = acc3;
    __syncthreads();
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const int rr = i >> 3, cc = i & 7;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[w][rr][cc];
        J.y[(size_t) cc * J.n_out + row0 + rr] = v;
    }
#endif
}

// ---------------------------------------------------------------- Fast BlkQ6K_Fast -> FP16 Dequant
__global__ void __launch_bounds__(128) dequant_q6k_fast_f16_kernel(
    const BlkQ6K_Fast* __restrict__ w, int64_t n_blocks, __half* __restrict__ dst) {
    const int64_t b = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int l = threadIdx.x & 31;
    const int is = l >> 4;
    const BlkQ6K_Fast* q = w + b;
    const float d = __half2float(q->d);
    __half* out = dst + b * 256;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = q->ql + 64 * h;
        const uint8_t* qh = q->qh + 32 * h;
        const int8_t* sc = q->scales + 8 * h;
        const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qh0 = qh[l];
        const int q0 = ((ql0 & 0xF) | (((qh0 >> 0) & 3) << 4)) - 32;
        const int q1 = ((ql1 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32;
        const int q2 = ((ql0 >> 4)  | (((qh0 >> 4) & 3) << 4)) - 32;
        const int q3 = ((ql1 >> 4)  | (((qh0 >> 6) & 3) << 4)) - 32;
        out[128 * h + 0  + l] = __float2half(d * (float) sc[is + 0] * (float) q0);
        out[128 * h + 32 + l] = __float2half(d * (float) sc[is + 2] * (float) q1);
        out[128 * h + 64 + l] = __float2half(d * (float) sc[is + 4] * (float) q2);
        out[128 * h + 96 + l] = __float2half(d * (float) sc[is + 6] * (float) q3);
    }
}

// ---------------------------------------------------------------- Native sm_80+/sm_120a Tensor Core FP16/BF16->FP32 GEMM
// 3-stage cp.async.cg pipeline with SINGLE __syncthreads() per K-tile + L2-friendly N-major grid swizzle
// (blockIdx.x = token tile, blockIdx.y = weight-row tile -> all token tiles share W_nk hot in RTX 5080's 48 MB L2!).
//   - BM=128, BN=64,  BK=32 (STAGES=3, 45 KB static smem -> 2 CTAs/SM): used for T < 128 or narrow N
//   - BM=128, BN=128, BK=32 (STAGES=3, 60 KB dyn smem -> 2x W_nk reuse, 32 MMAs/barrier): used for T >= 128
template<bool IS_BF16>
__global__ void __launch_bounds__(256) bw_gemm_128x64_kernel(
    const uint16_t* __restrict__ W_nk, const uint16_t* __restrict__ X_tk, float* __restrict__ Y_tn,
    int T, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    constexpr int BM = 128, BN = 64, BK = 32, STAGES = 3;
    constexpr int SA_LD = BK + 8;  // 40 b16 = 80B (16B aligned, bank-conflict-free)
    constexpr int SB_LD = BK + 8;

    __shared__ __align__(16) uint16_t sA[STAGES][BM * SA_LD];
    __shared__ __align__(16) uint16_t sB[STAGES][BN * SB_LD];

    // Swizzled grid: blockIdx.x = token tile (n0), blockIdx.y = output row tile (m0) -> W_nk stays hot in L2!
    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;  // 0, 32, 64, 96
    const int wn = (warp & 1) * 32;   // 0 or 32

    float acc[2][4][4];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 4; ++in)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[im][in][c] = 0.0f;

    const int row_l0 = tid >> 2;      // 0..63
    const int row_l1 = row_l0 + 64;   // 64..127
    const int col_l  = (tid & 3) * 8; // 0, 8, 16, 24

    auto issue_tile = [&](int stage, int k0) {
        uint32_t dst_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row_l0 * SA_LD + col_l]));
        uint32_t dst_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[stage][row_l1 * SA_LD + col_l]));
        if (m0 + row_l0 < N) {
            const void* src = W_nk + (size_t) (m0 + row_l0) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_a0), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&sA[stage][row_l0 * SA_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }
        if (m0 + row_l1 < N) {
            const void* src = W_nk + (size_t) (m0 + row_l1) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_a1), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&sA[stage][row_l1 * SA_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }

        uint32_t dst_b = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[stage][row_l0 * SB_LD + col_l]));
        if (n0 + row_l0 < T) {
            const void* src = X_tk + (size_t) (n0 + row_l0) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_b), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&sB[stage][row_l0 * SB_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int num_k = K / BK;
    issue_tile(0, 0);
    if (num_k > 1) issue_tile(1, BK);

    for (int ki = 0; ki < num_k; ++ki) {
        const int cur = ki % STAGES;
        if (ki + 1 < num_k) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();  // Single barrier per K-tile! Guarantees cur is ready AND (ki+2)%3 was consumed.

        if (ki + 2 < num_k) {
            issue_tile((ki + 2) % STAGES, (ki + 2) * BK);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            uint32_t a_frag[2][4];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ar = wm + im * 16 + (lane & 15);
                const int ac = koff + ((lane >> 4) << 3);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[cur][ar * SA_LD + ac]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                             : "r"(addr));
            }
            uint32_t b_frag[4][2];
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int br = wn + in * 8 + (lane & 7);
                const int bc = koff + (((lane >> 3) & 1) << 3);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[cur][br * SB_LD + bc]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b_frag[in][0]), "=r"(b_frag[in][1])
                             : "r"(addr));
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 4; ++in) {
                    if constexpr (IS_BF16) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[im][in][0]), "+f"(acc[im][in][1]), "+f"(acc[im][in][2]), "+f"(acc[im][in][3])
                            : "r"(a_frag[im][0]), "r"(a_frag[im][1]), "r"(a_frag[im][2]), "r"(a_frag[im][3]),
                              "r"(b_frag[in][0]), "r"(b_frag[in][1]));
                    } else {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[im][in][0]), "+f"(acc[im][in][1]), "+f"(acc[im][in][2]), "+f"(acc[im][in][3])
                            : "r"(a_frag[im][0]), "r"(a_frag[im][1]), "r"(a_frag[im][2]), "r"(a_frag[im][3]),
                              "r"(b_frag[in][0]), "r"(b_frag[in][1]));
                    }
                }
            }
        }
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = m0 + wm + im * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int t0 = n0 + wn + in * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) {
                if (r0 < N) Y_tn[(size_t) t0 * N + r0] = acc[im][in][0];
                if (r1 < N) Y_tn[(size_t) t0 * N + r1] = acc[im][in][2];
            }
            if (t1 < T) {
                if (r0 < N) Y_tn[(size_t) t1 * N + r0] = acc[im][in][1];
                if (r1 < N) Y_tn[(size_t) t1 * N + r1] = acc[im][in][3];
            }
        }
    }
#endif
}

// High-intensity 128x128x32 3-stage cp.async Tensor Core GEMM (60 KB dynamic smem, 1 barrier/K-tile, 64 MMAs/warp/K-tile!)
template<bool IS_BF16>
__global__ void __launch_bounds__(256) bw_gemm_128x128_kernel(
    const uint16_t* __restrict__ W_nk, const uint16_t* __restrict__ X_tk, float* __restrict__ Y_tn,
    int T, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    constexpr int BM = 128, BN = 128, BK = 32, STAGES = 3;
    constexpr int SA_LD = BK + 8;  // 40 b16 = 80B
    constexpr int SB_LD = BK + 8;
    constexpr int SA_SZ = BM * SA_LD;
    constexpr int SB_SZ = BN * SB_LD;

    extern __shared__ uint16_t smem[];
    uint16_t* sA = smem;
    uint16_t* sB = smem + STAGES * SA_SZ;

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;  // 0, 32, 64, 96 (4x2 warp layout: each warp computes 32x64!)
    const int wn = (warp & 1) * 64;   // 0 or 64

    float acc[2][8][4];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 8; ++in)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[im][in][c] = 0.0f;

    const int row_l0 = tid >> 2;      // 0..63
    const int row_l1 = row_l0 + 64;   // 64..127
    const int col_l  = (tid & 3) * 8; // 0, 8, 16, 24

    auto issue_tile = [&](int stage, int k0) {
        uint16_t* a_st = sA + stage * SA_SZ;
        uint16_t* b_st = sB + stage * SB_SZ;
        uint32_t dst_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&a_st[row_l0 * SA_LD + col_l]));
        uint32_t dst_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&a_st[row_l1 * SA_LD + col_l]));
        if (m0 + row_l0 < N) {
            const void* src = W_nk + (size_t) (m0 + row_l0) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_a0), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&a_st[row_l0 * SA_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }
        if (m0 + row_l1 < N) {
            const void* src = W_nk + (size_t) (m0 + row_l1) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_a1), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&a_st[row_l1 * SA_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }

        uint32_t dst_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&b_st[row_l0 * SB_LD + col_l]));
        uint32_t dst_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&b_st[row_l1 * SB_LD + col_l]));
        if (n0 + row_l0 < T) {
            const void* src = X_tk + (size_t) (n0 + row_l0) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_b0), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&b_st[row_l0 * SB_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }
        if (n0 + row_l1 < T) {
            const void* src = X_tk + (size_t) (n0 + row_l1) * K + k0 + col_l;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_b1), "l"(src));
        } else {
            *reinterpret_cast<uint4*>(&b_st[row_l1 * SB_LD + col_l]) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int num_k = K / BK;
    issue_tile(0, 0);
    if (num_k > 1) issue_tile(1, BK);

    for (int ki = 0; ki < num_k; ++ki) {
        const int cur = ki % STAGES;
        if (ki + 1 < num_k) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (ki + 2 < num_k) {
            issue_tile((ki + 2) % STAGES, (ki + 2) * BK);
        }

        const uint16_t* a_st = sA + cur * SA_SZ;
        const uint16_t* b_st = sB + cur * SB_SZ;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            uint32_t a_frag[2][4];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ar = wm + im * 16 + (lane & 15);
                const int ac = koff + ((lane >> 4) << 3);
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&a_st[ar * SA_LD + ac]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frag[im][0]), "=r"(a_frag[im][1]), "=r"(a_frag[im][2]), "=r"(a_frag[im][3])
                             : "r"(addr));
            }
            uint32_t b_frag[2][2];
            {
                const int br0 = wn + (lane & 7);
                const int bc0 = koff + (((lane >> 3) & 1) << 3);
                uint32_t addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&b_st[br0 * SB_LD + bc0]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b_frag[0][0]), "=r"(b_frag[0][1]) : "r"(addr0));
            }
#pragma unroll
            for (int in = 0; in < 8; ++in) {
                const int cur_b = in & 1;
                if (in + 1 < 8) {
                    const int br = wn + (in + 1) * 8 + (lane & 7);
                    const int bc = koff + (((lane >> 3) & 1) << 3);
                    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&b_st[br * SB_LD + bc]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b_frag[cur_b ^ 1][0]), "=r"(b_frag[cur_b ^ 1][1]) : "r"(addr));
                }
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    if constexpr (IS_BF16) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[im][in][0]), "+f"(acc[im][in][1]), "+f"(acc[im][in][2]), "+f"(acc[im][in][3])
                            : "r"(a_frag[im][0]), "r"(a_frag[im][1]), "r"(a_frag[im][2]), "r"(a_frag[im][3]),
                              "r"(b_frag[cur_b][0]), "r"(b_frag[cur_b][1]));
                    } else {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[im][in][0]), "+f"(acc[im][in][1]), "+f"(acc[im][in][2]), "+f"(acc[im][in][3])
                            : "r"(a_frag[im][0]), "r"(a_frag[im][1]), "r"(a_frag[im][2]), "r"(a_frag[im][3]),
                              "r"(b_frag[cur_b][0]), "r"(b_frag[cur_b][1]));
                    }
                }
            }
        }
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = m0 + wm + im * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            const int t0 = n0 + wn + in * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) {
                if (r0 < N) Y_tn[(size_t) t0 * N + r0] = acc[im][in][0];
                if (r1 < N) Y_tn[(size_t) t0 * N + r1] = acc[im][in][2];
            }
            if (t1 < T) {
                if (r0 < N) Y_tn[(size_t) t1 * N + r0] = acc[im][in][1];
                if (r1 < N) Y_tn[(size_t) t1 * N + r1] = acc[im][in][3];
            }
        }
    }
#endif
}

// ---------------------------------------------------------------- Native sm_80+/sm_120a Tensor Core FlashAttention-2 Prefill
// Causal GQA FlashAttention-2 for head_dim=128, G=6:
//   - Grid: dim3(n_kv, ceil(T / 16)), 192 threads = 6 warps (1 warp per GQA query head g=0..5).
//   - Each warp keeps its full 16x128 FP16 Q tile and 16x128 FP32 O accumulator in registers.
//   - Shared memory holds only 32x128 K and 32x128 V (17.4 KB total -> 96x KV reuse across 16 tokens x 6 GQA heads!).
//   - C-fragment of Q@K^T (m16n8k16) maps 1:1 with A-fragment of P@V -> zero shared-memory traffic for S/P!
template<int KV_MODE>
__global__ void __launch_bounds__(192, 2) bw_flash_attn_prefill_kernel(
    const float* __restrict__ Q, const void* __restrict__ kv_k, const void* __restrict__ kv_v,
    int T, int pos0, int n_head, int n_kv, float scale, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP)
    constexpr int Bc = 32;
    constexpr int D = 128;
    constexpr int S_LD = D + 8;  // 136 halves = 272 bytes (16B aligned, ldmatrix bank-conflict-free)
    constexpr float kNegInf = -3.402823466e+38f;

    __shared__ __align__(16) __half sK[Bc * S_LD];
    __shared__ __align__(16) __half sV[Bc * S_LD];

    const int kvh = blockIdx.x;
    const int tq0 = blockIdx.y * 16;
    const int warp = threadIdx.x >> 5;  // 0..5 (GQA head g)
    const int lane = threadIdx.x & 31;
    const int rg = lane >> 2;           // 0..7
    const int tig = lane & 3;           // 0..3
    const int h = kvh * 6 + warp;

    const int r0 = tq0 + rg;
    const int r1 = r0 + 8;
    const float* q_row0 = (r0 < T) ? (Q + ((size_t) r0 * n_head + h) * D) : nullptr;
    const float* q_row1 = (r1 < T) ? (Q + ((size_t) r1 * n_head + h) * D) : nullptr;

    uint32_t q_frag[8][4];
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        const int d0 = kc * 16 + 2 * tig;
        const int d1 = d0 + 8;
        const __half2 h0 = q_row0 ? __floats2half2_rn(q_row0[d0] * scale, q_row0[d0 + 1] * scale) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 h1 = q_row1 ? __floats2half2_rn(q_row1[d0] * scale, q_row1[d0 + 1] * scale) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 h2 = q_row0 ? __floats2half2_rn(q_row0[d1] * scale, q_row0[d1 + 1] * scale) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 h3 = q_row1 ? __floats2half2_rn(q_row1[d1] * scale, q_row1[d1 + 1] * scale) : __floats2half2_rn(0.0f, 0.0f);
        q_frag[kc][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_frag[kc][1] = *reinterpret_cast<const uint32_t*>(&h1);
        q_frag[kc][2] = *reinterpret_cast<const uint32_t*>(&h2);
        q_frag[kc][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }

    float O[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        O[dn][0] = 0.0f; O[dn][1] = 0.0f; O[dn][2] = 0.0f; O[dn][3] = 0.0f;
    }
    float m0 = kNegInf, l0 = 0.0f;
    float m1 = kNegInf, l1 = 0.0f;

    const int qpos0 = pos0 + r0;
    const int qpos1 = pos0 + r1;
    const int kv_end = pos0 + min(T, tq0 + 16);

    for (int kv0 = 0; kv0 < kv_end; kv0 += Bc) {
        // 1. Cooperative load of 32 x 128 K and V into shared memory
        if constexpr (KV_MODE == 0) {
            const __half* kk = reinterpret_cast<const __half*>(kv_k);
            const __half* vv = reinterpret_cast<const __half*>(kv_v);
            for (int idx = threadIdx.x; idx < 512; idx += 192) {
                const int r = idx >> 4;
                const int c = (idx & 15) << 3;
                const int kp = kv0 + r;
                if (kp < kv_end) {
                    const size_t off = ((size_t) kp * n_kv + kvh) * D + c;
                    *reinterpret_cast<uint4*>(&sK[r * S_LD + c]) = __ldg(reinterpret_cast<const uint4*>(kk + off));
                    *reinterpret_cast<uint4*>(&sV[r * S_LD + c]) = __ldg(reinterpret_cast<const uint4*>(vv + off));
                } else {
                    *reinterpret_cast<uint4*>(&sK[r * S_LD + c]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sV[r * S_LD + c]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            const BlkQ8_0* kk = reinterpret_cast<const BlkQ8_0*>(kv_k);
            const BlkQ8_0* vv = reinterpret_cast<const BlkQ8_0*>(kv_v);
            for (int bi = warp; bi < 128; bi += 6) {
                const int r = bi >> 2;
                const int blk_j = bi & 3;
                const int kp = kv0 + r;
                if (kp < kv_end) {
                    const size_t off = ((size_t) kp * n_kv + kvh) * 4 + blk_j;
                    const BlkQ8_0& kb = kk[off];
                    const BlkQ8_0& vb = vv[off];
                    sK[r * S_LD + blk_j * 32 + lane] = __float2half(__half2float(kb.d) * (float) kb.qs[lane]);
                    sV[r * S_LD + blk_j * 32 + lane] = __float2half(__half2float(vb.d) * (float) vb.qs[lane]);
                } else {
                    sK[r * S_LD + blk_j * 32 + lane] = __float2half(0.0f);
                    sV[r * S_LD + blk_j * 32 + lane] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 2. S[16 x 32] = Q_g[16 x 128] @ sK[32 x 128]^T via m16n8k16 Tensor Cores
        float S[4][4];
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            S[in][0] = 0.0f; S[in][1] = 0.0f; S[in][2] = 0.0f; S[in][3] = 0.0f;
        }
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16;
            const int kc_col = d0 + (((lane >> 3) & 1) << 3);
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int kr = in * 8 + (lane & 7);
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr * S_LD + kc_col]));
                uint32_t k0, k1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(k0), "=r"(k1) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(S[in][0]), "+f"(S[in][1]), "+f"(S[in][2]), "+f"(S[in][3])
                    : "r"(q_frag[kc][0]), "r"(q_frag[kc][1]), "r"(q_frag[kc][2]), "r"(q_frag[kc][3]),
                      "r"(k0), "r"(k1));
            }
        }

        // 3. Causal mask on boundary tiles + register-only online softmax + pack P into A-fragments
        if (kv0 + Bc > pos0 + tq0) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int kp0 = kv0 + in * 8 + 2 * tig;
                const int kp1 = kp0 + 1;
                if (kp0 > qpos0 || kp0 >= kv_end) S[in][0] = kNegInf;
                if (kp1 > qpos0 || kp1 >= kv_end) S[in][1] = kNegInf;
                if (kp0 > qpos1 || kp0 >= kv_end) S[in][2] = kNegInf;
                if (kp1 > qpos1 || kp1 >= kv_end) S[in][3] = kNegInf;
            }
        }

        float tm0 = fmaxf(fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1])),
                          fmaxf(fmaxf(S[2][0], S[2][1]), fmaxf(S[3][0], S[3][1])));
        float tm1 = fmaxf(fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3])),
                          fmaxf(fmaxf(S[2][2], S[2][3]), fmaxf(S[3][2], S[3][3])));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m0, tm0);
        const float mn1 = fmaxf(m1, tm1);
        const float corr0 = (m0 <= kNegInf) ? 0.0f : __expf(m0 - mn0);
        const float corr1 = (m1 <= kNegInf) ? 0.0f : __expf(m1 - mn1);

#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            O[dn][0] *= corr0; O[dn][1] *= corr0;
            O[dn][2] *= corr1; O[dn][3] *= corr1;
        }

        uint32_t p_frag[2][4];
        float tl0 = 0.0f, tl1 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int i0 = 2 * ks, i1 = 2 * ks + 1;
            const float p00 = (S[i0][0] <= kNegInf || mn0 <= kNegInf) ? 0.0f : __expf(S[i0][0] - mn0);
            const float p01 = (S[i0][1] <= kNegInf || mn0 <= kNegInf) ? 0.0f : __expf(S[i0][1] - mn0);
            const float p02 = (S[i0][2] <= kNegInf || mn1 <= kNegInf) ? 0.0f : __expf(S[i0][2] - mn1);
            const float p03 = (S[i0][3] <= kNegInf || mn1 <= kNegInf) ? 0.0f : __expf(S[i0][3] - mn1);
            const float p10 = (S[i1][0] <= kNegInf || mn0 <= kNegInf) ? 0.0f : __expf(S[i1][0] - mn0);
            const float p11 = (S[i1][1] <= kNegInf || mn0 <= kNegInf) ? 0.0f : __expf(S[i1][1] - mn0);
            const float p12 = (S[i1][2] <= kNegInf || mn1 <= kNegInf) ? 0.0f : __expf(S[i1][2] - mn1);
            const float p13 = (S[i1][3] <= kNegInf || mn1 <= kNegInf) ? 0.0f : __expf(S[i1][3] - mn1);
            tl0 += (p00 + p01) + (p10 + p11);
            tl1 += (p02 + p03) + (p12 + p13);
            const __half2 ha0 = __floats2half2_rn(p00, p01);
            const __half2 ha1 = __floats2half2_rn(p02, p03);
            const __half2 ha2 = __floats2half2_rn(p10, p11);
            const __half2 ha3 = __floats2half2_rn(p12, p13);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&ha0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&ha1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&ha2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&ha3);
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 = l0 * corr0 + tl0; m0 = mn0;
        l1 = l1 * corr1 + tl1; m1 = mn1;

        // 4. O[16 x 128] += P[16 x 32] @ sV[32 x 128] via ldmatrix.trans + m16n8k16 Tensor Cores
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + (lane & 15);
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[vr * S_LD + dn * 8]));
                uint32_t v0, v1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(v0), "=r"(v1) : "r"(addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(O[dn][0]), "+f"(O[dn][1]), "+f"(O[dn][2]), "+f"(O[dn][3])
                    : "r"(p_frag[ks][0]), "r"(p_frag[ks][1]), "r"(p_frag[ks][2]), "r"(p_frag[ks][3]),
                      "r"(v0), "r"(v1));
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: normalize by 1/l and store vectorized float2 pairs
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float* out0 = (r0 < T) ? (out + ((size_t) r0 * n_head + h) * D) : nullptr;
    float* out1 = (r1 < T) ? (out + ((size_t) r1 * n_head + h) * D) : nullptr;
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        const int c0 = dn * 8 + 2 * tig;
        if (out0) *reinterpret_cast<float2*>(out0 + c0) = make_float2(O[dn][0] * inv0, O[dn][1] * inv0);
        if (out1) *reinterpret_cast<float2*>(out1 + c0) = make_float2(O[dn][2] * inv1, O[dn][3] * inv1);
    }
#endif
}

}  // namespace

void launch_repack_q6k(const void* raw_q6k, BlkQ6K_Fast* fast_q6k, int64_t n_blocks, cudaStream_t s) {
    const int grid = (int) ((n_blocks + 7) / 8);
    repack_q6k_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const BlkQ6_K_Raw*>(raw_q6k), fast_q6k, n_blocks);
}

bool launch_gemv_b1(const BwJob* jobs, int n_jobs, const void* xq, cudaStream_t s) {
    if (n_jobs <= 0 || n_jobs > 3) return false;
    const int type = jobs[0].type;
    const int n_in = jobs[0].n_in;
    if ((type != 12 && type != 13 && type != kTypeQ6K_Fast) || (n_in % 256) != 0) return false;

    BwBatch b{};
    b.n = n_jobs;
    int acc = 0;
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].type != type || jobs[i].n_in != n_in) return false;
        b.j[i] = jobs[i];
        acc += (jobs[i].n_out + 7) / 8;
        b.blk_end[i] = acc;
    }
    const auto* xqp = reinterpret_cast<const BlkQ8_1*>(xq);
    if (type == 12)      bw_gemv_q4k_kernel<<<acc, 256, 0, s>>>(b, xqp);
    else if (type == 13) bw_gemv_q5k_kernel<<<acc, 256, 0, s>>>(b, xqp);
    else                 bw_gemv_q6k_fast_kernel<<<acc, 256, 0, s>>>(b, xqp);
    return true;
}

bool launch_mma_bn(const BwJob* jobs, int n_jobs, const void* xq, int64_t xq_cstride,
                   const float* xf, int B, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    (void) jobs; (void) n_jobs; (void) xq; (void) xq_cstride; (void) xf; (void) B; (void) s;
    return false;
#else
    if (n_jobs <= 0 || n_jobs > 3 || B < 5 || B > 8) return false;
    const int type = jobs[0].type;
    const int n_in = jobs[0].n_in;
    const bool is_bf16 = (type == 30);
    if (is_bf16) {
        if (xf == nullptr || (n_in % 128) != 0) return false;
    } else if ((type != 12 && type != 13 && type != kTypeQ6K_Fast) || xq == nullptr || (n_in % 256) != 0) {
        return false;
    }

    BwBatch b{};
    b.n = n_jobs;
    int acc = 0;
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].type != type || jobs[i].n_in != n_in) return false;
        b.j[i] = jobs[i];
        acc += (jobs[i].n_out + 15) / 16;
        b.blk_end[i] = acc;
    }

    if (is_bf16) {
        const int nb32 = n_in / 32;
        if ((nb32 % 8) == 0)      bw_mma_bf16_kernel<8><<<acc, 8 * 32, 0, s>>>(b, xf, B);
        else if ((nb32 % 6) == 0) bw_mma_bf16_kernel<6><<<acc, 6 * 32, 0, s>>>(b, xf, B);
        else                      bw_mma_bf16_kernel<4><<<acc, 4 * 32, 0, s>>>(b, xf, B);
        return true;
    }

    const auto* xqp = reinterpret_cast<const uint8_t*>(xq);
    const int nb = n_in / 256;
    // Per-type optimal warp count on RTX 5080 (measured by --bw-test):
    //   - Q6_K_Fast: NW=4 (highest SM occupancy with Q6_K register footprint; 635 GB/s = 1.37x vs glmf on 419 MB Head!)
    //   - Q4_K / Q5_K: largest exact divisor <= 8 (nb=24 -> NW=8, nb=12/42 -> NW=6 -> 658-688 GB/s = 1.51x-1.56x!)
    if (type == kTypeQ6K_Fast) {
        if ((nb % 4) == 0)      bw_mma_q6k_fast_kernel<4><<<acc, 4 * 32, 0, s>>>(b, xqp, xq_cstride, B);
        else if ((nb % 6) == 0) bw_mma_q6k_fast_kernel<6><<<acc, 6 * 32, 0, s>>>(b, xqp, xq_cstride, B);
        else                    bw_mma_q6k_fast_kernel<4><<<acc, 4 * 32, 0, s>>>(b, xqp, xq_cstride, B);
    } else if ((nb % 8) == 0) {
        if (type == 12)      bw_mma_q4k_kernel<8><<<acc, 8 * 32, 0, s>>>(b, xqp, xq_cstride, B);
        else                 bw_mma_q5k_kernel<8><<<acc, 8 * 32, 0, s>>>(b, xqp, xq_cstride, B);
    } else if ((nb % 6) == 0) {
        if (type == 12)      bw_mma_q4k_kernel<6><<<acc, 6 * 32, 0, s>>>(b, xqp, xq_cstride, B);
        else                 bw_mma_q5k_kernel<6><<<acc, 6 * 32, 0, s>>>(b, xqp, xq_cstride, B);
    } else {
        if (type == 12)      bw_mma_q4k_kernel<4><<<acc, 4 * 32, 0, s>>>(b, xqp, xq_cstride, B);
        else                 bw_mma_q5k_kernel<4><<<acc, 4 * 32, 0, s>>>(b, xqp, xq_cstride, B);
    }
    return true;
#endif
}

void launch_dequant_q6k_fast_f16(const BlkQ6K_Fast* w, int64_t n_blocks, __half* dst, cudaStream_t s) {
    dequant_q6k_fast_f16_kernel<<<(int) ((n_blocks + 3) / 4), 128, 0, s>>>(w, n_blocks, dst);
}

namespace {
template<bool IS_BF16>
bool launch_gemm_b16_f32_impl(const uint16_t* W_nk, const uint16_t* X_tk, float* Y_tn, int T, int N, int K, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    (void) W_nk; (void) X_tk; (void) Y_tn; (void) T; (void) N; (void) K; (void) s;
    return false;
#else
    if (T <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) return false;
    if (T >= 128 && N >= 2048) {
        constexpr size_t kSmem128 = 3u * (128u * 40u + 128u * 40u) * sizeof(uint16_t);  // 61,440 bytes
        static bool attr_ok = [] {
            return cudaFuncSetAttribute(bw_gemm_128x128_kernel<IS_BF16>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int) kSmem128) == cudaSuccess;
        }();
        if (attr_ok) {
            dim3 grid((T + 127) / 128, (N + 127) / 128);
            bw_gemm_128x128_kernel<IS_BF16><<<grid, 256, kSmem128, s>>>(W_nk, X_tk, Y_tn, T, N, K);
            return true;
        }
    }
    dim3 grid((T + 63) / 64, (N + 127) / 128);
    bw_gemm_128x64_kernel<IS_BF16><<<grid, 256, 0, s>>>(W_nk, X_tk, Y_tn, T, N, K);
    return true;
#endif
}
}  // namespace

bool launch_gemm_f16_f32(const __half* W_nk, const __half* X_tk, float* Y_tn, int T, int N, int K, cudaStream_t s) {
    return launch_gemm_b16_f32_impl<false>(reinterpret_cast<const uint16_t*>(W_nk),
                                           reinterpret_cast<const uint16_t*>(X_tk), Y_tn, T, N, K, s);
}

bool launch_gemm_bf16_f32(const uint16_t* W_nk, const uint16_t* X_tk, float* Y_tn, int T, int N, int K, cudaStream_t s) {
    return launch_gemm_b16_f32_impl<true>(W_nk, X_tk, Y_tn, T, N, K, s);
}

bool launch_flash_attn_prefill(const float* Q, const void* kv_k, const void* kv_v, int kv_mode,
                               int T, int pos0, int n_head, int n_kv, float scale,
                               float* out, cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    (void) Q; (void) kv_k; (void) kv_v; (void) kv_mode; (void) T; (void) pos0;
    (void) n_head; (void) n_kv; (void) scale; (void) out; (void) s;
    return false;
#else
    if (T <= 0 || n_kv <= 0 || n_head != n_kv * 6) return false;
    dim3 grid(n_kv, (T + 15) / 16);
    if (kv_mode == 0) {
        bw_flash_attn_prefill_kernel<0><<<grid, 192, 0, s>>>(Q, kv_k, kv_v, T, pos0, n_head, n_kv, scale, out);
    } else {
        bw_flash_attn_prefill_kernel<1><<<grid, 192, 0, s>>>(Q, kv_k, kv_v, T, pos0, n_head, n_kv, scale, out);
    }
    return true;
#endif
}

}  // namespace maya::nb43::bw
