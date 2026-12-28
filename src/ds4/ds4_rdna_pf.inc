// src/ds4/ds4_rdna_pf.inc - AMD (HIP) RDNA3/4 native WMMA prefill expert kernel for IQ3_XXS and IQ4_XS.
// Included inside namespace ds4::iq in src/ds4/ds4_iq.cu under #if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA.
// Replaces rocwmma set_tc_kernel for IQ3_XXS/IQ4_XS on gfx11/gfx12:
//  - 4 waves (128 threads), native wmma_f16 (16x16x16 FP16->FP32), zero rocwmma overhead, zero epilogue barriers.
//  - Loads each 256-value IQ3_XXS block once for all 4 BK=64 steps (grid in LDS); IQ4_XS loads header once per block.
//  - Tiles 64 rows (G=2, reusing Ws across 2x16-row groups per wave) or 32 rows (G=1) with small-tile wave sharing.
//  - Exact same dequantized FP16 values and SwiGLU activation as set_tc_kernel. DS4_IQ_RDNA_PF=0 disables.

#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA

namespace rdna_pf {

constexpr int kBK = 64;
constexpr int kLd = 72;   // 64 + 8 padding for bank-conflict-free LDS reads
constexpr int kBN = 128;  // 64 gate + 64 up (GU=true) or 128 down (GU=false)

#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 load_frag(const uint16_t* p) {
    maya::kernels::wmma_h16 v;
    const uint4* q = (const uint4*) p;
    const uint4 a = q[0], b = q[1];
    __builtin_memcpy(&v, &a, 16);
    __builtin_memcpy(((char*) &v) + 16, &b, 16);
    return v;
}
#endif

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ void load_iq3xxs_blk(const uint8_t* row, int kb, uint32_t (&bw)[25]) {
    const uint8_t* b = row + (size_t) kb * 98;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint4 v;
        __builtin_memcpy(&v, b + 16 * i, 16);
        bw[4 * i] = v.x;
        bw[4 * i + 1] = v.y;
        bw[4 * i + 2] = v.z;
        bw[4 * i + 3] = v.w;
    }
    uint16_t tail;
    __builtin_memcpy(&tail, b + 96, 2);
    bw[24] = (uint32_t) tail;
}

__device__ __forceinline__ void decode_iq3xxs_64(const uint32_t (&bw)[25], int s, uint16_t* dst,
                                                 const uint32_t* __restrict__ Gs) {
    const float d = __half2float(__ushort_as_half((uint16_t) bw[0])) * 0.25f;
    uint32_t out[32];
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const int ib = 2 * s + sb;
        const uint32_t w0 = (bw[2 * ib] >> 16) | (bw[2 * ib + 1] << 16);
        const uint32_t w1 = (bw[2 * ib + 1] >> 16) | (bw[2 * ib + 2] << 16);
        const uint32_t aux = (bw[16 + ib] >> 16) | (bw[17 + ib] << 16);
        const float dl = d * (float) (2 * (int) (aux >> 28) + 1);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w = p < 2 ? w0 : w1;
            const int sh = 16 * (p & 1);
            const uint32_t g1 = Gs[(w >> sh) & 255u];
            const uint32_t g2 = Gs[(w >> (sh + 8)) & 255u];
            const uint32_t v7 = (aux >> (7 * p)) & 127u;
            const uint32_t sg = v7 | ((__popc(v7) & 1u) << 7);
            auto val = [&](uint32_t g, int j, int bbit) __attribute__((always_inline)) -> float {
                const float x = dl * (float) ((g >> (8 * j)) & 255u);
                return ((sg >> bbit) & 1u) ? -x : x;
            };
            const int o = 16 * sb + 4 * p;
            out[o + 0] = pack_h2(val(g1, 0, 0), val(g1, 1, 1));
            out[o + 1] = pack_h2(val(g1, 2, 2), val(g1, 3, 3));
            out[o + 2] = pack_h2(val(g2, 0, 4), val(g2, 1, 5));
            out[o + 3] = pack_h2(val(g2, 2, 6), val(g2, 3, 7));
        }
    }
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int i = 0; i < 8; ++i) d4[i] = make_uint4(out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
}

__device__ __forceinline__ void decode_iq4xs_64(const uint8_t* blk, float d, uint32_t sh, uint32_t sl, int s,
                                                uint16_t* dst, const int8_t* __restrict__ kv) {
    uint32_t out[32];
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const int ib = 2 * s + sb;
        const int ls = (int) (((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float) (ls - 32);
        uint4 qv;
        __builtin_memcpy(&qv, blk + 8 + 16 * ib, 16);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const int o = 16 * sb;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = qw[i];
            out[o + 2 * i + 0] = pack_h2(dl * (float) kv[u & 15u], dl * (float) kv[(u >> 8) & 15u]);
            out[o + 2 * i + 1] = pack_h2(dl * (float) kv[(u >> 16) & 15u], dl * (float) kv[(u >> 24) & 15u]);
            out[o + 8 + 2 * i + 0] = pack_h2(dl * (float) kv[(u >> 4) & 15u], dl * (float) kv[(u >> 12) & 15u]);
            out[o + 8 + 2 * i + 1] = pack_h2(dl * (float) kv[(u >> 20) & 15u], dl * (float) kv[(u >> 28) & 15u]);
        }
    }
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int i = 0; i < 8; ++i) d4[i] = make_uint4(out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
}

__device__ __forceinline__ void decode_iq3xxs_32(const uint8_t* blk, float d, int ib, uint16_t* dst,
                                                 const uint32_t* __restrict__ Gs) {
    uint32_t w0, w1, aux;
    __builtin_memcpy(&w0, blk + 2 + 8 * ib, 4);
    __builtin_memcpy(&w1, blk + 6 + 8 * ib, 4);
    __builtin_memcpy(&aux, blk + 66 + 4 * ib, 4);
    const float dl = d * (float) (2 * (int) (aux >> 28) + 1);
    uint32_t out[16];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = p < 2 ? w0 : w1;
        const int sh = 16 * (p & 1);
        const uint32_t g1 = Gs[(w >> sh) & 255u];
        const uint32_t g2 = Gs[(w >> (sh + 8)) & 255u];
        const uint32_t v7 = (aux >> (7 * p)) & 127u;
        const uint32_t sg = v7 | ((__popc(v7) & 1u) << 7);
        auto val = [&](uint32_t g, int j, int bbit) __attribute__((always_inline)) -> float {
            const float x = dl * (float) ((g >> (8 * j)) & 255u);
            return ((sg >> bbit) & 1u) ? -x : x;
        };
        out[4 * p + 0] = pack_h2(val(g1, 0, 0), val(g1, 1, 1));
        out[4 * p + 1] = pack_h2(val(g1, 2, 2), val(g1, 3, 3));
        out[4 * p + 2] = pack_h2(val(g2, 0, 4), val(g2, 1, 5));
        out[4 * p + 3] = pack_h2(val(g2, 2, 6), val(g2, 3, 7));
    }
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int i = 0; i < 4; ++i) d4[i] = make_uint4(out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
}

__device__ __forceinline__ void decode_iq4xs_32(const uint8_t* blk, float d, uint32_t sh, uint32_t sl, int ib,
                                                uint16_t* dst, const int8_t* __restrict__ kv) {
    const int ls = (int) (((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4));
    const float dl = d * (float) (ls - 32);
    uint4 qv;
    __builtin_memcpy(&qv, blk + 8 + 16 * ib, 16);
    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    uint32_t out[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = qw[i];
        out[2 * i + 0] = pack_h2(dl * (float) kv[u & 15u], dl * (float) kv[(u >> 8) & 15u]);
        out[2 * i + 1] = pack_h2(dl * (float) kv[(u >> 16) & 15u], dl * (float) kv[(u >> 24) & 15u]);
        out[8 + 2 * i + 0] = pack_h2(dl * (float) kv[(u >> 4) & 15u], dl * (float) kv[(u >> 12) & 15u]);
        out[8 + 2 * i + 1] = pack_h2(dl * (float) kv[(u >> 20) & 15u], dl * (float) kv[(u >> 28) & 15u]);
    }
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int i = 0; i < 4; ++i) d4[i] = make_uint4(out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
}

__device__ __forceinline__ void decode_iq1s_32_reg(const uint8_t* blk, float d, int ib, uint4 wv[4],
                                                   const uint32_t* __restrict__ Gs) {
    const uint32_t q4 = ld2(blk + 2 + 4 * ib);
    const uint32_t h = *(const uint16_t*) (blk + 34 + 2 * ib);
    const float dl = d * (float) (2 * (int) ((h >> 12) & 7u) + 1);
    const float dt = (h & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
    const uint32_t h0 = (uint32_t) __half_as_ushort(__float2half_rn(dl * (-1.0f + dt)));
    const uint32_t h1 = (uint32_t) __half_as_ushort(__float2half_rn(dl * (0.0f + dt)));
    const uint32_t h2 = (uint32_t) __half_as_ushort(__float2half_rn(dl * (1.0f + dt)));
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t p01 = h0 | (h1 << 16);
    const uint32_t p20 = h2;
    auto perm_pair = [&](uint32_t pair) __attribute__((always_inline)) -> uint32_t {
        const uint32_t sel = (0x01000100u | (pair << 1)) | (pair << 9);
        return __builtin_amdgcn_perm(p20, p01, sel);
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t g = Gs[((q4 >> (8 * p)) & 255u) | (((h >> (3 * p)) & 7u) << 8)];
        const uint32_t r01 = __builtin_amdgcn_perm(0u, g, 0x04010400u);
        const uint32_t r23 = __builtin_amdgcn_perm(0u, g, 0x04030402u);
        const uint32_t v0 = perm_pair(r01 & 0x00030003u);
        const uint32_t v1 = perm_pair(r23 & 0x00030003u);
        const uint32_t v2 = perm_pair((r01 >> 4) & 0x00030003u);
        const uint32_t v3 = perm_pair((r23 >> 4) & 0x00030003u);
        wv[p] = make_uint4(v0, v1, v2, v3);
    }
#else
    const uint64_t lut = (uint64_t) h0 | ((uint64_t) h1 << 16) | ((uint64_t) h2 << 32);
    auto pick = [&](uint32_t c) __attribute__((always_inline)) -> uint32_t {
        return (uint32_t) (lut >> (c << 4)) & 0xffffu;
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t g = Gs[((q4 >> (8 * p)) & 255u) | (((h >> (3 * p)) & 7u) << 8)];
        const uint32_t v0 = pick(g & 3u) | (pick((g >> 8) & 3u) << 16);
        const uint32_t v1 = pick((g >> 16) & 3u) | (pick((g >> 24) & 3u) << 16);
        const uint32_t v2 = pick((g >> 4) & 3u) | (pick((g >> 12) & 3u) << 16);
        const uint32_t v3 = pick((g >> 20) & 3u) | (pick((g >> 28) & 3u) << 16);
        wv[p] = make_uint4(v0, v1, v2, v3);
    }
#endif
}

__device__ __forceinline__ void decode_iq1s_32(const uint8_t* blk, float d, int ib, uint16_t* dst,
                                               const uint32_t* __restrict__ Gs) {
    uint4 wv[4];
    decode_iq1s_32_reg(blk, d, ib, wv, Gs);
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int p = 0; p < 4; ++p) d4[p] = wv[p];
}

__device__ __forceinline__ void decode_iq2xxs_32_reg(const uint8_t* blk, float d, int ib, uint4 wv[4],
                                                     const uint32_t* __restrict__ Gs) {
    const uint8_t* q = blk + 2 + 8 * ib;
    const uint32_t a0 = ld2(q), a1 = ld2(q + 4);
    const float dl = d * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint2 g = ((const uint2*) Gs)[(a0 >> (8 * p)) & 255u];
        const uint32_t v = (a1 >> (7 * p)) & 127u;
        const uint32_t sg = v | ((__popc(v) & 1u) << 7);
        auto val = [&](uint32_t gw, int j, int bbit) __attribute__((always_inline)) -> float {
            const float x = dl * (float) ((gw >> (8 * j)) & 255u);
            return ((sg >> bbit) & 1u) ? -x : x;
        };
        wv[p] = make_uint4(pack_h2(val(g.x, 0, 0), val(g.x, 1, 1)),
                           pack_h2(val(g.x, 2, 2), val(g.x, 3, 3)),
                           pack_h2(val(g.y, 0, 4), val(g.y, 1, 5)),
                           pack_h2(val(g.y, 2, 6), val(g.y, 3, 7)));
    }
}

__device__ __forceinline__ void decode_iq2xxs_32(const uint8_t* blk, float d, int ib, uint16_t* dst,
                                                 const uint32_t* __restrict__ Gs) {
    uint4 wv[4];
    decode_iq2xxs_32_reg(blk, d, ib, wv, Gs);
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int p = 0; p < 4; ++p) d4[p] = wv[p];
}

__device__ __forceinline__ void decode_iq2xxs_32_reg_f16(const uint8_t* blk, float d, int ib, uint4 wv[4],
                                                         const uint4* __restrict__ Gs16) {
    const uint8_t* q = blk + 2 + 8 * ib;
    const uint32_t a0 = ld2(q), a1 = ld2(q + 4);
    const float dl = d * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f;
    const __half2 dl2 = __float2half2_rn(dl);
    auto mul_sign = [&](uint32_t pair_bits, uint32_t smask) __attribute__((always_inline)) -> uint32_t {
        __half2 h;
        __builtin_memcpy(&h, &pair_bits, 4);
        h = __hmul2(h, dl2);
        uint32_t u;
        __builtin_memcpy(&u, &h, 4);
        return u ^ smask;
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 g = Gs16[(a0 >> (8 * p)) & 255u];
        const uint32_t v = (a1 >> (7 * p)) & 127u;
        const uint32_t sg = v | ((__popc(v) & 1u) << 7);
        const uint32_t m0 = ((sg & 0x01u) << 15) | ((sg & 0x02u) << 30);
        const uint32_t m1 = ((sg & 0x04u) << 13) | ((sg & 0x08u) << 28);
        const uint32_t m2 = ((sg & 0x10u) << 11) | ((sg & 0x20u) << 26);
        const uint32_t m3 = ((sg & 0x40u) << 9)  | ((sg & 0x80u) << 24);
        wv[p] = make_uint4(mul_sign(g.x, m0), mul_sign(g.y, m1), mul_sign(g.z, m2), mul_sign(g.w, m3));
    }
}

__device__ __forceinline__ void decode_iq2xxs_32_f16(const uint8_t* blk, float d, int ib, uint16_t* dst,
                                                     const uint4* __restrict__ Gs16) {
    uint4 wv[4];
    decode_iq2xxs_32_reg_f16(blk, d, ib, wv, Gs16);
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int p = 0; p < 4; ++p) d4[p] = wv[p];
}

// 128-row, 8-wave (256-thread) RDNA3/4 WMMA prefill kernel: 2 threads/weight row (half decode cycles) & 2x row reuse.
template <int T, bool GU, bool L1G = false, bool FastFrag = false>
__global__ void __launch_bounds__(256) set_rdna_pf_128_kernel(const SetArgs a) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 128;
    constexpr int kTabN = (L1G && T == kIQ1_S) ? 1 : (L1G && T == kIQ2_XXS) ? 1024 : (Ty<T>::TAB > 0 ? Ty<T>::TAB : 1);
    __shared__ __align__(16) uint16_t Xs[BM * kLd];
    __shared__ __align__(16) uint16_t Ws[kBN * kLd];
    __shared__ __align__(16) uint32_t Gs[kTabN];
    __shared__ int src[BM];

    const int e = a.tiles ? (int) (a.tiles[blockIdx.y] >> 16) : (int) blockIdx.z;
    const int ti = a.tiles ? (int) (a.tiles[blockIdx.y] & 0xffffu) : (int) blockIdx.x;
    const int col_blk = a.tiles ? (int) blockIdx.x : (int) blockIdx.y;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + ti * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;
    const int nr = min(BM, hi - r0);
    const int K = GU ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int wr = tid >> 1, wh = tid & 1;
    const uint8_t* wrow;
    if constexpr (GU) {
        const int c0 = col_blk * 64;
        wrow = blob + (wr < 64 ? a.tr[0] : a.tr[1]) + (size_t) (c0 + (wr & 63)) * rb;
    } else {
        wrow = blob + a.tr[2] + (size_t) (col_blk * 128 + wr) * rb;
    }

    if constexpr (T == kIQ1_S) {
        if constexpr (!L1G) load_tab<T>(Gs);
    } else if constexpr (T == kIQ2_XXS) {
        if constexpr (L1G) {
            const uint2 g = ((const uint2*) iq2xxs_grid)[tid];
            ((uint4*) Gs)[tid] = make_uint4(
                pack_h2((float) (g.x & 255u), (float) ((g.x >> 8) & 255u)),
                pack_h2((float) ((g.x >> 16) & 255u), (float) ((g.x >> 24) & 255u)),
                pack_h2((float) (g.y & 255u), (float) ((g.y >> 8) & 255u)),
                pack_h2((float) ((g.y >> 16) & 255u), (float) ((g.y >> 24) & 255u)));
        } else {
            load_tab<T>(Gs);
        }
    } else if constexpr (T == kIQ3_XXS) {
        Gs[tid] = iq3xxs_grid[tid];
    } else {
        if (tid < 4) {
            const uint8_t* kv = (const uint8_t*) kvalues_iq4nl + 4 * tid;
            Gs[tid] = (uint32_t) kv[0] | ((uint32_t) kv[1] << 8) | ((uint32_t) kv[2] << 16) | ((uint32_t) kv[3] << 24);
        }
    }
    if (tid < BM) src[tid] = tid < nr ? (GU ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();

    const int xr = tid >> 1, xc = (tid & 1) * 32;
    const int sr = src[xr];
    const bool xok = sr >= 0;
    const uint4* xsrc = xok ? (const uint4*) (a.xh + (size_t) sr * a.ldx + xc) : nullptr;
    const int nk = K / kBK;

    const int m0 = 32 * wm, m1 = 32 * wm + 16;
    const bool g0_ok = m0 < nr, g1_ok = m1 < nr;

    uint4 xv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) xv[i] = xok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);

    wmma_f8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = wmma_f8{};

    auto x_store = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) *(uint4*) (Xs + xr * kLd + xc + 8 * i) = xv[i];
    };
    auto x_load = [&](int ks) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) xv[i] = xok ? xsrc[ks * (kBK / 8) + i] : make_uint4(0u, 0u, 0u, 0u);
    };
    auto tile_frag = [&](const uint16_t* ptr) __attribute__((always_inline)) {
#if defined(__GFX11__)
        if constexpr (!FastFrag && (T == kIQ1_S || T == kIQ2_XXS)) {
            // Match rocWMMA's two copies of a row. The upper half-wave
            // contributes its own eight K values before its peer's eight.
            const uint4* q = (const uint4*) ptr;
            const uint4 a = q[lane >> 4], b = q[1 - (lane >> 4)];
            wmma_h16 v;
            __builtin_memcpy(&v, &a, 16);
            __builtin_memcpy(((char*) &v) + 16, &b, 16);
            return v;
        }
#endif
        return load_frag(ptr);
    };
    auto products = [&]() __attribute__((always_inline)) {
        if (g1_ok) {
#pragma unroll
            for (int kk = 0; kk < kBK / 16; ++kk) {
                const wmma_h16 a0 = tile_frag(Xs + (m0 + (lane & 15)) * kLd + kk * 16);
                const wmma_h16 a1 = tile_frag(Xs + (m1 + (lane & 15)) * kLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wj = GU ? (j < 2 ? 32 * wn + 16 * j : 64 + 32 * wn + 16 * (j - 2)) : 64 * wn + 16 * j;
                    const wmma_h16 b = tile_frag(Ws + (wj + (lane & 15)) * kLd + kk * 16);
                    acc[j] = wmma_f16(a0, b, acc[j]);
                    acc[4 + j] = wmma_f16(a1, b, acc[4 + j]);
                }
            }
        } else if (g0_ok) {
#pragma unroll
            for (int kk = 0; kk < kBK / 16; ++kk) {
                const wmma_h16 a0 = tile_frag(Xs + (m0 + (lane & 15)) * kLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wj = GU ? (j < 2 ? 32 * wn + 16 * j : 64 + 32 * wn + 16 * (j - 2)) : 64 * wn + 16 * j;
                    acc[j] = wmma_f16(a0, tile_frag(Ws + (wj + (lane & 15)) * kLd + kk * 16), acc[j]);
                }
            }
        }
    };

    if constexpr (T == kIQ1_S) {
        const uint32_t* const gtab = L1G ? iq1s_grid_gpu : Gs;
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 50;
            const float d = h2f(blk);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                uint4 wv[4];
                decode_iq1s_32_reg(blk, d, 2 * s + wh, wv, gtab);
                lds_sync();
                x_store();
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    *(uint4*) (Ws + wr * kLd + 32 * wh + 8 * p) = wv[p];
                lds_sync();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    } else if constexpr (T == kIQ2_XXS) {
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 66;
            const float d = h2f(blk);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                uint4 wv[4];
                if constexpr (L1G) decode_iq2xxs_32_reg_f16(blk, d, 2 * s + wh, wv, (const uint4*) Gs);
                else decode_iq2xxs_32_reg(blk, d, 2 * s + wh, wv, Gs);
                lds_sync();
                x_store();
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    *(uint4*) (Ws + wr * kLd + 32 * wh + 8 * p) = wv[p];
                lds_sync();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    } else if constexpr (T == kIQ3_XXS) {
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 98;
            uint16_t dh;
            __builtin_memcpy(&dh, blk, 2);
            const float d = __half2float(__ushort_as_half(dh)) * 0.25f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                if (ks > 0) __syncthreads();
                x_store();
                decode_iq3xxs_32(blk, d, 2 * s + wh, Ws + wr * kLd + 32 * wh, Gs);
                __syncthreads();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    } else {
        const int8_t* kv = (const int8_t*) Gs;
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 136;
            uint2 hdr;
            __builtin_memcpy(&hdr, blk, 8);
            const float d = __half2float(__ushort_as_half((uint16_t) hdr.x));
            const uint32_t sh = hdr.x >> 16;
            const uint32_t sl = hdr.y;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                if (ks > 0) __syncthreads();
                x_store();
                decode_iq4xs_32(blk, d, sh, sl, 2 * s + wh, Ws + wr * kLd + 32 * wh, kv);
                __syncthreads();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    }

    const int hi_lane = lane >> 4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        if (g == 0 ? !g0_ok : !g1_ok) continue;
        const int mg = g == 0 ? m0 : m1;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = col_blk * 64 + 32 * wn + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi_lane);
                    if (m >= nr) continue;
                    const float gv = acc[4 * g + j][i], uv = acc[4 * g + j + 2][i];
                    float act = act_out<0>(gv, uv, a.limit);
                    // set_tc_kernel writes FP32 before converting. Prevent the
                    // final multiply and half conversion becoming a mixed FMA.
                    if constexpr (T == kIQ1_S || T == kIQ2_XXS) asm volatile("" : "+v"(act));
                    a.h[(size_t) (r0 + m) * a.ldo + col] = __half_as_ushort(__float2half_rn(act));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = col_blk * 128 + 64 * wn + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi_lane);
                    if (m < nr) a.y[(size_t) (r0 + m) * a.ldo + col] = acc[4 * g + j][i];
                }
            }
        }
    }
#else
    (void) a;
    __builtin_trap();
#endif
}

template <int T, bool GU, int G, bool L1G = false, bool FastFrag = false>
__global__ void __launch_bounds__(128) set_rdna_pf_kernel(const SetArgs a) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 32 * G;
    constexpr int XV = 2 * G;
    constexpr int kTabN = (L1G && T == kIQ1_S) ? 1 : (T == kIQ1_S ? 2048 : (T == kIQ2_XXS ? (L1G ? 1024 : 512) : (T == kIQ3_XXS ? 256 : 4)));
    __shared__ __align__(16) uint16_t Xs[BM * kLd];
    __shared__ __align__(16) uint16_t Ws[kBN * kLd];
    __shared__ __align__(16) uint32_t Gs[kTabN];
    __shared__ int src[BM];

    const int e = a.tiles ? (int) (a.tiles[blockIdx.y] >> 16) : (int) blockIdx.z;
    const int ti = a.tiles ? (int) (a.tiles[blockIdx.y] & 0xffffu) : (int) blockIdx.x;
    const int col_blk = a.tiles ? (int) blockIdx.x : (int) blockIdx.y;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + ti * BM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int mh = warp & 1, nh = warp >> 1;
    const int nr = min(BM, hi - r0);
    const int K = GU ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint8_t* wrow;
    if constexpr (GU) {
        const int c0 = col_blk * 64;
        wrow = blob + (tid < 64 ? a.tr[0] : a.tr[1]) + (size_t) (c0 + (tid & 63)) * rb;
    } else {
        wrow = blob + a.tr[2] + (size_t) (col_blk * 128 + tid) * rb;
    }

    if constexpr (T == kIQ1_S) {
        if constexpr (!L1G) {
            const uint4* g4 = (const uint4*) iq1s_grid_gpu;
            uint4* s4 = (uint4*) Gs;
            for (int i = tid; i < 512; i += 128) s4[i] = g4[i];
        }
    } else if constexpr (T == kIQ2_XXS) {
        if constexpr (L1G) {
            for (int i = tid; i < 256; i += 128) {
                const uint2 g = ((const uint2*) iq2xxs_grid)[i];
                ((uint4*) Gs)[i] = make_uint4(
                    pack_h2((float) (g.x & 255u), (float) ((g.x >> 8) & 255u)),
                    pack_h2((float) ((g.x >> 16) & 255u), (float) ((g.x >> 24) & 255u)),
                    pack_h2((float) (g.y & 255u), (float) ((g.y >> 8) & 255u)),
                    pack_h2((float) ((g.y >> 16) & 255u), (float) ((g.y >> 24) & 255u)));
            }
        } else {
            const uint4* g4 = (const uint4*) iq2xxs_grid;
            uint4* s4 = (uint4*) Gs;
            for (int i = tid; i < 128; i += 128) s4[i] = g4[i];
        }
    } else if constexpr (T == kIQ3_XXS) {
        for (int i = tid; i < 256; i += 128) Gs[i] = iq3xxs_grid[i];
    } else {
        if (tid < 4) {
            const uint8_t* kv = (const uint8_t*) kvalues_iq4nl + 4 * tid;
            Gs[tid] = (uint32_t) kv[0] | ((uint32_t) kv[1] << 8) | ((uint32_t) kv[2] << 16) | ((uint32_t) kv[3] << 24);
        }
    }
    if (tid < BM) src[tid] = tid < nr ? (GU ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();

    const int xr = tid / (4 / G), xc = (tid % (4 / G)) * (16 * G);
    const int sr = src[xr];
    const bool xok = sr >= 0;
    const uint4* xsrc = xok ? (const uint4*) (a.xh + (size_t) sr * a.ldx + xc) : nullptr;
    const int nk = K / kBK;

    const bool sm = nr <= 16;
    const bool mid3 = (G == 2) && nr > 32 && nr <= 48;
    const int m0 = sm ? 0 : 16 * mh;
    const int m1 = mid3 ? 32 : (32 + 16 * mh);
    const int ng = sm ? 1 : (G == 2 && (mid3 || nr > m1) ? 2 : (nr > m0 ? 1 : 0));
    auto mine_sm = [&](int j) __attribute__((always_inline)) { return GU ? (j & 1) == mh : (j >> 1) == mh; };
    auto mine0 = [&](int j) __attribute__((always_inline)) { return !sm || mine_sm(j); };
    auto mine1 = [&](int j) __attribute__((always_inline)) { return !mid3 || mine_sm(j); };

    uint4 xv[XV];
#pragma unroll
    for (int i = 0; i < XV; ++i) xv[i] = xok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);

    wmma_f8 acc[4 * G];
#pragma unroll
    for (int j = 0; j < 4 * G; ++j) acc[j] = wmma_f8{};

    auto x_store = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < XV; ++i) *(uint4*) (Xs + xr * kLd + xc + 8 * i) = xv[i];
    };
    auto x_load = [&](int ks) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < XV; ++i) xv[i] = xok ? xsrc[ks * (kBK / 8) + i] : make_uint4(0u, 0u, 0u, 0u);
    };
    auto tile_frag = [&](const uint16_t* ptr) __attribute__((always_inline)) {
#if defined(__GFX11__)
        if constexpr (!FastFrag && (T == kIQ1_S || T == kIQ2_XXS)) {
            const uint4* q = (const uint4*) ptr;
            const uint4 a = q[lane >> 4], b = q[1 - (lane >> 4)];
            wmma_h16 v;
            __builtin_memcpy(&v, &a, 16);
            __builtin_memcpy(((char*) &v) + 16, &b, 16);
            return v;
        }
#endif
        return load_frag(ptr);
    };
    auto products = [&]() __attribute__((always_inline)) {
        if (ng == 2) {
#pragma unroll
            for (int kk = 0; kk < kBK / 16; ++kk) {
                const wmma_h16 a0 = tile_frag(Xs + (m0 + (lane & 15)) * kLd + kk * 16);
                const wmma_h16 a1 = tile_frag(Xs + (m1 + (lane & 15)) * kLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wr = GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2)) : 64 * nh + 16 * j;
                    const wmma_h16 b = tile_frag(Ws + (wr + (lane & 15)) * kLd + kk * 16);
                    acc[j] = wmma_f16(a0, b, acc[j]);
                    if (mine1(j)) acc[4 * (G - 1) + j] = wmma_f16(a1, b, acc[4 * (G - 1) + j]);
                }
            }
        } else if (ng == 1) {
#pragma unroll
            for (int kk = 0; kk < kBK / 16; ++kk) {
                const wmma_h16 a0 = tile_frag(Xs + (m0 + (lane & 15)) * kLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (!mine0(j)) continue;
                    const int wr = GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2)) : 64 * nh + 16 * j;
                    acc[j] = wmma_f16(a0, tile_frag(Ws + (wr + (lane & 15)) * kLd + kk * 16), acc[j]);
                }
            }
        }
    };

    if constexpr (T == kIQ1_S) {
        const uint32_t* const gtab = L1G ? iq1s_grid_gpu : Gs;
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 50;
            const float d = h2f(blk);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                if (ks > 0) lds_sync();
                x_store();
                decode_iq1s_32(blk, d, 2 * s, Ws + tid * kLd, gtab);
                decode_iq1s_32(blk, d, 2 * s + 1, Ws + tid * kLd + 32, gtab);
                lds_sync();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    } else if constexpr (T == kIQ2_XXS) {
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 66;
            const float d = h2f(blk);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                if (ks > 0) lds_sync();
                x_store();
                if constexpr (L1G) {
                    decode_iq2xxs_32_f16(blk, d, 2 * s, Ws + tid * kLd, (const uint4*) Gs);
                    decode_iq2xxs_32_f16(blk, d, 2 * s + 1, Ws + tid * kLd + 32, (const uint4*) Gs);
                } else {
                    decode_iq2xxs_32(blk, d, 2 * s, Ws + tid * kLd, Gs);
                    decode_iq2xxs_32(blk, d, 2 * s + 1, Ws + tid * kLd + 32, Gs);
                }
                lds_sync();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    } else if constexpr (T == kIQ3_XXS) {
        uint32_t bw[25];
        load_iq3xxs_blk(wrow, 0, bw);
        for (int kb = 0; kb < nk / 4; ++kb) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                if (ks > 0) __syncthreads();
                x_store();
                decode_iq3xxs_64(bw, s, Ws + tid * kLd, Gs);
                __syncthreads();
                if (ks + 1 < nk) {
                    if (s == 3) load_iq3xxs_blk(wrow, kb + 1, bw);
                    x_load(ks + 1);
                }
                products();
            }
        }
    } else {
        const int8_t* kv = (const int8_t*) Gs;
        for (int kb = 0; kb < nk / 4; ++kb) {
            const uint8_t* blk = wrow + (size_t) kb * 136;
            uint2 hdr;
            __builtin_memcpy(&hdr, blk, 8);
            const float d = __half2float(__ushort_as_half((uint16_t) hdr.x));
            const uint32_t sh = hdr.x >> 16;
            const uint32_t sl = hdr.y;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                if (ks > 0) __syncthreads();
                x_store();
                decode_iq4xs_64(blk, d, sh, sl, s, Ws + tid * kLd, kv);
                __syncthreads();
                if (ks + 1 < nk) x_load(ks + 1);
                products();
            }
        }
    }

    const int hi_lane = lane >> 4;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= ng) continue;
        const int mg = g == 0 ? m0 : m1;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = col_blk * 64 + 32 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi_lane);
                    if (m >= nr) continue;
                    const float gv = acc[4 * g + j][i], uv = acc[4 * g + j + 2][i];
                    float act = act_out<0>(gv, uv, a.limit);
                    if constexpr (T == kIQ1_S || T == kIQ2_XXS) asm volatile("" : "+v"(act));
                    a.h[(size_t) (r0 + m) * a.ldo + col] = __half_as_ushort(__float2half_rn(act));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = col_blk * 128 + 64 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi_lane);
                    if (m < nr) a.y[(size_t) (r0 + m) * a.ldo + col] = acc[4 * g + j][i];
                }
            }
        }
    }
#else
    (void) a;
    __builtin_trap();
#endif
}

// (DS4_IQ_RDNA4_PF_AUTO: a build whose experts gain from these kernels on RDNA 4 too - maya-hy4's)
#if defined(DS4_IQ_RDNA4_PF_AUTO)
constexpr bool kRdna4Auto = true;
#else
constexpr bool kRdna4Auto = false;
#endif

static bool enabled() {
    static const int env = [] {
        const char* v = std::getenv("DS4_IQ_RDNA_PF");
        return v ? std::atoi(v) : 1;
    }();
    if (env == 0) return false;
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        ::ds4::iq::rdna_pf::rdna_pf_arch_supported(p.gcnArchName);
        k = ok ? 1 : -1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k > 0;
}

template <int T, bool GU, int EPI>
bool try_launch(const SetArgs& a, unsigned grid_z, cudaStream_t s) {
    if constexpr ((T == kIQ1_S || T == kIQ2_XXS || T == kIQ3_XXS || T == kIQ4_XS) && EPI == 0) {
        static const int opt_env = ::ds4::iq::rdna_pf::parse_rdna_pf_env(std::getenv("DS4_IQ1_RDNA_PF"));
        if (opt_env <= 0 || !enabled() || !tc_ok() || (GU && a.act != kActSwiglu)) return false;
        const int K = GU ? a.n_embd : a.n_ff;
        const int N = GU ? a.n_ff : a.n_embd;
        constexpr int bn = GU ? 64 : 128;
        if (K <= 0 || K % 256 || N <= 0 || N % bn || !a.xh || ((uintptr_t) a.xh & 15u) || (a.ldx & 7))
            return false;
        int opt = opt_env;
        if (opt == 6) {
            // Adaptive tiering per active device: RDNA 4 (gfx12xx) stays off in auto mode (#2031) unless kRdna4Auto;
            // RDNA 3 integrated / <= 60 CU GPUs prefer BM=64 max occupancy (opt=5), wider discrete GPUs prefer opt=4.
            static std::atomic<int> per_dev[64];
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                int m = per_dev[dev].load(std::memory_order_relaxed);
                if (m == 0) {
                    cudaDeviceProp p{};
                    const char* arch = (cudaGetDeviceProperties(&p, dev) == cudaSuccess) ? p.gcnArchName : "";
                    int integ = 0;
                    (void) cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
                    const int cus = dev_effective_cus(dev);
                    const int resolved = ::ds4::iq::rdna_pf::resolve_rdna_pf_opt(6, arch, integ, cus, kRdna4Auto);
                    m = resolved > 0 ? resolved : -1;
                    per_dev[dev].store(m, std::memory_order_relaxed);
                }
                opt = m > 0 ? m : 0;
            } else {
                opt = 0;
            }
            if (opt <= 0) return false;
        }
        // opt=1: single-launch BM=32/64/128 by max_rows; opt=2: cap at BM=64; opt=3: BM=128 only;
        // opt=4: 3-tier per-expert row-count split (<=32 -> BM=32, 33..64 -> BM=64, 65+ -> BM=128);
        // opt=5: 2-tier per-expert row-count split (<=32 -> BM=32, 33+ -> BM=64, max occupancy).
        if (!a.tiles && (opt == 4 || opt == 5)) {
            static const bool compact_on = [] {
                const char* e = std::getenv("DS4_IQ1_COMPACT");
                return e == nullptr || e[0] == '\0' ? true : std::atoi(e) != 0;   // default on (DS4_IQ1_COMPACT=0: off)
            }();
            const int* const hb = compact_on ? mmq_host_bounds_ptr() : nullptr;
            const int le0 = a.skip_le;
            const int ge0 = a.skip_ge;
            struct TileRing {
                enum { kCap = 1 << 20 };   // 4 MiB linear ring (~1M tiles; never wraps within a 40-layer chunk)
                std::mutex mu;
                uint32_t* h = nullptr;
                uint32_t* d = nullptr;
                size_t pos = 0;
                bool failed = false;
            };
            static TileRing rings[64];
            int cur_dev = 0;
            if (hb != nullptr && (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 64))
                cur_dev = -1;
            static const bool l1g_on = [] {
                if (const char* e = std::getenv("DS4_IQ1_L1G"); e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
                const char* pf = std::getenv("DS4_PROMPT_FAST");
                return pf != nullptr && std::atoi(pf) != 0;
            }();
            static const bool ffrag_env = [] {
                if (const char* e = std::getenv("DS4_IQ1_FAST_FRAG"); e != nullptr && e[0] != '\0')
                    return std::atoi(e) != 0;
                const char* pf = std::getenv("DS4_PROMPT_FAST");
                return pf != nullptr && std::atoi(pf) != 0;
            }();
            static const bool iq2_fast_deq = [] {
                const char* e = std::getenv("DS4_IQ2_FAST_DEQ");
                return e == nullptr || e[0] == '\0' ? true : std::atoi(e) != 0;
            }();
            static const bool iq2_ffrag = [] {
                if (const char* e = std::getenv("DS4_IQ1_FAST_FRAG"); e != nullptr && e[0] != '\0')
                    return std::atoi(e) != 0;
                return true;
            }();
            const bool ffrag_on = (T == kIQ2_XXS ? iq2_ffrag : ffrag_env) && a.max_rows >= 32;
            const auto launch_bm = [&](dim3 grid, const SetArgs& ta, int bm) {
                if (bm == 128) {
                    if constexpr (T == kIQ1_S) {
                        if (ffrag_on && l1g_on) set_rdna_pf_128_kernel<T, GU, true, true><<<grid, 256, 0, s>>>(ta);
                        else if (ffrag_on) set_rdna_pf_128_kernel<T, GU, false, true><<<grid, 256, 0, s>>>(ta);
                        else set_rdna_pf_128_kernel<T, GU, false, false><<<grid, 256, 0, s>>>(ta);
                    } else if constexpr (T == kIQ2_XXS) {
                        if (iq2_fast_deq && ffrag_on) set_rdna_pf_128_kernel<T, GU, true, true><<<grid, 256, 0, s>>>(ta);
                        else if (iq2_fast_deq) set_rdna_pf_128_kernel<T, GU, true, false><<<grid, 256, 0, s>>>(ta);
                        else if (ffrag_on) set_rdna_pf_128_kernel<T, GU, false, true><<<grid, 256, 0, s>>>(ta);
                        else set_rdna_pf_128_kernel<T, GU, false, false><<<grid, 256, 0, s>>>(ta);
                    } else {
                        set_rdna_pf_128_kernel<T, GU, false, false><<<grid, 256, 0, s>>>(ta);
                    }
                } else if (bm == 64) {
                    if constexpr (T == kIQ1_S) {
                        if (l1g_on && ffrag_on) set_rdna_pf_kernel<T, GU, 2, true, true><<<grid, 128, 0, s>>>(ta);
                        else if (l1g_on) set_rdna_pf_kernel<T, GU, 2, true, false><<<grid, 128, 0, s>>>(ta);
                        else if (ffrag_on) set_rdna_pf_kernel<T, GU, 2, false, true><<<grid, 128, 0, s>>>(ta);
                        else set_rdna_pf_kernel<T, GU, 2, false, false><<<grid, 128, 0, s>>>(ta);
                    } else if constexpr (T == kIQ2_XXS) {
                        if (iq2_fast_deq && ffrag_on) set_rdna_pf_kernel<T, GU, 2, true, true><<<grid, 128, 0, s>>>(ta);
                        else if (iq2_fast_deq) set_rdna_pf_kernel<T, GU, 2, true, false><<<grid, 128, 0, s>>>(ta);
                        else if (ffrag_on) set_rdna_pf_kernel<T, GU, 2, false, true><<<grid, 128, 0, s>>>(ta);
                        else set_rdna_pf_kernel<T, GU, 2, false, false><<<grid, 128, 0, s>>>(ta);
                    } else {
                        set_rdna_pf_kernel<T, GU, 2, false, false><<<grid, 128, 0, s>>>(ta);
                    }
                } else {
                    if constexpr (T == kIQ1_S) {
                        if (ffrag_on) set_rdna_pf_kernel<T, GU, 1, false, true><<<grid, 128, 0, s>>>(ta);
                        else set_rdna_pf_kernel<T, GU, 1, false, false><<<grid, 128, 0, s>>>(ta);
                    } else if constexpr (T == kIQ2_XXS) {
                        if (iq2_fast_deq && ffrag_on) set_rdna_pf_kernel<T, GU, 1, true, true><<<grid, 128, 0, s>>>(ta);
                        else if (iq2_fast_deq) set_rdna_pf_kernel<T, GU, 1, true, false><<<grid, 128, 0, s>>>(ta);
                        else if (ffrag_on) set_rdna_pf_kernel<T, GU, 1, false, true><<<grid, 128, 0, s>>>(ta);
                        else set_rdna_pf_kernel<T, GU, 1, false, false><<<grid, 128, 0, s>>>(ta);
                    } else {
                        set_rdna_pf_kernel<T, GU, 1, false, false><<<grid, 128, 0, s>>>(ta);
                    }
                }
            };
            const auto run_tier = [&](int t_le, int t_ge, int bm) {
                const int lo_req = std::max(le0, t_le);
                const int hi_req = (ge0 > 0 && t_ge > 0) ? std::min(ge0, t_ge) : (ge0 > 0 ? ge0 : t_ge);
                if (hi_req > 0 && lo_req + 1 >= hi_req) return;
                if (a.max_rows <= lo_req) return;
                SetArgs t = a;
                t.skip_le = lo_req;
                t.skip_ge = hi_req;
                if (hb != nullptr && cur_dev >= 0 && a.n_exp > 0) {
                    size_t n_tiles = 0;
                    for (int e = 0; e < a.n_exp; ++e) {
                        const int ne = hb[e + 1] - hb[e];
                        if (ne <= lo_req || (hi_req > 0 && ne >= hi_req)) continue;
                        n_tiles += (size_t) ((ne + bm - 1) / bm);
                    }
                    if (n_tiles == 0) return;
                    if (n_tiles <= (size_t) TileRing::kCap / 2) {
                        TileRing& R = rings[cur_dev];
                        std::lock_guard<std::mutex> lk(R.mu);
                        if (R.h == nullptr && !R.failed) {
                            if (cudaHostAlloc(&R.h, (size_t) TileRing::kCap * sizeof(uint32_t), cudaHostAllocDefault) !=
                                    cudaSuccess ||
                                cudaMalloc(&R.d, (size_t) TileRing::kCap * sizeof(uint32_t)) != cudaSuccess) {
                                (void) cudaGetLastError();
                                if (R.h != nullptr) { (void) cudaFreeHost(R.h); R.h = nullptr; }
                                if (R.d != nullptr) { (void) cudaFree(R.d); R.d = nullptr; }
                                R.failed = true;
                            }
                        }
                        if (R.h != nullptr && R.d != nullptr) {
                            if (R.pos + n_tiles > (size_t) TileRing::kCap) R.pos = 0;
                            const size_t off = R.pos;
                            R.pos += n_tiles;
                            uint32_t* dst = R.h + off;
                            size_t k = 0;
                            for (int e = 0; e < a.n_exp; ++e) {
                                const int ne = hb[e + 1] - hb[e];
                                if (ne <= lo_req || (hi_req > 0 && ne >= hi_req)) continue;
                                const int nt = (ne + bm - 1) / bm;
                                for (int ti = 0; ti < nt; ++ti) dst[k++] = ((uint32_t) e << 16) | (uint32_t) ti;
                            }
                            if (cudaMemcpyAsync(R.d + off, dst, n_tiles * sizeof(uint32_t), cudaMemcpyHostToDevice, s) ==
                                cudaSuccess) {
                                t.tiles = R.d + off;
                                t.n_tiles = (int) n_tiles;
                                const dim3 grid((unsigned) (N / bn), (unsigned) n_tiles, 1u);
                                launch_bm(grid, t, bm);
                                return;
                            }
                            (void) cudaGetLastError();
                        }
                    }
                }
                const int eff_max = (hi_req > 0) ? std::min(a.max_rows, hi_req - 1) : a.max_rows;
                const dim3 grid((unsigned) ((eff_max + bm - 1) / bm), (unsigned) (N / bn), grid_z);
                launch_bm(grid, t, bm);
            };
            run_tier(0, 33, 32);
            if (opt == 4) {
                run_tier(32, 65, 64);
                run_tier(64, 0, 128);
            } else {
                run_tier(32, 0, 64);
            }
            return true;
        }
        const bool use128 = (opt == 3) || ((opt == 1 || opt == 4) && a.max_rows > 64);
        const bool use64 = !use128 && a.max_rows > 32;
        const int bm = use128 ? 128 : (use64 ? 64 : 32);
        const dim3 grid = (a.tiles != nullptr && a.n_tiles > 0)
                              ? dim3((unsigned) (N / bn), (unsigned) a.n_tiles, 1u)
                              : dim3((unsigned) ((a.max_rows + bm - 1) / bm), (unsigned) (N / bn), grid_z);
        static const bool l1g_on = [] {
            if (const char* e = std::getenv("DS4_IQ1_L1G"); e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
            const char* pf = std::getenv("DS4_PROMPT_FAST");
            return pf != nullptr && std::atoi(pf) != 0;
        }();
        static const bool ffrag_env = [] {
            if (const char* e = std::getenv("DS4_IQ1_FAST_FRAG"); e != nullptr && e[0] != '\0')
                return std::atoi(e) != 0;
            const char* pf = std::getenv("DS4_PROMPT_FAST");
            return pf != nullptr && std::atoi(pf) != 0;
        }();
        const bool ffrag_on = ffrag_env && a.max_rows >= 32;
        if (use128) {
            if constexpr (T == kIQ1_S) {
                if (ffrag_on && l1g_on) set_rdna_pf_128_kernel<T, GU, true, true><<<grid, 256, 0, s>>>(a);
                else if (ffrag_on) set_rdna_pf_128_kernel<T, GU, false, true><<<grid, 256, 0, s>>>(a);
                else set_rdna_pf_128_kernel<T, GU, false, false><<<grid, 256, 0, s>>>(a);
            } else if constexpr (T == kIQ2_XXS) {
                if (ffrag_on) set_rdna_pf_128_kernel<T, GU, false, true><<<grid, 256, 0, s>>>(a);
                else set_rdna_pf_128_kernel<T, GU, false, false><<<grid, 256, 0, s>>>(a);
            } else {
                set_rdna_pf_128_kernel<T, GU, false, false><<<grid, 256, 0, s>>>(a);
            }
        } else if (use64) {
            if constexpr (T == kIQ1_S) {
                if (l1g_on && ffrag_on) set_rdna_pf_kernel<T, GU, 2, true, true><<<grid, 128, 0, s>>>(a);
                else if (l1g_on) set_rdna_pf_kernel<T, GU, 2, true, false><<<grid, 128, 0, s>>>(a);
                else if (ffrag_on) set_rdna_pf_kernel<T, GU, 2, false, true><<<grid, 128, 0, s>>>(a);
                else set_rdna_pf_kernel<T, GU, 2, false, false><<<grid, 128, 0, s>>>(a);
            } else if constexpr (T == kIQ2_XXS) {
                if (ffrag_on) set_rdna_pf_kernel<T, GU, 2, false, true><<<grid, 128, 0, s>>>(a);
                else set_rdna_pf_kernel<T, GU, 2, false, false><<<grid, 128, 0, s>>>(a);
            } else {
                set_rdna_pf_kernel<T, GU, 2, false, false><<<grid, 128, 0, s>>>(a);
            }
        } else {
            if constexpr (T == kIQ1_S || T == kIQ2_XXS) {
                if (ffrag_on) set_rdna_pf_kernel<T, GU, 1, false, true><<<grid, 128, 0, s>>>(a);
                else set_rdna_pf_kernel<T, GU, 1, false, false><<<grid, 128, 0, s>>>(a);
            } else {
                set_rdna_pf_kernel<T, GU, 1, false, false><<<grid, 128, 0, s>>>(a);
            }
        }
        return true;
    }
    return false;
}

}  // namespace rdna_pf

#endif  // defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
