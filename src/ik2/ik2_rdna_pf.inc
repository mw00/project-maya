// src/ik2/ik2_rdna_pf.inc - AMD (HIP) only: the prompt's routed experts (ik2_rdna.inc's experts_rdna_kernel) with
// less done twice.  That kernel is bound by making an expert's rows FP16, not by the matrix cores (a layer of 384
// experts costs half as much for 400 tokens as for 2,048 on a Radeon 8065S - a fixed price): it does so again for every 32 of the
// chunk's rows that picked the expert, runs every tile as 32 rows whatever it holds, and for IQ1_S / IQ2_XXS reads
// the grid from memory 8 times a thread a step and the block's bytes a quarter at a time.  Here
//  - a tile is up to 64 rows: a block still makes 128 rows of the expert FP16 a step, a wave multiplies them with two
//    groups of 16 of the tile's rows (each product's weights read from shared memory once for both), and a group with
//    no row is skipped;
//  - a tile of up to 16 rows: the four waves share its products (none waits idle);
//  - IQ1_S / IQ2_XXS: the grid lies in the block's shared memory (8 KB / 2 KB, copied at its start) and a 256-value
//    block's bytes are loaded once for its four steps.
// Every sum is the old kernel's: the same FP16 values (rm_iq1_group / rm_iq2_group on the same lut), the same
// matrix-core products in the same order (a row's sum does not see its neighbours), the SwiGLU line as written there -
// the same bits (tests/ik2_rdna_pf_test.cu holds them together).  IK2_RDNA_PF=0: the old kernel; 1: 32-row tiles
// always; 3: 64-row tiles always (the default, 2: 64-row tiles for a layer whose experts mostly hold well over 32 of
// the chunk's rows - experts_rdna_tile_rows).
// (ik2_rdna.inc includes this before its launchers; AMD builds only)

namespace {

template <int TY>
constexpr bool rp_blk = TY == kIQ1_S || TY == kIQ2_XXS;   // (a block's bytes at once, the grid in shared memory)
template <int TY>
constexpr int rp_nbw = TY == kIQ1_S ? 13 : TY == kIQ2_XXS ? 17 : 1;   // (the words of a block: 50 / 66 bytes)
template <int TY>
constexpr int rp_ngs = TY == kIQ1_S ? 2048 : TY == kIQ2_XXS ? 512 : 4;   // (the grid's words)

// a row's 256-value block kb, its bytes as words (the last word: its last two bytes)
template <int TY, int N>
__device__ __forceinline__ void rp_load_blk(const uint8_t* row, int kb, uint32_t (&bw)[N]) {
    constexpr int nv = (N - 1) / 4;
    const uint8_t* b = row + (size_t) kb * (TY == kIQ1_S ? 50 : 66);
#pragma unroll
    for (int i = 0; i < nv; ++i) {
        uint4 v;
        __builtin_memcpy(&v, b + 16 * i, 16);
        bw[4 * i] = v.x, bw[4 * i + 1] = v.y, bw[4 * i + 2] = v.z, bw[4 * i + 3] = v.w;
    }
    bw[4 * nv] = ld2u(b + 16 * nv);
}
// rm_store_w's values for step s (0 .. 3) of the block: 64 FP16 into shared memory, the grid read from Gs
template <int TY, int N>
__device__ __forceinline__ void rp_store_blk(const uint32_t (&bw)[N], int s, uint16_t* dst, const uint32_t* Gs) {
    uint32_t h[32];
    const float d = half_bits_to_float((uint16_t) bw[0]);
    if constexpr (TY == kIQ1_S) {   // (bytes 2 + 8 s ..: 2 x 4 grid bytes; 34 + 4 s ..: their 2 x 16 qh bits)
        const uint32_t qh = (bw[8 + s] >> 16) | (bw[9 + s] << 16);
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const uint32_t q = (bw[2 * s + sb] >> 16) | (bw[2 * s + sb + 1] << 16), hh = (qh >> (16 * sb)) & 0xFFFFu;
            const float dl = d * (float) (2 * (int) ((hh >> 12) & 7u) + 1);
            const float d8 = (hh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
            const uint64_t lut = rm_lut3(dl * (-1.0f + d8), dl * (0.0f + d8), dl * (1.0f + d8));
#pragma unroll
            for (int l = 0; l < 4; ++l)
                rm_iq1_group(Gs[((q >> (8 * l)) & 0xFFu) | (((hh >> (3 * l)) & 7u) << 8)], lut, h + 16 * sb + 4 * l);
        }
    } else {   // IQ2_XXS (bytes 2 + 16 s ..: 2 x (4 grid bytes, signs + scale))
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int i = 4 * s + 2 * sb;
            const uint32_t qw = (bw[i] >> 16) | (bw[i + 1] << 16), aux = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
            const float db = d * (0.5f + (float) (aux >> 28)) * 0.25f;
            const uint64_t lut = rm_lut3(db * 8.0f, db * 25.0f, db * 43.0f);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = 2u * ((qw >> (8 * l)) & 0xFFu);
                rm_iq2_group((uint64_t) Gs[gi] | ((uint64_t) Gs[gi + 1] << 32), iq_signs8((aux >> (7 * l)) & 127u), lut,
                             h + 16 * sb + 4 * l);
            }
        }
    }
    uint4* d4 = (uint4*) dst;
#pragma unroll
    for (int i = 0; i < 8; ++i) d4[i] = make_uint4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
}

// G: the groups of 16 rows a wave takes (1: tiles of 32 rows, 2: of 64)
template <int TY, bool GU, int G>
__global__ void __launch_bounds__(128) experts_rdna_pf_kernel(const uint8_t* const* __restrict__ eptr,
                                                              const int4* __restrict__ tiles, size_t off, size_t rb,
                                                              const uint16_t* __restrict__ x16, int K, int F, int C,
                                                              const float* __restrict__ sg, const float* __restrict__ su,
                                                              float gcap, float ucap, uint16_t* __restrict__ h16,
                                                              float* __restrict__ y32) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 32 * G, XV = 2 * G;   // (a tile's rows; the uint4 of a row's step a thread carries)
    __shared__ __align__(16) uint16_t Xs[BM * kRmLd];
    __shared__ __align__(16) uint16_t Ws[kRmBN * kRmLd];
    __shared__ __align__(16) uint32_t Gs[rp_ngs<TY>];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, mh = warp & 1, nh = warp >> 1;
    const int4 tl = tiles[blockIdx.y];   // (expert, first row, rows)
    const int row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = eptr[tl.x];
    const uint8_t* wrow;
    if constexpr (GU) {
        const int r0 = blockIdx.x * 64;
        wrow = blob + (tid < 64 ? 0 : off) + (size_t) (r0 + (tid & 63)) * rb;
    } else {
        wrow = blob + off + (size_t) (blockIdx.x * 128 + tid) * rb;
    }
    // this thread's part of the X tile: 16 G values of a row (4 / G threads a row)
    const int xr = tid / (4 / G), xc = (tid % (4 / G)) * 16 * G;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (row0 + (xok ? xr : 0)) * K + xc);
    const int nk = K / kRmBK;
    // the wave's rows: group g is rows m0 + 16 g .. + 15 of the tile; how many of its groups hold a row
    // (a tile of up to 16 rows on the 32-row kernel: its one group of rows goes to all four waves - each takes half
    //  of the weight rows its pair nh holds (gate group mh with up group mh; down groups 2 mh and 2 mh + 1) - where
    //  two waves did all 16 products a step and two waited at the barrier.  A sum stays one wave's, in its order)
    const bool sm = nrows <= 16;
    const bool mid3 = (G == 2) && nrows > 32 && nrows <= 48;
    const int m0 = sm ? 0 : 16 * mh;
    const int m1 = mid3 ? 32 : (32 + 16 * mh);
    const int ng = sm ? 1 : (G == 2 && (mid3 || nrows > m1) ? 2 : (nrows > m0 ? 1 : 0));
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
        for (int i = 0; i < XV; ++i) *(uint4*) (Xs + xr * kRmLd + xc + 8 * i) = xv[i];
    };
    auto x_load = [&](int ks) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < XV; ++i) xv[i] = xok ? xsrc[ks * (kRmBK / 8) + i] : make_uint4(0u, 0u, 0u, 0u);
    };
    auto products = [&]() __attribute__((always_inline)) {
        if (ng == 2) {
#pragma unroll
            for (int kk = 0; kk < kRmBK / 16; ++kk) {
                const wmma_h16 a0 = rm_frag(Xs + (m0 + (lane & 15)) * kRmLd + kk * 16);
                const wmma_h16 a1 = rm_frag(Xs + (m1 + (lane & 15)) * kRmLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wr = GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2)) : 64 * nh + 16 * j;
                    const wmma_h16 b = rm_frag(Ws + (wr + (lane & 15)) * kRmLd + kk * 16);
                    acc[j] = wmma_f16(a0, b, acc[j]);
                    if (mine1(j)) acc[4 * (G - 1) + j] = wmma_f16(a1, b, acc[4 * (G - 1) + j]);
                }
            }
        } else if (ng == 1) {
#pragma unroll
            for (int kk = 0; kk < kRmBK / 16; ++kk) {
                const wmma_h16 a0 = rm_frag(Xs + (m0 + (lane & 15)) * kRmLd + kk * 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (!mine0(j)) continue;
                    const int wr = GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2)) : 64 * nh + 16 * j;
                    acc[j] = wmma_f16(a0, rm_frag(Ws + (wr + (lane & 15)) * kRmLd + kk * 16), acc[j]);
                }
            }
        }
    };
    if constexpr (rp_blk<TY>) {
        if constexpr (TY == kIQ1_S) {
            for (int i = tid; i < 2048; i += 128) Gs[i] = __ldg(ik2_iq::dev::iq1s_grid_gpu + i);
        } else {
            for (int i = tid; i < 256; i += 128) {
                const uint64_t g = iq2xxs_grid_at(i);
                Gs[2 * i] = (uint32_t) g, Gs[2 * i + 1] = (uint32_t) (g >> 32);
            }
        }
        uint32_t bw[rp_nbw<TY>];
        rp_load_blk<TY>(wrow, 0, bw);
        for (int kb = 0; kb < nk / 4; ++kb) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ks = 4 * kb + s;
                __syncthreads();   // (the previous step's reads of the tiles are done; the first: the grid is there)
                x_store();
                rp_store_blk<TY>(bw, s, Ws + tid * kRmLd, Gs);
                __syncthreads();
                if (ks + 1 < nk) {   // (the next step's bytes in flight under this one's products)
                    if (s == 3) rp_load_blk<TY>(wrow, kb + 1, bw);
                    x_load(ks + 1);
                }
                products();
            }
        }
    } else {
        uint32_t w[rm_nw<TY>];
        rm_load_w<TY>(wrow, 0, w);
        for (int ks = 0; ks < nk; ++ks) {
            __syncthreads();   // (the previous step's reads of the tiles are done)
            x_store();
            rm_store_w<TY>(w, ks, Ws + tid * kRmLd);
            __syncthreads();
            if (ks + 1 < nk) {   // (the next step's bytes in flight under this one's products)
                rm_load_w<TY>(wrow, ks + 1, w);
                x_load(ks + 1);
            }
            products();
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= ng) continue;
        const int mg = (g == 0) ? m0 : m1;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = blockIdx.x * 64 + 32 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m >= nrows) continue;
                    const int r = row0 + m;
                    const float g_ = acc[4 * g + j][i] * sg[r], u = acc[4 * g + j + 2][i] * su[r];
                    h16[(size_t) r * F + col] =
                        f2h(gcap * tanhf(g_ / gcap) * (1.0f / (1.0f + expf(-g_))) * ucap * tanhf(u / ucap));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m < nrows) y32[(size_t) (row0 + m) * C + col] = acc[4 * g + j][i];
                }
            }
        }
    }
#else
    __trap();   // (never launched: experts_rdna_available() is false without the matrix cores)
#endif
}

template <bool GU, int G, class... A>
void rp_launch(int ty, dim3 g, cudaStream_t s, A... a) {
    switch (ty) {
    case kNVFP4: experts_rdna_pf_kernel<kNVFP4, GU, G><<<g, 128, 0, s>>>(a...); break;
    case kQ8_0: experts_rdna_pf_kernel<kQ8_0, GU, G><<<g, 128, 0, s>>>(a...); break;
    case kIQ2_XXS: experts_rdna_pf_kernel<kIQ2_XXS, GU, G><<<g, 128, 0, s>>>(a...); break;
    case kIQ2_XS: experts_rdna_pf_kernel<kIQ2_XS, GU, G><<<g, 128, 0, s>>>(a...); break;
    case kIQ1_S: experts_rdna_pf_kernel<kIQ1_S, GU, G><<<g, 128, 0, s>>>(a...); break;
    case kIQ1_M: experts_rdna_pf_kernel<kIQ1_M, GU, G><<<g, 128, 0, s>>>(a...); break;
    case kRmF16: experts_rdna_pf_kernel<kRmF16, GU, G><<<g, 128, 0, s>>>(a...); break;
    default: std::fprintf(stderr, "ik2: experts_rdna_pf: block type %d\n", ty), std::abort();
    }
}

// Fast RDNA3 prefill expert kernel for IQ1_S / IQ2_XXS: drops Gs[2048] from LDS (27.6 KB -> 2 WGs/CU), uses
// precomputed half2 LUTs (32 KB IQ1_S / 4 KB IQ2_XXS) with __hfma2 / __hmul2 + lds_sync().
// Off in unit tests / exact mode; enabled via experts_rdna_pf_fast_set(1) + experts_rdna_pf_fast_init().
__host__ __device__ __forceinline__ __half2 rp_u2h2(uint32_t u) { __half2 h; __builtin_memcpy(&h, &u, 4); return h; }
__host__ __device__ __forceinline__ uint32_t rp_h22u(__half2 h) { uint32_t u; __builtin_memcpy(&u, &h, 4); return u; }
#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 rp_frag_swiz(const uint4* base_row, int r, int kk) {
    const uint4 v0 = base_row[(2 * kk) ^ (r & 7)];
    const uint4 v1 = base_row[(2 * kk + 1) ^ (r & 7)];
    maya::kernels::wmma_h16 f;
    __builtin_memcpy((char*) &f, &v0, 16);
    __builtin_memcpy((char*) &f + 16, &v1, 16);
    return f;
}
#endif

template <int TY, bool GU, int G, bool OUT16 = false>
__global__ void __launch_bounds__(128)
experts_rdna_pf_fast_kernel(const uint8_t* const* __restrict__ eptr, const int4* __restrict__ tiles, size_t off,
                            size_t rb, const uint16_t* __restrict__ x16, int K, int F, int C,
                            const float* __restrict__ sg, const float* __restrict__ su, float gcap, float ucap,
                            uint16_t* __restrict__ h16, float* __restrict__ y32, const uint4* __restrict__ h2lut) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 32 * G, XV = 2 * G;
    __shared__ __align__(16) uint4 Xs[BM * 8];
    __shared__ __align__(16) uint4 Ws[kRmBN * 8];
    __shared__ __align__(16) uint4 Sm[TY == kIQ2_XXS ? 128 : 1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, mh = warp & 1, nh = warp >> 1;
    if constexpr (TY == kIQ2_XXS) {
        const uint32_t s7 = (uint32_t) tid;
        const uint32_t sg_ = s7 | ((uint32_t) (__builtin_popcount(s7) & 1) << 7);
        Sm[tid] = make_uint4(((sg_ & 1u) << 15) | ((sg_ & 2u) << 30),
                             ((sg_ & 4u) << 13) | ((sg_ & 8u) << 28),
                             ((sg_ & 16u) << 11) | ((sg_ & 32u) << 26),
                             ((sg_ & 64u) << 9) | ((sg_ & 128u) << 24));
    }
    const int4 tl = tiles[blockIdx.y];
    const int row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = eptr[tl.x];
    const uint8_t* wrow;
    if constexpr (GU) {
        const int r0 = blockIdx.x * 64;
        wrow = blob + (tid < 64 ? 0 : off) + (size_t) (r0 + (tid & 63)) * rb;
    } else {
        wrow = blob + off + (size_t) (blockIdx.x * 128 + tid) * rb;
    }
    const int xr = tid / (4 / G), xc4 = (tid % (4 / G)) * XV;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (row0 + (xok ? xr : 0)) * K) + xc4;
    const int nk = K / kRmBK;
    const bool sm = nrows <= 16;
    const bool mid3 = (G == 2) && nrows > 32 && nrows <= 48;
    const int m0 = sm ? 0 : 16 * mh;
    const int m1 = mid3 ? 32 : (32 + 16 * mh);
    const int ng = sm ? 1 : (G == 2 && (mid3 || nrows > m1) ? 2 : (nrows > m0 ? 1 : 0));
    auto mine_sm = [&](int j) __attribute__((always_inline)) { return GU ? (j & 1) == mh : (j >> 1) == mh; };
    auto mine0 = [&](int j) __attribute__((always_inline)) { return !sm || mine_sm(j); };
    auto mine1 = [&](int j) __attribute__((always_inline)) { return !mid3 || mine_sm(j); };
    uint4 xv[XV];
#pragma unroll
    for (int i = 0; i < XV; ++i) xv[i] = xok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);
    wmma_f8 acc[4 * G];
#pragma unroll
    for (int j = 0; j < 4 * G; ++j) acc[j] = wmma_f8{};
    uint32_t bw[rp_nbw<TY>];
    rp_load_blk<TY>(wrow, 0, bw);
    const int wr_s = tid & 7, xr_s = xr & 7;
    for (int kb = 0; kb < nk / 4; ++kb) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ks = 4 * kb + s;
            lds_sync();
#pragma unroll
            for (int i = 0; i < XV; ++i) Xs[xr * 8 + ((xc4 + i) ^ xr_s)] = xv[i];
            const float d = half_bits_to_float((uint16_t) bw[0]);
            uint4* d4 = Ws + tid * 8;
            if constexpr (TY == kIQ1_S) {
                const uint32_t qh = (bw[8 + s] >> 16) | (bw[9 + s] << 16);
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const uint32_t q = (bw[2 * s + sb] >> 16) | (bw[2 * s + sb + 1] << 16);
                    const uint32_t hh = (qh >> (16 * sb)) & 0xFFFFu;
                    const float dl = d * (float) (2 * (int) ((hh >> 12) & 7u) + 1);
                    const float d8 = (hh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const __half2 hdl = __half2half2(__float2half(dl));
                    const __half2 hoff = __half2half2(__float2half(dl * d8));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint4 g = __ldg(h2lut + (((q >> (8 * l)) & 0xFFu) | (((hh >> (3 * l)) & 7u) << 8)));
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            rp_h22u(__hfma2(rp_u2h2(g.x), hdl, hoff)),
                            rp_h22u(__hfma2(rp_u2h2(g.y), hdl, hoff)),
                            rp_h22u(__hfma2(rp_u2h2(g.z), hdl, hoff)),
                            rp_h22u(__hfma2(rp_u2h2(g.w), hdl, hoff)));
                    }
                }
            } else {
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const int i = 4 * s + 2 * sb;
                    const uint32_t qw = (bw[i] >> 16) | (bw[i + 1] << 16);
                    const uint32_t aux = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
                    const __half2 hdb = __half2half2(__float2half(d * (0.5f + (float) (aux >> 28))));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint4 g = __ldg(h2lut + ((qw >> (8 * l)) & 0xFFu));
                        const uint4 sm_ = Sm[(aux >> (7 * l)) & 127u];
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            rp_h22u(__hmul2(rp_u2h2(g.x ^ sm_.x), hdb)),
                            rp_h22u(__hmul2(rp_u2h2(g.y ^ sm_.y), hdb)),
                            rp_h22u(__hmul2(rp_u2h2(g.z ^ sm_.z), hdb)),
                            rp_h22u(__hmul2(rp_u2h2(g.w ^ sm_.w), hdb)));
                    }
                }
            }
            lds_sync();
            if (ks + 1 < nk) {
                if (s == 3) rp_load_blk<TY>(wrow, kb + 1, bw);
#pragma unroll
                for (int i = 0; i < XV; ++i) xv[i] = xok ? xsrc[(ks + 1) * (kRmBK / 8) + i] : make_uint4(0u, 0u, 0u, 0u);
            }
            if (ng == 2) {
                const int rA = m0 + (lane & 15), rB = m1 + (lane & 15);
#pragma unroll
                for (int kk = 0; kk < kRmBK / 16; ++kk) {
                    const wmma_h16 a0 = rp_frag_swiz(Xs + rA * 8, rA, kk);
                    const wmma_h16 a1 = rp_frag_swiz(Xs + rB * 8, rB, kk);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int wr = (GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2)) : 64 * nh + 16 * j) + (lane & 15);
                        const wmma_h16 b = rp_frag_swiz(Ws + wr * 8, wr, kk);
                        acc[j] = wmma_f16(a0, b, acc[j]);
                        if (mine1(j)) acc[4 * (G - 1) + j] = wmma_f16(a1, b, acc[4 * (G - 1) + j]);
                    }
                }
            } else if (ng == 1) {
                const int rA = m0 + (lane & 15);
#pragma unroll
                for (int kk = 0; kk < kRmBK / 16; ++kk) {
                    const wmma_h16 a0 = rp_frag_swiz(Xs + rA * 8, rA, kk);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (!mine0(j)) continue;
                        const int wr = (GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2)) : 64 * nh + 16 * j) + (lane & 15);
                        acc[j] = wmma_f16(a0, rp_frag_swiz(Ws + wr * 8, wr, kk), acc[j]);
                    }
                }
            }
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= ng) continue;
        const int mg = (g == 0) ? m0 : m1;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = blockIdx.x * 64 + 32 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m >= nrows) continue;
                    const int r = row0 + m;
                    const float g_ = acc[4 * g + j][i] * sg[r], u = acc[4 * g + j + 2][i] * su[r];
                    h16[(size_t) r * F + col] =
                        f2h(gcap * tanhf(g_ / gcap) * (1.0f / (1.0f + expf(-g_))) * ucap * tanhf(u / ucap));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m < nrows) {
                        if constexpr (OUT16) ((uint16_t*) y32)[(size_t) (row0 + m) * C + col] = f2h(acc[4 * g + j][i]);
                        else y32[(size_t) (row0 + m) * C + col] = acc[4 * g + j][i];
                    }
                }
            }
        }
    }
#else
    __trap();
#endif
}

// High-occupancy BM=16 XOR-swizzled kernel for nrows <= 16 (18.4 KB IQ1_S / 20.5 KB IQ2_XXS -> 3 WGs/WGP!)
template <int TY, bool GU, bool OUT16 = false>
__global__ void __launch_bounds__(128, 3)
experts_rdna_pf_sm16_kernel(const uint8_t* const* __restrict__ eptr, const int4* __restrict__ tiles, size_t off,
                            size_t rb, const uint16_t* __restrict__ x16, int K, int F, int C,
                            const float* __restrict__ sg, const float* __restrict__ su, float gcap, float ucap,
                            uint16_t* __restrict__ h16, float* __restrict__ y32, const uint4* __restrict__ h2lut) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) uint4 Xs[16 * 8];
    __shared__ __align__(16) uint4 Ws[kRmBN * 8];
    __shared__ __align__(16) uint4 Sm[TY == kIQ2_XXS ? 128 : 1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, mh = warp & 1, nh = warp >> 1;
    if constexpr (TY == kIQ2_XXS) {
        const uint32_t s7 = (uint32_t) tid;
        const uint32_t sg_ = s7 | ((uint32_t) (__builtin_popcount(s7) & 1) << 7);
        Sm[tid] = make_uint4(((sg_ & 1u) << 15) | ((sg_ & 2u) << 30),
                             ((sg_ & 4u) << 13) | ((sg_ & 8u) << 28),
                             ((sg_ & 16u) << 11) | ((sg_ & 32u) << 26),
                             ((sg_ & 64u) << 9) | ((sg_ & 128u) << 24));
    }
    const int4 tl = tiles[blockIdx.y];
    const int row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = eptr[tl.x];
    const uint8_t* wrow;
    if constexpr (GU) {
        const int r0 = blockIdx.x * 64;
        wrow = blob + (tid < 64 ? 0 : off) + (size_t) (r0 + (tid & 63)) * rb;
    } else {
        wrow = blob + off + (size_t) (blockIdx.x * 128 + tid) * rb;
    }
    const int xr = tid >> 3, xc4 = tid & 7;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (row0 + (xok ? xr : 0)) * K) + xc4;
    const int nk = K / kRmBK;
    uint4 xv = xok ? xsrc[0] : make_uint4(0u, 0u, 0u, 0u);
    wmma_f8 acc0 = wmma_f8{}, acc1 = wmma_f8{};
    uint32_t bw[rp_nbw<TY>];
    rp_load_blk<TY>(wrow, 0, bw);
    const int wr_s = tid & 7, xr_s = xr & 7;
    const int mr = lane & 15;
    const int w0 = GU ? (32 * nh + 16 * mh + mr) : (64 * nh + 32 * mh + mr);
    const int w1 = GU ? (64 + w0) : (w0 + 16);
    for (int kb = 0; kb < nk / 4; ++kb) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ks = 4 * kb + s;
            lds_sync();
            Xs[xr * 8 + (xc4 ^ xr_s)] = xv;
            const float d = half_bits_to_float((uint16_t) bw[0]);
            uint4* d4 = Ws + tid * 8;
            if constexpr (TY == kIQ1_S) {
                const uint32_t qh = (bw[8 + s] >> 16) | (bw[9 + s] << 16);
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const uint32_t q = (bw[2 * s + sb] >> 16) | (bw[2 * s + sb + 1] << 16);
                    const uint32_t hh = (qh >> (16 * sb)) & 0xFFFFu;
                    const float dl = d * (float) (2 * (int) ((hh >> 12) & 7u) + 1);
                    const float d8 = (hh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                    const __half2 hdl = __half2half2(__float2half(dl));
                    const __half2 hoff = __half2half2(__float2half(dl * d8));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint4 g = __ldg(h2lut + (((q >> (8 * l)) & 0xFFu) | (((hh >> (3 * l)) & 7u) << 8)));
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            rp_h22u(__hfma2(rp_u2h2(g.x), hdl, hoff)),
                            rp_h22u(__hfma2(rp_u2h2(g.y), hdl, hoff)),
                            rp_h22u(__hfma2(rp_u2h2(g.z), hdl, hoff)),
                            rp_h22u(__hfma2(rp_u2h2(g.w), hdl, hoff)));
                    }
                }
            } else {
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const int i = 4 * s + 2 * sb;
                    const uint32_t qw = (bw[i] >> 16) | (bw[i + 1] << 16);
                    const uint32_t aux = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
                    const __half2 hdb = __half2half2(__float2half(d * (0.5f + (float) (aux >> 28))));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint4 g = __ldg(h2lut + ((qw >> (8 * l)) & 0xFFu));
                        const uint4 sm_ = Sm[(aux >> (7 * l)) & 127u];
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            rp_h22u(__hmul2(rp_u2h2(g.x ^ sm_.x), hdb)),
                            rp_h22u(__hmul2(rp_u2h2(g.y ^ sm_.y), hdb)),
                            rp_h22u(__hmul2(rp_u2h2(g.z ^ sm_.z), hdb)),
                            rp_h22u(__hmul2(rp_u2h2(g.w ^ sm_.w), hdb)));
                    }
                }
            }
            lds_sync();
            if (ks + 1 < nk) {
                if (s == 3) rp_load_blk<TY>(wrow, kb + 1, bw);
                xv = xok ? xsrc[(ks + 1) * (kRmBK / 8)] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int kk = 0; kk < kRmBK / 16; ++kk) {
                const wmma_h16 a0 = rp_frag_swiz(Xs + mr * 8, mr, kk);
                acc0 = wmma_f16(a0, rp_frag_swiz(Ws + w0 * 8, w0, kk), acc0);
                acc1 = wmma_f16(a0, rp_frag_swiz(Ws + w1 * 8, w1, kk), acc1);
            }
        }
    }
    const int hi = lane >> 4;
    if constexpr (GU) {
        const int col = blockIdx.x * 64 + 32 * nh + 16 * mh + mr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = wmma_row(i, hi);
            if (m >= nrows) continue;
            const int r = row0 + m;
            const float g_ = acc0[i] * sg[r], u = acc1[i] * su[r];
            h16[(size_t) r * F + col] =
                f2h(gcap * tanhf(g_ / gcap) * (1.0f / (1.0f + expf(-g_))) * ucap * tanhf(u / ucap));
        }
    } else {
        const int col0 = blockIdx.x * 128 + 64 * nh + 32 * mh + mr;
        const int col1 = col0 + 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = wmma_row(i, hi);
            if (m < nrows) {
                if constexpr (OUT16) {
                    ((uint16_t*) y32)[(size_t) (row0 + m) * C + col0] = f2h(acc0[i]);
                    ((uint16_t*) y32)[(size_t) (row0 + m) * C + col1] = f2h(acc1[i]);
                } else {
                    y32[(size_t) (row0 + m) * C + col0] = acc0[i];
                    y32[(size_t) (row0 + m) * C + col1] = acc1[i];
                }
            }
        }
    }
#else
    __trap();
#endif
}

int g_rp_fast = 0;
uint4* g_rp_iq1s_h2[16] = {};
uint4* g_rp_iq2xxs_h2[16] = {};

int g_rp_set = -1;   // (the tests' setting; -1: the default)
int rp_mode() {
    static const int def = [] {
        const char* v = std::getenv("IK2_RDNA_PF");
        return v ? std::max(0, std::min(3, std::atoi(v))) : 2;
    }();
    return g_rp_set >= 0 ? g_rp_set : def;
}

int g_rp_tr = 32;   // (the rows a tile holds in the launches that follow: experts_rdna_tile_rows' last answer)
// the launch on these kernels (false: the old kernel's turn)
template <bool GU, class... A>
bool rp_run(int ty, dim3 g, cudaStream_t s, A... a) {
    if (rp_mode() == 0) return false;
    if (g_rp_fast && (ty == kIQ1_S || ty == kIQ2_XXS)) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        const uint4* lut = (dev >= 0 && dev < 16) ? (ty == kIQ1_S ? g_rp_iq1s_h2[dev] : g_rp_iq2xxs_h2[dev]) : nullptr;
        if (lut) {
            if (ty == kIQ1_S) {
                if (g_rp_tr == 64) experts_rdna_pf_fast_kernel<kIQ1_S, GU, 2><<<g, 128, 0, s>>>(a..., lut);
                else experts_rdna_pf_fast_kernel<kIQ1_S, GU, 1><<<g, 128, 0, s>>>(a..., lut);
            } else {
                if (g_rp_tr == 64) experts_rdna_pf_fast_kernel<kIQ2_XXS, GU, 2><<<g, 128, 0, s>>>(a..., lut);
                else experts_rdna_pf_fast_kernel<kIQ2_XXS, GU, 1><<<g, 128, 0, s>>>(a..., lut);
            }
            return true;
        }
    }
    if (g_rp_tr == 64) rp_launch<GU, 2>(ty, g, s, a...);
    else rp_launch<GU, 1>(ty, g, s, a...);
    return true;
}

template <class... A>
bool rp_run_down_f16(int ty, dim3 g, cudaStream_t s, A... a) {
    if (rp_mode() == 0 || !g_rp_fast || (ty != kIQ1_S && ty != kIQ2_XXS)) return false;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    const uint4* lut = (dev >= 0 && dev < 16) ? (ty == kIQ1_S ? g_rp_iq1s_h2[dev] : g_rp_iq2xxs_h2[dev]) : nullptr;
    if (!lut) return false;
    if (ty == kIQ1_S) {
        if (g_rp_tr == 64) experts_rdna_pf_fast_kernel<kIQ1_S, false, 2, true><<<g, 128, 0, s>>>(a..., lut);
        else experts_rdna_pf_fast_kernel<kIQ1_S, false, 1, true><<<g, 128, 0, s>>>(a..., lut);
    } else {
        if (g_rp_tr == 64) experts_rdna_pf_fast_kernel<kIQ2_XXS, false, 2, true><<<g, 128, 0, s>>>(a..., lut);
        else experts_rdna_pf_fast_kernel<kIQ2_XXS, false, 1, true><<<g, 128, 0, s>>>(a..., lut);
    }
    return true;
}

template <bool GU, bool OUT16, class... A>
bool rp_run_sm16(int ty, dim3 g, cudaStream_t s, A... a) {
    if (rp_mode() == 0 || !g_rp_fast || (ty != kIQ1_S && ty != kIQ2_XXS)) return false;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    const uint4* lut = (dev >= 0 && dev < 16) ? (ty == kIQ1_S ? g_rp_iq1s_h2[dev] : g_rp_iq2xxs_h2[dev]) : nullptr;
    if (!lut) return false;
    if (ty == kIQ1_S) experts_rdna_pf_sm16_kernel<kIQ1_S, GU, OUT16><<<g, 128, 0, s>>>(a..., lut);
    else experts_rdna_pf_sm16_kernel<kIQ2_XXS, GU, OUT16><<<g, 128, 0, s>>>(a..., lut);
    return true;
}

}  // namespace

void experts_rdna_pf_set(int mode) { g_rp_set = mode < 0 ? -1 : std::min(3, mode); }
void experts_rdna_pf_fast_set(int on) { g_rp_fast = on; }
void experts_rdna_pf_fast_init() {
#if !defined(MAYA_HIP_WAVE64)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
    if (g_rp_iq1s_h2[dev]) return;
    cudaDeviceProp dp{};
    if (cudaGetDeviceProperties(&dp, dev) != cudaSuccess || dp.major < 11) return;
    uint4 h1[2048], h2[256];
    for (int i = 0; i < 2048; ++i) {
        const uint64_t g = ik2_iq::host::iq1s_grid[i];
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = (float) (int8_t) (g >> (8 * j));
        h1[i] = make_uint4(rp_h22u(__floats2half2_rn(v[0], v[1])), rp_h22u(__floats2half2_rn(v[2], v[3])),
                           rp_h22u(__floats2half2_rn(v[4], v[5])), rp_h22u(__floats2half2_rn(v[6], v[7])));
    }
    for (int i = 0; i < 256; ++i) {
        const uint64_t g = ik2_iq::host::iq2xxs_grid[i];
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = (float) (uint8_t) (g >> (8 * j)) * 0.25f;
        h2[i] = make_uint4(rp_h22u(__floats2half2_rn(v[0], v[1])), rp_h22u(__floats2half2_rn(v[2], v[3])),
                           rp_h22u(__floats2half2_rn(v[4], v[5])), rp_h22u(__floats2half2_rn(v[6], v[7])));
    }
    uint4 *d1 = nullptr, *d2 = nullptr;
    if (cudaMalloc(&d1, sizeof(h1)) != cudaSuccess || cudaMalloc(&d2, sizeof(h2)) != cudaSuccess) {
        if (d1) (void) cudaFree(d1);
        if (d2) (void) cudaFree(d2);
        (void) cudaGetLastError();
        return;
    }
    (void) cudaMemcpy(d1, h1, sizeof(h1), cudaMemcpyHostToDevice);
    (void) cudaMemcpy(d2, h2, sizeof(h2), cudaMemcpyHostToDevice);
    g_rp_iq1s_h2[dev] = d1;
    g_rp_iq2xxs_h2[dev] = d2;
#endif
}
// (64-row tiles when they are at most three quarters as many as 32-row ones, from the chunk's own counts: a block of
//  64 rows costs more than one of 32 when its second half is empty.  IK2_RDNA_PF_Q: the rule in twelfths, a
//  measurement (default 9).  A layer timed on its own - ik2_rdna_pf_test, IQ1_S, IQ2_XXS and NVFP4 over chunk
//  lengths - has the two tilings cross near 7 twelfths since the small tiles share their products; whole prompts of
//  400 to 12,000 tokens read the same with 7, with 9 and with 32-row tiles always, so the rule was left as it was)
int experts_rdna_tile_rows(int n32, int n64) {
    static const int q_env = [] {
        const char* v = std::getenv("IK2_RDNA_PF_Q");
        return v ? std::max(0, std::min(12, std::atoi(v))) : -1;
    }();
    const int q = q_env >= 0 ? q_env : (g_rp_fast ? 12 : 9);
    g_rp_tr = rp_mode() == 3 || (rp_mode() == 2 && (long long) n64 * 12 <= (long long) n32 * q) ? 64 : 32;
    return g_rp_tr;
}
