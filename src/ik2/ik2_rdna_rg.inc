// src/ik2/ik2_rdna_rg.inc - AMD (HIP) only: a short prompt's expert groups (experts_gate_up_swiglu_g /
// experts_down_g: a prompt of up to 96 tokens, an expert's rows read once for the tokens that picked it) for IQ1_S and
// IQ2_XXS.  The generic group kernels have no branch for these types: every value goes through decode_value on its
// own - six byte loads, a software FP16 conversion and a table read a value - which a Radeon 8065S runs at about
// nine times the one-token kernels' price a pick (nine tenths of an 86-token prompt's time).  Here a lane loads a row's 256-value block
// once (ik2_rdna_pf.inc's rp_load_blk), takes its 8 values of the block (value 32 ib + lane of sub-block ib, as the
// generic loop walks them) from 8 grid reads, a gate row and its up row (or two down rows) share each input load,
// and a group's members go 4, 2 or 1 at a time against the same decoded values.
// Every sum is the generic kernels': a lane's values in the same order, each the same float (decode_value's own
// expression), added the way this compiler adds them there (RG_FMA: fused), the lanes' butterfly, the SwiGLU line as
// ik2_rdna_iq.inc keeps it - tests/ik2_rdna_iq_test.cu holds h and y to the generic group kernels in every bit.
// IK2_RDNA_RG=0 (or IK2_RDNA_IQ_ROWS=0): the generic group kernels.  Other types (IQ1_M, NVFP4, ...): the generic ones.
// (ik2_rdna_iq.inc includes this at its end; AMD builds only)

#ifndef RG_FMA
#define RG_FMA 1   // (0: a rounded product added - the test says which the generic kernels are)
#endif
#ifndef RG_ROWS_GU
#define RG_ROWS_GU 2   // (gate, up) row pairs a wave
#endif
#ifndef RG_ROWS_DN
#define RG_ROWS_DN 4   // down rows a wave (in pairs)
#endif

namespace {

constexpr int kRgW = 4;   // waves a block, each on its own (no shared memory, no barrier)

// the grid word a lane needs for sub-block ib of a block (its words bw): its group l = lane / 8, its value j = lane % 8
template <int TY, int N>
__device__ __forceinline__ uint32_t rg_grid(const uint32_t (&bw)[N], int ib, int l, int j) {
    if constexpr (TY == kIQ1_S) {
        const uint32_t q = (bw[ib] >> 16) | (bw[ib + 1] << 16);
        const uint32_t hh = (ib & 1) ? bw[9 + (ib >> 1)] & 0xFFFFu : bw[8 + (ib >> 1)] >> 16;
        return __ldg(ik2_iq::dev::iq1s_grid_gpu + (((q >> (8 * l)) & 0xFFu) | (((hh >> (3 * l)) & 7u) << 8)));
    } else {
        const uint32_t qw = (bw[2 * ib] >> 16) | (bw[2 * ib + 1] << 16);
        return __ldg((const uint32_t*) ik2_iq::dev::iq2xxs_grid + 2 * ((qw >> (8 * l)) & 0xFFu) + (j >> 2));
    }
}
// decode_value's float for value 32 ib + lane of the block (d: its scale, gw: rg_grid's word)
template <int TY, int N>
__device__ __forceinline__ float rg_val(const uint32_t (&bw)[N], float d, uint32_t gw, int ib, int l, int j) {
#pragma clang fp contract(off)
    if constexpr (TY == kIQ1_S) {
        const uint32_t hh = (ib & 1) ? bw[9 + (ib >> 1)] & 0xFFFFu : bw[8 + (ib >> 1)] >> 16;
        const float dl = d * (float) (2 * (int) ((hh >> 12) & 7u) + 1);
        const float delta = (hh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        const int g = (int) ((gw >> (8 * (j & 3) + 4 * (j >> 2))) & 0xFu) - 1;
        return dl * ((float) g + delta);
    } else {
        const uint32_t aux = (bw[2 * ib + 1] >> 16) | (bw[2 * ib + 2] << 16);
        const float db = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint32_t sg = iq_signs8((aux >> (7 * l)) & 127u);
        return db * (float) ((gw >> (8 * (j & 3))) & 0xFFu) * (((sg >> j) & 1u) ? -1.0f : 1.0f);
    }
}
__device__ __forceinline__ float rg_x(const float* p) { return __ldg(p); }
__device__ __forceinline__ float rg_x(const uint16_t* p) { return h2f(__ldg(p)); }
__device__ __forceinline__ float rg_acc(float w, float x, float a) {
#pragma clang fp contract(off)
#if RG_FMA
    return __builtin_fmaf(w, x, a);
#else
    return a + w * x;
#endif
}

// the lanes' sums of two rows (w0 of type TY0, w1 of TY1; K values each) against NM inputs: row_dot_multi's lane sums
// before the butterfly - lane L: values L, L + 32, ... in turn
template <int TY0, int TY1, int NM, class XT>
__device__ __forceinline__ void rg_pair(const uint8_t* w0, const uint8_t* w1, const XT* const (&xs)[NM], int K,
                                        float (&a0)[NM], float (&a1)[NM]) {
    const int lane = threadIdx.x & 31, l = lane >> 3, j = lane & 7;
#pragma unroll
    for (int m = 0; m < NM; ++m) a0[m] = 0.0f, a1[m] = 0.0f;
    uint32_t b0[rp_nbw<TY0>], b1[rp_nbw<TY1>];
    rp_load_blk<TY0>(w0, 0, b0);
    rp_load_blk<TY1>(w1, 0, b1);
    const int nb = K / 256;
    for (int kb = 0; kb < nb; ++kb) {
        // (a block's loads all in flight before its arithmetic: the 16 grid words, the inputs' 8 values a member)
        uint32_t g0[8], g1[8];
        float xv[8][NM];
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            g0[ib] = rg_grid<TY0>(b0, ib, l, j), g1[ib] = rg_grid<TY1>(b1, ib, l, j);
#pragma unroll
            for (int m = 0; m < NM; ++m) xv[ib][m] = rg_x(xs[m] + (size_t) kb * 256 + 32 * ib + lane);
        }
        const float d0 = h2f((uint16_t) b0[0]), d1 = h2f((uint16_t) b1[0]);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const float v0 = rg_val<TY0>(b0, d0, g0[ib], ib, l, j), v1 = rg_val<TY1>(b1, d1, g1[ib], ib, l, j);
#pragma unroll
            for (int m = 0; m < NM; ++m) a0[m] = rg_acc(v0, xv[ib][m], a0[m]), a1[m] = rg_acc(v1, xv[ib][m], a1[m]);
        }
        if (kb + 1 < nb) {
            rp_load_blk<TY0>(w0, kb + 1, b0);
            rp_load_blk<TY1>(w1, kb + 1, b1);
        }
    }
}

// gate row r and up row r of a group against members m0 .. m0 + NM - 1 (the first `live` are written)
template <int TYG, int TYU, int NM>
__device__ __forceinline__ void rg_gu_pass(const uint8_t* wg, const uint8_t* wu, int r, int C, int F,
                                           const float* x, const int* tok, const int* row, int m0, int live,
                                           const float* sg, const float* su, float gcap, float ucap, uint16_t* h) {
    const int lane = threadIdx.x & 31;
    const float* xs[NM];
#pragma unroll
    for (int m = 0; m < NM; ++m) xs[m] = x + (size_t) tok[m0 + (m < live ? m : 0)] * C;
    float ag[NM], au[NM];
    rg_pair<TYG, TYU, NM, float>(wg, wu, xs, C, ag, au);
    // lane m holds member m's sums, scales and place in h; lane 0 takes them in turn (ik2_rdna_iq.inc's way: the
    // SwiGLU expression once, in lane 0, in a loop that is not unrolled - its bits depend on how it is written)
    float vg = 0.0f, vu = 0.0f, sgl = 1.0f, sul = 1.0f;
    uint32_t ro = 0u;
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        const float tg = rq_wsum(ag[m]), tu = rq_wsum(au[m]);
        if (lane == m) {
            const int slot = row[m0 + (m < live ? m : 0)];
            vg = tg, vu = tu, ro = (uint32_t) slot;
            sgl = sg ? sg[slot] : 1.0f, sul = su ? su[slot] : 1.0f;
        }
    }
#pragma clang loop unroll(disable)
    for (int i = 0; i < live; ++i) {
        const float cg = __shfl_sync(0xffffffffu, vg, i), cu = __shfl_sync(0xffffffffu, vu, i);
        const float csg = __shfl_sync(0xffffffffu, sgl, i), csu = __shfl_sync(0xffffffffu, sul, i);
        const uint32_t cro = __shfl_sync(0xffffffffu, ro, i);
        if (lane == 0) {
            const float g = cg * csg, u = cu * csu;
            h[(size_t) cro * F + r] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
        }
    }
}

// grid (F / (W R), groups): group g = blob[g], n[g] members, their input rows tok[g][m], their slots row[g][m]
template <int TYG, int TYU>
__global__ void __launch_bounds__(kRgW * 32)
rg_gu_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ tok_g,
             const int* __restrict__ row_g, size_t eb0, const float* __restrict__ x, int C, int F, size_t rbg,
             size_t rbu, const float* __restrict__ sg, const float* __restrict__ su, float gcap, float ucap,
             uint16_t* __restrict__ h) {
    const int grp = blockIdx.y, n = min(n_g[grp], kGroupMax);
    if (n <= 0) return;
    const uint8_t* bl = blob[grp];
    const int* tok = tok_g + grp * kGroupMax;
    const int* row = row_g + grp * kGroupMax;
    for (int jr = 0; jr < RG_ROWS_GU; ++jr) {
        const int r = (blockIdx.x * kRgW + (threadIdx.x >> 5)) * RG_ROWS_GU + jr;
        if (r >= F) break;
        const uint8_t* wg = bl + (size_t) r * rbg;
        const uint8_t* wu = bl + eb0 + (size_t) r * rbu;
        for (int m = 0; m < n;) {
            const int left = n - m;
            if (left >= 3) {
                rg_gu_pass<TYG, TYU, 4>(wg, wu, r, C, F, x, tok, row, m, min(left, 4), sg, su, gcap, ucap, h);
                m += 4;
            } else if (left == 2) {
                rg_gu_pass<TYG, TYU, 2>(wg, wu, r, C, F, x, tok, row, m, 2, sg, su, gcap, ucap, h);
                m += 2;
            } else {
                rg_gu_pass<TYG, TYU, 1>(wg, wu, r, C, F, x, tok, row, m, 1, sg, su, gcap, ucap, h);
                m += 1;
            }
        }
    }
}

// down rows r and r + 1 of a group against members m0 .. (their rows of h; y[slot][row])
template <int TY, int NM>
__device__ __forceinline__ void rg_down_pass(const uint8_t* w, size_t rb, int r, int C, int F, const uint16_t* h,
                                             const int* row, int m0, int live, float* y) {
    const int lane = threadIdx.x & 31;
    const bool two = r + 1 < C;
    const uint16_t* xs[NM];
#pragma unroll
    for (int m = 0; m < NM; ++m) xs[m] = h + (size_t) row[m0 + (m < live ? m : 0)] * F;
    float a0[NM], a1[NM];
    rg_pair<TY, TY, NM, uint16_t>(w + (size_t) r * rb, w + (size_t) (two ? r + 1 : r) * rb, xs, F, a0, a1);
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        const float v0 = rq_wsum(a0[m]), v1 = rq_wsum(a1[m]);
        if (lane == 0 && m < live) {
            float* yp = y + (size_t) row[m0 + m] * C + r;
            yp[0] = v0;
            if (two) yp[1] = v1;
        }
    }
}

// grid (C / (W R), groups)
template <int TY>
__global__ void __launch_bounds__(kRgW * 32)
rg_down_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ row_g,
               size_t off_down, const uint16_t* __restrict__ h, int C, int F, size_t rb, float* __restrict__ y) {
    const int grp = blockIdx.y, n = min(n_g[grp], kGroupMax);
    if (n <= 0) return;
    const uint8_t* w = blob[grp] + off_down;
    const int* row = row_g + grp * kGroupMax;
    for (int jr = 0; jr < RG_ROWS_DN; jr += 2) {
        const int r = (blockIdx.x * kRgW + (threadIdx.x >> 5)) * RG_ROWS_DN + jr;
        if (r >= C) break;
        for (int m = 0; m < n;) {
            const int left = n - m;
            if (left >= 3) {
                rg_down_pass<TY, 4>(w, rb, r, C, F, h, row, m, min(left, 4), y);
                m += 4;
            } else if (left == 2) {
                rg_down_pass<TY, 2>(w, rb, r, C, F, h, row, m, 2, y);
                m += 2;
            } else {
                rg_down_pass<TY, 1>(w, rb, r, C, F, h, row, m, 1, y);
                m += 1;
            }
        }
    }
}

bool rg_on() {
    static const bool env = !(getenv("IK2_RDNA_RG") && !atoi(getenv("IK2_RDNA_RG")));
    return env && rq_on();
}
// (a row: whole 256-value blocks)
bool rg_fits(int ty, int K) { return rq_type(ty) && K % 256 == 0 && K >= 256; }

}  // namespace

// the launches: false = not these kernels' (the caller's generic ones run)
static bool rg_gu(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G, int ty_gate,
                  int ty_up, size_t eb0, const float* x, int C, int F, const float* sg, const float* su, float gcap,
                  float ucap, uint16_t* h, cudaStream_t s) {
    if (!rg_on() || !rg_fits(ty_gate, C) || !rg_fits(ty_up, C)) return false;
    const dim3 g((unsigned) ((F + kRgW * RG_ROWS_GU - 1) / (kRgW * RG_ROWS_GU)), (unsigned) G);
    const size_t rbg = mv_row_bytes(ty_gate, C), rbu = mv_row_bytes(ty_up, C);
#define IK2_RG_GU(TG, TU) \
    rg_gu_kernel<TG, TU><<<g, kRgW * 32, 0, s>>>(blob, n, tok, row, eb0, x, C, F, rbg, rbu, sg, su, gcap, ucap, h)
    if (ty_gate == kIQ1_S && ty_up == kIQ1_S) IK2_RG_GU(kIQ1_S, kIQ1_S);
    else if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) IK2_RG_GU(kIQ2_XXS, kIQ2_XXS);
    else if (ty_gate == kIQ1_S) IK2_RG_GU(kIQ1_S, kIQ2_XXS);
    else IK2_RG_GU(kIQ2_XXS, kIQ1_S);
#undef IK2_RG_GU
    check("rg_gu");
    return true;
}
static bool rg_down(const uint8_t* const* blob, const int* n, const int* row, int G, int ty_down, size_t off_down,
                    const uint16_t* h, int C, int F, float* y, cudaStream_t s) {
    if (!rg_on() || !rg_fits(ty_down, F)) return false;
    const dim3 g((unsigned) ((C + kRgW * RG_ROWS_DN - 1) / (kRgW * RG_ROWS_DN)), (unsigned) G);
    const size_t rb = mv_row_bytes(ty_down, F);
    if (ty_down == kIQ1_S) rg_down_kernel<kIQ1_S><<<g, kRgW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    else rg_down_kernel<kIQ2_XXS><<<g, kRgW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    check("rg_down");
    return true;
}
