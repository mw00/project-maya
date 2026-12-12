// src/ik2/ik2_rdna_iq.inc - maya-ik2 on AMD (HIP builds only: ik2_kernels.cu includes it inside ik2::k under
// MAYA_USE_HIP): a token's and a verify window's IQ1_S / IQ2_XXS experts, the generic kernels' rows to the bit
// (experts_gate_up_swiglu_kernel / experts_down_kernel and their window twins experts_*_mem_kernel: row_dot_2 /
// sub32_dot as this compiler builds them - lane l sums the sub-blocks l, l + 32, .. of a row in that order, the same
// butterfly over the lanes; every multiply-add is written out below under "fp contract(off)", nothing is left to
// the compiler's contraction).  What changes is how the values are had and how often:
//  - no shared memory and no barrier: a wave owns R rows (gate / up: R rows of gate and the same R of up) and walks
//    them a step of 32 sub-blocks at a time, so a step's inputs are read once for its R rows (the generic kernels
//    copy the whole input into shared memory for every 8 rows);
//  - a sub-block's values are made floats once (a grid entry: 8 values) and used for every member of a window's
//    group - the generic window kernels decode an expert's rows again for each row of the window that picked it;
//  - a row's last sub-blocks (fewer than 32: 16 of a 4608-wide row, 8 of a 2304-wide one) of several rows in one
//    step, each sum handed to its lane, instead of a step with most lanes idle for each row;
//  - the block's scale by the card's own FP16 convert, IQ2_XXS's signs on the grid bytes before they are floats.
// The values themselves are exact either way (small integers, +-1/8 steps), so only the order of the rounded
// operations matters, and that is the generic kernels'.  tests/ik2_rdna_iq_test.cu holds every row to the generic
// kernels' bits (the sign of a zero included); IK2_RDNA_IQ_ROWS=0: the generic kernels.
// NVFP4 experts (a 64-value block: four E4M3 scales, 4 x 8 bytes of E2M1 codes) run on the same kernels - a lane's
// unit there is a 16-value sub-block, as row_dot's.  The generic line makes each code a float through __byte_perm,
// which HIP has as a walk over a byte array; here a code is a shift into a constant (the same value, a zero's sign
// kept).  The sum is the generic line itself (rq_nv_acc: the same expression, left to the same contraction), with
// the wave's rows sharing each step's inputs, the last sub-blocks of 2 / 4 rows in one step and a window's group on
// the same decoded codes.  IK2_RDNA_NV=0: the generic kernels for NVFP4 only.

#ifndef RQ_PROBE   // (1: the tests' build - a row's dots as floats beside the generic row_dot_pair's)
#define RQ_PROBE 0
#endif
#ifndef RQ_WAVES
#define RQ_WAVES 4
#endif
#ifndef RQ_ROWS_GU   // (measured on gfx1151: gate / up 2 rows a wave - 4 hold too many registers: fewer waves in
#define RQ_ROWS_GU 2 //  flight, a token's layer of IQ1_S a tenth slower, of IQ2_XXS nearly twice as slow; down 4 -
#endif               //  a sixth faster than with 2; 8 rows a wave: slower than the generic kernels)
#ifndef RQ_ROWS_DN
#define RQ_ROWS_DN 4
#endif
#ifndef RQ_NM4   // (1: a group's members four at a time where it has three or more; 0: in pairs)
#define RQ_NM4 1
#endif
#ifndef RQ_IQ2GU   // (1: IQ2_XXS gate / up rows here too)
#define RQ_IQ2GU 1
#endif
#ifndef RQ_NV_ROWS_GU   // (NVFP4's rows a wave: gate / up, down)
#define RQ_NV_ROWS_GU 2
#endif
#ifndef RQ_NV_ROWS_DN
#define RQ_NV_ROWS_DN 4
#endif

namespace {

constexpr int kRqW = RQ_WAVES;   // waves a block (each on its own)
constexpr int kRqRG = RQ_ROWS_GU, kRqRD = RQ_ROWS_DN;   // rows a wave: gate / up (of each), down

template <int TY> struct Rq;
template <> struct Rq<kIQ1_S> { static constexpr int B = 50; };
template <> struct Rq<kIQ2_XXS> { static constexpr int B = 66; };
template <> struct Rq<kNVFP4> { static constexpr int B = 36; };
__host__ __device__ constexpr bool rq_type(int t) { return t == kIQ1_S || t == kIQ2_XXS; }
__host__ __device__ constexpr int rq_unit(int t) { return t == kNVFP4 ? 16 : 32; }   // values a lane takes a step
__host__ __device__ constexpr int rq_rg(int t) { return t == kNVFP4 ? RQ_NV_ROWS_GU : kRqRG; }
__host__ __device__ constexpr int rq_rd(int t) { return t == kNVFP4 ? RQ_NV_ROWS_DN : kRqRD; }

struct RqRaw {   // a sub-block's words - IQ1_S a: qs, b: qh | IQ2_XXS a: the 4 grid bytes, b: signs and scale | c: d
    uint32_t a, b, c;   // NVFP4 a, b: the 16 codes, c: the block's four scales
};
template <int TY>
__device__ __forceinline__ RqRaw rq_load(const uint8_t* row, int sb) {
    if constexpr (TY == kNVFP4) {
        const uint8_t* b = row + (size_t) (sb >> 2) * 36;
        uint2 q;
        __builtin_memcpy(&q, b + 4 + 8 * (sb & 3), 8);
        RqRaw r;
        r.a = q.x, r.b = q.y, r.c = ld4u(b) >> (8 * (sb & 3));
        return r;
    }
    const uint8_t* b = row + (size_t) (sb >> 3) * Rq<TY>::B;
    const int ib = sb & 7;
    RqRaw r;
    if constexpr (TY == kIQ1_S) r.a = ld4u(b + 2 + 4 * ib), r.b = ld2u(b + 34 + 2 * ib);
    else r.a = ld4u(b + 2 + 8 * ib), r.b = ld4u(b + 6 + 8 * ib);
    r.c = ld2u(b);
    return r;
}
// 4 grid bytes with sign bits 0..3 of s applied (a grid byte is > 0 and < 128: no borrow between the bytes)
__device__ __forceinline__ uint32_t rq_sgn4(uint32_t g, uint32_t s) {
    const uint32_t t = ((s & 15u) * 0x00204081u) & 0x01010101u;
    return (g ^ (t * 0xFFu)) + t;
}
// iq1_dot4's four multiply-adds as the generic kernels have them: w1 x1 rounded, the others fused onto it in turn
__device__ __forceinline__ float rq_d4f(const float* w, const float4 x) {
#pragma clang fp contract(off)
    return __builtin_fmaf(w[3], x.w, __builtin_fmaf(w[2], x.z, __builtin_fmaf(w[0], x.x, w[1] * x.y)));
}
// sdot4_u8's: four rounded products added in order (its sign flips: the values' own signs here - the same products)
__device__ __forceinline__ float rq_d4s(const float* w, const float4 x) {
#pragma clang fp contract(off)
    return ((w[0] * x.x + w[1] * x.y) + w[2] * x.z) + w[3] * x.w;
}
// a sub-block's grid entries (IQ1_S: 4 words of 8 nibbles; IQ2_XXS: 4 x 8 bytes) - read apart from their use, so
// that a step's loads are all in flight before its arithmetic (a wave waits for each load it uses at once)
template <int TY>
__device__ __forceinline__ void rq_grid(const RqRaw& r, uint32_t* n) {
    if constexpr (TY == kNVFP4) return;   // (no table)
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        if constexpr (TY == kIQ1_S) {
            n[l] = __ldg(ik2_iq::dev::iq1s_grid_gpu + (((r.a >> (8 * l)) & 0xFFu) | (((r.b >> (3 * l)) & 7u) << 8)));
        } else {
            uint2 g;
            __builtin_memcpy(&g, ik2_iq::dev::iq2xxs_grid + ((r.a >> (8 * l)) & 0xFFu), 8);
            n[2 * l] = g.x, n[2 * l + 1] = g.y;
        }
    }
}
// a sub-block against each of NM members' 32 inputs: sub32_dot's value for each (gr: rq_grid's entries)
template <int TY, int NM>
__device__ __forceinline__ void rq_sub(const RqRaw& r, const uint32_t* gr, const float4 (&xv)[NM][8], float* val) {
#pragma clang fp contract(off)
    if constexpr (TY == kIQ1_S) {   // a value: g + delta, g in {-1, 0, 1}: the grid's nibble g + 1 as a float, - 1 + delta
        const float dm = (r.b & 0x8000u) ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
        const float dl = h2f((uint16_t) r.c) * (float) (2 * (int) ((r.b >> 12) & 7u) + 1);
        float a0[NM], a1[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) a0[m] = 0.0f, a1[m] = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t n = gr[l];
            float w[8];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w[j] = (float) ((n >> (8 * j)) & 15u) + dm, w[4 + j] = (float) ((n >> (8 * j + 4)) & 15u) + dm;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const float v = rq_d4f(w, xv[m][2 * l]) + rq_d4f(w + 4, xv[m][2 * l + 1]);
                if (l < 2) a0[m] += v;
                else a1[m] += v;
            }
        }
#pragma unroll
        for (int m = 0; m < NM; ++m) val[m] = __builtin_fmaf(dl, a0[m], dl * a1[m]);
    } else {
        const float sc = h2f((uint16_t) r.c) * (0.5f + (float) (r.b >> 28)) * 0.25f;
        float a[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) a[m] = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7 = (r.b >> (7 * l)) & 127u;
            const uint32_t sg = s7 | ((uint32_t) (__builtin_popcount(s7) & 1) << 7);
            const uint32_t s0 = rq_sgn4(gr[2 * l], sg), s1 = rq_sgn4(gr[2 * l + 1], sg >> 4);
            float w[8];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w[j] = (float) (int) (int8_t) (s0 >> (8 * j)), w[4 + j] = (float) (int) (int8_t) (s1 >> (8 * j));
#pragma unroll
            for (int m = 0; m < NM; ++m) a[m] += rq_d4s(w, xv[m][2 * l]) + rq_d4s(w + 4, xv[m][2 * l + 1]);
        }
#pragma unroll
        for (int m = 0; m < NM; ++m) val[m] = sc * a[m];
    }
}
// NVFP4: a code's value - 0 1 2 3 4 6 8 12 by its low three bits, bit 3 the sign (kept on a zero)
__device__ __forceinline__ float rq_nv_val(uint32_t n) {
    const float m = (float) (int) ((0xC8643210u >> (4u * (n & 7u))) & 15u);
    return __uint_as_float(__float_as_uint(m) | ((n & 8u) << 28));
}
// a sub-block's 16 values in nvfp4_sub_dot's order: value i byte i's low nibble, value 8 + i its high one
__device__ __forceinline__ void rq_nv_w16(uint32_t q0, uint32_t q1, float* w) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = q0 >> (8 * i), b1 = q1 >> (8 * i);
        w[i] = rq_nv_val(b0), w[8 + i] = rq_nv_val(b0 >> 4);
        w[4 + i] = rq_nv_val(b1), w[12 + i] = rq_nv_val(b1 >> 4);
    }
}
// row_dot's NVFP4 line, `acc += d * nvfp4_sub_dot(..)`, as one expression under the default contraction - the
// compiler fuses it here as it fuses it there (no "fp contract" pragma in this function, on purpose)
__device__ __forceinline__ float rq_nv_acc(float acc, float d, const float* w, const float4 x0, const float4 x1,
                                           const float4 x2, const float4 x3) {
    acc += d * ((w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w) +
                (w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w) +
                (w[8] * x2.x + w[9] * x2.y + w[10] * x2.z + w[11] * x2.w) +
                (w[12] * x3.x + w[13] * x3.y + w[14] * x3.z + w[15] * x3.w));
    return acc;
}
// a sub-block joins the lane's sums of NM members (acc[m]): row_dot's step for the type
template <int TY, int NM>
__device__ __forceinline__ void rq_step(const RqRaw& r, const uint32_t* gr, const float4 (&xv)[NM][8], float* acc) {
#pragma clang fp contract(off)
    if constexpr (TY == kNVFP4) {
        float w[16];
        rq_nv_w16(r.a, r.b, w);
        const float d = ue4m3((uint8_t) r.c);
#pragma unroll
        for (int m = 0; m < NM; ++m) acc[m] = rq_nv_acc(acc[m], d, w, xv[m][0], xv[m][1], xv[m][2], xv[m][3]);
    } else {
        float v[NM];
        rq_sub<TY, NM>(r, gr, xv, v);
#pragma unroll
        for (int m = 0; m < NM; ++m) acc[m] += v[m];
    }
}
template <int U>
__device__ __forceinline__ void rq_x32(const float* p, float4 (&xv)[8]) {
#pragma unroll
    for (int k = 0; k < U / 4; ++k) __builtin_memcpy(&xv[k], p + 4 * k, 16);
}
template <int U>
__device__ __forceinline__ void rq_x16(const uint16_t* p, float4 (&xv)[8]) {
#pragma unroll
    for (int k = 0; k < U / 8; ++k) {
        uint4 u;
        __builtin_memcpy(&u, p + 8 * k, 16);
        const float2 a = u32_to_f2(u.x), b = u32_to_f2(u.y), c = u32_to_f2(u.z), d = u32_to_f2(u.w);
        xv[2 * k] = make_float4(a.x, a.y, b.x, b.y), xv[2 * k + 1] = make_float4(c.x, c.y, d.x, d.y);
    }
}
template <int U>
__device__ __forceinline__ void rq_xload(const float* p, float4 (&xv)[8]) { rq_x32<U>(p, xv); }
template <int U>
__device__ __forceinline__ void rq_xload(const uint16_t* p, float4 (&xv)[8]) { rq_x16<U>(p, xv); }
__device__ __forceinline__ float rq_wsum(float a) {   // (row_dot's butterfly)
#pragma clang fp contract(off)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}

// the lanes' sums of rows r0 .. r0 + R - 1 of NA matrices (wa[q], rows rb[q] bytes, types TY0 / TY1; the rows past
// N - 1: the last again) against NM members' inputs (x[m]: a row of K floats or FP16s): acc[q][j][m], row_dot's
// lane sums before the butterfly
template <int TY0, int TY1, int NA, int NM, int R, class XT>
__device__ __forceinline__ void rq_rows(const uint8_t* const* wa, const size_t* rb, int r0, int N, int K,
                                        const XT* const* x, float (&acc)[NA][R][NM]) {
#pragma clang fp contract(off)
    constexpr int U = rq_unit(TY0);
    static_assert(NA == 1 || rq_unit(TY1) == U, "gate and up: the same unit");
    const int lane = threadIdx.x & 31, nsub = K / U, nfull = nsub >> 5, tail = nsub & 31;
#pragma unroll
    for (int q = 0; q < NA; ++q)
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int m = 0; m < NM; ++m) acc[q][j][m] = 0.0f;
    for (int st = 0; st < nfull; ++st) {
        const int sb = st * 32 + lane;
        float4 xv[NM][8];
#pragma unroll
        for (int m = 0; m < NM; ++m) rq_xload<U>(x[m] + (size_t) sb * U, xv[m]);
        RqRaw raw[NA][R];
        uint32_t gr[NA][R][8];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int r = min(r0 + j, N - 1);
            raw[0][j] = rq_load<TY0>(wa[0] + (size_t) r * rb[0], sb);
            if constexpr (NA == 2) raw[1][j] = rq_load<TY1>(wa[1] + (size_t) r * rb[1], sb);
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
            rq_grid<TY0>(raw[0][j], gr[0][j]);
            if constexpr (NA == 2) rq_grid<TY1>(raw[1][j], gr[1][j]);
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
            rq_step<TY0, NM>(raw[0][j], gr[0][j], xv, acc[0][j]);
            if constexpr (NA == 2) rq_step<TY1, NM>(raw[1][j], gr[1][j], xv, acc[1][j]);
        }
    }
    if (tail == 0) return;
    // the last `tail` sub-blocks of a row.  tail a power of two: 32 / tail rows a step - lane L the sub-block L % tail
    // of row L / tail of the step's rows, its sum then handed to lane L % tail of that row's sums (the add is the
    // row's own next add, in its own lane); else a step a row, its lanes past the tail idle
    const bool pack = (tail & (tail - 1)) == 0;
    const int tb = 31 - __builtin_clz((unsigned) tail), per = pack ? 32 >> tb : 1;
    for (int p = 0; p < R; p += per) {
        const int jl = pack ? p + (lane >> tb) : p, sb = nfull * 32 + (pack ? lane & (tail - 1) : min(lane, tail - 1));
        const int r = min(r0 + jl, N - 1);
        float4 xv[NM][8];
#pragma unroll
        for (int m = 0; m < NM; ++m) rq_xload<U>(x[m] + (size_t) sb * U, xv[m]);
        float v[NA][NM];
        RqRaw raw[NA];
        uint32_t gr[NA][8];
        raw[0] = rq_load<TY0>(wa[0] + (size_t) r * rb[0], sb);
        if constexpr (NA == 2) raw[1] = rq_load<TY1>(wa[1] + (size_t) r * rb[1], sb);
        if constexpr (TY0 == kNVFP4) {
            // (NVFP4's step is one line with the row's sum in it: the sum comes to the lane that holds the sub-block,
            //  takes it there by that line, and goes back to its own lane)
            const int home = pack ? lane & (tail - 1) : lane;
#pragma unroll
            for (int q = 0; q < NA; ++q) {
                float a[NM];
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    a[m] = 0.0f;
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const float t = pack ? __shfl_sync(0xffffffffu, acc[q][j][m], home) : acc[q][j][m];
                        a[m] = j == jl ? t : a[m];
                    }
                }
                rq_step<TY0, NM>(raw[q], gr[q], xv, a);
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const int k = j - p;
                    const bool in = k >= 0 && k < per && lane < tail;
                    const int src = (lane & (tail - 1)) + ((k & (per - 1)) << (pack ? tb : 0));
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        const float t = pack ? __shfl_sync(0xffffffffu, a[m], src) : a[m];
                        acc[q][j][m] = in ? t : acc[q][j][m];
                    }
                }
            }
            continue;
        }
        rq_grid<TY0>(raw[0], gr[0]);
        if constexpr (NA == 2) rq_grid<TY1>(raw[1], gr[1]);
        rq_sub<TY0, NM>(raw[0], gr[0], xv, v[0]);
        if constexpr (NA == 2) rq_sub<TY1, NM>(raw[1], gr[1], xv, v[1]);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int k = j - p;
            const bool in = k >= 0 && k < per && lane < tail;
            const int src = (lane & (tail - 1)) + ((k & (per - 1)) << (pack ? tb : 0));
#pragma unroll
            for (int q = 0; q < NA; ++q)
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    const float t = pack ? __shfl_sync(0xffffffffu, v[q][m], src) : v[q][m];
                    acc[q][j][m] = in ? acc[q][j][m] + t : acc[q][j][m];
                }
        }
    }
}

struct RqGu {   // a member of a gate / up group: its input row, its scales, its row of h
    const float* x;
    float sg, su;
    uint16_t* h;
};
// rows r0 .. r0 + R - 1 of gate and of up against NM members (the first `live` are written)
template <int TYG, int TYU, int NM>
__device__ __forceinline__ void rq_gu_pass(const uint8_t* wg, const uint8_t* wu, size_t rbg, size_t rbu, int r0, int C,
                                           int F, const RqGu* mem, int live, float gcap, float ucap) {
    constexpr int R = rq_rg(TYG);
    const int lane = threadIdx.x & 31;
    float acc[2][R][NM];
    {
        const uint8_t* const wa[2] = {wg, wu};
        const size_t rb[2] = {rbg, rbu};
        const float* x[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) x[m] = mem[m].x;
        rq_rows<TYG, TYU, 2, NM, R, float>(wa, rb, r0, F, C, x, acc);
    }
    // the wave's R NM (row, member) pairs: lane j NM + m holds pair (j, m)'s sums, scales and place in h
    float vg = 0.0f, vu = 0.0f, sgl = 1.0f, sul = 1.0f;
    uint16_t* hp = mem[0].h;
    bool wr = false;
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float tg = rq_wsum(acc[0][j][m]), tu = rq_wsum(acc[1][j][m]);
            if (lane == j * NM + m) {
                vg = tg, vu = tu, sgl = mem[m].sg, sul = mem[m].su;
                hp = mem[m].h + (r0 + j), wr = r0 + j < F && m < live;
            }
        }
    static_assert(R * NM <= 32, "a lane a (row, member) pair");
    // lane 0 takes the pairs in turn, as the generic kernels' lane 0 takes its rows: the same expression in the same
    // kind of place.  (This compiler folds tanhf's last step into the products around it where it sees both - an
    // exact zero's sign and the last bit depend on it - so the expression is not written a second way: the test
    // holds these kernels to the generic h in every bit.)
    const uint64_t hpu = (uint64_t) (uintptr_t) hp;
    const uint32_t hlo = (uint32_t) hpu, hhi = (uint32_t) (hpu >> 32), wri = wr ? 1u : 0u;
#pragma clang loop unroll(disable)
    for (int i = 0; i < R * NM; ++i) {
        const float cg = __shfl_sync(0xffffffffu, vg, i), cu = __shfl_sync(0xffffffffu, vu, i);
        const float csg = __shfl_sync(0xffffffffu, sgl, i), csu = __shfl_sync(0xffffffffu, sul, i);
        const uint32_t clo = __shfl_sync(0xffffffffu, hlo, i), chi = __shfl_sync(0xffffffffu, hhi, i);
        const uint32_t cw = __shfl_sync(0xffffffffu, wri, i);
        if (lane == 0 && cw) {
            const float g = cg * csg, u = cu * csu;
            *(uint16_t*) (uintptr_t) ((uint64_t) clo | ((uint64_t) chi << 32)) =
                f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
        }
    }
}
// grid (rows / (W R), groups).  n_g null: a token's picks - group s one member, its input row tok_g[s], its scales
// sg[s] / su[s], its h row orow[s] (or s); else group_route's groups (members' input rows tok_g, slots row_g)
template <int TYG, int TYU>
__global__ void __launch_bounds__(kRqW * 32)
rq_gu_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ tok_g,
             const int* __restrict__ row_g, const int* __restrict__ orow, size_t eb0, const float* __restrict__ x,
             int C, int F, size_t rbg, size_t rbu, const float* __restrict__ sg, const float* __restrict__ su,
             float gcap, float ucap, uint16_t* __restrict__ h, int h_ld) {
    const int grp = blockIdx.y, n = n_g ? n_g[grp] : 1;
    const uint8_t* bl = blob[grp];
    if (n <= 0 || (uintptr_t) bl <= 1u) return;   // (two GPUs: a group the other GPU runs)
    const int r0 = (blockIdx.x * kRqW + (threadIdx.x >> 5)) * rq_rg(TYG);
    if (r0 >= F) return;
    auto member = [&](int m) {
        RqGu g;
        const int slot = n_g ? row_g[grp * kGroupMax + m] : grp;
        g.x = x + (size_t) (n_g ? tok_g[grp * kGroupMax + m] : tok_g[grp]) * C;
        g.sg = sg ? sg[slot] : 1.0f, g.su = su ? su[slot] : 1.0f;
        g.h = h + (size_t) (n_g ? slot : (orow ? orow[grp] : grp)) * h_ld;
        return g;
    };
    for (int m = 0; m < n;) {
        const int left = n - m;
#if RQ_NM4
        if (left >= 3) {
            const RqGu mem[4] = {member(m), member(m + 1), member(m + 2), member(min(m + 3, n - 1))};
            rq_gu_pass<TYG, TYU, 4>(bl, bl + eb0, rbg, rbu, r0, C, F, mem, min(left, 4), gcap, ucap);
            m += 4;
            continue;
        }
#endif
        if (left >= 2) {
            const RqGu mem[2] = {member(m), member(m + 1)};
            rq_gu_pass<TYG, TYU, 2>(bl, bl + eb0, rbg, rbu, r0, C, F, mem, 2, gcap, ucap);
            m += 2;
        } else {
            const RqGu mem[1] = {member(m)};
            rq_gu_pass<TYG, TYU, 1>(bl, bl + eb0, rbg, rbu, r0, C, F, mem, 1, gcap, ucap);
            m += 1;
        }
    }
}

struct RqDn {   // a member of a down group: its row of h, its row of y
    const uint16_t* h;
    float* y;
};
template <int TY, int NM>
__device__ __forceinline__ void rq_down_pass(const uint8_t* w, size_t rbd, int r0, int C, int F, const RqDn* mem,
                                             int live) {
    constexpr int R = rq_rd(TY);
    const int lane = threadIdx.x & 31;
    float acc[1][R][NM];
    {
        const uint8_t* const wa[1] = {w};
        const size_t rb[1] = {rbd};
        const uint16_t* x[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) x[m] = mem[m].h;
        rq_rows<TY, TY, 1, NM, R, uint16_t>(wa, rb, r0, C, F, x, acc);
    }
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float v = rq_wsum(acc[0][j][m]);
            if (lane == 0 && r0 + j < C && m < live) mem[m].y[r0 + j] = v;
        }
}
// grid (C / (W R), groups).  n_g null: a token's picks (slot s); else group_route's groups (slots row_g)
template <int TY>
__global__ void __launch_bounds__(kRqW * 32)
rq_down_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ row_g,
               size_t off_down, const uint16_t* __restrict__ h, int C, int F, size_t rb, float* __restrict__ y) {
    const int grp = blockIdx.y, n = n_g ? n_g[grp] : 1;
    if (n <= 0 || (uintptr_t) blob[grp] <= 1u) return;
    const uint8_t* w = blob[grp] + off_down;
    const int r0 = (blockIdx.x * kRqW + (threadIdx.x >> 5)) * rq_rd(TY);
    if (r0 >= C) return;
    auto member = [&](int m) {
        RqDn d;
        const int slot = n_g ? row_g[grp * kGroupMax + m] : grp;
        d.h = h + (size_t) slot * F, d.y = y + (size_t) slot * C;
        return d;
    };
    for (int m = 0; m < n;) {
        const int left = n - m;
#if RQ_NM4
        if (left >= 3) {
            const RqDn mem[4] = {member(m), member(m + 1), member(m + 2), member(min(m + 3, n - 1))};
            rq_down_pass<TY, 4>(w, rb, r0, C, F, mem, min(left, 4));
            m += 4;
            continue;
        }
#endif
        if (left >= 2) {
            const RqDn mem[2] = {member(m), member(m + 1)};
            rq_down_pass<TY, 2>(w, rb, r0, C, F, mem, 2);
            m += 2;
        } else {
            const RqDn mem[1] = {member(m)};
            rq_down_pass<TY, 1>(w, rb, r0, C, F, mem, 1);
            m += 1;
        }
    }
}

// ---- Fast RDNA3 sudot4 + persistent LDS IQ1_S / IQ2_XXS expert path (IK2_RDNA_IQ_FAST) ----
// Pre-quantizes active token/hidden rows to per-32 int8 (Qx32) once per launch, loads the 16 KB IQ1_S / 2 KB IQ2_XXS
// int8 grid table into LDS once per workgroup (6 * n_wgp persistent workgroups), and uses __builtin_amdgcn_sudot4
// (8 instructions per 32-weight sub-block). NM=1, 2, 4 execute the exact same dot order so off == on bit-for-bit.
// Off in unit tests and exact/repeatable mode; enabled via experts_rdna_iq_fast_set(1) + experts_rdna_iq_fast_init().
struct RqQx32 {
    uint4 q0, q1;
    float sc, xsum, pad0, pad1;
};

__device__ __forceinline__ int32_t rq_sdot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(MAYA_RDNA_WMMA) && !defined(MAYA_HIP_WAVE64)
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, c, false);
#else
    int32_t s = c;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        s += (int32_t) (int8_t) (a >> (8 * i)) * (int32_t) (int8_t) (b >> (8 * i));
    return s;
#endif
}

__device__ __forceinline__ RqQx32 rq_pack_f32_32(const float* xp) {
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
    RqQx32 out;
    out.q0 = make_uint4(q[0], q[1], q[2], q[3]);
    out.q1 = make_uint4(q[4], q[5], q[6], q[7]);
    out.sc = sc, out.xsum = s, out.pad0 = 0.0f, out.pad1 = 0.0f;
    return out;
}

__device__ __forceinline__ RqQx32 rq_pack_f16_32(const uint16_t* xp) {
    float4 fv[8];
    float am = 0.0f, s = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint4 u;
        __builtin_memcpy(&u, xp + 8 * k, 16);
        const float2 a = u32_to_f2(u.x), b = u32_to_f2(u.y), c = u32_to_f2(u.z), d = u32_to_f2(u.w);
        fv[2 * k] = make_float4(a.x, a.y, b.x, b.y);
        fv[2 * k + 1] = make_float4(c.x, c.y, d.x, d.y);
        s += ((a.x + a.y) + (b.x + b.y)) + ((c.x + c.y) + (d.x + d.y));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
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
    RqQx32 out;
    out.q0 = make_uint4(q[0], q[1], q[2], q[3]);
    out.q1 = make_uint4(q[4], q[5], q[6], q[7]);
    out.sc = sc, out.xsum = s, out.pad0 = 0.0f, out.pad1 = 0.0f;
    return out;
}

__global__ void rq_quant_f32_picks_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ tok_g,
                                          int G, const float* __restrict__ x, int C, RqQx32* __restrict__ Q) {
    const int grp = blockIdx.y;
    if (grp >= G || (uintptr_t) blob[grp] <= 1u) return;
    const int nsub = C >> 5;
    const int sb = blockIdx.x * 32 + threadIdx.x;
    if (sb >= nsub) return;
    const int tk = tok_g[grp];
    Q[(size_t) grp * nsub + sb] = rq_pack_f32_32(x + (size_t) tk * C + (size_t) sb * 32);
}

__global__ void rq_quant_f32_win_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                        const int* __restrict__ tok_g, int G, const float* __restrict__ x, int C,
                                        RqQx32* __restrict__ Q) {
    const int t = blockIdx.y;
    const int nsub = C >> 5;
    const int sb = blockIdx.x * 32 + threadIdx.x;
    if (sb >= nsub) return;
    bool used = false;
    for (int g = 0; g < G; ++g) {
        if ((uintptr_t) blob[g] <= 1u) continue;
        const int ng = n_g[g];
        for (int m = 0; m < ng; ++m)
            if (tok_g[g * kGroupMax + m] == t) {
                used = true;
                break;
            }
        if (used) break;
    }
    if (!used) return;
    Q[(size_t) t * nsub + sb] = rq_pack_f32_32(x + (size_t) t * C + (size_t) sb * 32);
}

__global__ void rq_quant_f16_picks_kernel(const uint8_t* const* __restrict__ blob, int G, const uint16_t* __restrict__ h,
                                          int F, RqQx32* __restrict__ Q) {
    const int grp = blockIdx.y;
    if (grp >= G || (uintptr_t) blob[grp] <= 1u) return;
    const int nsub = F >> 5;
    const int sb = blockIdx.x * 32 + threadIdx.x;
    if (sb >= nsub) return;
    Q[(size_t) grp * nsub + sb] = rq_pack_f16_32(h + (size_t) grp * F + (size_t) sb * 32);
}

__global__ void rq_quant_f16_win_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g,
                                        const int* __restrict__ row_g, int G, const uint16_t* __restrict__ h, int F,
                                        RqQx32* __restrict__ Q) {
    const int grp = blockIdx.y;
    if (grp >= G || (uintptr_t) blob[grp] <= 1u) return;
    const int ng = n_g[grp];
    const int nsub = F >> 5;
    const int sb = blockIdx.x * 32 + threadIdx.x;
    if (sb >= nsub) return;
    for (int m = 0; m < ng; ++m) {
        const int slot = row_g[grp * kGroupMax + m];
        Q[(size_t) slot * nsub + sb] = rq_pack_f16_32(h + (size_t) slot * F + (size_t) sb * 32);
    }
}

template <int TY, int NM>
__device__ __forceinline__ void rq_fast_sub(const RqRaw& r, const uint2* Gs1, const uint2* Gs2, const RqQx32 (&qx)[NM],
                                            float* acc) {
    if constexpr (TY == kIQ1_S) {
        const uint2 g0 = Gs1[((r.a >> 0) & 0xFFu) | (((r.b >> 0) & 7u) << 8)];
        const uint2 g1 = Gs1[((r.a >> 8) & 0xFFu) | (((r.b >> 3) & 7u) << 8)];
        const uint2 g2 = Gs1[((r.a >> 16) & 0xFFu) | (((r.b >> 6) & 7u) << 8)];
        const uint2 g3 = Gs1[((r.a >> 24) & 0xFFu) | (((r.b >> 9) & 7u) << 8)];
        const float dl = h2f((uint16_t) r.c) * (float) (2 * (int) ((r.b >> 12) & 7u) + 1);
        const float delta = (r.b & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            int32_t isum = 0;
            isum = rq_sdot4(g0.x, qx[m].q0.x, isum);
            isum = rq_sdot4(g0.y, qx[m].q0.y, isum);
            isum = rq_sdot4(g1.x, qx[m].q0.z, isum);
            isum = rq_sdot4(g1.y, qx[m].q0.w, isum);
            isum = rq_sdot4(g2.x, qx[m].q1.x, isum);
            isum = rq_sdot4(g2.y, qx[m].q1.y, isum);
            isum = rq_sdot4(g3.x, qx[m].q1.z, isum);
            isum = rq_sdot4(g3.y, qx[m].q1.w, isum);
            const float dot = fmaf(qx[m].sc, (float) isum, delta * qx[m].xsum);
            acc[m] = fmaf(dl, dot, acc[m]);
        }
    } else {
        const float sc = h2f((uint16_t) r.c) * (0.5f + (float) (r.b >> 28)) * 0.25f;
        uint32_t sw[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = Gs2[(r.a >> (8 * l)) & 0xFFu];
            const uint32_t s7 = (r.b >> (7 * l)) & 127u;
            const uint32_t sg = s7 | ((uint32_t) (__builtin_popcount(s7) & 1) << 7);
            sw[2 * l + 0] = rq_sgn4(g.x, sg);
            sw[2 * l + 1] = rq_sgn4(g.y, sg >> 4);
        }
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            int32_t isum = 0;
            isum = rq_sdot4(sw[0], qx[m].q0.x, isum);
            isum = rq_sdot4(sw[1], qx[m].q0.y, isum);
            isum = rq_sdot4(sw[2], qx[m].q0.z, isum);
            isum = rq_sdot4(sw[3], qx[m].q0.w, isum);
            isum = rq_sdot4(sw[4], qx[m].q1.x, isum);
            isum = rq_sdot4(sw[5], qx[m].q1.y, isum);
            isum = rq_sdot4(sw[6], qx[m].q1.z, isum);
            isum = rq_sdot4(sw[7], qx[m].q1.w, isum);
            acc[m] = fmaf(sc * qx[m].sc, (float) isum, acc[m]);
        }
    }
}

struct RqFastGu {
    int qidx;
    float sg, su;
    uint16_t* h;
};

template <int TYG, int TYU, int NM>
__device__ __forceinline__ void rq_fast_gu_pass(const uint8_t* wg, const uint8_t* wu, size_t rbg, size_t rbu, int r0,
                                                int C, int F, const RqQx32* Q, const uint2* Gs1, const uint2* Gs2,
                                                const RqFastGu* mem, int live, float gcap, float ucap) {
    constexpr int R = 2;
    const int lane = threadIdx.x & 31;
    const int nsub = C >> 5;
    const int full = nsub & ~31;
    const int tail = nsub & 31;
    float acc[2][R][NM];
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int m = 0; m < NM; ++m) acc[q][j][m] = 0.0f;

    for (int sb0 = 0; sb0 < full; sb0 += 32) {
        const int sb = sb0 + lane;
        RqQx32 qx[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) mem[m].qidx * nsub + sb];
        RqRaw rg[R], ru[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int r = min(r0 + j, F - 1);
            rg[j] = rq_load<TYG>(wg + (size_t) r * rbg, sb);
            ru[j] = rq_load<TYU>(wu + (size_t) r * rbu, sb);
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
            rq_fast_sub<TYG, NM>(rg[j], Gs1, Gs2, qx, acc[0][j]);
            rq_fast_sub<TYU, NM>(ru[j], Gs1, Gs2, qx, acc[1][j]);
        }
    }
    if (tail > 0 && tail <= 16) {
        // Pack both rows (R=2) into lanes 0..15 and 16..31 (bit-exact with original fmaf order).
        const int j_t = lane >> 4;
        const int lk = lane & 15;
        const int sb = full + lk;
        float tg[NM], tu[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float g1 = __shfl_xor_sync(0xffffffffu, acc[0][1][m], 16);
            const float u1 = __shfl_xor_sync(0xffffffffu, acc[1][1][m], 16);
            tg[m] = (j_t == 0) ? acc[0][0][m] : g1;
            tu[m] = (j_t == 0) ? acc[1][0][m] : u1;
        }
        if (lk < tail) {
            RqQx32 qx[NM];
#pragma unroll
            for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) mem[m].qidx * nsub + sb];
            const int r = min(r0 + j_t, F - 1);
            const RqRaw rg = rq_load<TYG>(wg + (size_t) r * rbg, sb);
            const RqRaw ru = rq_load<TYU>(wu + (size_t) r * rbu, sb);
            rq_fast_sub<TYG, NM>(rg, Gs1, Gs2, qx, tg);
            rq_fast_sub<TYU, NM>(ru, Gs1, Gs2, qx, tu);
        }
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float g1 = __shfl_xor_sync(0xffffffffu, tg[m], 16);
            const float u1 = __shfl_xor_sync(0xffffffffu, tu[m], 16);
            if (lane < tail) {
                acc[0][0][m] = tg[m];
                acc[0][1][m] = g1;
                acc[1][0][m] = tu[m];
                acc[1][1][m] = u1;
            }
        }
    } else if (tail > 0) {
        const int sb = full + lane;
        if (sb < nsub) {
            RqQx32 qx[NM];
#pragma unroll
            for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) mem[m].qidx * nsub + sb];
            RqRaw rg[R], ru[R];
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const int r = min(r0 + j, F - 1);
                rg[j] = rq_load<TYG>(wg + (size_t) r * rbg, sb);
                ru[j] = rq_load<TYU>(wu + (size_t) r * rbu, sb);
            }
#pragma unroll
            for (int j = 0; j < R; ++j) {
                rq_fast_sub<TYG, NM>(rg[j], Gs1, Gs2, qx, acc[0][j]);
                rq_fast_sub<TYU, NM>(ru[j], Gs1, Gs2, qx, acc[1][j]);
            }
        }
    }
    float vg = 0.0f, vu = 0.0f, sgl = 1.0f, sul = 1.0f;
    uint16_t* hp = mem[0].h;
    bool wr = false;
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float tg = rq_wsum(acc[0][j][m]), tu = rq_wsum(acc[1][j][m]);
            if (lane == j * NM + m) {
                vg = tg, vu = tu, sgl = mem[m].sg, sul = mem[m].su;
                hp = mem[m].h + (r0 + j), wr = r0 + j < F && m < live;
            }
        }
    if (wr) {
        const float g = vg * sgl, u = vu * sul;
        *hp = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
    }
}

template <int TYG, int TYU, bool SHARED_Q = false>
__global__ void __launch_bounds__(128)
rq_fast_gu_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ tok_g,
                  const int* __restrict__ row_g, const int* __restrict__ orow, int G, size_t eb0,
                  const RqQx32* __restrict__ Q, const uint2* __restrict__ i8lut1, const uint2* __restrict__ i8lut2,
                  int C, int F, size_t rbg, size_t rbu, const float* __restrict__ sg, const float* __restrict__ su,
                  float gcap, float ucap, uint16_t* __restrict__ h, int h_ld) {
    __shared__ int act[64];
    __shared__ int n_act;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int na = 0;
        for (int g = 0; g < G; ++g) {
            const int n = n_g ? n_g[g] : 1;
            if (n_g && n <= 0) break;
            if (n > 0 && (uintptr_t) blob[g] > 1u) act[na++] = g;
        }
        n_act = na;
    }
    __syncthreads();
    const int na = n_act;
    if (na == 0) return;

    constexpr bool has1 = (TYG == kIQ1_S || TYU == kIQ1_S);
    constexpr bool has2 = (TYG == kIQ2_XXS || TYU == kIQ2_XXS);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[has2 ? 256 : 1];
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 128) Gs1[i] = __ldg(i8lut1 + i);
    if constexpr (has2)
        for (int i = tid; i < 256; i += 128) Gs2[i] = __ldg(i8lut2 + i);
    __syncthreads();

    constexpr int R = 2;
    const int warp = tid >> 5;
    const int tiles_per_exp = (F + R - 1) / R;
    const int total_tiles = na * tiles_per_exp;
    const int w_stride = gridDim.x * 4;

    for (int t = blockIdx.x * 4 + warp; t < total_tiles; t += w_stride) {
        const int ai = t / tiles_per_exp;
        const int grp = act[ai];
        const int n = n_g ? n_g[grp] : 1;
        const uint8_t* bl = blob[grp];
        const int r0 = (t - ai * tiles_per_exp) * R;
        auto member = [&](int m) {
            RqFastGu g;
            const int slot = n_g ? row_g[grp * kGroupMax + m] : grp;
            g.qidx = SHARED_Q ? 0 : (n_g ? tok_g[grp * kGroupMax + m] : grp);
            g.sg = sg ? sg[slot] : 1.0f, g.su = su ? su[slot] : 1.0f;
            g.h = h + (size_t) (n_g ? slot : (orow ? orow[grp] : grp)) * h_ld;
            return g;
        };
        for (int m = 0; m < n;) {
            const int left = n - m;
            if (left >= 3) {
                const RqFastGu mem[4] = {member(m), member(m + 1), member(m + 2), member(min(m + 3, n - 1))};
                rq_fast_gu_pass<TYG, TYU, 4>(bl, bl + eb0, rbg, rbu, r0, C, F, Q, Gs1, Gs2, mem, min(left, 4), gcap, ucap);
                m += 4;
            } else if (left >= 2) {
                const RqFastGu mem[2] = {member(m), member(m + 1)};
                rq_fast_gu_pass<TYG, TYU, 2>(bl, bl + eb0, rbg, rbu, r0, C, F, Q, Gs1, Gs2, mem, 2, gcap, ucap);
                m += 2;
            } else {
                const RqFastGu mem[1] = {member(m)};
                rq_fast_gu_pass<TYG, TYU, 1>(bl, bl + eb0, rbg, rbu, r0, C, F, Q, Gs1, Gs2, mem, 1, gcap, ucap);
                m += 1;
            }
        }
    }
}

struct RqFastDn {
    int qidx;
    float* y;
};

template <int TY, int NM>
__device__ __forceinline__ void rq_fast_down_pass(const uint8_t* w, size_t rbd, int r0, int C, int F,
                                                  const RqQx32* Q, const uint2* Gs1, const uint2* Gs2,
                                                  const RqFastDn* mem, int live) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31;
    const int nsub = F >> 5;
    const int full = nsub & ~31;
    const int tail = nsub & 31;
    float acc[R][NM];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) acc[j][m] = 0.0f;

    for (int sb0 = 0; sb0 < full; sb0 += 32) {
        const int sb = sb0 + lane;
        RqQx32 qx[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) mem[m].qidx * nsub + sb];
        RqRaw raw[R];
#pragma unroll
        for (int j = 0; j < R; ++j) raw[j] = rq_load<TY>(w + (size_t) min(r0 + j, C - 1) * rbd, sb);
#pragma unroll
        for (int j = 0; j < R; ++j) rq_fast_sub<TY, NM>(raw[j], Gs1, Gs2, qx, acc[j]);
    }
    if (tail > 0 && tail <= 8) {
        // Pack all 4 rows (R=4) into 4x8 lanes (bit-exact with original fmaf order; -25% loop steps for F=2304).
        const int j_t = lane >> 3;
        const int lk = lane & 7;
        const int sb = full + lk;
        float td[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float a0 = __shfl_sync(0xffffffffu, acc[0][m], lk);
            const float a1 = __shfl_sync(0xffffffffu, acc[1][m], lk);
            const float a2 = __shfl_sync(0xffffffffu, acc[2][m], lk);
            const float a3 = __shfl_sync(0xffffffffu, acc[3][m], lk);
            td[m] = (j_t == 0) ? a0 : (j_t == 1) ? a1 : (j_t == 2) ? a2 : a3;
        }
        if (lk < tail) {
            RqQx32 qx[NM];
#pragma unroll
            for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) mem[m].qidx * nsub + sb];
            const RqRaw raw = rq_load<TY>(w + (size_t) min(r0 + j_t, C - 1) * rbd, sb);
            rq_fast_sub<TY, NM>(raw, Gs1, Gs2, qx, td);
        }
#pragma unroll
        for (int m = 0; m < NM; ++m) {
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const float v = __shfl_sync(0xffffffffu, td[m], (j << 3) | lk);
                if (lane < tail) acc[j][m] = v;
            }
        }
    } else if (tail > 0) {
        const int sb = full + lane;
        if (sb < nsub) {
            RqQx32 qx[NM];
#pragma unroll
            for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) mem[m].qidx * nsub + sb];
            RqRaw raw[R];
#pragma unroll
            for (int j = 0; j < R; ++j) raw[j] = rq_load<TY>(w + (size_t) min(r0 + j, C - 1) * rbd, sb);
#pragma unroll
            for (int j = 0; j < R; ++j) rq_fast_sub<TY, NM>(raw[j], Gs1, Gs2, qx, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float v = rq_wsum(acc[j][m]);
            if (lane == 0 && r0 + j < C && m < live) mem[m].y[r0 + j] = v;
        }
}

template <int TY>
__global__ void __launch_bounds__(128)
rq_fast_down_kernel(const uint8_t* const* __restrict__ blob, const int* __restrict__ n_g, const int* __restrict__ row_g,
                    int G, size_t off_down, const RqQx32* __restrict__ Q, const uint2* __restrict__ i8lut1,
                    const uint2* __restrict__ i8lut2, int C, int F, size_t rb, float* __restrict__ y) {
    __shared__ int act[64];
    __shared__ int n_act;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int na = 0;
        for (int g = 0; g < G; ++g) {
            const int n = n_g ? n_g[g] : 1;
            if (n_g && n <= 0) break;
            if (n > 0 && (uintptr_t) blob[g] > 1u) act[na++] = g;
        }
        n_act = na;
    }
    __syncthreads();
    const int na = n_act;
    if (na == 0) return;

    constexpr bool has1 = (TY == kIQ1_S);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[!has1 ? 256 : 1];
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 128) Gs1[i] = __ldg(i8lut1 + i);
    else
        for (int i = tid; i < 256; i += 128) Gs2[i] = __ldg(i8lut2 + i);
    __syncthreads();

    constexpr int R = 4;
    const int warp = tid >> 5;
    const int tiles_per_exp = (C + R - 1) / R;
    const int total_tiles = na * tiles_per_exp;
    const int w_stride = gridDim.x * 4;

    for (int t = blockIdx.x * 4 + warp; t < total_tiles; t += w_stride) {
        const int ai = t / tiles_per_exp;
        const int grp = act[ai];
        const int n = n_g ? n_g[grp] : 1;
        const uint8_t* bl = blob[grp];
        const uint8_t* w = bl + off_down;
        const int r0 = (t - ai * tiles_per_exp) * R;
        auto member = [&](int m) {
            RqFastDn d;
            const int slot = n_g ? row_g[grp * kGroupMax + m] : grp;
            d.qidx = slot;
            d.y = y + (size_t) slot * C;
            return d;
        };
        for (int m = 0; m < n;) {
            const int left = n - m;
            if (left >= 3) {
                const RqFastDn mem[4] = {member(m), member(m + 1), member(m + 2), member(min(m + 3, n - 1))};
                rq_fast_down_pass<TY, 4>(w, rb, r0, C, F, Q, Gs1, Gs2, mem, min(left, 4));
                m += 4;
            } else if (left >= 2) {
                const RqFastDn mem[2] = {member(m), member(m + 1)};
                rq_fast_down_pass<TY, 2>(w, rb, r0, C, F, Q, Gs1, Gs2, mem, 2);
                m += 2;
            } else {
                const RqFastDn mem[1] = {member(m)};
                rq_fast_down_pass<TY, 1>(w, rb, r0, C, F, Q, Gs1, Gs2, mem, 1);
                m += 1;
            }
        }
    }
}

__device__ __forceinline__ int32_t rq_f32_to_i32(float v) {
    return __float2int_rn(fmaxf(-2.0e9f, fminf(2.0e9f, v * 16384.0f)));
}

template <int TYG, int TYU, bool Q_LDS>
__global__ void __launch_bounds__(512)
rq_fast_gu_q_t1_kernel(const uint8_t* const* __restrict__ blob, int G, size_t eb0, const RqQx32* __restrict__ Qx,
                       const uint2* __restrict__ i8lut1, const uint2* __restrict__ i8lut2, int C, int F, size_t rbg,
                       size_t rbu, const float* __restrict__ sg, const float* __restrict__ su, float gcap, float ucap,
                       RqQx32* __restrict__ Qh) {
    __shared__ int act[64];
    __shared__ int n_act;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int na = 0;
        for (int g = 0; g < G; ++g)
            if ((uintptr_t) blob[g] > 1u) act[na++] = g;
        n_act = na;
    }
    __syncthreads();
    const int na = n_act;
    if (na == 0) return;

    constexpr bool has1 = (TYG == kIQ1_S || TYU == kIQ1_S);
    constexpr bool has2 = (TYG == kIQ2_XXS || TYU == kIQ2_XXS);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[has2 ? 256 : 1];
    __shared__ RqQx32 Qs[Q_LDS ? 144 : 1];
    __shared__ uint16_t sm_h[32];
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 512) Gs1[i] = __ldg(i8lut1 + i);
    if constexpr (has2)
        for (int i = tid; i < 256; i += 512) Gs2[i] = __ldg(i8lut2 + i);
    if constexpr (Q_LDS) {
        const int nsub_q = C >> 5;
        const uint4* src = (const uint4*) Qx;
        uint4* dst = (uint4*) Qs;
        for (int i = tid; i < nsub_q * 3; i += 512) dst[i] = src[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsub = C >> 5;
    const int full = nsub & ~31;
    const int tail = nsub & 31;
    const int fsub = F >> 5;
    const int tot = na * fsub;
    for (int bt = blockIdx.x; bt < tot; bt += gridDim.x) {
        const int ai = bt / fsub;
        const int sb_f = bt - ai * fsub;
        const int grp = act[ai];
        const int r0 = sb_f * 32 + warp * 2;
        const uint8_t* wg = blob[grp];
        const uint8_t* wu = wg + eb0;
        float acc[2][2][1] = {};
        for (int sb0 = 0; sb0 < full; sb0 += 32) {
            const int sb = sb0 + lane;
            RqQx32 qx[1];
            if constexpr (Q_LDS) qx[0] = Qs[sb];
            else qx[0] = Qx[sb];
            const RqRaw rg0 = rq_load<TYG>(wg + (size_t) r0 * rbg, sb);
            const RqRaw ru0 = rq_load<TYU>(wu + (size_t) r0 * rbu, sb);
            const RqRaw rg1 = rq_load<TYG>(wg + (size_t) (r0 + 1) * rbg, sb);
            const RqRaw ru1 = rq_load<TYU>(wu + (size_t) (r0 + 1) * rbu, sb);
            rq_fast_sub<TYG, 1>(rg0, Gs1, Gs2, qx, acc[0][0]);
            rq_fast_sub<TYU, 1>(ru0, Gs1, Gs2, qx, acc[1][0]);
            rq_fast_sub<TYG, 1>(rg1, Gs1, Gs2, qx, acc[0][1]);
            rq_fast_sub<TYU, 1>(ru1, Gs1, Gs2, qx, acc[1][1]);
        }
        if (tail > 0 && tail <= 16) {
            const int j_t = lane >> 4;
            const int lk = lane & 15;
            const int sb = full + lk;
            const float g1 = __shfl_xor_sync(0xffffffffu, acc[0][1][0], 16);
            const float u1 = __shfl_xor_sync(0xffffffffu, acc[1][1][0], 16);
            float tg[1] = {(j_t == 0) ? acc[0][0][0] : g1};
            float tu[1] = {(j_t == 0) ? acc[1][0][0] : u1};
            if (lk < tail) {
                RqQx32 qx[1];
                if constexpr (Q_LDS) qx[0] = Qs[sb];
                else qx[0] = Qx[sb];
                const int r = r0 + j_t;
                rq_fast_sub<TYG, 1>(rq_load<TYG>(wg + (size_t) r * rbg, sb), Gs1, Gs2, qx, tg);
                rq_fast_sub<TYU, 1>(rq_load<TYU>(wu + (size_t) r * rbu, sb), Gs1, Gs2, qx, tu);
            }
            const float g1o = __shfl_xor_sync(0xffffffffu, tg[0], 16);
            const float u1o = __shfl_xor_sync(0xffffffffu, tu[0], 16);
            if (lane < tail) {
                acc[0][0][0] = tg[0];
                acc[0][1][0] = g1o;
                acc[1][0][0] = tu[0];
                acc[1][1][0] = u1o;
            }
        } else if (tail > 0) {
            const int sb = full + lane;
            if (sb < nsub) {
                RqQx32 qx[1];
                if constexpr (Q_LDS) qx[0] = Qs[sb];
                else qx[0] = Qx[sb];
                rq_fast_sub<TYG, 1>(rq_load<TYG>(wg + (size_t) r0 * rbg, sb), Gs1, Gs2, qx, acc[0][0]);
                rq_fast_sub<TYU, 1>(rq_load<TYU>(wu + (size_t) r0 * rbu, sb), Gs1, Gs2, qx, acc[1][0]);
                rq_fast_sub<TYG, 1>(rq_load<TYG>(wg + (size_t) (r0 + 1) * rbg, sb), Gs1, Gs2, qx, acc[0][1]);
                rq_fast_sub<TYU, 1>(rq_load<TYU>(wu + (size_t) (r0 + 1) * rbu, sb), Gs1, Gs2, qx, acc[1][1]);
            }
        }
        const float vg0 = rq_wsum(acc[0][0][0]), vu0 = rq_wsum(acc[1][0][0]);
        const float vg1 = rq_wsum(acc[0][1][0]), vu1 = rq_wsum(acc[1][1][0]);
        if (lane < 2) {
            const float vg = lane == 0 ? vg0 : vg1;
            const float vu = lane == 0 ? vu0 : vu1;
            const float sgl = sg ? sg[grp] : 1.0f;
            const float sul = su ? su[grp] : 1.0f;
            const float g = vg * sgl, u = vu * sul;
            sm_h[warp * 2 + lane] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
        }
        __syncthreads();
        if (tid == 0) Qh[(size_t) grp * fsub + sb_f] = rq_pack_f16_32(sm_h);
        __syncthreads();
    }
}

template <int TY>
__global__ void __launch_bounds__(512)
rq_fast_down_t1_kernel(const uint8_t* const* __restrict__ blob, int G, size_t off_down, const RqQx32* __restrict__ Qh,
                       const uint2* __restrict__ i8lut1, const uint2* __restrict__ i8lut2, int C, int F, size_t rb,
                       float* __restrict__ y) {
    __shared__ int act[64];
    __shared__ int n_act;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int na = 0;
        for (int g = 0; g < G; ++g)
            if ((uintptr_t) blob[g] > 1u) act[na++] = g;
        n_act = na;
    }
    __syncthreads();
    const int na = n_act;
    if (na == 0) return;

    constexpr bool has1 = (TY == kIQ1_S);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[!has1 ? 256 : 1];
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 512) Gs1[i] = __ldg(i8lut1 + i);
    else
        for (int i = tid; i < 256; i += 512) Gs2[i] = __ldg(i8lut2 + i);
    __syncthreads();

    constexpr int R = 4;
    const int warp = tid >> 5;
    const int tiles_per_exp = (C + R - 1) / R;
    const int total_tiles = na * tiles_per_exp;
    const int w_stride = gridDim.x * 16;
    for (int t = blockIdx.x * 16 + warp; t < total_tiles; t += w_stride) {
        const int ai = t / tiles_per_exp;
        const int grp = act[ai];
        const uint8_t* w = blob[grp] + off_down;
        const int r0 = (t - ai * tiles_per_exp) * R;
        const RqFastDn mem[1] = {{grp, y + (size_t) grp * C}};
        rq_fast_down_pass<TY, 1>(w, rb, r0, C, F, Qh, Gs1, Gs2, mem, 1);
    }
}

template <int TY>
__global__ void __launch_bounds__(512)
rq_fast_down_pub_i32_t1_kernel(const uint8_t* const* __restrict__ blob, const float* __restrict__ wt, int G,
                               size_t off_down, const RqQx32* __restrict__ Qh, const uint2* __restrict__ i8lut1,
                               const uint2* __restrict__ i8lut2, int C, int F, size_t rb,
                               int32_t* __restrict__ slot_rows, uint32_t* __restrict__ done_cnt,
                               uint32_t* __restrict__ y_word, const uint32_t* __restrict__ gen_d) {
    __shared__ int act[64];
    __shared__ float act_wt[64];
    __shared__ int n_act;
    const int tid = threadIdx.x;
    if (tid == 0) {
        int na = 0;
        for (int g = 0; g < G; ++g)
            if ((uintptr_t) blob[g] > 1u) {
                act[na] = g;
                act_wt[na] = wt[g];
                ++na;
            }
        n_act = na;
    }
    __syncthreads();
    const int na = n_act;
    if (na > 0) {
        constexpr bool has1 = (TY == kIQ1_S);
        __shared__ uint2 Gs1[has1 ? 2048 : 1];
        __shared__ uint2 Gs2[!has1 ? 256 : 1];
        if constexpr (has1)
            for (int i = tid; i < 2048; i += 512) Gs1[i] = __ldg(i8lut1 + i);
        else
            for (int i = tid; i < 256; i += 512) Gs2[i] = __ldg(i8lut2 + i);
        __syncthreads();

        constexpr int R = 4;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nsub = F >> 5;
        const int full = nsub & ~31;
        const int tail = nsub & 31;
        const int ntiles = (C + R - 1) / R;
        const int stride = gridDim.x * 16;
        for (int t = blockIdx.x * 16 + warp; t < ntiles; t += stride) {
            const int r0 = t * R;
            int32_t acc_i[R] = {};
            for (int ai = 0; ai < na; ++ai) {
                const int grp = act[ai];
                const float wj = act_wt[ai];
                const uint8_t* w = blob[grp] + off_down;
                const RqQx32* Qa = Qh + (size_t) grp * nsub;
                float acc[R][1] = {};
                for (int sb0 = 0; sb0 < full; sb0 += 32) {
                    const int sb = sb0 + lane;
                    const RqQx32 qx[1] = {Qa[sb]};
                    RqRaw raw[R];
#pragma unroll
                    for (int j = 0; j < R; ++j) raw[j] = rq_load<TY>(w + (size_t) min(r0 + j, C - 1) * rb, sb);
#pragma unroll
                    for (int j = 0; j < R; ++j) rq_fast_sub<TY, 1>(raw[j], Gs1, Gs2, qx, acc[j]);
                }
                if (tail > 0 && tail <= 8) {
                    const int j_t = lane >> 3;
                    const int lk = lane & 7;
                    const int sb = full + lk;
                    const float a0 = __shfl_sync(0xffffffffu, acc[0][0], lk);
                    const float a1 = __shfl_sync(0xffffffffu, acc[1][0], lk);
                    const float a2 = __shfl_sync(0xffffffffu, acc[2][0], lk);
                    const float a3 = __shfl_sync(0xffffffffu, acc[3][0], lk);
                    float td[1] = {(j_t == 0) ? a0 : (j_t == 1) ? a1 : (j_t == 2) ? a2 : a3};
                    if (lk < tail) {
                        const RqQx32 qx[1] = {Qa[sb]};
                        rq_fast_sub<TY, 1>(rq_load<TY>(w + (size_t) min(r0 + j_t, C - 1) * rb, sb), Gs1, Gs2, qx, td);
                    }
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const float v = __shfl_sync(0xffffffffu, td[0], (j << 3) | lk);
                        if (lane < tail) acc[j][0] = v;
                    }
                } else if (tail > 0) {
                    const int sb = full + lane;
                    if (sb < nsub) {
                        const RqQx32 qx[1] = {Qa[sb]};
                        RqRaw raw[R];
#pragma unroll
                        for (int j = 0; j < R; ++j) raw[j] = rq_load<TY>(w + (size_t) min(r0 + j, C - 1) * rb, sb);
#pragma unroll
                        for (int j = 0; j < R; ++j) rq_fast_sub<TY, 1>(raw[j], Gs1, Gs2, qx, acc[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const float v = rq_wsum(acc[j][0]);
                    if (lane == 0) acc_i[j] += rq_f32_to_i32(wj * v);
                }
            }
            if (lane == 0) {
                if (r0 + 3 < C && (((uintptr_t) (slot_rows + r0) & 15u) == 0))
                    *(int4*) (slot_rows + r0) = make_int4(acc_i[0], acc_i[1], acc_i[2], acc_i[3]);
                else {
#pragma unroll
                    for (int j = 0; j < R; ++j)
                        if (r0 + j < C) slot_rows[r0 + j] = acc_i[j];
                }
            }
        }
    }
    if ((tid & 31) == 0) __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(done_cnt, 1u);
        if (prev + 1u == (uint32_t) gridDim.x) {
            *done_cnt = 0u;
            const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(y_word, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

struct alignas(16) RqHaloAct {
    int n_act;
    int pad[3];
    const uint8_t* blob[64];
    float sg[64];
    float su[64];
    float wt[64];
};

static constexpr uint64_t kRqMailTimeoutTicks = 1500000000ULL;

template <int TYG, int TYU, int TYD>
__global__ void __launch_bounds__(512)
rq_fast_halo_layer_i32_t1_kernel(const RqQx32* __restrict__ slot_qx, const int* __restrict__ slot_aux,
                                 const uint32_t* x_word, const uint32_t* gen_d, uint32_t* err_d, int K,
                                 const uint8_t* const* __restrict__ tab, const float* __restrict__ sg_t,
                                 const float* __restrict__ su_t, const float* __restrict__ sd_t, size_t eb0,
                                 size_t off_down, int C, int F, size_t rbg, size_t rbu, size_t rbd, float gcap,
                                 float ucap, const uint2* __restrict__ i8lut1, const uint2* __restrict__ i8lut2,
                                 RqQx32* __restrict__ Qx_dev, RqQx32* __restrict__ Qh_dev,
                                 RqHaloAct* __restrict__ halo_act, uint32_t* __restrict__ sync4,
                                 int32_t* __restrict__ slot_rows, uint32_t* y_word) {
    constexpr bool has1 = (TYG == kIQ1_S || TYU == kIQ1_S || TYD == kIQ1_S);
    constexpr bool has2 = (TYG == kIQ2_XXS || TYU == kIQ2_XXS || TYD == kIQ2_XXS);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[has2 ? 256 : 1];
    __shared__ union {
        RqQx32 qx[144];
        RqQx32 qh[160];
    } Qsm;
    __shared__ const uint8_t* sh_blob[32];
    __shared__ float sh_sg[32];
    __shared__ float sh_su[32];
    __shared__ float sh_wt[32];
    __shared__ int sh_na;
    __shared__ uint32_t sh_gen;
    __shared__ int sh_go;

    const int tid = threadIdx.x;
    // Pre-load LUTs into LDS while XTX is still running attention (100% hidden latency!)
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 512) Gs1[i] = __ldg(i8lut1 + i);
    if constexpr (has2)
        for (int i = tid; i < 256; i += 512) Gs2[i] = __ldg(i8lut2 + i);

    uint32_t* ready_gen_p = sync4 + 0;
    uint32_t* bar_gu_p = sync4 + 1;
    uint32_t* gu_done_gen_p = sync4 + 2;
    uint32_t* bar_dn_p = sync4 + 3;
    const int nsub_c = C >> 5;
    const int n4_q = nsub_c * 3;

    if (blockIdx.x == 0) {
        if (tid == 0) {
            const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t t0 = wall_clock64();
            int ok = 1;
            while (__hip_atomic_load(const_cast<uint32_t*>(x_word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != g) {
                if (wall_clock64() - t0 > kRqMailTimeoutTicks) {
                    __hip_atomic_store(err_d, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    ok = 0;
                    break;
                }
                __builtin_amdgcn_s_sleep(2);
            }
            sh_gen = g;
            sh_go = ok;
            if (ok) {
                const uint32_t* aux_u = (const uint32_t*) slot_aux;
                int na = 0;
                for (int k = 0; k < K; ++k) {
                    const int ek = (int) __hip_atomic_load(const_cast<uint32_t*>(aux_u + k), __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_SYSTEM);
                    const uint8_t* bp = tab[ek];
                    if ((uintptr_t) bp > 1u) {
                        const uint32_t wbits = __hip_atomic_load(const_cast<uint32_t*>(aux_u + K + k), __ATOMIC_RELAXED,
                                                                 __HIP_MEMORY_SCOPE_SYSTEM);
                        const float wk = __uint_as_float(wbits);
                        const float sgl = sg_t ? sg_t[ek] : 1.0f;
                        const float sul = su_t ? su_t[ek] : 1.0f;
                        const float wtl = wk * (sd_t ? sd_t[ek] : 1.0f);
                        sh_blob[na] = bp;
                        sh_sg[na] = sgl;
                        sh_su[na] = sul;
                        sh_wt[na] = wtl;
                        halo_act->blob[na] = bp;
                        halo_act->sg[na] = sgl;
                        halo_act->su[na] = sul;
                        halo_act->wt[na] = wtl;
                        ++na;
                    }
                }
                sh_na = na;
                halo_act->n_act = na;
                if (na == 0) {
                    __hip_atomic_store(y_word, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence();
                    __hip_atomic_store(ready_gen_p, g | 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    sh_go = 0;
                }
            } else {
                __threadfence();
                __hip_atomic_store(ready_gen_p, g | 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        __syncthreads();
        if (!sh_go) return;
        using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
        const v4u32* src4 = (const v4u32*) slot_qx;
        uint4* qx4 = (uint4*) Qx_dev;
        uint4* qs4 = (uint4*) Qsm.qx;
        for (int i = tid; i < n4_q; i += 512) {
            const v4u32 raw = __builtin_nontemporal_load(src4 + i);
            const uint4 v = make_uint4(raw[0], raw[1], raw[2], raw[3]);
            qs4[i] = v;
            qx4[i] = v;
        }
        if ((tid & 31) == 0) __threadfence();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(ready_gen_p, sh_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            const uint32_t g = __hip_atomic_load(const_cast<uint32_t*>(gen_d), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            sh_gen = g;
            uint32_t rv = 0;
            while (true) {
                rv = __hip_atomic_load(ready_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((rv & 0x7fffffffu) == g) break;
                __builtin_amdgcn_s_sleep(1);
            }
            sh_go = (rv & 0x80000000u) ? 0 : 1;
            if (sh_go) sh_na = halo_act->n_act;
        }
        __syncthreads();
        if (!sh_go) return;
        if ((tid & 31) == 0)
            (void) __hip_atomic_load(ready_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const int na = sh_na;
        if (tid < na) {
            sh_blob[tid] = halo_act->blob[tid];
            sh_sg[tid] = halo_act->sg[tid];
            sh_su[tid] = halo_act->su[tid];
            sh_wt[tid] = halo_act->wt[tid];
        }
        const uint4* qx4 = (const uint4*) Qx_dev;
        uint4* qs4 = (uint4*) Qsm.qx;
        for (int i = tid; i < n4_q; i += 512) qs4[i] = qx4[i];
        __syncthreads();
    }

    const int na = sh_na;
    const uint32_t gen = sh_gen;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint16_t* h16_dev = (uint16_t*) (Qh_dev + 64 * 128);

    // Phase 1: Warp-parallel GU -> h16_dev (eliminates 25-40% GU block-tile tail imbalance & tid==0 serial pack stall)
    {
        const int full = nsub_c & ~31;
        const int tail = nsub_c & 31;
        const int r_tiles = F >> 1;
        const int tot_w = na * r_tiles;
        const int w_stride = gridDim.x * 16;
        for (int wt = blockIdx.x * 16 + warp; wt < tot_w; wt += w_stride) {
            const int ai = wt / r_tiles;
            const int r0 = (wt - ai * r_tiles) * 2;
            const uint8_t* wg = sh_blob[ai];
            const uint8_t* wu = wg + eb0;
            float acc[2][2][1] = {};
            for (int sb0 = 0; sb0 < full; sb0 += 32) {
                const int sb = sb0 + lane;
                const RqQx32 qx[1] = {Qsm.qx[sb]};
                const RqRaw rg0 = rq_load<TYG>(wg + (size_t) r0 * rbg, sb);
                const RqRaw ru0 = rq_load<TYU>(wu + (size_t) r0 * rbu, sb);
                const RqRaw rg1 = rq_load<TYG>(wg + (size_t) (r0 + 1) * rbg, sb);
                const RqRaw ru1 = rq_load<TYU>(wu + (size_t) (r0 + 1) * rbu, sb);
                rq_fast_sub<TYG, 1>(rg0, Gs1, Gs2, qx, acc[0][0]);
                rq_fast_sub<TYU, 1>(ru0, Gs1, Gs2, qx, acc[1][0]);
                rq_fast_sub<TYG, 1>(rg1, Gs1, Gs2, qx, acc[0][1]);
                rq_fast_sub<TYU, 1>(ru1, Gs1, Gs2, qx, acc[1][1]);
            }
            if (tail > 0 && tail <= 16) {
                const int j_t = lane >> 4;
                const int lk = lane & 15;
                const int sb = full + lk;
                const float g1 = __shfl_xor_sync(0xffffffffu, acc[0][1][0], 16);
                const float u1 = __shfl_xor_sync(0xffffffffu, acc[1][1][0], 16);
                float tg[1] = {(j_t == 0) ? acc[0][0][0] : g1};
                float tu[1] = {(j_t == 0) ? acc[1][0][0] : u1};
                if (lk < tail) {
                    const RqQx32 qx[1] = {Qsm.qx[sb]};
                    const int r = r0 + j_t;
                    rq_fast_sub<TYG, 1>(rq_load<TYG>(wg + (size_t) r * rbg, sb), Gs1, Gs2, qx, tg);
                    rq_fast_sub<TYU, 1>(rq_load<TYU>(wu + (size_t) r * rbu, sb), Gs1, Gs2, qx, tu);
                }
                const float g1o = __shfl_xor_sync(0xffffffffu, tg[0], 16);
                const float u1o = __shfl_xor_sync(0xffffffffu, tu[0], 16);
                if (lane < tail) {
                    acc[0][0][0] = tg[0];
                    acc[0][1][0] = g1o;
                    acc[1][0][0] = tu[0];
                    acc[1][1][0] = u1o;
                }
            } else if (tail > 0) {
                const int sb = full + lane;
                if (sb < nsub_c) {
                    const RqQx32 qx[1] = {Qsm.qx[sb]};
                    rq_fast_sub<TYG, 1>(rq_load<TYG>(wg + (size_t) r0 * rbg, sb), Gs1, Gs2, qx, acc[0][0]);
                    rq_fast_sub<TYU, 1>(rq_load<TYU>(wu + (size_t) r0 * rbu, sb), Gs1, Gs2, qx, acc[1][0]);
                    rq_fast_sub<TYG, 1>(rq_load<TYG>(wg + (size_t) (r0 + 1) * rbg, sb), Gs1, Gs2, qx, acc[0][1]);
                    rq_fast_sub<TYU, 1>(rq_load<TYU>(wu + (size_t) (r0 + 1) * rbu, sb), Gs1, Gs2, qx, acc[1][1]);
                }
            }
            const float vg0 = rq_wsum(acc[0][0][0]), vu0 = rq_wsum(acc[1][0][0]);
            const float vg1 = rq_wsum(acc[0][1][0]), vu1 = rq_wsum(acc[1][1][0]);
            if (lane < 2) {
                const float vg = lane == 0 ? vg0 : vg1;
                const float vu = lane == 0 ? vu0 : vu1;
                const float sgl = sh_sg[ai];
                const float sul = sh_su[ai];
                const float g = vg * sgl, u = vu * sul;
                h16_dev[(size_t) ai * F + r0 + lane] =
                    f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
            }
        }
    }

    // Fast on-chip grid barrier between GU and Down (all blocks co-resident; per-warp fence/acquire for dual-CU WGP)
    if (lane == 0) __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t arr = __hip_atomic_fetch_add(bar_gu_p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arr == (uint32_t) gridDim.x) {
            *bar_gu_p = 0u;
            __hip_atomic_store(gu_done_gen_p, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(gu_done_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != gen) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    if (lane == 0)
        (void) __hip_atomic_load(gu_done_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();

    // Parallel LDS Qh pack: all <= 160 sub-blocks (na <= 5 at F=1024, ~95% of layers) packed simultaneously into
    // Qsm.qh (26.7 KB LDS -> guarantees 2 blocks/WGP = 40 co-resident blocks); na > 5 falls back cleanly to Qh_dev.
    const int nsub_f = F >> 5;
    const int tot_qh = na * nsub_f;
    const bool qh_lds = (tot_qh <= 160);
    if (qh_lds) {
        for (int i = tid; i < tot_qh; i += 512) Qsm.qh[i] = rq_pack_f16_32(h16_dev + (size_t) i * 32);
    } else {
        for (int i = blockIdx.x * 512 + tid; i < tot_qh; i += gridDim.x * 512)
            Qh_dev[i] = rq_pack_f16_32(h16_dev + (size_t) i * 32);
        if (lane == 0) __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t arr = __hip_atomic_fetch_add(bar_gu_p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (arr == (uint32_t) gridDim.x) {
                *bar_gu_p = 0u;
                __hip_atomic_store(gu_done_gen_p, gen | 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(gu_done_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != (gen | 0x80000000u))
                    __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        if (lane == 0)
            (void) __hip_atomic_load(gu_done_gen_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    // Phase 2: Down -> associative int32 sum -> slot_rows (Gs1/Gs2 AND Qsm.qh HOT in LDS!)
    {
        constexpr int R = 4;
        const int full = nsub_f & ~31;
        const int tail = nsub_f & 31;
        const int ntiles = (C + R - 1) / R;
        const int stride = gridDim.x * 16;
        for (int t = blockIdx.x * 16 + warp; t < ntiles; t += stride) {
            const int r0 = t * R;
            int32_t acc_i[R] = {};
            for (int ai = 0; ai < na; ++ai) {
                const float wj = sh_wt[ai];
                const uint8_t* w = sh_blob[ai] + off_down;
                const RqQx32* Qa = (qh_lds ? Qsm.qh : Qh_dev) + (size_t) ai * nsub_f;
                float acc[R][1] = {};
                for (int sb0 = 0; sb0 < full; sb0 += 32) {
                    const int sb = sb0 + lane;
                    const RqQx32 qx[1] = {Qa[sb]};
                    RqRaw raw[R];
#pragma unroll
                    for (int j = 0; j < R; ++j) raw[j] = rq_load<TYD>(w + (size_t) min(r0 + j, C - 1) * rbd, sb);
#pragma unroll
                    for (int j = 0; j < R; ++j) rq_fast_sub<TYD, 1>(raw[j], Gs1, Gs2, qx, acc[j]);
                }
                if (tail > 0 && tail <= 8) {
                    const int j_t = lane >> 3;
                    const int lk = lane & 7;
                    const int sb = full + lk;
                    const float a0 = __shfl_sync(0xffffffffu, acc[0][0], lk);
                    const float a1 = __shfl_sync(0xffffffffu, acc[1][0], lk);
                    const float a2 = __shfl_sync(0xffffffffu, acc[2][0], lk);
                    const float a3 = __shfl_sync(0xffffffffu, acc[3][0], lk);
                    float td[1] = {(j_t == 0) ? a0 : (j_t == 1) ? a1 : (j_t == 2) ? a2 : a3};
                    if (lk < tail) {
                        const RqQx32 qx[1] = {Qa[sb]};
                        rq_fast_sub<TYD, 1>(rq_load<TYD>(w + (size_t) min(r0 + j_t, C - 1) * rbd, sb), Gs1, Gs2, qx, td);
                    }
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const float v = __shfl_sync(0xffffffffu, td[0], (j << 3) | lk);
                        if (lane < tail) acc[j][0] = v;
                    }
                } else if (tail > 0) {
                    const int sb = full + lane;
                    if (sb < nsub_f) {
                        const RqQx32 qx[1] = {Qa[sb]};
                        RqRaw raw[R];
#pragma unroll
                        for (int j = 0; j < R; ++j) raw[j] = rq_load<TYD>(w + (size_t) min(r0 + j, C - 1) * rbd, sb);
#pragma unroll
                        for (int j = 0; j < R; ++j) rq_fast_sub<TYD, 1>(raw[j], Gs1, Gs2, qx, acc[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const float v = rq_wsum(acc[j][0]);
                    if (lane == 0) acc_i[j] += rq_f32_to_i32(wj * v);
                }
            }
            if (lane == 0) {
                if (r0 + 3 < C && (((uintptr_t) (slot_rows + r0) & 15u) == 0))
                    *(int4*) (slot_rows + r0) = make_int4(acc_i[0], acc_i[1], acc_i[2], acc_i[3]);
                else {
#pragma unroll
                    for (int j = 0; j < R; ++j)
                        if (r0 + j < C) slot_rows[r0 + j] = acc_i[j];
                }
            }
        }
    }
    if (lane == 0) __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(bar_dn_p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (uint32_t) gridDim.x) {
            *bar_dn_p = 0u;
            __hip_atomic_store(y_word, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

int g_rq_fast = 0;
uint2* g_rq_iq1s_lut[16] = {};
uint2* g_rq_iq2xxs_lut[16] = {};
RqQx32* g_rq_qx[16] = {};
RqQx32* g_rq_qh[16] = {};
uint32_t* g_rq_pub_cnt[16] = {};
RqHaloAct* g_rq_halo_act[16] = {};
uint32_t* g_rq_halo_sync[16] = {};
int g_rq_wgp[16] = {};

int g_rq_on = -1;
bool rq_on() {
#if defined(MAYA_HIP_WAVE64)
    return false;   // (the lanes' butterfly is a 32-lane wave's)
#else
    if (g_rq_on < 0) g_rq_on = !(getenv("IK2_RDNA_IQ_ROWS") && !atoi(getenv("IK2_RDNA_IQ_ROWS")));
    return g_rq_on > 0;
#endif
}
// (a row: whole 256-value blocks, at least a step of 32 sub-blocks; NVFP4: whole 64-value blocks, a step of 512)
bool rq_fits(int ty, int K) {
    if (ty == kNVFP4) {
        static const bool nv = !(getenv("IK2_RDNA_NV") && !atoi(getenv("IK2_RDNA_NV")));
        return nv && K % 64 == 0 && K >= 512;
    }
    return rq_type(ty) && K % 256 == 0 && K >= 1024;
}

}  // namespace

void experts_rdna_iq_set(int on) { g_rq_on = on; }
void experts_rdna_iq_fast_set(int on) {
    g_rq_fast = on;
    const bool pf_off = getenv("IK2_RDNA_PF_FAST") && !atoi(getenv("IK2_RDNA_PF_FAST"));
    experts_rdna_pf_fast_set(on && !pf_off ? 1 : 0);
}
void experts_rdna_iq_fast_init() {
#if !defined(MAYA_HIP_WAVE64)
    experts_rdna_pf_fast_init();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
    if (g_rq_qx[dev]) return;
    cudaDeviceProp dp{};
    if (cudaGetDeviceProperties(&dp, dev) != cudaSuccess) return;
    // RDNA3 / 3.5 / 4 only (gfx11xx / gfx12xx have v_dot4_i32_iu8)
    if (dp.major < 11) return;
    uint2 *l1 = nullptr, *l2 = nullptr;
    RqQx32 *qx = nullptr, *qh = nullptr;
    uint32_t *pcnt = nullptr, *hsync = nullptr;
    RqHaloAct* hact = nullptr;
    if (cudaMalloc(&l1, 2048 * sizeof(uint2)) != cudaSuccess ||
        cudaMalloc(&l2, 256 * sizeof(uint2)) != cudaSuccess ||
        cudaMalloc(&qx, (size_t) 64 * 256 * sizeof(RqQx32)) != cudaSuccess ||
        cudaMalloc(&qh, (size_t) 64 * 256 * sizeof(RqQx32)) != cudaSuccess ||
        cudaMalloc(&pcnt, 64 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&hact, 128 * sizeof(RqHaloAct)) != cudaSuccess ||
        cudaMalloc(&hsync, 128 * 4 * sizeof(uint32_t)) != cudaSuccess) {
        if (l1) cudaFree(l1);
        if (l2) cudaFree(l2);
        if (qx) cudaFree(qx);
        if (qh) cudaFree(qh);
        if (pcnt) cudaFree(pcnt);
        if (hact) cudaFree(hact);
        if (hsync) cudaFree(hsync);
        (void) cudaGetLastError();
        return;
    }
    cudaMemset(pcnt, 0, 64 * sizeof(uint32_t));
    cudaMemset(hsync, 0, 128 * 4 * sizeof(uint32_t));
    cudaMemcpy(l1, ik2_iq::host::iq1s_grid, 2048 * sizeof(uint2), cudaMemcpyHostToDevice);
    cudaMemcpy(l2, ik2_iq::host::iq2xxs_grid, 256 * sizeof(uint2), cudaMemcpyHostToDevice);
    g_rq_iq1s_lut[dev] = l1;
    g_rq_iq2xxs_lut[dev] = l2;
    g_rq_qx[dev] = qx;
    g_rq_qh[dev] = qh;
    g_rq_pub_cnt[dev] = pcnt;
    g_rq_halo_act[dev] = hact;
    g_rq_halo_sync[dev] = hsync;
    g_rq_wgp[dev] = std::max(1, dp.multiProcessorCount);
#endif
}

static unsigned rq_nblk(int dev, int def_mul) {
    static const int env_mul = getenv("IK2_RQ_NBLK") ? atoi(getenv("IK2_RQ_NBLK")) : 0;
    const int mul = env_mul > 0 ? env_mul : def_mul;
    return (unsigned) std::max(8, g_rq_wgp[dev] * mul);
}

void* experts_rdna_iq_fast_qx_ptr(int dev) {
    return (g_rq_fast && dev >= 0 && dev < 16) ? (void*) g_rq_qx[dev] : nullptr;
}
bool experts_rdna_iq_fast_fits_gu(int ty_gate, int ty_up, int C) {
    return g_rq_fast && rq_on() && rq_type(ty_gate) && rq_type(ty_up) && rq_fits(ty_gate, C) && rq_fits(ty_up, C) &&
           C <= 8192;
}
bool experts_rdna_iq_fast_fits_down(int ty_down, int F) {
    return g_rq_fast && rq_on() && rq_type(ty_down) && rq_fits(ty_down, F) && F <= 8192;
}
bool experts_rdna_iq_fast_gu_q_t1(const uint8_t* const* blob, int G, int ty_gate, int ty_up, size_t eb0, int C, int F,
                                  const float* sg, const float* su, float gcap, float ucap, cudaStream_t s) {
    if (!experts_rdna_iq_fast_fits_gu(ty_gate, ty_up, C) || G <= 0 || G > 64 || (F & 31) != 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_qx[dev] || !g_rq_qh[dev]) return false;
    const size_t rbg = mv_row_bytes(ty_gate, C), rbu = mv_row_bytes(ty_up, C);
    const unsigned nblk = rq_nblk(dev, 2);
    const bool q_lds = (C <= 4608);
#define IK2_RQF_GUQ(TG, TU, QL) \
    rq_fast_gu_q_t1_kernel<TG, TU, QL><<<nblk, 512, 0, s>>>(blob, G, eb0, g_rq_qx[dev], g_rq_iq1s_lut[dev], \
                                                            g_rq_iq2xxs_lut[dev], C, F, rbg, rbu, sg, su, gcap, ucap, \
                                                            g_rq_qh[dev])
    if (q_lds) {
        if (ty_gate == kIQ1_S && ty_up == kIQ1_S) IK2_RQF_GUQ(kIQ1_S, kIQ1_S, true);
        else if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) IK2_RQF_GUQ(kIQ2_XXS, kIQ2_XXS, true);
        else if (ty_gate == kIQ1_S) IK2_RQF_GUQ(kIQ1_S, kIQ2_XXS, true);
        else IK2_RQF_GUQ(kIQ2_XXS, kIQ1_S, true);
    } else {
        if (ty_gate == kIQ1_S && ty_up == kIQ1_S) IK2_RQF_GUQ(kIQ1_S, kIQ1_S, false);
        else if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) IK2_RQF_GUQ(kIQ2_XXS, kIQ2_XXS, false);
        else if (ty_gate == kIQ1_S) IK2_RQF_GUQ(kIQ1_S, kIQ2_XXS, false);
        else IK2_RQF_GUQ(kIQ2_XXS, kIQ1_S, false);
    }
#undef IK2_RQF_GUQ
    check("rq_fast_gu_q_t1");
    return true;
}
bool experts_rdna_iq_fast_down_preq_t1(const uint8_t* const* blob, int G, int ty_down, size_t off_down, int C, int F,
                                       float* y, cudaStream_t s) {
    if (!experts_rdna_iq_fast_fits_down(ty_down, F) || G <= 0 || G > 64) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_qh[dev]) return false;
    const size_t rb = mv_row_bytes(ty_down, F);
    const unsigned nblk = rq_nblk(dev, 2);
    if (ty_down == kIQ1_S)
        rq_fast_down_t1_kernel<kIQ1_S><<<nblk, 512, 0, s>>>(blob, G, off_down, g_rq_qh[dev], g_rq_iq1s_lut[dev],
                                                            g_rq_iq2xxs_lut[dev], C, F, rb, y);
    else
        rq_fast_down_t1_kernel<kIQ2_XXS><<<nblk, 512, 0, s>>>(blob, G, off_down, g_rq_qh[dev], g_rq_iq1s_lut[dev],
                                                              g_rq_iq2xxs_lut[dev], C, F, rb, y);
    check("rq_fast_down_preq_t1");
    return true;
}
bool experts_rdna_iq_fast_down_pub_i32_t1(const uint8_t* const* blob, const float* wt, int G, int ty_down,
                                          size_t off_down, int C, int F, int32_t* slot_rows, uint32_t* y_word,
                                          const uint32_t* gen_d, int vis, cudaStream_t s) {
    if (!experts_rdna_iq_fast_fits_down(ty_down, F) || G <= 0 || G > 64) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_qh[dev] || !g_rq_pub_cnt[dev]) return false;
    const size_t rb = mv_row_bytes(ty_down, F);
    const unsigned nblk = rq_nblk(dev, 2);
    uint32_t* cnt = g_rq_pub_cnt[dev] + (vis & 63);
    if (ty_down == kIQ1_S)
        rq_fast_down_pub_i32_t1_kernel<kIQ1_S><<<nblk, 512, 0, s>>>(blob, wt, G, off_down, g_rq_qh[dev],
                                                                    g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb,
                                                                    slot_rows, cnt, y_word, gen_d);
    else
        rq_fast_down_pub_i32_t1_kernel<kIQ2_XXS><<<nblk, 512, 0, s>>>(blob, wt, G, off_down, g_rq_qh[dev],
                                                                      g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb,
                                                                      slot_rows, cnt, y_word, gen_d);
    check("rq_fast_down_pub_i32_t1");
    return true;
}

template <int TYG, int TYU, int TYD>
static bool rq_launch_halo_layer(int dev, const void* slot_qx, const void* slot_aux, const uint32_t* x_word,
                                 const uint32_t* gen_d, uint32_t* err_d, int K, const uint8_t* const* tab,
                                 const float* sg_t, const float* su_t, const float* sd_t, size_t eb0, size_t off_down,
                                 int C, int F, size_t rbg, size_t rbu, size_t rbd, float gcap, float ucap,
                                 int32_t* slot_rows, uint32_t* y_word, int vis, cudaStream_t s) {
    static int s_max_b[16] = {};
    int max_b = s_max_b[dev];
    if (max_b == 0) {
        int mb = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&mb, rq_fast_halo_layer_i32_t1_kernel<TYG, TYU, TYD>, 512, 0) !=
            hipSuccess)
            mb = -1;
        s_max_b[dev] = mb > 0 ? mb : -1;
        max_b = s_max_b[dev];
    }
    if (max_b < 1) return false;
    static const int env_mul = getenv("IK2_HALO_FUSE_MUL") ? atoi(getenv("IK2_HALO_FUSE_MUL")) : 2;
    const int mul = std::max(1, std::min(env_mul > 0 ? env_mul : 2, max_b));
    const unsigned nblk = (unsigned) (g_rq_wgp[dev] * mul);
    rq_fast_halo_layer_i32_t1_kernel<TYG, TYU, TYD><<<nblk, 512, 0, s>>>(
        (const RqQx32*) slot_qx, (const int*) slot_aux, x_word, gen_d, err_d, K, tab, sg_t, su_t, sd_t, eb0, off_down,
        C, F, rbg, rbu, rbd, gcap, ucap, g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], g_rq_qx[dev], g_rq_qh[dev],
        g_rq_halo_act[dev] + vis, g_rq_halo_sync[dev] + vis * 4, slot_rows, y_word);
    check("rq_fast_halo_layer_i32_t1");
    return true;
}

bool experts_rdna_iq_fast_halo_layer_i32_t1(const void* slot_qx, const void* slot_aux, const uint32_t* x_word,
                                            const uint32_t* gen_d, uint32_t* err_d, int K,
                                            const uint8_t* const* tab, const float* sg_t, const float* su_t,
                                            const float* sd_t, int ty_gate, int ty_up, int ty_down, size_t eb0,
                                            size_t off_down, int C, int F, float gcap, float ucap, int32_t* slot_rows,
                                            uint32_t* y_word, int vis, cudaStream_t s) {
    if (!experts_rdna_iq_fast_fits_gu(ty_gate, ty_up, C) || !experts_rdna_iq_fast_fits_down(ty_down, F) ||
        K <= 0 || K > 32 || (size_t) K * (size_t) F * 2 > (size_t) 64 * 128 * sizeof(RqQx32) || C > 4608 ||
        (C & 31) != 0 || (F & 31) != 0 || vis < 0 || vis >= 128)
        return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_qx[dev] || !g_rq_qh[dev] || !g_rq_halo_act[dev] || !g_rq_halo_sync[dev])
        return false;
    const size_t rbg = mv_row_bytes(ty_gate, C), rbu = mv_row_bytes(ty_up, C), rbd = mv_row_bytes(ty_down, F);
#define IK2_HL(TG, TU, TD)                                                                                           \
    rq_launch_halo_layer<TG, TU, TD>(dev, slot_qx, slot_aux, x_word, gen_d, err_d, K, tab, sg_t, su_t, sd_t, eb0,   \
                                     off_down, C, F, rbg, rbu, rbd, gcap, ucap, slot_rows, y_word, vis, s)
    if (ty_down == kIQ1_S) {
        if (ty_gate == kIQ1_S && ty_up == kIQ1_S) return IK2_HL(kIQ1_S, kIQ1_S, kIQ1_S);
        if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) return IK2_HL(kIQ2_XXS, kIQ2_XXS, kIQ1_S);
        if (ty_gate == kIQ1_S) return IK2_HL(kIQ1_S, kIQ2_XXS, kIQ1_S);
        return IK2_HL(kIQ2_XXS, kIQ1_S, kIQ1_S);
    } else {
        if (ty_gate == kIQ1_S && ty_up == kIQ1_S) return IK2_HL(kIQ1_S, kIQ1_S, kIQ2_XXS);
        if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) return IK2_HL(kIQ2_XXS, kIQ2_XXS, kIQ2_XXS);
        if (ty_gate == kIQ1_S) return IK2_HL(kIQ1_S, kIQ2_XXS, kIQ2_XXS);
        return IK2_HL(kIQ2_XXS, kIQ1_S, kIQ2_XXS);
    }
#undef IK2_HL
}
bool experts_rdna_iq_fast_gu_preq(const uint8_t* const* blob, int G, int ty_gate, int ty_up, size_t eb0, int C, int F,
                                  const float* sg, const float* su, float gcap, float ucap, uint16_t* h,
                                  cudaStream_t s) {
    if (!experts_rdna_iq_fast_fits_gu(ty_gate, ty_up, C) || G <= 0 || G > 64) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_qx[dev]) return false;
    const size_t rbg = mv_row_bytes(ty_gate, C), rbu = mv_row_bytes(ty_up, C);
    const unsigned nblk = rq_nblk(dev, 6);
#define IK2_RQF_GU_PREQ(TG, TU) \
    rq_fast_gu_kernel<TG, TU, true><<<nblk, 128, 0, s>>>(blob, nullptr, nullptr, nullptr, nullptr, G, eb0, \
                                                         g_rq_qx[dev], g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], \
                                                         C, F, rbg, rbu, sg, su, gcap, ucap, h, F)
    if (ty_gate == kIQ1_S && ty_up == kIQ1_S) IK2_RQF_GU_PREQ(kIQ1_S, kIQ1_S);
    else if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) IK2_RQF_GU_PREQ(kIQ2_XXS, kIQ2_XXS);
    else if (ty_gate == kIQ1_S) IK2_RQF_GU_PREQ(kIQ1_S, kIQ2_XXS);
    else IK2_RQF_GU_PREQ(kIQ2_XXS, kIQ1_S);
#undef IK2_RQF_GU_PREQ
    check("rq_fast_gu_preq");
    return true;
}

// the launches: false = not these kernels' (the caller's generic ones run)
static bool rq_gu(const uint8_t* const* blob, const int* n, const int* tok, const int* row, const int* orow, int G,
                  int ty_gate, int ty_up, size_t eb0, const float* x, int C, int F, const float* sg, const float* su,
                  float gcap, float ucap, uint16_t* h, int h_ld, cudaStream_t s) {
    if (!rq_on() || !rq_fits(ty_gate, C) || !rq_fits(ty_up, C)) return false;
    if ((ty_gate == kNVFP4) != (ty_up == kNVFP4)) return false;   // (another unit a lane: not in one wave)
#if !RQ_IQ2GU
    if (ty_gate == kIQ2_XXS || ty_up == kIQ2_XXS) return false;
#endif
    if (g_rq_fast && rq_type(ty_gate) && rq_type(ty_up) && G > 0 && G <= 64 && C <= 8192) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 16 && g_rq_qx[dev]) {
            const size_t rbg = mv_row_bytes(ty_gate, C), rbu = mv_row_bytes(ty_up, C);
            const int nsub = C >> 5;
            if (!n) {
                rq_quant_f32_picks_kernel<<<dim3((unsigned) ((nsub + 31) / 32), (unsigned) G), 32, 0, s>>>(
                    blob, tok, G, x, C, g_rq_qx[dev]);
            } else {
                rq_quant_f32_win_kernel<<<dim3((unsigned) ((nsub + 31) / 32), 8u), 32, 0, s>>>(
                    blob, n, tok, G, x, C, g_rq_qx[dev]);
            }
            const unsigned nblk = rq_nblk(dev, 6);
#define IK2_RQF_GU(TG, TU) \
    rq_fast_gu_kernel<TG, TU><<<nblk, 128, 0, s>>>(blob, n, tok, row, orow, G, eb0, g_rq_qx[dev], g_rq_iq1s_lut[dev], \
                                                   g_rq_iq2xxs_lut[dev], C, F, rbg, rbu, sg, su, gcap, ucap, h, h_ld)
            if (ty_gate == kIQ1_S && ty_up == kIQ1_S) IK2_RQF_GU(kIQ1_S, kIQ1_S);
            else if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) IK2_RQF_GU(kIQ2_XXS, kIQ2_XXS);
            else if (ty_gate == kIQ1_S) IK2_RQF_GU(kIQ1_S, kIQ2_XXS);
            else IK2_RQF_GU(kIQ2_XXS, kIQ1_S);
#undef IK2_RQF_GU
            check("rq_fast_gu");
            return true;
        }
    }
    const int rw = kRqW * rq_rg(ty_gate);
    const dim3 g((unsigned) ((F + rw - 1) / rw), (unsigned) G);
    const size_t rbg = mv_row_bytes(ty_gate, C), rbu = mv_row_bytes(ty_up, C);
#define IK2_RQ_GU(TG, TU) \
    rq_gu_kernel<TG, TU><<<g, kRqW * 32, 0, s>>>(blob, n, tok, row, orow, eb0, x, C, F, rbg, rbu, sg, su, gcap, ucap, \
                                                 h, h_ld)
    if (ty_gate == kNVFP4) IK2_RQ_GU(kNVFP4, kNVFP4);
    else if (ty_gate == kIQ1_S && ty_up == kIQ1_S) IK2_RQ_GU(kIQ1_S, kIQ1_S);
    else if (ty_gate == kIQ2_XXS && ty_up == kIQ2_XXS) IK2_RQ_GU(kIQ2_XXS, kIQ2_XXS);
    else if (ty_gate == kIQ1_S) IK2_RQ_GU(kIQ1_S, kIQ2_XXS);
    else IK2_RQ_GU(kIQ2_XXS, kIQ1_S);
#undef IK2_RQ_GU
    check("rq_gu");
    return true;
}
static bool rq_down(const uint8_t* const* blob, const int* n, const int* row, int G, int ty_down, size_t off_down,
                    const uint16_t* h, int C, int F, float* y, cudaStream_t s) {
    if (!rq_on() || !rq_fits(ty_down, F)) return false;
    if (g_rq_fast && rq_type(ty_down) && G > 0 && G <= 64 && F <= 8192) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 16 && g_rq_qx[dev]) {
            const size_t rb = mv_row_bytes(ty_down, F);
            const int nsub = F >> 5;
            if (!n) {
                rq_quant_f16_picks_kernel<<<dim3((unsigned) ((nsub + 31) / 32), (unsigned) G), 32, 0, s>>>(
                    blob, G, h, F, g_rq_qx[dev]);
            } else {
                rq_quant_f16_win_kernel<<<dim3((unsigned) ((nsub + 31) / 32), (unsigned) G), 32, 0, s>>>(
                    blob, n, row, G, h, F, g_rq_qx[dev]);
            }
            const unsigned nblk = rq_nblk(dev, 6);
            if (ty_down == kIQ1_S)
                rq_fast_down_kernel<kIQ1_S><<<nblk, 128, 0, s>>>(blob, n, row, G, off_down, g_rq_qx[dev],
                                                                 g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb, y);
            else
                rq_fast_down_kernel<kIQ2_XXS><<<nblk, 128, 0, s>>>(blob, n, row, G, off_down, g_rq_qx[dev],
                                                                   g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb, y);
            check("rq_fast_down");
            return true;
        }
    }
    const int rw = kRqW * rq_rd(ty_down);
    const dim3 g((unsigned) ((C + rw - 1) / rw), (unsigned) G);
    const size_t rb = mv_row_bytes(ty_down, F);
    if (ty_down == kNVFP4) rq_down_kernel<kNVFP4><<<g, kRqW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    else if (ty_down == kIQ1_S) rq_down_kernel<kIQ1_S><<<g, kRqW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    else rq_down_kernel<kIQ2_XXS><<<g, kRqW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    check("rq_down");
    return true;
}

// ---- Low-row-count (nr <= 8) coalesced sudot4 IQ1_S / IQ2_XXS prefill kernels ----
namespace {
__global__ void rq_quant_f16_contig_kernel(const uint16_t* __restrict__ x16, int n_rows, int K, RqQx32* __restrict__ Q) {
    const int row = blockIdx.y;
    if (row >= n_rows) return;
    const int nsub = K >> 5;
    const int sb = blockIdx.x * 32 + threadIdx.x;
    if (sb >= nsub) return;
    Q[(size_t) row * nsub + sb] = rq_pack_f16_32(x16 + (size_t) row * K + (size_t) sb * 32);
}

template <int TY, int NM>
__device__ __forceinline__ void rq_pf_gu_pass_r1(const uint8_t* wg, const uint8_t* wu, size_t rb, int r0, int C, int F,
                                                 const RqQx32* Q, const uint2* Gs1, const uint2* Gs2, int row0, int live,
                                                 const float* sg, const float* su, float gcap, float ucap, uint16_t* h16) {
    const int lane = threadIdx.x & 31;
    const int nsub = C >> 5;
    const int full = nsub & ~31;
    const int tail = nsub & 31;
    float accg[NM], accu[NM];
#pragma unroll
    for (int m = 0; m < NM; ++m) accg[m] = 0.0f, accu[m] = 0.0f;
    const int r = min(r0, F - 1);
    const uint8_t* wgr = wg + (size_t) r * rb;
    const uint8_t* wur = wu + (size_t) r * rb;
    for (int sb0 = 0; sb0 < full; sb0 += 32) {
        const int sb = sb0 + lane;
        RqQx32 qx[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) (row0 + min(m, live - 1)) * nsub + sb];
        const RqRaw rg = rq_load<TY>(wgr, sb);
        const RqRaw ru = rq_load<TY>(wur, sb);
        rq_fast_sub<TY, NM>(rg, Gs1, Gs2, qx, accg);
        rq_fast_sub<TY, NM>(ru, Gs1, Gs2, qx, accu);
    }
    if (tail > 0) {
        const int sb = full + lane;
        if (sb < nsub) {
            RqQx32 qx[NM];
#pragma unroll
            for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) (row0 + min(m, live - 1)) * nsub + sb];
            const RqRaw rg = rq_load<TY>(wgr, sb);
            const RqRaw ru = rq_load<TY>(wur, sb);
            rq_fast_sub<TY, NM>(rg, Gs1, Gs2, qx, accg);
            rq_fast_sub<TY, NM>(ru, Gs1, Gs2, qx, accu);
        }
    }
    float vg = 0.0f, vu = 0.0f;
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        const float tg = rq_wsum(accg[m]), tu = rq_wsum(accu[m]);
        if (lane == m) vg = tg, vu = tu;
    }
    if (lane < live && r0 < F) {
        const int rr = row0 + lane;
        const float g = vg * sg[rr], u = vu * su[rr];
        h16[(size_t) rr * F + r0] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
    }
}

template <int TY>
__global__ void __launch_bounds__(128)
rq_fast_pf_gu_kernel(const uint8_t* const* __restrict__ eptr, const int4* __restrict__ tiles, int n_tiles, size_t eb0,
                     const RqQx32* __restrict__ Q, const uint2* __restrict__ i8lut1, const uint2* __restrict__ i8lut2,
                     int C, int F, size_t rb, const float* __restrict__ sg, const float* __restrict__ su,
                     float gcap, float ucap, uint16_t* __restrict__ h16) {
    if (n_tiles <= 0) return;
    constexpr bool has1 = (TY == kIQ1_S);
    constexpr bool has2 = (TY == kIQ2_XXS);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[has2 ? 256 : 1];
    const int tid = threadIdx.x;
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 128) Gs1[i] = __ldg(i8lut1 + i);
    if constexpr (has2)
        for (int i = tid; i < 256; i += 128) Gs2[i] = __ldg(i8lut2 + i);
    __syncthreads();

    constexpr int R = 2;
    const int warp = tid >> 5;
    const int tiles_per_exp = (F + R - 1) / R;
    const int total_tiles = n_tiles * tiles_per_exp;
    const int w_stride = gridDim.x * 4;

    for (int t = blockIdx.x * 4 + warp; t < total_tiles; t += w_stride) {
        const int ti = t / tiles_per_exp;
        const int4 tl = tiles[ti];
        const uint8_t* bl = eptr[tl.x];
        if (!bl) continue;
        const int row0 = tl.y, n = tl.z;
        const int r0 = (t - ti * tiles_per_exp) * R;
        for (int m = 0; m < n;) {
            const int left = n - m;
            if (left >= 5) {
                const int lv = min(left, 8);
                rq_pf_gu_pass_r1<TY, 8>(bl, bl + eb0, rb, r0, C, F, Q, Gs1, Gs2, row0 + m, lv, sg, su, gcap, ucap, h16);
                if (r0 + 1 < F)
                    rq_pf_gu_pass_r1<TY, 8>(bl, bl + eb0, rb, r0 + 1, C, F, Q, Gs1, Gs2, row0 + m, lv, sg, su, gcap, ucap, h16);
                m += 8;
            } else if (left >= 3) {
                RqFastGu mem[4];
                for (int k_ = 0; k_ < 4; ++k_) {
                    const int rr = row0 + m + min(k_, left - 1);
                    mem[k_] = {rr, sg[rr], su[rr], h16 + (size_t) rr * F};
                }
                rq_fast_gu_pass<TY, TY, 4>(bl, bl + eb0, rb, rb, r0, C, F, Q, Gs1, Gs2, mem, left, gcap, ucap);
                m += 4;
            } else if (left == 2) {
                const int rA = row0 + m, rB = row0 + m + 1;
                const RqFastGu mem[2] = {{rA, sg[rA], su[rA], h16 + (size_t) rA * F},
                                         {rB, sg[rB], su[rB], h16 + (size_t) rB * F}};
                rq_fast_gu_pass<TY, TY, 2>(bl, bl + eb0, rb, rb, r0, C, F, Q, Gs1, Gs2, mem, 2, gcap, ucap);
                m += 2;
            } else {
                const int rA = row0 + m;
                const RqFastGu mem[1] = {{rA, sg[rA], su[rA], h16 + (size_t) rA * F}};
                rq_fast_gu_pass<TY, TY, 1>(bl, bl + eb0, rb, rb, r0, C, F, Q, Gs1, Gs2, mem, 1, gcap, ucap);
                m += 1;
            }
        }
    }
}

template <int TY, int R, int NM>
__device__ __forceinline__ void rq_pf_down_pass_f16(const uint8_t* w, size_t rbd, int r0, int C, int F,
                                                    const RqQx32* Q, const uint2* Gs1, const uint2* Gs2,
                                                    int row0, int live, uint16_t* y16) {
    const int lane = threadIdx.x & 31;
    const int nsub = F >> 5;
    const int full = nsub & ~31;
    const int tail = nsub & 31;
    float acc[R][NM];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) acc[j][m] = 0.0f;
    for (int sb0 = 0; sb0 < full; sb0 += 32) {
        const int sb = sb0 + lane;
        RqQx32 qx[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) (row0 + min(m, live - 1)) * nsub + sb];
        RqRaw raw[R];
#pragma unroll
        for (int j = 0; j < R; ++j) raw[j] = rq_load<TY>(w + (size_t) min(r0 + j, C - 1) * rbd, sb);
#pragma unroll
        for (int j = 0; j < R; ++j) rq_fast_sub<TY, NM>(raw[j], Gs1, Gs2, qx, acc[j]);
    }
    if (tail > 0) {
        const int sb = full + lane;
        if (sb < nsub) {
            RqQx32 qx[NM];
#pragma unroll
            for (int m = 0; m < NM; ++m) qx[m] = Q[(size_t) (row0 + min(m, live - 1)) * nsub + sb];
            RqRaw raw[R];
#pragma unroll
            for (int j = 0; j < R; ++j) raw[j] = rq_load<TY>(w + (size_t) min(r0 + j, C - 1) * rbd, sb);
#pragma unroll
            for (int j = 0; j < R; ++j) rq_fast_sub<TY, NM>(raw[j], Gs1, Gs2, qx, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < R; ++j) {
        float val = 0.0f;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float v = rq_wsum(acc[j][m]);
            if (lane == m) val = v;
        }
        if (lane < live && r0 + j < C) y16[(size_t) (row0 + lane) * C + r0 + j] = f2h(val);
    }
}

template <int TY>
__global__ void __launch_bounds__(128)
rq_fast_pf_down_f16_kernel(const uint8_t* const* __restrict__ eptr, const int4* __restrict__ tiles, int n_tiles,
                           size_t off_down, const RqQx32* __restrict__ Q, const uint2* __restrict__ i8lut1,
                           const uint2* __restrict__ i8lut2, int C, int F, size_t rbd, uint16_t* __restrict__ y16) {
    if (n_tiles <= 0) return;
    constexpr bool has1 = (TY == kIQ1_S);
    constexpr bool has2 = (TY == kIQ2_XXS);
    __shared__ uint2 Gs1[has1 ? 2048 : 1];
    __shared__ uint2 Gs2[has2 ? 256 : 1];
    const int tid = threadIdx.x;
    if constexpr (has1)
        for (int i = tid; i < 2048; i += 128) Gs1[i] = __ldg(i8lut1 + i);
    if constexpr (has2)
        for (int i = tid; i < 256; i += 128) Gs2[i] = __ldg(i8lut2 + i);
    __syncthreads();

    constexpr int R = 4;
    const int warp = tid >> 5;
    const int tiles_per_exp = (C + R - 1) / R;
    const int total_tiles = n_tiles * tiles_per_exp;
    const int w_stride = gridDim.x * 4;

    for (int t = blockIdx.x * 4 + warp; t < total_tiles; t += w_stride) {
        const int ti = t / tiles_per_exp;
        const int4 tl = tiles[ti];
        const uint8_t* bl = eptr[tl.x];
        if (!bl) continue;
        const uint8_t* w = bl + off_down;
        const int row0 = tl.y, n = tl.z;
        const int r0 = (t - ti * tiles_per_exp) * R;
        for (int m = 0; m < n;) {
            const int left = n - m;
            if (left >= 5) {
                const int lv = min(left, 8);
                rq_pf_down_pass_f16<TY, 2, 8>(w, rbd, r0, C, F, Q, Gs1, Gs2, row0 + m, lv, y16);
                if (r0 + 2 < C) rq_pf_down_pass_f16<TY, 2, 8>(w, rbd, r0 + 2, C, F, Q, Gs1, Gs2, row0 + m, lv, y16);
                m += 8;
            } else if (left >= 3) {
                rq_pf_down_pass_f16<TY, 4, 4>(w, rbd, r0, C, F, Q, Gs1, Gs2, row0 + m, left, y16);
                m += 4;
            } else if (left == 2) {
                rq_pf_down_pass_f16<TY, 4, 2>(w, rbd, r0, C, F, Q, Gs1, Gs2, row0 + m, 2, y16);
                m += 2;
            } else {
                rq_pf_down_pass_f16<TY, 4, 1>(w, rbd, r0, C, F, Q, Gs1, Gs2, row0 + m, 1, y16);
                m += 1;
            }
        }
    }
}

RqQx32* g_rq_pf_qx[16] = {};
size_t g_rq_pf_qx_cap[16] = {};
RqQx32* rq_pf_qx_buf(int dev, size_t need) {
    if (dev < 0 || dev >= 16) return nullptr;
    if (g_rq_pf_qx_cap[dev] < need) {
        if (g_rq_pf_qx[dev]) (void) cudaFree(g_rq_pf_qx[dev]);
        g_rq_pf_qx[dev] = nullptr, g_rq_pf_qx_cap[dev] = 0;
        const size_t cap = std::max(need, (size_t) 65536);
        if (cudaMalloc(&g_rq_pf_qx[dev], cap * sizeof(RqQx32)) == cudaSuccess) g_rq_pf_qx_cap[dev] = cap;
        else (void) cudaGetLastError();
    }
    return g_rq_pf_qx[dev];
}
}  // namespace

bool experts_rdna_pf_lownr_gu(const uint8_t* const* eptr, const int* tiles, int n_tiles, int low_rows, int ty,
                              size_t off_up, const uint16_t* x16, int C, int F, const float* sg, const float* su,
                              float gcap, float ucap, uint16_t* h16, cudaStream_t s) {
    if (!g_rq_fast || !rq_type(ty) || !rq_fits(ty, C) || n_tiles <= 0 || low_rows <= 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_iq1s_lut[dev]) return false;
    const int nsub = C >> 5;
    RqQx32* Q = rq_pf_qx_buf(dev, (size_t) low_rows * nsub);
    if (!Q) return false;
    rq_quant_f16_contig_kernel<<<dim3((unsigned) ((nsub + 31) / 32), (unsigned) low_rows), 32, 0, s>>>(x16, low_rows, C, Q);
    const size_t rb = mv_row_bytes(ty, C);
    const unsigned nblk = rq_nblk(dev, 6);
    if (ty == kIQ1_S)
        rq_fast_pf_gu_kernel<kIQ1_S><<<nblk, 128, 0, s>>>(eptr, (const int4*) tiles, n_tiles, off_up, Q,
                                                          g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb, sg, su,
                                                          gcap, ucap, h16);
    else
        rq_fast_pf_gu_kernel<kIQ2_XXS><<<nblk, 128, 0, s>>>(eptr, (const int4*) tiles, n_tiles, off_up, Q,
                                                            g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb, sg, su,
                                                            gcap, ucap, h16);
    check("rq_fast_pf_gu");
    return true;
}

bool experts_rdna_pf_lownr_down_f16(const uint8_t* const* eptr, const int* tiles, int n_tiles, int low_rows, int ty,
                                    size_t off_down, const uint16_t* h16, int C, int F, uint16_t* y16, cudaStream_t s) {
    if (!g_rq_fast || !rq_type(ty) || !rq_fits(ty, F) || n_tiles <= 0 || low_rows <= 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !g_rq_iq1s_lut[dev]) return false;
    const int nsub = F >> 5;
    RqQx32* Q = rq_pf_qx_buf(dev, (size_t) low_rows * nsub);
    if (!Q) return false;
    rq_quant_f16_contig_kernel<<<dim3((unsigned) ((nsub + 31) / 32), (unsigned) low_rows), 32, 0, s>>>(h16, low_rows, F, Q);
    const size_t rb = mv_row_bytes(ty, F);
    const unsigned nblk = rq_nblk(dev, 6);
    if (ty == kIQ1_S)
        rq_fast_pf_down_f16_kernel<kIQ1_S><<<nblk, 128, 0, s>>>(eptr, (const int4*) tiles, n_tiles, off_down, Q,
                                                                g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb, y16);
    else
        rq_fast_pf_down_f16_kernel<kIQ2_XXS><<<nblk, 128, 0, s>>>(eptr, (const int4*) tiles, n_tiles, off_down, Q,
                                                                  g_rq_iq1s_lut[dev], g_rq_iq2xxs_lut[dev], C, F, rb, y16);
    check("rq_fast_pf_down_f16");
    return true;
}

#if RQ_PROBE
// (the tests' probe: a row's gate and up dots as floats - the generic row_dot_pair's, and these kernels' - and the
//  SwiGLU of each, so that a difference is seen where it is made)
namespace {
__global__ void rq_probe_old_kernel(const uint8_t* wg, const uint8_t* wu, int ty, size_t rb, const float* x, int C,
                                    int F, float sgs, float sus, float gcap, float ucap, float* out, uint16_t* h) {
    extern __shared__ float xs[];
    load_xs_f32(x, C, xs);
    __syncthreads();
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= F) return;
    float vg, vu;
    row_dot_pair<true>(ty, wg + (size_t) r * rb, wu + (size_t) r * rb, xs, C, vg, vu);
    if ((threadIdx.x & 31) == 0) {
        out[2 * r] = vg, out[2 * r + 1] = vu;
        const float g = vg * sgs, u = vu * sus;
        h[r] = f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
    }
}
template <int TY>
__global__ void rq_probe_new_kernel(const uint8_t* wg, const uint8_t* wu, size_t rbb, const float* x, int C, int F,
                                    float* out) {
    const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * kRqRG, lane = threadIdx.x & 31;
    if (r0 >= F) return;
    float acc[2][kRqRG][1];
    const uint8_t* const wa[2] = {wg, wu};
    const size_t rb[2] = {rbb, rbb};
    const float* xp1[1] = {x};
    rq_rows<TY, TY, 2, 1, kRqRG, float>(wa, rb, r0, F, C, xp1, acc);
#pragma unroll
    for (int j = 0; j < kRqRG; ++j) {
        const float vg = rq_wsum(acc[0][j][0]), vu = rq_wsum(acc[1][j][0]);
        if (lane == 0 && r0 + j < F) out[2 * (r0 + j)] = vg, out[2 * (r0 + j) + 1] = vu;
    }
}
}  // namespace
void experts_rdna_iq_probe(const uint8_t* wg, const uint8_t* wu, int ty, const float* x, int C, int F, float sgs,
                           float sus, float* out_old, uint16_t* h_old, float* out_new, cudaStream_t s) {
    const size_t rb = mv_row_bytes(ty, C);
    rq_probe_old_kernel<<<dim3((unsigned) ((F + 3) / 4)), 128, xp_floats(C) * 4, s>>>(wg, wu, ty, rb, x, C, F, sgs, sus,
                                                                                    20.0f, 20.0f, out_old, h_old);
    const dim3 g((unsigned) ((F + 4 * kRqRG - 1) / (4 * kRqRG)));
    if (ty == kIQ1_S) rq_probe_new_kernel<kIQ1_S><<<g, 128, 0, s>>>(wg, wu, rb, x, C, F, out_new);
    else rq_probe_new_kernel<kIQ2_XXS><<<g, 128, 0, s>>>(wg, wu, rb, x, C, F, out_new);
    check("rq_probe");
}
#endif

#include "ik2_rdna_rg.inc"   // (a short prompt's IQ1_S / IQ2_XXS expert groups)
