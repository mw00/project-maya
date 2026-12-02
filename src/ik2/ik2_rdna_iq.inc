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
#define RQ_ROWS_GU 2 //  flight, 0.27 against 0.25 ms a token's layer of IQ1_S, 0.50 against 0.27 of IQ2_XXS; down 4 -
#endif               //  0.117 against 0.139 ms with 2; 8 rows a wave: slower than the generic kernels)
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

// the launches: false = not these kernels' (the caller's generic ones run)
static bool rq_gu(const uint8_t* const* blob, const int* n, const int* tok, const int* row, const int* orow, int G,
                  int ty_gate, int ty_up, size_t eb0, const float* x, int C, int F, const float* sg, const float* su,
                  float gcap, float ucap, uint16_t* h, int h_ld, cudaStream_t s) {
    if (!rq_on() || !rq_fits(ty_gate, C) || !rq_fits(ty_up, C)) return false;
    if ((ty_gate == kNVFP4) != (ty_up == kNVFP4)) return false;   // (another unit a lane: not in one wave)
#if !RQ_IQ2GU
    if (ty_gate == kIQ2_XXS || ty_up == kIQ2_XXS) return false;
#endif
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
    const int rw = kRqW * rq_rd(ty_down);
    const dim3 g((unsigned) ((C + rw - 1) / rw), (unsigned) G);
    const size_t rb = mv_row_bytes(ty_down, F);
    if (ty_down == kNVFP4) rq_down_kernel<kNVFP4><<<g, kRqW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    else if (ty_down == kIQ1_S) rq_down_kernel<kIQ1_S><<<g, kRqW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    else rq_down_kernel<kIQ2_XXS><<<g, kRqW * 32, 0, s>>>(blob, n, row, off_down, h, C, F, rb, y);
    check("rq_down");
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
