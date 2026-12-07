// Project Maya - qwen4moe
//
// gpu/q4k_exl3.h - EXL3 matrices on the GPU (q4_exl3.h, docs/qwen4moe/EXL3.md): y = H(H(x * suh) . Wq) * svh with Wq
// decoded from its trellis on the fly. One body for CUDA, HIP and the emulation (q4_gpu.h). Specification: exllamav3
// (MIT, Copyright (c) 2025 turboderp) as EXL3.md states it; the kernels are written for this engine.
//
//   q4k_exl3_had_in<NT = 128>(it, lds, q4a_exl3_had)   xh[t] = H(x[ct] * suh) for each block of 128 inputs:
//                                                       grid (n_in / 128, T); 512 bytes of group memory
//   q4k_exl3_mm<NT = 256>(it, lds, q4a_mm, xh)          y = epilogue(H(xh . Wq) * svh) for T <= 8 columns: one
//                                                       work-group per 128 outputs (8 tile columns), grid (n_out / 128)
//
// The product: every 16-lane group decodes whole tiles. Tile position t (the bitstream's order) is element
// perm[t] of the 16 x 16 tile (EXL3.md 2): the run of positions 8 l .. 8 l + 7 (l = 0 .. 31) holds rows r0, r0 + 1,
// r0 + 8, r0 + 9 (r0 = 2 (l mod 4)) of columns l / 4 and l / 4 + 8. Lane L of a group decodes the runs l = L and
// l = L + 16: four rows and four columns, its dot products accumulated per column and column of x; the four lanes of
// a column (L mod 4) are summed with q4_shfl_xor 1 and 2. Two groups share a tile column, taking alternate tiles down
// the inputs; the work-group adds their sums (first, then second), applies the output transform on its 128 outputs
// in group memory, scales by svh and stores through q4k_mm_store (the GEMV's epilogues and column gather). The
// arithmetic order is fixed (any lane width gives the same bits), not the CPU reference's: the GPU tests hold the
// product to a tolerance.
#pragma once

#include "q4k_gemv.h"

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#endif

constexpr int q4k_exl3_had_nt = 128;
constexpr int q4k_exl3_mm_nt  = 256;
constexpr int q4k_exl3_tmax   = 8;    // columns of one product launch
constexpr int q4k_exl3_kc     = 512;  // inputs of xh staged in group memory at a time

struct q4a_exl3_had {
    const float *    x    = nullptr;
    int32_t          ldx  = 0;
    const int32_t *  cols = nullptr;  // column t reads x row cols[t] (else t)
    const uint16_t * suh  = nullptr;  // FP16 [n_in]
    float *          xh   = nullptr;  // [T][n_in]
    int32_t          n_in = 0;
    int32_t          T    = 0;
};

// the product's arguments: the GEMV's (w, y, epilogue, column gather: T <= 8), the transformed input, and the split of
// the inputs over grid y (ks slices of whole tiles; ks > 1: each slice's sums go to part, q4k_exl3_out adds them)
struct q4a_exl3_mm {
    q4a_mm        mm;
    const float * xh   = nullptr;  // [T][n_in]
    int32_t       ks   = 1;
    float *       part = nullptr;  // ks > 1: [ks][T][n_out]
};

Q4_DEV float q4k_exl3_inv_sqrt128() { return 0.08838834764831845f; }

// v rounded to FP16 (to nearest, ties to even), as a float; v is a codebook's finite value
Q4_DEV float q4k_exl3_round16(float v) {
#if defined(Q4_GPU_CUDA)
    return __half2float(__float2half_rn(v));
#elif defined(Q4_GPU_HIP)
    return (float) (_Float16) v;
#else
    return q4_f16_to_f32(q4_f32_to_f16(v));
#endif
}

// one codebook entry: the FP16 value of a 16-bit state, as a float (q4_exl3.cpp's tables bit for bit)
Q4_DEV float q4k_exl3_cb(uint32_t s, int cb) {
    if (cb == 2) {
        const uint32_t x = s * 0x83DCD12Du;
        // the sum of x's four bytes: q4_dp4a is signed, so each byte b is read as b - 128 (its top bit flipped) and
        // the 4 * 128 added back (exact)
        const uint32_t sum = (uint32_t) q4_dp4a((int) (x ^ 0x80808080u), 0x01010101, 512);
        // (1024 + sum) * 0x1eee + 0xc931 is exact in FP32 (22-bit product, 23-bit sum), so one rounding to FP16
        const float v = fmaf((float) (1024u + sum), q4_f16_to_f32(0x1eee), q4_f16_to_f32(0xc931));
        return q4k_exl3_round16(v);
    }
    uint32_t x = cb == 1 ? s * 0xCBAC1FEDu : s * 89226354u + 64248484u;
    x          = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    const float v = q4_f16_to_f32((uint16_t) (x & 0xffffu)) + q4_f16_to_f32((uint16_t) (x >> 16));
    return q4k_exl3_round16(v);
}

// Where the eight 16-bit states of positions p0 .. p0 + 7 lie in a tile of K bits a weight (8K words, MSB first):
// the same for every tile, so a lane works it out once. Each state is the 16 bits that end at (p + 1) K of the
// circular stream: from the words idx[0..3] taken as three overlapping pairs, pair sel[k] shifted right by sh[k].
struct q4k_exl3_run {
    int idx[4];
    int sel[8];
    int sh[8];
};

template <int K>
Q4_DEV q4k_exl3_run q4k_exl3_run_of(int p0) {
    constexpr int nw = 8 * K;
    const int     e0 = (p0 + 1) * K + 256 * K;  // end (exclusive) of the first state's window, unwrapped
    const int     iw = (e0 - 16) >> 5;
    q4k_exl3_run  r;
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        r.idx[j] = (iw + j) % nw;
    }
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const int e = e0 + k * K - iw * 32;  // local end: 16 .. 103
        r.sel[k]    = e <= 64 ? 0 : e <= 96 ? 1 : 2;
        r.sh[k]     = (r.sel[k] == 0 ? 64 : r.sel[k] == 1 ? 96 : 128) - e;
    }
    return r;
}

// the eight states of a run in the tile w
Q4_DEV void q4k_exl3_states(const uint32_t * w, const q4k_exl3_run & r, uint32_t * st) {
    const uint32_t q0 = w[r.idx[0]], q1 = w[r.idx[1]], q2 = w[r.idx[2]], q3 = w[r.idx[3]];
    const uint64_t p0 = ((uint64_t) q0 << 32) | q1, p1 = ((uint64_t) q1 << 32) | q2, p2 = ((uint64_t) q2 << 32) | q3;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const uint64_t p = r.sel[k] == 0 ? p0 : r.sel[k] == 1 ? p1 : p2;  // selects, not an indexed array
        st[k]            = (uint32_t) (p >> r.sh[k]) & 0xffffu;
    }
}

template <int NT>
Q4_DEV void q4k_exl3_had_in(const q4_item & it, unsigned char * lds, const q4a_exl3_had & a) {
    float *     s  = reinterpret_cast<float *>(lds);  // 128 values
    const int   i  = it.tid();
    const int   b  = it.bx();
    const int   t  = it.by();
    const int   ct = a.cols != nullptr ? a.cols[t] : t;
    const int   k  = b * 128 + i;
    s[i]           = a.x[(int64_t) ct * a.ldx + k] * q4_f16_to_f32(a.suh[k]);
    q4_sync(it);
    for (int h = 1; h < 128; h <<= 1) {
        if ((i & h) == 0) {
            const float u = s[i], v = s[i + h];
            s[i]     = u + v;
            s[i + h] = u - v;
        }
        q4_sync(it);
    }
    a.xh[(int64_t) t * a.n_in + k] = s[i] * q4k_exl3_inv_sqrt128();
}

// group memory of q4k_exl3_mm: xh staging [tmax][kc], the two halves' sums [2][tmax][128], and the 16 tiles of one
// step (two tile rows of the work-group's 8 tile columns, up to K 8: 64 words each)
constexpr size_t q4k_exl3_mm_lds_bytes() {
    return sizeof(float) * ((size_t) q4k_exl3_tmax * q4k_exl3_kc + 2u * q4k_exl3_tmax * 128u) +
           sizeof(uint32_t) * 16u * 64u;
}

// the output transform of 128 raw sums ys[t][128] (group memory) and the store: threads 0 .. 127 own an output
template <int NT>
Q4_DEV void q4k_exl3_finish(const q4_item & it, const q4a_mm & a, float * ys, int ob) {
    const int tid = it.tid();
    const int T   = a.T;
    for (int h = 1; h < 128; h <<= 1) {
        if (tid < 128 && (tid & h) == 0) {
            for (int t = 0; t < T; ++t) {
                const float u = ys[t * 128 + tid], v = ys[t * 128 + tid + h];
                ys[t * 128 + tid]     = u + v;
                ys[t * 128 + tid + h] = u - v;
            }
        }
        q4_sync(it);
    }
    if (tid < 128) {
        const int   r  = ob * 128 + tid;
        const float sv = q4_f16_to_f32(a.w.svh[r]);
        for (int t = 0; t < T; ++t) {
            q4k_mm_store<q4::T_F32>(a, r, t, (ys[t * 128 + tid] * q4k_exl3_inv_sqrt128()) * sv);
        }
    }
}

// TC: the columns the launch holds sums for (1, 2, 4 or 8; T <= TC): fewer registers for the decode steps' few
// columns, the same products in the same order at every TC.
template <int NT, int K, int TC = q4k_exl3_tmax>
Q4_DEV void q4k_exl3_mm(const q4_item & it, unsigned char * lds, const q4a_exl3_mm & ar) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_exl3_mm: TC is 1, 2, 4 or 8");
    const q4a_mm & a  = ar.mm;
    const float *  xh = ar.xh;
    static_assert(NT == 256, "q4k_exl3_mm: 16 groups of 16 lanes");
    float *        xs   = reinterpret_cast<float *>(lds);           // [tmax][kc]
    float *        part = xs + q4k_exl3_tmax * q4k_exl3_kc;        // [2][tmax][128]
    uint32_t *     tl   = reinterpret_cast<uint32_t *>(part + 2 * q4k_exl3_tmax * 128);  // [2][8][8K] this step's tiles
    const int      tid  = it.tid();
    const int      g    = tid >> 4;   // group 0 .. 15
    const int      L    = tid & 15;   // lane in the group
    const int      tc   = g & 7;      // the tile column of this work-group's 8
    const int      half = g >> 3;     // which alternate tiles down the inputs
    const int      T    = a.T;
    const int      n_in = a.w.n_in;
    const int      nt   = a.w.n_out / 16;
    const int      ob   = it.bx();                // 128-output block
    const uint64_t tb   = 32u * (uint64_t) K;   // bytes of a tile
    const q4k_exl3_run run_lay[2] = {q4k_exl3_run_of<K>(L * 8), q4k_exl3_run_of<K>((L + 16) * 8)};
    const int      r0   = (L & 3) * 2;          // the lane's rows: r0, r0 + 1, r0 + 8, r0 + 9
    // the lane's columns, in the order the runs give them: run L (c, c + 8), run L + 16 (c + 4, c + 12), c = L / 4
    float acc[4][TC];
    Q4_UNROLL
    for (int c = 0; c < 4; ++c) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[c][t] = 0.0f;
        }
    }
    const int kt   = n_in / 16;
    const int tps  = (kt + ar.ks - 1) / ar.ks;  // tiles a slice
    const int kb0  = it.by() * tps;
    const int kb1  = kb0 + tps < kt ? kb0 + tps : kt;
    for (int k0 = kb0 * 16; k0 < kb1 * 16; k0 += q4k_exl3_kc) {
        const int kn = (kb1 * 16 - k0) < q4k_exl3_kc ? (kb1 * 16 - k0) : q4k_exl3_kc;
        q4_sync(it);
        for (int j = tid; j < T * q4k_exl3_kc; j += NT) {
            const int t = j / q4k_exl3_kc, i = j % q4k_exl3_kc;
            xs[j]       = i < kn ? xh[(int64_t) t * n_in + k0 + i] : 0.0f;
        }
        q4_sync(it);
        // two tile rows a step: the work-group's 8 tiles of each are contiguous in the trellis (a row of tiles is
        // [n_out / 16] tiles), so all 256 threads load them as consecutive words, then each group decodes its own.
        // A thread loads its words of the next step into registers before it decodes this one (the loads are in
        // flight during the decode).
        constexpr int nw  = 8 * K;                  // words a tile
        constexpr int per = (16 * nw + NT - 1) / NT;  // words a thread loads a step
        const int     kq  = (k0 + kn) / 16;
        uint32_t      pre[per] = {};
        const auto    fetch = [&](int ks) {
            Q4_UNROLL
            for (int j = 0; j < per; ++j) {
                const int i = tid + j * NT;
                if (i < 16 * nw) {
                    const int h = i / (8 * nw), r = i % (8 * nw);  // which tile row, word within the 8 tiles
                    const int kb = ks + h;
                    pre[j]       = kb < kq ? reinterpret_cast<const uint32_t *>(
                                           a.w.data + ((uint64_t) kb * (uint64_t) nt + (uint64_t) ob * 8u) * tb)[r]
                                            : 0u;
                }
            }
        };
        fetch(k0 / 16);
        for (int ks0 = k0 / 16; ks0 < kq; ks0 += 2) {
            q4_sync(it);  // (the step before is decoded)
            Q4_UNROLL
            for (int j = 0; j < per; ++j) {
                const int i = tid + j * NT;
                if (i < 16 * nw) {
                    tl[i] = pre[j];
                }
            }
            q4_sync(it);
            if (ks0 + 2 < kq) {
                fetch(ks0 + 2);
            }
            const int kb = ks0 + half;
            if (kb >= kq) {
                continue;
            }
            const uint32_t * w  = tl + (half * 8 + tc) * nw;
            const int        xr = (kb * 16 - k0);  // the tile's first input in xs
            Q4_UNROLL
            for (int run = 0; run < 2; ++run) {
                uint32_t st[8];
                q4k_exl3_states(w, run_lay[run], st);
                float v[8];
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    v[k] = q4k_exl3_cb(st[k], a.w.cb);
                }
                float * lo = acc[2 * run];
                float * hi = acc[2 * run + 1];
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        const float * x  = xs + t * q4k_exl3_kc + xr;
                        const float   x0 = x[r0], x1 = x[r0 + 1], x2 = x[r0 + 8], x3 = x[r0 + 9];
                        lo[t] = fmaf(v[3], x3, fmaf(v[2], x2, fmaf(v[1], x1, fmaf(v[0], x0, lo[t]))));
                        hi[t] = fmaf(v[7], x3, fmaf(v[6], x2, fmaf(v[5], x1, fmaf(v[4], x0, hi[t]))));
                    }
                }
            }
        }
    }
    // the four lanes of each column (L mod 4), then the two halves, into part
    Q4_UNROLL
    for (int c = 0; c < 4; ++c) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = acc[c][t];
            v += q4_shfl_xor(it, v, 1);
            v += q4_shfl_xor(it, v, 2);
            acc[c][t] = v;
        }
    }
    q4_sync(it);
    if ((L & 3) == 0) {
        const int cb0   = L >> 2;  // 0 .. 3
        const int col[4] = {cb0, cb0 + 8, cb0 + 4, cb0 + 12};
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    part[(half * q4k_exl3_tmax + t) * 128 + tc * 16 + col[c]] = acc[c][t];
                }
            }
        }
    }
    q4_sync(it);
    // the sums of the two halves; then the output transform (one slice) or the slice's sums into part
    float * ys = part;  // [tmax][128]: half 0's place
    if (tid < 128) {
        for (int t = 0; t < T; ++t) {
            ys[t * 128 + tid] = part[t * 128 + tid] + part[(q4k_exl3_tmax + t) * 128 + tid];
        }
    }
    q4_sync(it);
    if (ar.ks == 1) {
        q4k_exl3_finish<NT>(it, a, ys, ob);
    } else if (tid < 128) {
        for (int t = 0; t < T; ++t) {
            ar.part[((int64_t) it.by() * T + t) * a.w.n_out + ob * 128 + tid] = ys[t * 128 + tid];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// grouped (q4_dev_ops::mm_group): the matrices of a table in one launch each of the input transform, the product
// and the slices' sums, matrix z of the grid's third dimension (the output's second for the sums); each runs the
// bodies above with its own trellis, sign-scale vectors, columns and y, so its bits are a single matrix's. xh holds
// tstride columns of n_in a matrix, part ks * tstride * n_out a matrix.
struct q4a_exl3_group {
    q4a_mm            base;
    const q4a_mm_gm * mats    = nullptr;
    int32_t           n_mat   = 0;
    int32_t           ks      = 1;
    int32_t           tstride = 8;
    float *           xh      = nullptr;
    float *           part    = nullptr;
    const int32_t *   n_dev   = nullptr;  // the count in device memory (n_mat its bound), or nullptr
};

// whether matrix z of the launch is one of the table's (the count may be the router's, in device memory)
Q4_DEV bool q4k_exl3_group_has(const q4a_exl3_group & g, int z) {
    return z < (g.n_dev != nullptr ? *g.n_dev : g.n_mat);
}

Q4_DEV q4a_exl3_mm q4k_exl3_group_mat(const q4a_exl3_group & g, int z) {
    const q4a_mm_gm m = g.mats[z];
    q4a_exl3_mm     a;
    a.mm       = g.base;
    a.mm.w.data = m.data;
    a.mm.w.suh  = m.suh;
    a.mm.w.svh  = m.svh;
    a.mm.cols   = m.cols;
    a.mm.y      = m.y;
    a.mm.T      = m.T;
    a.xh        = g.xh + (size_t) z * (size_t) g.tstride * (size_t) g.base.w.n_in;
    a.ks        = g.ks;
    a.part      = g.part != nullptr ? g.part + (size_t) z * (size_t) g.ks * (size_t) g.tstride * (size_t) g.base.w.n_out
                                    : nullptr;
    return a;
}

template <int NT>
Q4_DEV void q4k_exl3_had_in_g(const q4_item & it, unsigned char * lds, const q4a_exl3_group & g) {
    if (!q4k_exl3_group_has(g, it.bz())) {  // (the whole work-group: no barrier is left waiting)
        return;
    }
    const q4a_mm_gm m = g.mats[it.bz()];
    if (it.by() >= m.T) {
        return;
    }
    q4a_exl3_had h;
    h.x    = g.base.x;
    h.ldx  = g.base.ldx;
    h.cols = m.cols;
    h.suh  = m.suh;
    h.xh   = g.xh + (size_t) it.bz() * (size_t) g.tstride * (size_t) g.base.w.n_in;
    h.n_in = g.base.w.n_in;
    h.T    = m.T;
    q4k_exl3_had_in<NT>(it, lds, h);
}

template <int NT, int K, int TC>
Q4_DEV void q4k_exl3_mm_g(const q4_item & it, unsigned char * lds, const q4a_exl3_group & g) {
    if (!q4k_exl3_group_has(g, it.bz())) {
        return;
    }
    q4k_exl3_mm<NT, K, TC>(it, lds, q4k_exl3_group_mat(g, it.bz()));
}

template <int NT> Q4_DEV void q4k_exl3_out(const q4_item & it, unsigned char * lds, const q4a_exl3_mm & ar);

template <int NT>
Q4_DEV void q4k_exl3_out_g(const q4_item & it, unsigned char * lds, const q4a_exl3_group & g) {
    if (!q4k_exl3_group_has(g, it.by())) {
        return;
    }
    q4k_exl3_out<NT>(it, lds, q4k_exl3_group_mat(g, it.by()));
}

// the slices' sums added in slice order, then the output transform and the store: grid (n_out / 128, T)... one
// work-group of 128 threads per output block, all T columns
template <int NT>
Q4_DEV void q4k_exl3_out(const q4_item & it, unsigned char * lds, const q4a_exl3_mm & ar) {
    float *   ys  = reinterpret_cast<float *>(lds);  // [T][128]
    const int tid = it.tid();
    const int ob  = it.bx();
    const int T   = ar.mm.T;
    const int n   = ar.mm.w.n_out;
    for (int t = 0; t < T; ++t) {
        float v = 0.0f;
        for (int s = 0; s < ar.ks; ++s) {
            v += ar.part[((int64_t) s * T + t) * n + ob * 128 + tid];
        }
        ys[t * 128 + tid] = v;
    }
    q4_sync(it);
    q4k_exl3_finish<NT>(it, ar.mm, ys, ob);
}

#if !defined(Q4_GPU_SYCL)
// ----------------------------------------------------------------------------------------------------------------
// Fast EXL3 MUL1 (cb == 2, K in 1..4) register-streaming 4-tile-per-warp single/multi-matrix kernel (repeatable off).
// Eliminates separate had_in and out launches via warp-shuffle 128-pt Hadamard, uses exact FP32 dp4a.u32.u32 MUL1
// decode (0x4B000000u bit-hack), zero SMEM weight staging, zero inner-loop barriers, and optional multi-matrix merge.

constexpr int q4k_exl3_fast_nt       = 128;
constexpr int q4k_exl3_fast_max_mats = 8;

struct q4a_exl3_mat {
    const uint8_t *  data  = nullptr;
    const uint16_t * suh   = nullptr;
    const uint16_t * svh   = nullptr;
    float *          y     = nullptr;
    int32_t          ldy   = 0;
    int32_t          n_out        = 0;  // multiple of 128
    int32_t          n_out_stride = 0;  // physical full n_out for trellis row stride (0 -> n_out)
    int32_t          blk0         = 0;  // starting 128-col block in the combined grid
    int32_t          nblk         = 0;  // n_out / 128
};

struct q4a_exl3_fast {
    const float * x         = nullptr;
    int32_t       ldx       = 0;
    int32_t       n_in      = 0;        // multiple of 128
    int32_t       T         = 0;        // 1 .. 8
    int32_t       ksplit    = 1;        // >= 1
    int32_t       total_blk = 0;        // sum of m[i].nblk
    int32_t       n_mat     = 0;        // 1 .. q4k_exl3_fast_max_mats
    int32_t       max_kc    = 1;        // max 128-elem chunks staged in sh_ah at once
    int32_t *     counters  = nullptr;  // [total_blk], zero-initialized and reset by last block
    float *       partials  = nullptr;  // [ksplit][T][total_blk * 128]
    q4a_exl3_mat  m[q4k_exl3_fast_max_mats];
};

// Exact MUL1 (cb == 2) constants:
//   w = K_INV * (byte_sum - 510) + K_RESID
//   dp4a_u32(s * MUL1_M, 0x01010101u, 0x4B000000u) -> as_f32 - 8389118.0f = exact float(byte_sum - 510).
Q4_DEV float q4k_exl3_mul1_w(uint32_t s) {
    const uint32_t fb = q4_dp4a_u32(s * 0x83DCD12Du, 0x01010101u, 0x4B000000u);
    return q4_as_f32(fb) - 8389118.0f;
}

Q4_DEV float q4k_exl3_k_inv() { return 0.00676727294921875f; }
Q4_DEV float q4k_exl3_k_resid() { return -0.0018157958984375f; }

// 128-point Sylvester-Hadamard transform in registers over a 32-thread logical warp (4 elements per thread).
// On Q4_WARP >= 32: pure warp shuffles (zero SMEM, zero barriers). On Q4_WARP == 16: last stage (mask 16) via sh_had.
Q4_DEV void q4k_exl3_had128_reg(const q4_item & it, float & v0, float & v1, float & v2, float & v3, int l32,
                                float4 * sh_had) {
    const float s0 = v0 + v1, d0 = v0 - v1;
    const float s1 = v2 + v3, d1 = v2 - v3;
    float       h0 = s0 + s1, h1 = d0 + d1;
    float       h2 = s0 - s1, h3 = d0 - d1;
    Q4_UNROLL
    for (int mask = 1; mask < 16; mask <<= 1) {
        const float o0  = q4_shfl_xor(it, h0, mask);
        const float o1  = q4_shfl_xor(it, h1, mask);
        const float o2  = q4_shfl_xor(it, h2, mask);
        const float o3  = q4_shfl_xor(it, h3, mask);
        const bool  neg = (l32 & mask) != 0;
        h0              = neg ? (o0 - h0) : (h0 + o0);
        h1              = neg ? (o1 - h1) : (h1 + o1);
        h2              = neg ? (o2 - h2) : (h2 + o2);
        h3              = neg ? (o3 - h3) : (h3 + o3);
    }
    if constexpr (Q4_WARP >= 32) {
        (void) sh_had;
        const float o0  = q4_shfl_xor(it, h0, 16);
        const float o1  = q4_shfl_xor(it, h1, 16);
        const float o2  = q4_shfl_xor(it, h2, 16);
        const float o3  = q4_shfl_xor(it, h3, 16);
        const bool  neg = (l32 & 16) != 0;
        h0              = neg ? (o0 - h0) : (h0 + o0);
        h1              = neg ? (o1 - h1) : (h1 + o1);
        h2              = neg ? (o2 - h2) : (h2 + o2);
        h3              = neg ? (o3 - h3) : (h3 + o3);
    } else {
        const int tid = it.tid();
        sh_had[tid]   = make_float4(h0, h1, h2, h3);
        q4_sync(it);
        const float4 o   = sh_had[tid ^ 16];
        q4_sync(it);
        const bool   neg = (l32 & 16) != 0;
        h0               = neg ? (o.x - h0) : (h0 + o.x);
        h1               = neg ? (o.y - h1) : (h1 + o.y);
        h2               = neg ? (o.z - h2) : (h2 + o.z);
        h3               = neg ? (o.w - h3) : (h3 + o.w);
    }
    const float sc = q4k_exl3_inv_sqrt128();
    v0             = h0 * sc;
    v1             = h1 * sc;
    v2             = h2 * sc;
    v3             = h3 * sc;
}

template <int SHIFT>
Q4_DEV void q4k_exl3_ext8_k1(uint32_t a, uint32_t b, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
                             uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    const uint32_t v = q4_fshf_imm<SHIFT>(b, a);
    w7               = v & 0xffffu;
    w6               = q4_bfe16<1>(v);
    w5               = q4_bfe16<2>(v);
    w4               = q4_bfe16<3>(v);
    w3               = q4_bfe16<4>(v);
    w2               = q4_bfe16<5>(v);
    w1               = q4_bfe16<6>(v);
    w0               = q4_bfe16<7>(v);
}

template <int SHIFT16>
Q4_DEV void q4k_exl3_ext8_k2(uint32_t a, uint32_t b, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
                             uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    const uint32_t v = SHIFT16 ? q4_fshf_imm<16>(b, a) : b;
    w7               = v & 0xffffu;
    w6               = q4_bfe16<2>(v);
    w5               = q4_bfe16<4>(v);
    w4               = q4_bfe16<6>(v);
    w3               = q4_bfe16<8>(v);
    w2               = q4_bfe16<10>(v);
    w1               = q4_bfe16<12>(v);
    w0               = q4_bfe16<14>(v);
}

template <int S2>
Q4_DEV void q4k_exl3_ext8_k3(uint32_t a, uint32_t b, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
                             uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    const uint32_t t_hi = q4_fshf_imm<S2>(b, a);
    uint32_t       t_lo = 0u;
    if constexpr (S2 + 12 >= 32) {
        t_lo = a >> (S2 + 12 - 32);
    } else {
        t_lo = q4_fshf_imm<S2 + 12>(b, a);
    }
    w7                  = t_hi & 0xffffu;
    w6                  = q4_bfe16<3>(t_hi);
    w5                  = q4_bfe16<6>(t_hi);
    w4                  = q4_bfe16<9>(t_hi);
    w3                  = t_lo & 0xffffu;
    w2                  = q4_bfe16<3>(t_lo);
    w1                  = q4_bfe16<6>(t_lo);
    w0                  = q4_bfe16<9>(t_lo);
}

Q4_DEV void q4k_exl3_ext8_k4(uint32_t a, uint32_t b, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
                             uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    const uint32_t s = q4_fshf_imm<20>(b, a);
    w7               = b & 0xffffu;
    w6               = q4_bfe16<4>(b);
    w5               = q4_bfe16<8>(b);
    w4               = q4_bfe16<12>(b);
    w3               = q4_bfe16<16>(b);
    w2               = s & 0xffffu;
    w1               = q4_bfe16<4>(s);
    w0               = q4_bfe16<8>(s);
}

template <int K, int RUN, int k>
Q4_DEV uint32_t q4k_exl3_ext1_generic(const uint32_t * w) {
    constexpr int e   = 32 + (RUN * 8 + k + 1) * K;
    constexpr int s   = e - 16;
    constexpr int idx = s >> 5;
    constexpr int off = s & 31;
    if constexpr (off <= 16) {
        return q4_bfe16<16 - off>(w[idx]);
    } else {
        return q4_fshf_imm<48 - off>(w[idx + 1], w[idx]) & 0xffffu;
    }
}

template <int K, int RUN>
Q4_DEV void q4k_exl3_ext8_generic(const uint32_t * w, uint32_t & w0, uint32_t & w1, uint32_t & w2, uint32_t & w3,
                                  uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    w0 = q4k_exl3_ext1_generic<K, RUN, 0>(w);
    w1 = q4k_exl3_ext1_generic<K, RUN, 1>(w);
    w2 = q4k_exl3_ext1_generic<K, RUN, 2>(w);
    w3 = q4k_exl3_ext1_generic<K, RUN, 3>(w);
    w4 = q4k_exl3_ext1_generic<K, RUN, 4>(w);
    w5 = q4k_exl3_ext1_generic<K, RUN, 5>(w);
    w6 = q4k_exl3_ext1_generic<K, RUN, 6>(w);
    w7 = q4k_exl3_ext1_generic<K, RUN, 7>(w);
}

Q4_DEV void q4k_exl3_ext8_k8(uint32_t p, uint32_t hi, uint32_t lo, uint32_t & w0, uint32_t & w1, uint32_t & w2,
                             uint32_t & w3, uint32_t & w4, uint32_t & w5, uint32_t & w6, uint32_t & w7) {
    w0 = q4_fshf_imm<24>(hi, p) & 0xffffu;
    w1 = q4_bfe16<16>(hi);
    w2 = q4_bfe16<8>(hi);
    w3 = hi & 0xffffu;
    w4 = q4_fshf_imm<24>(lo, hi) & 0xffffu;
    w5 = q4_bfe16<16>(lo);
    w6 = q4_bfe16<8>(lo);
    w7 = lo & 0xffffu;
}

template <int TC, int RUN>
Q4_DEV void q4k_exl3_accum8_tc(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
                               uint32_t w6, uint32_t w7, const float * sh_ah, size_t step_stride, int r, int T,
                               float (&fa0)[TC], float (&fa1)[TC]) {
    const float f0 = q4k_exl3_mul1_w(w0);
    const float f1 = q4k_exl3_mul1_w(w1);
    const float f2 = q4k_exl3_mul1_w(w2);
    const float f3 = q4k_exl3_mul1_w(w3);
    const float f4 = q4k_exl3_mul1_w(w4);
    const float f5 = q4k_exl3_mul1_w(w5);
    const float f6 = q4k_exl3_mul1_w(w6);
    const float f7 = q4k_exl3_mul1_w(w7);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < T) {
            const float2 * af2 = reinterpret_cast<const float2 *>(sh_ah + (size_t) t * step_stride + (size_t) (r << 4));
            const float2   p01 = af2[RUN];
            const float2   p89 = af2[RUN + 4];
            fa0[t] = q4_fma(p89.y, f3, q4_fma(p89.x, f2, q4_fma(p01.y, f1, q4_fma(p01.x, f0, fa0[t]))));
            fa1[t] = q4_fma(p89.y, f7, q4_fma(p89.x, f6, q4_fma(p01.y, f5, q4_fma(p01.x, f4, fa1[t]))));
        }
    }
}

inline size_t q4k_exl3_fast_lds_bytes(int max_kc, int tc) {
    const size_t ah_floats  = (size_t) tc * (size_t) max_kc * 128u;
    const size_t red_floats = (size_t) (2 * tc * 128) > 512u ? (size_t) (2 * tc * 128) : 512u;
    return ((ah_floats * sizeof(float) + 15u) & ~(size_t) 15u) + ((red_floats * sizeof(float) + 15u) & ~(size_t) 15u);
}

template <int NT, int K, int TC>
Q4_DEV void q4k_exl3_fast_mm(const q4_item & it, unsigned char * lds, const q4a_exl3_fast & a) {
    static_assert(NT == 128, "q4k_exl3_fast_mm: NT = 128 (4 logical warps)");
    static_assert(K >= 1 && K <= 8, "q4k_exl3_fast_mm: K = 1..8");
    static_assert(TC == 1 || TC == 2 || TC == 3 || TC == 4 || TC == 8, "q4k_exl3_fast_mm: TC = 1, 2, 3, 4 or 8");

    const int tid = it.tid();
    const int w32 = tid >> 5;   // 0..3
    const int l32 = tid & 31;   // 0..31
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
    const int T   = TC == 1 ? 1 : a.T;

    const int slice = it.bx() / a.total_blk;
    const int g_blk = it.bx() - slice * a.total_blk;
    int       mi    = 0;
    if (a.n_mat > 1) {
        Q4_UNROLL
        for (int i = 1; i < q4k_exl3_fast_max_mats; ++i) {
            if (i < a.n_mat && g_blk >= a.m[i].blk0) {
                mi = i;
            }
        }
    }
    const q4a_exl3_mat & mat       = a.m[mi];
    const int            local_blk = g_blk - mat.blk0;

    const int kchunks_total = a.n_in >> 7;
    const int kc0           = (kchunks_total * slice) / a.ksplit;
    const int kc1           = (kchunks_total * (slice + 1)) / a.ksplit;
    const int nchunks       = kc1 - kc0;
    if (nchunks <= 0) {
        return;
    }

    const size_t step_stride = (size_t) a.max_kc * 128u;
    const size_t red_floats  = (size_t) (2 * TC * 128) > 512u ? (size_t) (2 * TC * 128) : 512u;
    float *      sh_ah       = q4_lds_take<float>(lds, (size_t) TC * step_stride);
    float *      sh_red      = q4_lds_take<float>(lds, red_floats);
    float4 *     sh_had      = reinterpret_cast<float4 *>(sh_red);  // 128 float4 = 512 floats (used only on Q4_WARP < 32)

    float fa0[TC], fa1[TC], sum_a[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        fa0[t]   = 0.0f;
        fa1[t]   = 0.0f;
        sum_a[t] = 0.0f;
    }

    constexpr int   TWORDS     = 8 * K;
    const int       n_out_phy  = mat.n_out_stride > 0 ? mat.n_out_stride : mat.n_out;
    const size_t    row_stride = (size_t) (n_out_phy >> 4) * (size_t) TWORDS;
    const uint32_t * B32       = reinterpret_cast<const uint32_t *>(mat.data);
    const int       wn         = w32 & 1;
    const int       wk         = w32 >> 1;
    const int       tile_base  = local_blk * 8 + wn * 4;
    const int       prev_in_sg = (q4_lane(it) & ~7) | ((q4_lane(it) + 7) & 7);

    // Outer loop over staged chunks of up to a.max_kc 128-element chunks (runs once for typical shapes).
    for (int ch_off = 0; ch_off < nchunks; ch_off += a.max_kc) {
        const int cur_kc = (nchunks - ch_off) < a.max_kc ? (nchunks - ch_off) : a.max_kc;
        const int ch_lim = (cur_kc + 3) & ~3;
        if (ch_off > 0) {
            q4_sync(it);
        }
        // Stage & transform input chunks with mat.suh into sh_ah, accumulating sum_a[t] with a single sync per ch_off.
        float s16_t[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            s16_t[t] = 0.0f;
            if (TC == 1 || t < T) {
                float local_sum = 0.0f;
                for (int ch = w32; ch < ch_lim; ch += 4) {
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    const int base = (kc0 + ch_off + ch) * 128 + (l32 << 2);
                    if (ch < cur_kc) {
                        const float4 xv = *reinterpret_cast<const float4 *>(a.x + (size_t) t * (size_t) a.ldx + base);
                        const uint2  sv = *reinterpret_cast<const uint2 *>(mat.suh + base);
                        const float2 s0 = q4_f16x2_to_f32x2(sv.x);
                        const float2 s1 = q4_f16x2_to_f32x2(sv.y);
                        v0              = xv.x * s0.x;
                        v1              = xv.y * s0.y;
                        v2              = xv.z * s1.x;
                        v3              = xv.w * s1.y;
                    }
                    q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, sh_had);
                    if (ch < cur_kc) {
                        local_sum += (v0 + v1) + (v2 + v3);
                        *reinterpret_cast<float4 *>(sh_ah + (size_t) t * step_stride + ((size_t) ch << 7) +
                                                    (size_t) (l32 << 2)) = make_float4(v0, v1, v2, v3);
                    }
                }
                s16_t[t] = q4_sum16(it, local_sum);
            }
        }
        if constexpr (Q4_WARP < 32) {
            q4_sync(it);
        }
        if (l16 == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    sh_red[t * 8 + g16] = s16_t[t];
                }
            }
        }
        q4_sync(it);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < T) {
                sum_a[t] += ((sh_red[t * 8 + 0] + sh_red[t * 8 + 1]) + (sh_red[t * 8 + 2] + sh_red[t * 8 + 3])) +
                            ((sh_red[t * 8 + 4] + sh_red[t * 8 + 5]) + (sh_red[t * 8 + 6] + sh_red[t * 8 + 7]));
            }
        }

        // 4-tile-per-warp register-streaming accumulation over cur_nrows = cur_kc * 8 tile rows.
        const int        cur_nrows = cur_kc << 3;
        const int        mid       = cur_nrows >> 1;
        const int        r_begin   = wk ? mid : 0;
        const int        r_end     = wk ? cur_nrows : mid;
        const int        kb_start  = ((kc0 + ch_off) << 3) + r_begin;
        const uint32_t * bp        = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;

        if constexpr (K == 1) {
            const uint32_t * bp1 = bp + l32;
            uint32_t         r0  = r_begin < r_end ? q4_ldcs_u32(bp1) : 0u;
            uint32_t         r1  = (r_begin + 1) < r_end ? q4_ldcs_u32(bp1 + row_stride) : 0u;
            for (int r = r_begin; r < r_end; ++r) {
                const uint32_t r2 = (r + 2) < r_end ? q4_ldcs_u32(bp1 + (size_t) (r - r_begin + 2) * row_stride) : 0u;
                const uint32_t prev = q4_shfl_u32(it, r0, prev_in_sg);
                uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
                q4k_exl3_ext8_k1<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k1<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k1<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k1<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                r0 = r1;
                r1 = r2;
            }
        } else if constexpr (K == 2) {
            const uint2 * bp2     = reinterpret_cast<const uint2 *>(bp) + l32;
            const size_t  stride2 = row_stride >> 1;
            uint2         r0      = r_begin < r_end ? q4_ldcs_u2(bp2) : make_uint2(0u, 0u);
            uint2         r1      = (r_begin + 1) < r_end ? q4_ldcs_u2(bp2 + stride2) : make_uint2(0u, 0u);
            for (int r = r_begin; r < r_end; ++r) {
                const uint2 r2 = (r + 2) < r_end ? q4_ldcs_u2(bp2 + (size_t) (r - r_begin + 2) * stride2)
                                                 : make_uint2(0u, 0u);
                const uint32_t prev = q4_shfl_u32(it, r0.y, prev_in_sg);
                uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
                q4k_exl3_ext8_k2<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k2<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k2<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k2<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                r0 = r1;
                r1 = r2;
            }
        } else if constexpr (K == 3) {
            auto ld3 = [&](int i, uint32_t & u0, uint32_t & u1, uint32_t & u2) {
                const uint32_t * p = bp + (size_t) i * row_stride + 3 * l32;
                u0                 = q4_ldcs_u32(p);
                u1                 = q4_ldcs_u32(p + 1);
                u2                 = q4_ldcs_u32(p + 2);
            };
            uint32_t a0 = 0u, b0 = 0u, c0 = 0u, a1 = 0u, b1 = 0u, c1 = 0u;
            if (r_begin < r_end) {
                ld3(0, a0, b0, c0);
            }
            if (r_begin + 1 < r_end) {
                ld3(1, a1, b1, c1);
            }
            for (int r = r_begin; r < r_end; ++r) {
                uint32_t a2 = 0u, b2 = 0u, c2 = 0u;
                if (r + 2 < r_end) {
                    ld3(r - r_begin + 2, a2, b2, c2);
                }
                const uint32_t prev = q4_shfl_u32(it, c0, prev_in_sg);
                uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
                q4k_exl3_ext8_k3<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k3<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k3<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k3<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                a0 = a1;
                b0 = b1;
                c0 = c1;
                a1 = a2;
                b1 = b2;
                c1 = c2;
            }
        } else if constexpr (K == 4) {
            const uint4 * bp4     = reinterpret_cast<const uint4 *>(bp) + l32;
            const size_t  stride4 = row_stride >> 2;
            uint4         r0      = r_begin < r_end ? q4_ldcs_u4(bp4) : make_uint4(0u, 0u, 0u, 0u);
            uint4         r1      = (r_begin + 1) < r_end ? q4_ldcs_u4(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
            for (int r = r_begin; r < r_end; ++r) {
                const uint4 r2 = (r + 2) < r_end ? q4_ldcs_u4(bp4 + (size_t) (r - r_begin + 2) * stride4)
                                                 : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev = q4_shfl_u32(it, r0.w, prev_in_sg);
                uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
                q4k_exl3_ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                r0 = r1;
                r1 = r2;
            }
        } else if constexpr (K == 8) {
            const uint4 * bp4     = reinterpret_cast<const uint4 *>(bp) + 2 * l32;
            const size_t  stride4 = row_stride >> 2;
            uint4         a0      = r_begin < r_end ? q4_ldcs_u4(bp4) : make_uint4(0u, 0u, 0u, 0u);
            uint4         b0      = r_begin < r_end ? q4_ldcs_u4(bp4 + 1) : make_uint4(0u, 0u, 0u, 0u);
            uint4         a1      = (r_begin + 1) < r_end ? q4_ldcs_u4(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
            uint4         b1      = (r_begin + 1) < r_end ? q4_ldcs_u4(bp4 + stride4 + 1) : make_uint4(0u, 0u, 0u, 0u);
            for (int r = r_begin; r < r_end; ++r) {
                const uint4 *  pn   = bp4 + (size_t) (r - r_begin + 2) * stride4;
                const uint4    a2   = (r + 2) < r_end ? q4_ldcs_u4(pn) : make_uint4(0u, 0u, 0u, 0u);
                const uint4    b2   = (r + 2) < r_end ? q4_ldcs_u4(pn + 1) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t prev = q4_shfl_u32(it, b0.w, prev_in_sg);
                uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
                q4k_exl3_ext8_k8(prev, a0.x, a0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k8(a0.y, a0.z, a0.w, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k8(a0.w, b0.x, b0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_k8(b0.y, b0.z, b0.w, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                a0 = a1;
                b0 = b1;
                a1 = a2;
                b1 = b2;
            }
        } else {  // K == 5, 6, 7
            auto ldK = [&](int i, uint32_t * dst) {
                const uint32_t * p = bp + (size_t) i * row_stride + K * l32;
                Q4_UNROLL
                for (int j = 0; j < K; ++j) {
                    dst[j] = q4_ldcs_u32(p + j);
                }
            };
            uint32_t cur[K + 1] = {}, nxt[K] = {};
            if (r_begin < r_end) {
                ldK(0, cur + 1);
            }
            if (r_begin + 1 < r_end) {
                ldK(1, nxt);
            }
            for (int r = r_begin; r < r_end; ++r) {
                uint32_t nxt2[K] = {};
                if (r + 2 < r_end) {
                    ldK(r - r_begin + 2, nxt2);
                }
                cur[0] = q4_shfl_u32(it, cur[K], prev_in_sg);
                uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                q4k_exl3_ext8_generic<K, 0>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_generic<K, 1>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_generic<K, 2>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                q4k_exl3_ext8_generic<K, 3>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
                q4k_exl3_accum8_tc<TC, 3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_ah, step_stride, r, T, fa0, fa1);
                Q4_UNROLL
                for (int j = 0; j < K; ++j) {
                    cur[j + 1] = nxt[j];
                    nxt[j]     = nxt2[j];
                }
            }
        }
    }

    // Reduce the two K-halves (wk = 0, 1) through sh_red.
    q4_sync(it);
    const int col0 = wn * 64 + (l32 >> 3) * 16 + (l32 & 7);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < T) {
            sh_red[(wk * TC + t) * 128 + col0]     = fa0[t];
            sh_red[(wk * TC + t) * 128 + col0 + 8] = fa1[t];
        }
    }
    q4_sync(it);

    // Output Hadamard + svh scale + float4 store from sh_ah[0..T-1][128].
    auto finish_out = [&]() {
        const int    base = local_blk * 128 + (l32 << 2);
        const uint2  sv   = *reinterpret_cast<const uint2 *>(mat.svh + base);
        const float2 s0   = q4_f16x2_to_f32x2(sv.x);
        const float2 s1   = q4_f16x2_to_f32x2(sv.y);
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int t = t0 + w32;
            if constexpr (Q4_WARP >= 32) {
                if (t < T) {
                    float4 v = *reinterpret_cast<const float4 *>(sh_ah + (size_t) t * 128u + (size_t) (l32 << 2));
                    q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
                    v.x *= s0.x;
                    v.y *= s0.y;
                    v.z *= s1.x;
                    v.w *= s1.y;
                    *reinterpret_cast<float4 *>(mat.y + (size_t) t * (size_t) mat.ldy + base) = v;
                }
            } else {
                float4 v = t < T ? *reinterpret_cast<const float4 *>(sh_ah + (size_t) t * 128u + (size_t) (l32 << 2))
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
                if (t < T) {
                    v.x *= s0.x;
                    v.y *= s0.y;
                    v.z *= s1.x;
                    v.w *= s1.y;
                    *reinterpret_cast<float4 *>(mat.y + (size_t) t * (size_t) mat.ldy + base) = v;
                }
            }
        }
    };

    const float k_inv   = q4k_exl3_k_inv();
    const float k_resid = q4k_exl3_k_resid();

    if (a.ksplit == 1) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < T) {
                sh_ah[t * 128 + tid] =
                    q4_fma(k_inv, sh_red[t * 128 + tid] + sh_red[(TC + t) * 128 + tid], k_resid * sum_a[t]);
            }
        }
        q4_sync(it);
        finish_out();
        return;
    }

    const size_t total_n = (size_t) a.total_blk * 128u;
    const size_t g_col   = (size_t) g_blk * 128u + (size_t) tid;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < T) {
            const float val = q4_fma(k_inv, sh_red[t * 128 + tid] + sh_red[(TC + t) * 128 + tid], k_resid * sum_a[t]);
            a.partials[((size_t) slice * (size_t) T + (size_t) t) * total_n + g_col] = val;
        }
    }
    q4_threadfence();
    q4_sync(it);
    if (tid == 0) {
        reinterpret_cast<int32_t *>(sh_red)[0] = (q4_atomic_add(&a.counters[g_blk], 1) == a.ksplit - 1) ? 1 : 0;
    }
    q4_sync(it);
    const int32_t is_last = reinterpret_cast<int32_t *>(sh_red)[0];
    q4_sync(it);
    if (is_last) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < T) {
                float s = 0.0f;
                for (int sl = 0; sl < a.ksplit; ++sl) {
                    s += q4_ldcg_f32(a.partials + ((size_t) sl * (size_t) T + (size_t) t) * total_n + g_col);
                }
                sh_ah[t * 128 + tid] = s;
            }
        }
        q4_sync(it);
        finish_out();
        if (tid == 0) {
            a.counters[g_blk] = 0;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Tensor-Core EXL3 prefill GEMM (T >= 16, K = 1..8, cb == 2, n_in % 128 == 0, n_out % 128 == 0, sm_70+).
constexpr int q4k_exl3_tc_nt     = 256;
constexpr int q4k_exl3_tc_stride = 72;  // 64 + 8 for aligned conflict-free wmma loads

struct q4a_exl3_tc {
    const float *    x     = nullptr;
    int32_t          ldx   = 0;
    int32_t          n_in  = 0;
    int32_t          T     = 0;
    const uint8_t *  data  = nullptr;
    const uint16_t * suh   = nullptr;
    const uint16_t * svh   = nullptr;
    float *          y     = nullptr;
    int32_t          ldy   = 0;
    int32_t          n_out = 0;
    uint16_t *       xh    = nullptr;  // [T, n_in] FP16 transformed input
    float *          xsc   = nullptr;  // [T] power-of-2 undo scale (1.0f normally)
};

inline size_t q4k_exl3_tc_mm_lds() {
    // Phase 1: sh_x[64][72] (9216 B) + sh_w[128][72] (18432 B) = 27648 B.
    // Phase 2 overlays sh_c[32][128] (16384 B), flushed in two 32-row halves (fits 2 CTAs/SM in 64 KB, 3 in 99 KB).
    return (size_t) (64u + 128u) * (size_t) q4k_exl3_tc_stride * sizeof(uint16_t) + 128u;
}

template <class T>
Q4_DEV T * q4k_exl3_lds_take32(unsigned char *& p, size_t n) {
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
}

// Exact MUL1 (cb == 2) decode directly to packed FP16x2:
//   0x6400 + byte_sum (in 1024..2044) is exact IEEE FP16(1024 + byte_sum); single HFMA2 with 0x1eee / 0xc931.
Q4_DEV uint32_t q4k_exl3_mul1_f16x2(uint32_t s0, uint32_t s1) {
    const uint32_t b0 = q4_dp4a_u32(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t b1 = q4_dp4a_u32(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    return q4_hfma2_u32(b0 | (b1 << 16), 0x1eee1eeeu, 0xc931c931u);
}

template <int RUN>
Q4_DEV void q4k_exl3_store_run_f16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
                                   uint32_t w6, uint32_t w7, uint16_t * sh_w, int col0, int k_tile, int stride_h) {
    uint32_t * d0 = reinterpret_cast<uint32_t *>(sh_w + (size_t) col0 * (size_t) stride_h + (size_t) k_tile);
    uint32_t * d1 = reinterpret_cast<uint32_t *>(sh_w + (size_t) (col0 + 8) * (size_t) stride_h + (size_t) k_tile);
    d0[RUN]       = q4k_exl3_mul1_f16x2(w0, w1);
    d0[RUN + 4]   = q4k_exl3_mul1_f16x2(w2, w3);
    d1[RUN]       = q4k_exl3_mul1_f16x2(w4, w5);
    d1[RUN + 4]   = q4k_exl3_mul1_f16x2(w6, w7);
}

// Decodes a pre-fetched K=4 uint4 (4 contiguous 16x16 EXL3 MUL1 tiles per warp) into sh_w[n][k].
Q4_DEV void q4k_exl3_decode_4tiles_f16_u4(const q4_item & it, uint4 r0, int l32, int prev_in_sg, uint16_t * sh_w,
                                          int col_off, int k_tile, int stride_h) {
    const int      col0 = col_off + ((l32 >> 3) << 4) + (l32 & 7);
    const uint32_t prev = q4_shfl_u32(it, r0.w, prev_in_sg);
    uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
    q4k_exl3_ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
    q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    q4k_exl3_ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
    q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    q4k_exl3_ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
    q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    q4k_exl3_ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
    q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
}

// One 32-lane warp decodes 4 contiguous 16x16 EXL3 MUL1 tiles (64 output cols x 16 input rows) into sh_w[n][k].
template <int K>
Q4_DEV void q4k_exl3_decode_4tiles_f16(const q4_item & it, const uint32_t * bp, int l32, int prev_in_sg,
                                       uint16_t * sh_w, int col_off, int k_tile, int stride_h) {
    const int col0 = col_off + ((l32 >> 3) << 4) + (l32 & 7);
    uint32_t  w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (K == 4) {
        const uint4    r0   = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp) + l32);
        const uint32_t prev = q4_shfl_u32(it, r0.w, prev_in_sg);
        q4k_exl3_ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    } else if constexpr (K == 1) {
        const uint32_t r0   = q4_ldcs_u32(bp + l32);
        const uint32_t prev = q4_shfl_u32(it, r0, prev_in_sg);
        q4k_exl3_ext8_k1<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k1<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k1<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k1<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    } else if constexpr (K == 2) {
        const uint2    r0   = q4_ldcs_u2(reinterpret_cast<const uint2 *>(bp) + l32);
        const uint32_t prev = q4_shfl_u32(it, r0.y, prev_in_sg);
        q4k_exl3_ext8_k2<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k2<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k2<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k2<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    } else if constexpr (K == 3) {
        const uint32_t * p    = bp + 3 * l32;
        const uint32_t   a0   = q4_ldcs_u32(p);
        const uint32_t   b0   = q4_ldcs_u32(p + 1);
        const uint32_t   c0   = q4_ldcs_u32(p + 2);
        const uint32_t   prev = q4_shfl_u32(it, c0, prev_in_sg);
        q4k_exl3_ext8_k3<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k3<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k3<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k3<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    } else if constexpr (K == 8) {
        const uint4 *  bp4  = reinterpret_cast<const uint4 *>(bp) + 2 * l32;
        const uint4    a0   = q4_ldcs_u4(bp4);
        const uint4    b0   = q4_ldcs_u4(bp4 + 1);
        const uint32_t prev = q4_shfl_u32(it, b0.w, prev_in_sg);
        q4k_exl3_ext8_k8(prev, a0.x, a0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k8(a0.y, a0.z, a0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k8(a0.w, b0.x, b0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_k8(b0.y, b0.z, b0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    } else {
        uint32_t         cur[K + 1];
        const uint32_t * p = bp + K * l32;
        Q4_UNROLL
        for (int j = 0; j < K; ++j) {
            cur[j + 1] = q4_ldcs_u32(p + j);
        }
        cur[0] = q4_shfl_u32(it, cur[K], prev_in_sg);
        q4k_exl3_ext8_generic<K, 0>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_generic<K, 1>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_generic<K, 2>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
        q4k_exl3_ext8_generic<K, 3>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_f16<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_h);
    }
}

template <int NT>
Q4_DEV void q4k_exl3_had_in_f16(const q4_item & it, unsigned char * lds, const q4a_exl3_tc & a) {
    static_assert(NT == 256, "q4k_exl3_had_in_f16: NT = 256");
    const int tid = it.tid();
    const int w32 = tid >> 5;
    const int l32 = tid & 31;
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
    const int t   = it.bx();
    const int nch = a.n_in >> 7;
    float *   red = q4_lds_take<float>(lds, 16u);
    float4 *  shh = q4_lds_take<float4>(lds, (size_t) NT);

    const float * xr  = a.x + (size_t) t * (size_t) a.ldx;
    uint16_t *    xhr = a.xh + (size_t) t * (size_t) a.n_in;
    float         mx  = 0.0f;
    for (int ch = w32; ch < nch; ch += 8) {
        const int    base = (ch << 7) + (l32 << 2);
        const float4 xv   = *reinterpret_cast<const float4 *>(xr + base);
        const uint2  sv   = *reinterpret_cast<const uint2 *>(a.suh + base);
        const float2 s0   = q4_f16x2_to_f32x2(sv.x);
        const float2 s1   = q4_f16x2_to_f32x2(sv.y);
        float        v0   = xv.x * s0.x;
        float        v1   = xv.y * s0.y;
        float        v2   = xv.z * s1.x;
        float        v3   = xv.w * s1.y;
        q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, shh);
        const float a01 = fmaxf(fabsf(v0), fabsf(v1));
        const float a23 = fmaxf(fabsf(v2), fabsf(v3));
        mx              = fmaxf(mx, fmaxf(a01, a23));
        *reinterpret_cast<uint2 *>(xhr + base) =
            make_uint2(q4_f32x2_to_f16x2(v0, v1), q4_f32x2_to_f16x2(v2, v3));
    }
    const float m16 = q4_max16(it, mx);
    if (l16 == 0) {
        red[g16] = m16;
    }
    q4_sync(it);
    const float mtot_all = q4_max16(it, red[l16]);
    if (tid == 0) {
        red[0] = mtot_all;
    }
    q4_sync(it);
    const float mtot = red[0];
    if (!(mtot > 16384.0f) || (q4_as_u32(mtot) & 0x7f800000u) == 0x7f800000u) {
        if (tid == 0) {
            a.xsc[t] = 1.0f;
        }
        return;
    }
    float sc = 1.0f;
    while (mtot > sc * 16384.0f && sc < 1e30f) {
        sc *= 2.0f;
    }
    const float inv_sc = 1.0f / sc;
    if (tid == 0) {
        a.xsc[t] = sc;
    }
    for (int ch = w32; ch < nch; ch += 8) {
        const int    base = (ch << 7) + (l32 << 2);
        const float4 xv   = *reinterpret_cast<const float4 *>(xr + base);
        const uint2  sv   = *reinterpret_cast<const uint2 *>(a.suh + base);
        const float2 s0   = q4_f16x2_to_f32x2(sv.x);
        const float2 s1   = q4_f16x2_to_f32x2(sv.y);
        float        v0   = xv.x * s0.x;
        float        v1   = xv.y * s0.y;
        float        v2   = xv.z * s1.x;
        float        v3   = xv.w * s1.y;
        q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, shh);
        *reinterpret_cast<uint2 *>(xhr + base) =
            make_uint2(q4_f32x2_to_f16x2(v0 * inv_sc, v1 * inv_sc), q4_f32x2_to_f16x2(v2 * inv_sc, v3 * inv_sc));
    }
}

template <int NT, int K>
Q4_DEV void q4k_exl3_tc_mm(const q4_item & it, unsigned char * lds, const q4a_exl3_tc & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_exl3_tc_mm: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_exl3_tc_mm: K = 1..8");
    namespace wm                 = nvcuda::wmma;
    const int        tid         = it.tid();
    const int        w32         = tid >> 5;
    const int        l32         = tid & 31;
    const int        blk         = it.bx();
    const int        n0          = blk << 7;
    const int        t0          = it.by() << 6;
    const int        mt          = (w32 >> 2) * 32;
    const int        nt          = (w32 & 3) * 32;
    const int        wk          = w32 & 3;
    const int        wn          = w32 >> 2;
    const int        prev_in_sg  = (l32 & ~7) | ((l32 + 7) & 7);
    constexpr int    TWORDS      = 8 * K;
    const size_t     row_stride  = (size_t) (a.n_out >> 4) * (size_t) TWORDS;
    const uint32_t * B32         = reinterpret_cast<const uint32_t *>(a.data);
    unsigned char *  p           = lds;
    uint16_t *       sh_x        = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 64 * q4k_exl3_tc_stride);
    uint16_t *       sh_w        = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 128 * q4k_exl3_tc_stride);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
    Q4_UNROLL
    for (int im = 0; im < 2; ++im) {
        Q4_UNROLL
        for (int in = 0; in < 2; ++in) {
            wm::fill_fragment(acc[im][in], 0.0f);
        }
    }

    const size_t w_col_off = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    uint4        raw_cur   = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (K == 4) {
        if (a.n_in > 0) {
            const uint32_t * bp0 = B32 + (size_t) wk * row_stride + w_col_off;
            raw_cur              = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp0) + l32);
        }
    }

    for (int k0 = 0; k0 < a.n_in; k0 += 64) {
        uint4 raw_nxt = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (K == 4) {
            if (k0 + 64 < a.n_in) {
                const int        kr_n = ((k0 + 64) >> 4) + wk;
                const uint32_t * bp_n = B32 + (size_t) kr_n * row_stride + w_col_off;
                raw_nxt               = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp_n) + l32);
            }
        }
        Q4_UNROLL
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * NT;
            const int m   = idx >> 4;
            const int ck  = (idx & 15) << 2;
            const int t   = t0 + m;
            uint2     vx  = make_uint2(0u, 0u);
            if (t < a.T) {
                vx = *reinterpret_cast<const uint2 *>(a.xh + (size_t) t * (size_t) a.n_in + (size_t) (k0 + ck));
            }
            *reinterpret_cast<uint2 *>(sh_x + (size_t) m * q4k_exl3_tc_stride + ck) = vx;
        }
        if constexpr (K == 4) {
            q4k_exl3_decode_4tiles_f16_u4(it, raw_cur, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
            raw_cur = raw_nxt;
        } else {
            const int        kr = (k0 >> 4) + wk;
            const uint32_t * bp = B32 + (size_t) kr * row_stride + w_col_off;
            q4k_exl3_decode_4tiles_f16<K>(it, bp, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
        }
        q4_sync(it);

        Q4_UNROLL
        for (int kk = 0; kk < 64; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af[2];
            wm::load_matrix_sync(af[0], reinterpret_cast<const __half *>(sh_x + (size_t) mt * q4k_exl3_tc_stride + kk),
                                 q4k_exl3_tc_stride);
            wm::load_matrix_sync(
                af[1], reinterpret_cast<const __half *>(sh_x + (size_t) (mt + 16) * q4k_exl3_tc_stride + kk),
                q4k_exl3_tc_stride);
            Q4_UNROLL
            for (int in = 0; in < 2; ++in) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                wm::load_matrix_sync(
                    bf, reinterpret_cast<const __half *>(sh_w + (size_t) (nt + in * 16) * q4k_exl3_tc_stride + kk),
                    q4k_exl3_tc_stride);
                wm::mma_sync(acc[0][in], af[0], bf, acc[0][in]);
                wm::mma_sync(acc[1][in], af[1], bf, acc[1][in]);
            }
        }
        q4_sync(it);
    }

    // Two-pass 32-row epilogue (16 KB SMEM) so total SMEM stays at 27.8 KB (higher SM occupancy).
    float *      sh_c = reinterpret_cast<float *>(sh_x);
    const int    base = n0 + (l32 << 2);
    const uint2  sv   = *reinterpret_cast<const uint2 *>(a.svh + base);
    const float2 s0   = q4_f16x2_to_f32x2(sv.x);
    const float2 s1   = q4_f16x2_to_f32x2(sv.y);
    for (int im = 0; im < 2; ++im) {
        if (im > 0) {
            q4_sync(it);
        }
        if ((w32 >> 2) == im) {
            Q4_UNROLL
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                Q4_UNROLL
                for (int in = 0; in < 2; ++in) {
                    wm::store_matrix_sync(sh_c + (size_t) (r_sub * 16) * 128u + (size_t) (nt + in * 16), acc[r_sub][in],
                                          128, wm::mem_row_major);
                }
            }
        }
        q4_sync(it);
        for (int ml = w32; ml < 32; ml += 8) {
            const int t = t0 + im * 32 + ml;
            if (t < a.T) {
                float4 v = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (l32 << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, nullptr);
                const float sc = a.xsc[t];
                v.x *= sc * s0.x;
                v.y *= sc * s0.y;
                v.z *= sc * s1.x;
                v.w *= sc * s1.y;
                *reinterpret_cast<float4 *>(a.y + (size_t) t * (size_t) a.ldy + base) = v;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Dequant-once EXL3 MUL1 -> FP16 + Ampere/Blackwell m16n8k16 cp.async HGEMM for large-T dense prefill (T >= 128).
// Avoids decoding the EXL3 trellis 16-32x across token tiles; reuses existing tc_buf.w16 scratch in chunks of n_rows.

struct q4a_exl3_dq {
    const uint8_t * data   = nullptr;
    uint16_t *      w16    = nullptr;  // [n_rows, n_in] FP16 row-major
    int32_t         n_in   = 0;
    int32_t         n_out  = 0;
    int32_t         row0   = 0;        // multiple of 128
    int32_t         n_rows = 0;        // multiple of 128
};

struct q4a_exl3_hg {
    const uint16_t * xh     = nullptr;  // [T, n_in] FP16
    const float *    xsc    = nullptr;  // [T]
    const uint16_t * w16    = nullptr;  // [n_rows, n_in] FP16
    const uint16_t * svh    = nullptr;  // [n_out] FP16
    float *          y      = nullptr;  // [T, ldy]
    int32_t          ldy    = 0;
    int32_t          n_in   = 0;
    int32_t          T      = 0;
    int32_t          row0   = 0;        // multiple of 128
    int32_t          n_rows = 0;        // multiple of 128
};

inline size_t q4k_exl3_dq_lds() {
    return (size_t) 128u * (size_t) q4k_exl3_tc_stride * sizeof(uint16_t) + 64u;
}

inline size_t q4k_exl3_hg_lds() {
    // 2 stages * (128 + 128) * 32 * 2B = 32768 B; epilogue overlays float sh_c[64][128] = 32768 B.
    return 32768u + 64u;
}

template <int NT, int K>
Q4_DEV void q4k_exl3_dequant_f16(const q4_item & it, unsigned char * lds, const q4a_exl3_dq & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_exl3_dequant_f16: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_exl3_dequant_f16: K = 1..8");
    const int        tid        = it.tid();
    const int        w32        = tid >> 5;
    const int        l32        = tid & 31;
    const int        wk         = w32 & 3;
    const int        wn         = w32 >> 2;
    const int        prev_in_sg = (l32 & ~7) | ((l32 + 7) & 7);
    const int        local_blk  = it.bx();
    const int        blk        = (a.row0 >> 7) + local_blk;
    const int        k0         = it.by() << 6;
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_out >> 4) * (size_t) TWORDS;
    const size_t     w_col_off  = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    const uint32_t * B32        = reinterpret_cast<const uint32_t *>(a.data);
    unsigned char *  p          = lds;
    uint16_t *       sh_w       = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 128u * (size_t) q4k_exl3_tc_stride);

    const int        kr = (k0 >> 4) + wk;
    const uint32_t * bp = B32 + (size_t) kr * row_stride + w_col_off;
    q4k_exl3_decode_4tiles_f16<K>(it, bp, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
    q4_sync(it);

    Q4_UNROLL
    for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * NT;
        const int r   = idx >> 3;
        const int c   = (idx & 7) << 3;
        *reinterpret_cast<uint4 *>(a.w16 + (size_t) (local_blk * 128 + r) * (size_t) a.n_in + (size_t) (k0 + c)) =
            *reinterpret_cast<const uint4 *>(sh_w + (size_t) r * (size_t) q4k_exl3_tc_stride + (size_t) c);
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT>
Q4_DEV void q4k_exl3_hgemm_ampere(const q4_item & it, unsigned char * lds, const q4a_exl3_hg & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 256, "q4k_exl3_hgemm_ampere: NT = 256");
    constexpr int BM     = 128;
    constexpr int BN     = 128;
    constexpr int BK     = 32;
    constexpr int PANEL  = BK * (BN + BM);
    constexpr int STAGES = 2;
    constexpr int MT     = 4;
    constexpr int MR     = 4;

    const int tid       = it.tid();
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int rt        = (warp >> 2) * 64;
    const int rr        = (warp & 3) * 32;
    const int local_blk = it.bx();
    const int r0_loc    = local_blk * BM;
    const int r0_glob   = a.row0 + r0_loc;
    const int t0        = it.by() * BN;

    unsigned char * p_al = lds;
    uint16_t *      sm0  = q4k_exl3_lds_take32<uint16_t>(p_al, (size_t) (STAGES * PANEL));

    auto panel_idx = [](int row, int col) -> int { return row * BK + (col ^ ((row & 3) << 3)); };

    auto stage = [&](int step, int k) {
        uint16_t * x_sm = sm0 + (step & 1) * PANEL;
        uint16_t * w_sm = x_sm + BN * BK;
        const int  c    = (tid & 3) << 3;
        const int  r_th = tid >> 2;
        Q4_UNROLL
        for (int u = 0; u < 2; ++u) {
            const int row = r_th + u * 64;
            const int dst = panel_idx(row, c);
            const int tg  = t0 + row;
            if (tg < a.T) {
                const unsigned sd = (unsigned) __cvta_generic_to_shared(x_sm + dst);
                const void *   gs = a.xh + (size_t) tg * (size_t) a.n_in + (size_t) (k + c);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(gs) : "memory");
            } else {
                *reinterpret_cast<uint4 *>(x_sm + dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            {
                const unsigned sd = (unsigned) __cvta_generic_to_shared(w_sm + dst);
                const void *   gs = a.w16 + (size_t) (r0_loc + row) * (size_t) a.n_in + (size_t) (k + c);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(gs) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float hi[MT][MR][4];
    Q4_UNROLL
    for (int i = 0; i < MT; ++i) {
        Q4_UNROLL
        for (int j = 0; j < MR; ++j) {
            hi[i][j][0] = 0.0f;
            hi[i][j][1] = 0.0f;
            hi[i][j][2] = 0.0f;
            hi[i][j][3] = 0.0f;
        }
    }

    stage(0, 0);
    for (int k = 0, step = 0; k < a.n_in; k += BK, ++step) {
        const bool has_next = (k + BK) < a.n_in;
        if (has_next) {
            stage(step + 1, k + BK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        q4_sync(it);

        const uint16_t * x_sm = sm0 + (step & 1) * PANEL;
        const uint16_t * w_sm = x_sm + BN * BK;
        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t b0[MR], b1[MR];
            Q4_UNROLL
            for (int j = 0; j < MR; ++j) {
                const int      idx = panel_idx(rr + j * 8 + (lane & 7), ks + ((lane >> 3) & 1) * 8);
                const unsigned sp  = (unsigned) __cvta_generic_to_shared(w_sm + idx);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0[j]), "=r"(b1[j])
                             : "r"(sp));
            }
            Q4_UNROLL
            for (int i = 0; i < MT; ++i) {
                const int      idx = panel_idx(rt + i * 16 + (lane & 15), ks + (lane >> 4) * 8);
                const unsigned sp  = (unsigned) __cvta_generic_to_shared(x_sm + idx);
                uint32_t       a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(sp));
                Q4_UNROLL
                for (int j = 0; j < MR; ++j) {
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};"
                        : "+f"(hi[i][j][0]), "+f"(hi[i][j][1]), "+f"(hi[i][j][2]), "+f"(hi[i][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
                }
            }
        }
        q4_sync(it);
    }

    // Two-pass 64-row epilogue overlaying sm0 (32 KB = 64 * 128 * 4B): H128 + xsc * svh + float4 store.
    float *      sh_c = reinterpret_cast<float *>(sm0);
    const int    base = r0_glob + (lane << 2);
    const uint2  sv   = *reinterpret_cast<const uint2 *>(a.svh + base);
    const float2 s0   = q4_f16x2_to_f32x2(sv.x);
    const float2 s1   = q4_f16x2_to_f32x2(sv.y);
    const int    w_h  = warp >> 2;
    const int    tr0  = lane >> 2;
    const int    rc0  = (lane & 3) << 1;

    for (int half = 0; half < 2; ++half) {
        if (half > 0) {
            q4_sync(it);
        }
        if (w_h == half) {
            Q4_UNROLL
            for (int i = 0; i < MT; ++i) {
                const int r_a = i * 16 + tr0;
                const int r_b = r_a + 8;
                Q4_UNROLL
                for (int j = 0; j < MR; ++j) {
                    const int c = rr + j * 8 + rc0;
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_a * 128u + (size_t) c) =
                        make_float2(hi[i][j][0], hi[i][j][1]);
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_b * 128u + (size_t) c) =
                        make_float2(hi[i][j][2], hi[i][j][3]);
                }
            }
        }
        q4_sync(it);
        for (int ml = warp; ml < 64; ml += 8) {
            const int t = t0 + half * 64 + ml;
            if (t < a.T) {
                float4 v = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (lane << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, lane, nullptr);
                const float sc = a.xsc[t];
                v.x *= sc * s0.x;
                v.y *= sc * s0.y;
                v.z *= sc * s1.x;
                v.w *= sc * s1.y;
                *reinterpret_cast<float4 *>(a.y + (size_t) t * (size_t) a.ldy + (size_t) base) = v;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Dequant-once EXL3 MUL1 -> INT8 + Ampere/Blackwell m16n8k32 cp.async INT8 IMMA GEMM (T >= 128, sm_80+).
// EXL3 weights and Hadamard-rotated activations are Gaussian with zero outliers, so unbiased INT8 quantization
// (q = ((byte_sum - 508) >> 2), folded -0.5 * k_inv residual bias) preserves perplexity while running at 4x the
// FP16->FP32 Tensor Core throughput on GeForce Ampere/Ada/Blackwell GPUs.

struct q4a_exl3_hi8 {
    const float *    x    = nullptr;
    int32_t          ldx  = 0;
    int32_t          n_in = 0;
    int32_t          T    = 0;
    const uint16_t * suh  = nullptr;
    int8_t *         xi8  = nullptr;  // [T, n_in]
    float *          xsc  = nullptr;  // [T]
    float *          xsum = nullptr;  // [T]
};

struct q4a_exl3_dqi8 {
    const uint8_t * data   = nullptr;
    int8_t *        wi8    = nullptr;  // [n_rows, n_in]
    int32_t         n_in   = 0;
    int32_t         n_out  = 0;
    int32_t         row0   = 0;        // multiple of 128
    int32_t         n_rows = 0;        // multiple of 128
};

struct q4a_exl3_ig {
    const int8_t *   xi8    = nullptr;  // [T, n_in]
    const float *    xsc    = nullptr;  // [T]
    const float *    xsum   = nullptr;  // [T]
    const int8_t *   wi8    = nullptr;  // [n_rows, n_in]
    const uint16_t * svh    = nullptr;  // [n_out]
    float *          y      = nullptr;  // [T, ldy]
    int32_t          ldy    = 0;
    int32_t          n_in   = 0;
    int32_t          T      = 0;
    int32_t          row0   = 0;        // multiple of 128
    int32_t          n_rows = 0;        // multiple of 128
};

constexpr int q4k_exl3_dqi8_stride = 80;  // 64 + 16 bytes (16B aligned, bank-conflict-free)

inline size_t q4k_exl3_hi8_lds(int n_in) {
    const size_t red = 32u * sizeof(float);
    const size_t had = (size_t) q4k_exl3_tc_nt * sizeof(float4);
    const size_t buf = n_in <= 4096 ? (size_t) n_in * sizeof(float) : 0u;
    return red + (buf > had ? buf : had) + 64u;
}

inline size_t q4k_exl3_dqi8_lds() {
    return (size_t) 128u * (size_t) q4k_exl3_dqi8_stride + 64u;
}

inline size_t q4k_exl3_ig_lds() {
    // 2 stages * (128 + 128) * 64 * 1B = 32768 B; epilogue overlays float sh_c[64][128] = 32768 B.
    return 32768u + 64u;
}

Q4_DEV uint32_t q4k_exl3_mul1_i8_pair(uint32_t s0, uint32_t s1) {
    const uint32_t b0 = q4_dp4a_u32(s0 * 0x83DCD12Du, 0x01010101u, 0u);
    const uint32_t b1 = q4_dp4a_u32(s1 * 0x83DCD12Du, 0x01010101u, 0u);
    const uint32_t q0 = ((b0 >> 2) - 127u) & 0xffu;
    const uint32_t q1 = ((b1 >> 2) - 127u) & 0xffu;
    return q0 | (q1 << 8);
}

Q4_DEV uint32_t q4k_exl3_pack4_i8(float v0, float v1, float v2, float v3, float inv_sc) {
    auto cvt = [&](float v) -> uint32_t {
        int32_t q = (int32_t) rintf(v * inv_sc);
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        return (uint32_t) (q & 0xff);
    };
    return cvt(v0) | (cvt(v1) << 8) | (cvt(v2) << 16) | (cvt(v3) << 24);
}

template <int NT>
Q4_DEV void q4k_exl3_had_in_i8(const q4_item & it, unsigned char * lds, const q4a_exl3_hi8 & a) {
    static_assert(NT == 256, "q4k_exl3_had_in_i8: NT = 256");
    const int tid = it.tid();
    const int w32 = tid >> 5;
    const int l32 = tid & 31;
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
    const int t   = it.bx();
    const int nch = a.n_in >> 7;
    float *   red = q4_lds_take<float>(lds, 32u);
    float *   shf = q4_lds_take<float>(lds, a.n_in <= 4096 ? (size_t) a.n_in : (size_t) NT * 4u);
    float4 *  shh = reinterpret_cast<float4 *>(shf);

    const float * xr  = a.x + (size_t) t * (size_t) a.ldx;
    int8_t *      xir = a.xi8 + (size_t) t * (size_t) a.n_in;
    float         mx  = 0.0f;
    float         sm  = 0.0f;
    const bool    cache_smem = (a.n_in <= 4096);
    for (int ch = w32; ch < nch; ch += 8) {
        const int    base = (ch << 7) + (l32 << 2);
        const float4 xv   = *reinterpret_cast<const float4 *>(xr + base);
        const uint2  sv   = *reinterpret_cast<const uint2 *>(a.suh + base);
        const float2 s0   = q4_f16x2_to_f32x2(sv.x);
        const float2 s1   = q4_f16x2_to_f32x2(sv.y);
        float        v0   = xv.x * s0.x;
        float        v1   = xv.y * s0.y;
        float        v2   = xv.z * s1.x;
        float        v3   = xv.w * s1.y;
        q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, cache_smem ? nullptr : shh);
        const float a01 = fmaxf(fabsf(v0), fabsf(v1));
        const float a23 = fmaxf(fabsf(v2), fabsf(v3));
        mx              = fmaxf(mx, fmaxf(a01, a23));
        sm += (v0 + v1) + (v2 + v3);
        if (cache_smem) {
            *reinterpret_cast<float4 *>(shf + base) = make_float4(v0, v1, v2, v3);
        }
    }
    const float m16 = q4_max16(it, mx);
    const float s16 = q4_sum16(it, sm);
    if (l16 == 0) {
        red[g16]      = m16;
        red[16 + g16] = s16;
    }
    q4_sync(it);
    const float mtot_all = q4_max16(it, red[l16]);
    const float stot_all = q4_sum16(it, red[16 + l16]);
    if (tid == 0) {
        red[0]    = mtot_all;
        a.xsc[t]  = mtot_all * (1.0f / 127.0f);
        a.xsum[t] = stot_all;
    }
    q4_sync(it);
    const float mtot   = red[0];
    const float inv_sc = mtot > 0.0f ? (127.0f / mtot) : 0.0f;
    if (cache_smem) {
        const int n4 = a.n_in >> 2;
        for (int i = tid; i < n4; i += NT) {
            const float4 v = reinterpret_cast<const float4 *>(shf)[i];
            reinterpret_cast<uint32_t *>(xir)[i] = q4k_exl3_pack4_i8(v.x, v.y, v.z, v.w, inv_sc);
        }
    } else {
        for (int ch = w32; ch < nch; ch += 8) {
            const int    base = (ch << 7) + (l32 << 2);
            const float4 xv   = *reinterpret_cast<const float4 *>(xr + base);
            const uint2  sv   = *reinterpret_cast<const uint2 *>(a.suh + base);
            const float2 s0   = q4_f16x2_to_f32x2(sv.x);
            const float2 s1   = q4_f16x2_to_f32x2(sv.y);
            float        v0   = xv.x * s0.x;
            float        v1   = xv.y * s0.y;
            float        v2   = xv.z * s1.x;
            float        v3   = xv.w * s1.y;
            q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, shh);
            *reinterpret_cast<uint32_t *>(xir + base) = q4k_exl3_pack4_i8(v0, v1, v2, v3, inv_sc);
        }
    }
}

template <int RUN>
Q4_DEV void q4k_exl3_store_run_i8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
                                  uint32_t w6, uint32_t w7, int8_t * sh_w, int col0, int k_tile, int stride_b) {
    uint16_t * d0 = reinterpret_cast<uint16_t *>(sh_w + (size_t) col0 * (size_t) stride_b + (size_t) k_tile);
    uint16_t * d1 = reinterpret_cast<uint16_t *>(sh_w + (size_t) (col0 + 8) * (size_t) stride_b + (size_t) k_tile);
    d0[RUN]       = (uint16_t) q4k_exl3_mul1_i8_pair(w0, w1);
    d0[RUN + 4]   = (uint16_t) q4k_exl3_mul1_i8_pair(w2, w3);
    d1[RUN]       = (uint16_t) q4k_exl3_mul1_i8_pair(w4, w5);
    d1[RUN + 4]   = (uint16_t) q4k_exl3_mul1_i8_pair(w6, w7);
}

Q4_DEV void q4k_exl3_decode_4tiles_i8_u4(const q4_item & it, uint4 r0, int l32, int prev_in_sg, int8_t * sh_w,
                                         int col_off, int k_tile, int stride_b) {
    const int      col0 = col_off + ((l32 >> 3) << 4) + (l32 & 7);
    const uint32_t prev = q4_shfl_u32(it, r0.w, prev_in_sg);
    uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
    q4k_exl3_ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t p00 = q4k_exl3_mul1_i8_pair(w0, w1);
    const uint32_t p04 = q4k_exl3_mul1_i8_pair(w2, w3);
    const uint32_t q00 = q4k_exl3_mul1_i8_pair(w4, w5);
    const uint32_t q04 = q4k_exl3_mul1_i8_pair(w6, w7);
    q4k_exl3_ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t a0 = p00 | (q4k_exl3_mul1_i8_pair(w0, w1) << 16);
    const uint32_t a2 = p04 | (q4k_exl3_mul1_i8_pair(w2, w3) << 16);
    const uint32_t b0 = q00 | (q4k_exl3_mul1_i8_pair(w4, w5) << 16);
    const uint32_t b2 = q04 | (q4k_exl3_mul1_i8_pair(w6, w7) << 16);
    q4k_exl3_ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t p20 = q4k_exl3_mul1_i8_pair(w0, w1);
    const uint32_t p24 = q4k_exl3_mul1_i8_pair(w2, w3);
    const uint32_t q20 = q4k_exl3_mul1_i8_pair(w4, w5);
    const uint32_t q24 = q4k_exl3_mul1_i8_pair(w6, w7);
    q4k_exl3_ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t a1 = p20 | (q4k_exl3_mul1_i8_pair(w0, w1) << 16);
    const uint32_t a3 = p24 | (q4k_exl3_mul1_i8_pair(w2, w3) << 16);
    const uint32_t b1 = q20 | (q4k_exl3_mul1_i8_pair(w4, w5) << 16);
    const uint32_t b3 = q24 | (q4k_exl3_mul1_i8_pair(w6, w7) << 16);
    *reinterpret_cast<uint4 *>(sh_w + (size_t) col0 * (size_t) stride_b + (size_t) k_tile)       = make_uint4(a0, a1, a2, a3);
    *reinterpret_cast<uint4 *>(sh_w + (size_t) (col0 + 8) * (size_t) stride_b + (size_t) k_tile) = make_uint4(b0, b1, b2, b3);
}

template <int K>
Q4_DEV void q4k_exl3_decode_4tiles_i8(const q4_item & it, const uint32_t * bp, int l32, int prev_in_sg, int8_t * sh_w,
                                      int col_off, int k_tile, int stride_b) {
    const int col0 = col_off + ((l32 >> 3) << 4) + (l32 & 7);
    uint32_t  w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (K == 4) {
        const uint4 r0 = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp) + l32);
        q4k_exl3_decode_4tiles_i8_u4(it, r0, l32, prev_in_sg, sh_w, col_off, k_tile, stride_b);
    } else if constexpr (K == 1) {
        const uint32_t r0   = q4_ldcs_u32(bp + l32);
        const uint32_t prev = q4_shfl_u32(it, r0, prev_in_sg);
        q4k_exl3_ext8_k1<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k1<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k1<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k1<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
    } else if constexpr (K == 2) {
        const uint2    r0   = q4_ldcs_u2(reinterpret_cast<const uint2 *>(bp) + l32);
        const uint32_t prev = q4_shfl_u32(it, r0.y, prev_in_sg);
        q4k_exl3_ext8_k2<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k2<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k2<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k2<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
    } else if constexpr (K == 3) {
        const uint32_t * p    = bp + 3 * l32;
        const uint32_t   a0   = q4_ldcs_u32(p);
        const uint32_t   b0   = q4_ldcs_u32(p + 1);
        const uint32_t   c0   = q4_ldcs_u32(p + 2);
        const uint32_t   prev = q4_shfl_u32(it, c0, prev_in_sg);
        q4k_exl3_ext8_k3<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k3<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k3<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k3<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
    } else if constexpr (K == 8) {
        const uint4 *  bp4  = reinterpret_cast<const uint4 *>(bp) + 2 * l32;
        const uint4    a0   = q4_ldcs_u4(bp4);
        const uint4    b0   = q4_ldcs_u4(bp4 + 1);
        const uint32_t prev = q4_shfl_u32(it, b0.w, prev_in_sg);
        q4k_exl3_ext8_k8(prev, a0.x, a0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k8(a0.y, a0.z, a0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k8(a0.w, b0.x, b0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_k8(b0.y, b0.z, b0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
    } else {
        uint32_t         cur[K + 1];
        const uint32_t * p = bp + K * l32;
        Q4_UNROLL
        for (int j = 0; j < K; ++j) {
            cur[j + 1] = q4_ldcs_u32(p + j);
        }
        cur[0] = q4_shfl_u32(it, cur[K], prev_in_sg);
        q4k_exl3_ext8_generic<K, 0>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_generic<K, 1>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_generic<K, 2>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
        q4k_exl3_ext8_generic<K, 3>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_exl3_store_run_i8<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile, stride_b);
    }
}

template <int NT, int K>
Q4_DEV void q4k_exl3_dequant_i8(const q4_item & it, unsigned char * lds, const q4a_exl3_dqi8 & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_exl3_dequant_i8: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_exl3_dequant_i8: K = 1..8");
    const int        tid        = it.tid();
    const int        w32        = tid >> 5;
    const int        l32        = tid & 31;
    const int        wk         = w32 & 3;
    const int        wn         = w32 >> 2;
    const int        prev_in_sg = (l32 & ~7) | ((l32 + 7) & 7);
    const int        local_blk  = it.bx();
    const int        blk        = (a.row0 >> 7) + local_blk;
    const int        k0         = it.by() << 6;
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_out >> 4) * (size_t) TWORDS;
    const size_t     w_col_off  = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    const uint32_t * B32        = reinterpret_cast<const uint32_t *>(a.data);
    unsigned char *  p          = lds;
    int8_t *         sh_w       = q4k_exl3_lds_take32<int8_t>(p, (size_t) 128u * (size_t) q4k_exl3_dqi8_stride);

    const int        kr = (k0 >> 4) + wk;
    const uint32_t * bp = B32 + (size_t) kr * row_stride + w_col_off;
    q4k_exl3_decode_4tiles_i8<K>(it, bp, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_dqi8_stride);
    q4_sync(it);

    Q4_UNROLL
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * NT;
        const int r   = idx >> 2;
        const int c   = (idx & 3) << 4;
        *reinterpret_cast<uint4 *>(a.wi8 + (size_t) (local_blk * 128 + r) * (size_t) a.n_in + (size_t) (k0 + c)) =
            *reinterpret_cast<const uint4 *>(sh_w + (size_t) r * (size_t) q4k_exl3_dqi8_stride + (size_t) c);
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT>
Q4_DEV void q4k_exl3_igemm_ampere(const q4_item & it, unsigned char * lds, const q4a_exl3_ig & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 256, "q4k_exl3_igemm_ampere: NT = 256");
    constexpr int BM     = 128;
    constexpr int BN     = 128;
    constexpr int BK     = 64;
    constexpr int PANEL  = BK * (BN + BM);
    constexpr int STAGES = 2;
    constexpr int MT     = 4;
    constexpr int MR     = 4;

    const int tid       = it.tid();
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int rt        = (warp >> 2) * 64;
    const int rr        = (warp & 3) * 32;
    const int local_blk = it.bx();
    const int r0_loc    = local_blk * BM;
    const int r0_glob   = a.row0 + r0_loc;
    const int t0        = it.by() * BN;

    unsigned char * p_al = lds;
    int8_t *        sm0  = q4k_exl3_lds_take32<int8_t>(p_al, (size_t) (STAGES * PANEL));

    auto panel_idx = [](int row, int col) -> int { return row * BK + (col ^ ((row & 3) << 4)); };

    auto stage = [&](int step, int k) {
        int8_t *  x_sm = sm0 + (step & 1) * PANEL;
        int8_t *  w_sm = x_sm + BN * BK;
        const int c    = (tid & 3) << 4;
        const int r_th = tid >> 2;
        Q4_UNROLL
        for (int u = 0; u < 2; ++u) {
            const int row = r_th + u * 64;
            const int dst = panel_idx(row, c);
            const int tg  = t0 + row;
            if (tg < a.T) {
                const unsigned sd = (unsigned) __cvta_generic_to_shared(x_sm + dst);
                const void *   gs = a.xi8 + (size_t) tg * (size_t) a.n_in + (size_t) (k + c);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(gs) : "memory");
            } else {
                *reinterpret_cast<uint4 *>(x_sm + dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            {
                const unsigned sd = (unsigned) __cvta_generic_to_shared(w_sm + dst);
                const void *   gs = a.wi8 + (size_t) (r0_loc + row) * (size_t) a.n_in + (size_t) (k + c);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(gs) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int32_t acc[MT][MR][4];
    Q4_UNROLL
    for (int i = 0; i < MT; ++i) {
        Q4_UNROLL
        for (int j = 0; j < MR; ++j) {
            acc[i][j][0] = 0;
            acc[i][j][1] = 0;
            acc[i][j][2] = 0;
            acc[i][j][3] = 0;
        }
    }

    stage(0, 0);
    for (int k = 0, step = 0; k < a.n_in; k += BK, ++step) {
        const bool has_next = (k + BK) < a.n_in;
        if (has_next) {
            stage(step + 1, k + BK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        q4_sync(it);

        const int8_t * x_sm = sm0 + (step & 1) * PANEL;
        const int8_t * w_sm = x_sm + BN * BK;
        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 32) {
            uint32_t b0[MR], b1[MR];
            Q4_UNROLL
            for (int j = 0; j < MR; ++j) {
                const int      idx = panel_idx(rr + j * 8 + (lane & 7), ks + ((lane >> 3) & 1) * 16);
                const unsigned sp  = (unsigned) __cvta_generic_to_shared(w_sm + idx);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0[j]), "=r"(b1[j])
                             : "r"(sp));
            }
            Q4_UNROLL
            for (int i = 0; i < MT; ++i) {
                const int      idx = panel_idx(rt + i * 16 + (lane & 15), ks + (lane >> 4) * 16);
                const unsigned sp  = (unsigned) __cvta_generic_to_shared(x_sm + idx);
                uint32_t       a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(sp));
                Q4_UNROLL
                for (int j = 0; j < MR; ++j) {
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};"
                        : "+r"(acc[i][j][0]), "+r"(acc[i][j][1]), "+r"(acc[i][j][2]), "+r"(acc[i][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
                }
            }
        }
        q4_sync(it);
    }

    float *      sh_c    = reinterpret_cast<float *>(sm0);
    const int    base    = r0_glob + (lane << 2);
    const uint2  sv      = *reinterpret_cast<const uint2 *>(a.svh + base);
    const float2 s0      = q4_f16x2_to_f32x2(sv.x);
    const float2 s1      = q4_f16x2_to_f32x2(sv.y);
    const float  w_scale = 4.0f * q4k_exl3_k_inv();
    const float  r_bias  = q4k_exl3_k_resid() - 0.5f * q4k_exl3_k_inv();
    const int    w_h     = warp >> 2;
    const int    tr0     = lane >> 2;
    const int    rc0     = (lane & 3) << 1;

    for (int half = 0; half < 2; ++half) {
        if (half > 0) {
            q4_sync(it);
        }
        if (w_h == half) {
            Q4_UNROLL
            for (int i = 0; i < MT; ++i) {
                const int   r_a   = i * 16 + tr0;
                const int   r_b   = r_a + 8;
                const int   ta    = t0 + half * 64 + r_a;
                const int   tb    = t0 + half * 64 + r_b;
                const float sca   = ta < a.T ? (a.xsc[ta] * w_scale) : 0.0f;
                const float bia   = ta < a.T ? (a.xsum[ta] * r_bias) : 0.0f;
                const float scb   = tb < a.T ? (a.xsc[tb] * w_scale) : 0.0f;
                const float bib   = tb < a.T ? (a.xsum[tb] * r_bias) : 0.0f;
                Q4_UNROLL
                for (int j = 0; j < MR; ++j) {
                    const int c = rr + j * 8 + rc0;
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_a * 128u + (size_t) c) =
                        make_float2(q4_fma((float) acc[i][j][0], sca, bia), q4_fma((float) acc[i][j][1], sca, bia));
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_b * 128u + (size_t) c) =
                        make_float2(q4_fma((float) acc[i][j][2], scb, bib), q4_fma((float) acc[i][j][3], scb, bib));
                }
            }
        }
        q4_sync(it);
        for (int ml = warp; ml < 64; ml += 8) {
            const int t = t0 + half * 64 + ml;
            if (t < a.T) {
                float4 v = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (lane << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, lane, nullptr);
                v.x *= s0.x;
                v.y *= s0.y;
                v.z *= s1.x;
                v.w *= s1.y;
                *reinterpret_cast<float4 *>(a.y + (size_t) t * (size_t) a.ldy + (size_t) base) = v;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
#endif
