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
