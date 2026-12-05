// Project Maya - qwen4moe
//
// gpu/q4k_fitq.h - FITQ matrices on the GPU (q4_fitq.h, docs/qwen4moe/FITQ.md): W x = R_out^-1(W~ . R_in(x)) with W~
// decoded from its trellis tiles (or plain8 bytes) on the fly. One body for CUDA, HIP and the emulation (q4_gpu.h).
// Specification: the FITQ format, snapshot 1.0 (Morrowmake, FORMAT.md 5-7; its reference decoder Apache-2.0); the
// kernels are written for this engine.
//
//   q4k_fitq_in<NT = 256>(it, lds, q4a_fitq_in)   xh[t] = had_b(sigma . x[ct][perm]) for each segment of max(b, 256)
//                                                  inputs: grid (segments, T); 4 * max(b, 256) bytes of group memory
//   q4k_fitq_mm<NT = 256, CODE>(it, lds, ...)     the raw sums of 128 stored rows for T <= 8 columns, one slice of the
//                                                  inputs (grid (view rows / 128, ks)); ks == 1 finishes them
//   q4k_fitq_out<NT = 128>(it, lds, ...)          the slices' sums added in slice order, then finished
//
// The product: 16 groups of 16 lanes; group g takes band g % 8 (16 stored rows) of the work-group's 128 and every
// second tile down the inputs (g / 8 the first). Lane L owns row L of the band: per tile it decodes the four steps of
// its row (steps 4L .. 4L + 3: columns 0 .. 15, FORMAT.md 6.1) and adds their (q - centre) x products, column by
// column, for each column of x. The work-group adds the two halves (first, then second). Finishing: the row scale
// (unit * s_row; plain8: s_row), the output Hadamard over each block of rot_out rows, the stored row's sign, and the
// GEMV's epilogue (q4k_mm_store) at the view row. The arithmetic order is fixed (any lane width gives the same bits).
#pragma once

#include "q4k_gemv.h"

constexpr int q4k_fitq_in_nt  = 256;
constexpr int q4k_fitq_mm_nt  = 256;
constexpr int q4k_fitq_out_nt = 128;
constexpr int q4k_fitq_tmax   = 8;    // columns of one product launch
constexpr int q4k_fitq_kc     = 512;  // inputs of xh staged in group memory at a time

struct q4a_fitq_in {
    const float *    x     = nullptr;
    int32_t          ldx   = 0;
    const int32_t *  cols  = nullptr;  // column t reads x row cols[t] (else t)
    const int32_t *  perm  = nullptr;  // stored input i reads x[in_perm[i]] (else i)
    const uint32_t * signs = nullptr;  // [K / 32] (rot_in > 1)
    float *          xh    = nullptr;  // [T][K]
    int32_t          K     = 0;
    int32_t          rot   = 1;
    int32_t          T     = 0;
};

// the product's arguments: the GEMV's (w, y, epilogue, column gather: T <= 8), the slice's record, the transformed
// input and the split of the inputs over grid y (ks slices of whole tiles; ks > 1: each slice's sums go to part)
struct q4a_fitq_mm {
    q4a_mm           mm;
    const uint8_t *  span      = nullptr;  // the record's parts (device)
    uint32_t         off_s_row = 0, off_out_signs = 0, off_payload = 0;
    float            unit      = 0.0f;
    int32_t          K         = 0;
    int32_t          rot_out   = 1;
    const int32_t *  rows_map  = nullptr;  // view block -> stored block of 128 rows (else in order)
    const float *    xh        = nullptr;  // [T][K]
    int32_t          ks        = 1;
    float *          part      = nullptr;  // ks > 1: [ks][T][view rows]
};

// ---- the code types (FORMAT.md 6.1 - 6.3), one compile-time description each ------------------------------------
template <int CODE> struct q4k_fitq_code;
// monolithic SyAv codes: kS bits a step, L = 32
template <> struct q4k_fitq_code<0> { static constexpr int kS = 8,  W = 16, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0, c256 = 32347; };
template <> struct q4k_fitq_code<1> { static constexpr int kS = 10, W = 20, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0, c256 = 32347; };
template <> struct q4k_fitq_code<2> { static constexpr int kS = 12, W = 24, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0, c256 = 32347; };
// split-trellis codes: kSc coarse bits a step, f fine bits a weight
template <> struct q4k_fitq_code<3> { static constexpr int kS = 14, W = 28, L = 24, kSc = 6, f = 2, q2 = 1, sc = 1, dl = 4, c256 = 5376; };
template <> struct q4k_fitq_code<4> { static constexpr int kS = 16, W = 32, L = 32, kSc = 8, f = 2, q2 = 0, sc = 1, dl = 4, c256 = 7296; };
template <> struct q4k_fitq_code<5> { static constexpr int kS = 20, W = 40, L = 32, kSc = 8, f = 3, q2 = 0, sc = 4, dl = 7, c256 = 29312; };
template <> struct q4k_fitq_code<6> { static constexpr int kS = 24, W = 48, L = 32, kSc = 8, f = 4, q2 = 0, sc = 4, dl = 3, c256 = 28800; };

// the L-bit window that ends before bit e of a circular stream of nw whole words (MSB first)
template <int L>
Q4_DEV uint32_t q4k_fitq_window(const uint32_t * w, int nw, int e) {
    const int B     = nw * 32;
    int       start = e - L;
    start           = start < 0 ? start + B : start;
    const int      wi = start >> 5, off = start & 31;
    const int      wj = wi + 1 < nw ? wi + 1 : 0;
    const uint64_t v  = ((uint64_t) w[wi] << 32) | (uint64_t) w[wj];
    const uint64_t m  = L == 32 ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
    return (uint32_t) ((v >> (64 - off - L)) & m);
}

// the value word of step t of a 256-value tile w (four q bytes, byte v = the step's column 4 (t mod 4) + v)
template <int CODE>
Q4_DEV uint32_t q4k_fitq_step(const uint32_t * w, int t) {
    using C = q4k_fitq_code<CODE>;
    if (C::kSc == 0) {
        constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        const uint32_t     r1   = q4k_fitq_window<C::L>(w, C::W, (t + 1) * C::kS) * K[t & 3];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
    constexpr int      Wc    = (64 * C::kSc + 31) / 32;
    constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t     x     = q4k_fitq_window<C::L>(w, Wc, (t + 1) * C::kSc);
    const uint32_t     A     = x * K0[t & 3];
    uint32_t           cv    = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (!C::q2) {
        cv += (x * K1[t & 3]) & 0x0F0F0F0Fu;
    }
    const uint32_t * wf = w + Wc;
    uint32_t         fv;
    if (C::f == 2) {
        fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    } else if (C::f == 4) {
        const uint32_t u = wf[t >> 1];
        fv               = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    } else {
        const int      g = t >> 3, s = t & 7;
        const uint32_t u0 = wf[3 * g], u1 = wf[3 * g + 1], u2 = wf[3 * g + 2];
        fv = s == 0 ? (u0 & 0x07070707u)
           : s == 1 ? ((u0 >> 3) & 0x07070707u)
           : s == 2 ? (u1 & 0x07070707u)
           : s == 3 ? ((u1 >> 3) & 0x07070707u)
           : s == 4 ? (u2 & 0x07070707u)
           : s == 5 ? ((u2 >> 3) & 0x07070707u)
           : s == 6 ? (((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u))
                    : (((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u));
    }
    return (uint32_t) C::sc * cv + (uint32_t) C::dl * fv;
}

template <int NT>
Q4_DEV void q4k_fitq_in(const q4_item & it, unsigned char * lds, const q4a_fitq_in & a) {
    float *     s   = reinterpret_cast<float *>(lds);
    const int   seg = a.rot > 256 ? a.rot : 256;
    const int   tid = it.tid();
    const int   k0  = it.bx() * seg;
    const int   t   = it.by();
    const int   ct  = a.cols != nullptr ? a.cols[t] : t;
    const float * xr = a.x + (int64_t) ct * a.ldx;
    for (int i = tid; i < seg; i += NT) {
        const int k = k0 + i;
        float     v = 0.0f;
        if (k < a.K) {
            v = xr[a.perm != nullptr ? a.perm[k] : k];
            if (a.signs != nullptr && ((a.signs[k >> 5] >> (k & 31)) & 1u)) {
                v = -v;
            }
        }
        s[i] = v;
    }
    q4_sync(it);
    if (a.rot > 1) {
        for (int h = 1; h < a.rot; h <<= 1) {
            for (int p = tid; p < seg / 2; p += NT) {
                const int   i = (p / h) * 2 * h + p % h;
                const float u = s[i], v = s[i + h];
                s[i]     = u + v;
                s[i + h] = u - v;
            }
            q4_sync(it);
        }
    }
    const float scale = a.rot > 1 ? 1.0f / sqrtf((float) a.rot) : 1.0f;
    for (int i = tid; i < seg; i += NT) {
        const int k = k0 + i;
        if (k < a.K) {
            a.xh[(int64_t) t * a.K + k] = s[i] * scale;
        }
    }
}

// group memory of q4k_fitq_mm: xh staging [tmax][kc], the two halves' sums [2][tmax][128]
constexpr size_t q4k_fitq_mm_lds_bytes() {
    return sizeof(float) * ((size_t) q4k_fitq_tmax * q4k_fitq_kc + 2u * q4k_fitq_tmax * 128u);
}

// the stored block of view block ob
Q4_DEV int q4k_fitq_sblock(const q4a_fitq_mm & a, int ob) { return a.rows_map != nullptr ? a.rows_map[ob] : ob; }

// finishing 128 raw sums ys[t][128] (group memory) of view block ob: threads 0 .. 127 own a row
Q4_DEV void q4k_fitq_finish(const q4_item & it, const q4a_fitq_mm & ar, float * ys, int ob, bool packed) {
    const q4a_mm &   a   = ar.mm;
    const int        tid = it.tid();
    const int        T   = a.T;
    const int        sb  = q4k_fitq_sblock(ar, ob);
    const int        sr  = sb * 128 + tid;  // the stored row
    const uint16_t * srw = reinterpret_cast<const uint16_t *>(ar.span + ar.off_s_row);
    if (tid < 128) {
        const float sc = packed ? ar.unit * q4_f16_to_f32(srw[sr]) : q4_f16_to_f32(srw[sr]);
        for (int t = 0; t < T; ++t) {
            ys[t * 128 + tid] *= sc;
        }
    }
    q4_sync(it);
    if (ar.rot_out > 1) {
        for (int h = 1; h < ar.rot_out; h <<= 1) {
            if (tid < 128 && (tid & h) == 0 && (tid % ar.rot_out) + h < ar.rot_out) {
                for (int t = 0; t < T; ++t) {
                    const float u = ys[t * 128 + tid], v = ys[t * 128 + tid + h];
                    ys[t * 128 + tid]     = u + v;
                    ys[t * 128 + tid + h] = u - v;
                }
            }
            q4_sync(it);
        }
    }
    if (tid < 128) {
        const float      inv = ar.rot_out > 1 ? 1.0f / sqrtf((float) ar.rot_out) : 1.0f;
        const uint32_t * osg = ar.rot_out > 1 ? reinterpret_cast<const uint32_t *>(ar.span + ar.off_out_signs) : nullptr;
        const bool       neg = osg != nullptr && ((osg[sr >> 5] >> (sr & 31)) & 1u);
        for (int t = 0; t < T; ++t) {
            float v = ys[t * 128 + tid] * inv;
            q4k_mm_store<q4::T_F32>(a, ob * 128 + tid, t, neg ? -v : v);
        }
    }
}

template <int NT, int CODE>
Q4_DEV void q4k_fitq_mm(const q4_item & it, unsigned char * lds, const q4a_fitq_mm & ar) {
    const q4a_mm & a = ar.mm;
    static_assert(NT == 256, "q4k_fitq_mm: 16 groups of 16 lanes");
    float *        xs   = reinterpret_cast<float *>(lds);        // [tmax][kc]
    float *        part = xs + q4k_fitq_tmax * q4k_fitq_kc;      // [2][tmax][128]
    const int      tid  = it.tid();
    const int      g    = tid >> 4;    // group 0 .. 15
    const int      L    = tid & 15;    // lane: the row of the band
    const int      band = g & 7;
    const int      half = g >> 3;
    const int      T    = a.T;
    const int      K    = ar.K;
    const int      ob   = it.bx();
    const int      sb   = q4k_fitq_sblock(ar, ob);
    const int      srow = sb * 128 + band * 16 + L;  // the lane's stored row
    const int      kt   = K / 16;
    float          acc[q4k_fitq_tmax];
    Q4_UNROLL
    for (int t = 0; t < q4k_fitq_tmax; ++t) {
        acc[t] = 0.0f;
    }
    const int tps = (kt + ar.ks - 1) / ar.ks;  // tiles a slice
    const int kb0 = it.by() * tps;
    const int kb1 = kb0 + tps < kt ? kb0 + tps : kt;
    for (int k0 = kb0 * 16; k0 < kb1 * 16; k0 += q4k_fitq_kc) {
        const int kn = (kb1 * 16 - k0) < q4k_fitq_kc ? (kb1 * 16 - k0) : q4k_fitq_kc;
        q4_sync(it);
        for (int j = tid; j < T * q4k_fitq_kc; j += NT) {
            const int t = j / q4k_fitq_kc, i = j % q4k_fitq_kc;
            xs[j]       = i < kn ? ar.xh[(int64_t) t * K + k0 + i] : 0.0f;
        }
        q4_sync(it);
        for (int kb = k0 / 16 + half; kb < (k0 + kn) / 16; kb += 2) {
            const int xr = kb * 16 - k0;  // the tile's first input in xs
            float     v[16];
            if (CODE < 0) {  // plain8: the row's 16 bytes, u - 128
                const uint8_t * u = ar.span + ar.off_payload + (uint64_t) srow * (uint64_t) K + (uint64_t) kb * 16;
                Q4_UNROLL
                for (int c = 0; c < 16; ++c) {
                    v[c] = (float) ((int) u[c] - 128);
                }
            } else {
                constexpr int    CI = CODE < 0 ? 0 : CODE;
                using C            = q4k_fitq_code<CI>;
                const float      cf = (float) C::c256 / 256.0f;
                const uint32_t * w  = reinterpret_cast<const uint32_t *>(ar.span + ar.off_payload) +
                                     ((uint64_t) (srow >> 4) * (uint64_t) kt + (uint64_t) kb) * C::W;
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint32_t r = q4k_fitq_step<CI>(w, 4 * L + k);
                    Q4_UNROLL
                    for (int b = 0; b < 4; ++b) {
                        v[4 * k + b] = (float) ((r >> (8 * b)) & 255u) - cf;
                    }
                }
            }
            Q4_UNROLL
            for (int t = 0; t < q4k_fitq_tmax; ++t) {
                if (t < T) {
                    const float * x = xs + t * q4k_fitq_kc + xr;
                    float         s = acc[t];
                    Q4_UNROLL
                    for (int c = 0; c < 16; ++c) {
                        s = fmaf(v[c], x[c], s);
                    }
                    acc[t] = s;
                }
            }
        }
    }
    q4_sync(it);
    Q4_UNROLL
    for (int t = 0; t < q4k_fitq_tmax; ++t) {
        if (t < T) {
            part[(half * q4k_fitq_tmax + t) * 128 + band * 16 + L] = acc[t];
        }
    }
    q4_sync(it);
    float * ys = part;  // [tmax][128]: half 0's place
    if (tid < 128) {
        for (int t = 0; t < T; ++t) {
            ys[t * 128 + tid] = part[t * 128 + tid] + part[(q4k_fitq_tmax + t) * 128 + tid];
        }
    }
    q4_sync(it);
    if (ar.ks == 1) {
        q4k_fitq_finish(it, ar, ys, ob, CODE >= 0);
    } else if (tid < 128) {
        for (int t = 0; t < T; ++t) {
            ar.part[((int64_t) it.by() * T + t) * a.w.n_out + ob * 128 + tid] = ys[t * 128 + tid];
        }
    }
}

// the slices' sums added in slice order, then finished: one work-group of 128 threads per view block, all T columns
template <int NT>
Q4_DEV void q4k_fitq_out(const q4_item & it, unsigned char * lds, const q4a_fitq_mm & ar, bool packed) {
    float *   ys  = reinterpret_cast<float *>(lds);  // [T][128]
    const int tid = it.tid();
    const int ob  = it.bx();
    const int T   = ar.mm.T;
    if (tid < 128) {
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            for (int k = 0; k < ar.ks; ++k) {
                s += ar.part[((int64_t) k * T + t) * ar.mm.w.n_out + ob * 128 + tid];
            }
            ys[t * 128 + tid] = s;
        }
    }
    q4_sync(it);
    q4k_fitq_finish(it, ar, ys, ob, packed);
}
