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

#if defined(Q4_GPU_CUDA) && defined(__CUDACC__)
#    include <mma.h>  // nvcuda::wmma for the prompt GEMM's tensor-core body (sm_70 and later)
#endif

constexpr int q4k_fitq_in_nt  = 256;
constexpr int q4k_fitq_mm_nt  = 256;
constexpr int q4k_fitq_out_nt = 128;
constexpr int q4k_fitq_tmax   = 8;    // columns of one product launch
constexpr int q4k_fitq_kc     = 256;  // inputs of xh (and tiles of the payload) staged in group memory at a time

struct q4a_fitq_in {
    const float *    x     = nullptr;
    int32_t          ldx   = 0;
    const int32_t *  cols  = nullptr;  // column t reads x row cols[t] (else t)
    const int32_t *  perm  = nullptr;  // stored input i reads x[in_perm[i]] (else i)
    const uint32_t * signs = nullptr;  // [K / 32] (rot_in > 1)
    const int32_t *  col_sign = nullptr;  // grouped: column t takes sign vector col_sign[t] (signs + that * words)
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

// the integer the GEMMs take off q before F16 staging (q - ci is exact, and its products stay near the signal's size);
// the centre's fraction (c - ci) comes off once a column with the column's sum
Q4_DEV float q4k_fitq_ci(int code) {
    return code < 0 ? 128.0f : code <= 2 ? 126.0f : code == 3 ? 21.0f : code == 4 ? 28.0f : code == 5 ? 114.0f : 112.0f;
}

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
            const uint32_t * sg = a.signs == nullptr ? nullptr
                                : a.col_sign == nullptr ? a.signs
                                                        : a.signs + (int64_t) a.col_sign[t] * ((a.K + 31) / 32);
            if (sg != nullptr && ((sg[k >> 5] >> (k & 31)) & 1u)) {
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

// group memory of q4k_fitq_mm: xh staging [tmax][kc], then one region that holds the payload of the work-group's 8
// bands for kc inputs while the product runs - packed: [8][kc / 16][W] words (W: the code's words a tile); plain8:
// the 128 rows' kc bytes each, rows q4k_fitq_p8_row bytes apart - and the two halves' sums [2][tmax][128] after it
constexpr int q4k_fitq_p8_row = q4k_fitq_kc + 16;  // a staged plain8 row (16 bytes more: the lanes' banks differ)

constexpr size_t q4k_fitq_mm_stage_bytes(int W) {  // W < 0: plain8
    return W < 0 ? (size_t) 128 * q4k_fitq_p8_row : sizeof(uint32_t) * 8u * (size_t) (q4k_fitq_kc / 16) * (size_t) W;
}

constexpr size_t q4k_fitq_mm_lds_bytes(int W) {
    return sizeof(float) * (size_t) q4k_fitq_tmax * q4k_fitq_kc +
           (q4k_fitq_mm_stage_bytes(W) > sizeof(float) * 2u * q4k_fitq_tmax * 128u
                ? q4k_fitq_mm_stage_bytes(W)
                : sizeof(float) * 2u * q4k_fitq_tmax * 128u);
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
    float *        part = xs + q4k_fitq_tmax * q4k_fitq_kc;      // [2][tmax][128] (after the product)
    uint32_t *     ps   = reinterpret_cast<uint32_t *>(part);    // the staged payload (during it)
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
        if (CODE < 0) {  // plain8: the 128 rows' bytes of these inputs, read with consecutive words (one run a row)
            const int        wpr = kn / 4;  // words a row
            const uint32_t * pay = reinterpret_cast<const uint32_t *>(ar.span + ar.off_payload);
            for (int j = tid; j < 128 * wpr; j += NT) {
                const int r = j / wpr, i = j % wpr;
                ps[r * (q4k_fitq_p8_row / 4) + i] =
                    pay[((uint64_t) (sb * 128 + r) * (uint64_t) K + (uint64_t) k0) / 4u + (uint64_t) i];
            }
        } else {  // the 8 bands' tiles of these inputs, read with consecutive words (one run a band)
            constexpr int    CI    = CODE < 0 ? 0 : CODE;
            constexpr int    W     = q4k_fitq_code<CI>::W;
            const int        words = (kn / 16) * W;
            const uint32_t * pay   = reinterpret_cast<const uint32_t *>(ar.span + ar.off_payload);
            for (int j = tid; j < 8 * words; j += NT) {
                const int b = j / words, i = j % words;
                ps[b * (q4k_fitq_kc / 16) * W + i] =
                    pay[((uint64_t) (sb * 8 + b) * (uint64_t) kt + (uint64_t) (k0 / 16)) * (uint64_t) W + (uint64_t) i];
            }
        }
        q4_sync(it);
        for (int kb = k0 / 16 + half; kb < (k0 + kn) / 16; kb += 2) {
            const int xr = kb * 16 - k0;  // the tile's first input in xs
            float     v[16];
            if (CODE < 0) {  // plain8: the row's 16 bytes, u - 128
                const uint32_t * u = ps + ((band * 16 + L) * q4k_fitq_p8_row + (kb - k0 / 16) * 16) / 4;
                (void) srow;
                Q4_UNROLL
                for (int w4 = 0; w4 < 4; ++w4) {
                    const uint32_t q = u[w4];  // bytes 4 w4 .. 4 w4 + 3 (little-endian)
                    Q4_UNROLL
                    for (int b = 0; b < 4; ++b) {
                        v[4 * w4 + b] = (float) ((int) ((q >> (8 * b)) & 255u) - 128);
                    }
                }
            } else {
                constexpr int    CI = CODE < 0 ? 0 : CODE;
                using C            = q4k_fitq_code<CI>;
                const float      cf = (float) C::c256 / 256.0f;
                const uint32_t * w  = ps + (band * (q4k_fitq_kc / 16) + (kb - k0 / 16)) * C::W;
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

// ================================================================================================================
// The prompt GEMM (T > 8 columns): xh's column sums and scales, the product on the matrix units, the finish.
//
//   q4k_fitq_colstat<NT = 256>   grid (T): cstat[t] = sum_k xh[t][k], cstat[T + t] = 2^-e, the power of two that
//                                brings the column's largest |value| to 2^14 or below (its F16 staging cannot overflow)
//   q4k_fitq_gemm<NT = 256, CODE>  grid (view rows / 64, ceil(T / 64)): raw[t][view row] = sum_k (q - centre) xh[t][k]
//                                over 64 stored rows and 64 columns: the q bytes (exact in F16) and the scaled columns
//                                staged in F16, the 16 x 16 x 16 products in FP32 (WMMA on sm_70 and later, else an FP32
//                                body), the centre taken off once a column: sum q x - centre * sum x
//   q4k_fitq_gemm_out<NT = 128>  grid (view rows / 128, ceil(T / 8)): the finish of 8 columns of raw (q4k_fitq_finish)
constexpr int q4k_fitq_gemm_rk     = 64;                        // values of K a round: 4 tiles
constexpr int q4k_fitq_gemm_stride = q4k_fitq_gemm_rk + 8;      // the staged rows' stride (halves)

struct q4a_fitq_gemm {
    q4a_fitq_mm m;                 // the record, the epilogue (m.mm), rows_map; m.xh = [T][K]
    const float * cstat = nullptr; // [2][T]: column sums, then the columns' scales
    float *       raw   = nullptr; // [T][view rows]
};

template <int NT>
Q4_DEV void q4k_fitq_colstat(const q4_item & it, unsigned char * lds, const float * xh, int K, int T, float * cstat) {
    float *   red = reinterpret_cast<float *>(lds);  // [2][NT]
    const int tid = it.tid();
    const int t   = it.bx();
    float     s = 0.0f, m = 0.0f;
    for (int k = tid; k < K; k += NT) {
        const float v = xh[(int64_t) t * K + k];
        s += v;
        m = fmaxf(m, fabsf(v));
    }
    red[tid]      = s;
    red[NT + tid] = m;
    q4_sync(it);
    for (int h = NT / 2; h > 0; h >>= 1) {
        if (tid < h) {
            red[tid] += red[tid + h];
            red[NT + tid] = fmaxf(red[NT + tid], red[NT + tid + h]);
        }
        q4_sync(it);
    }
    if (tid == 0) {
        float sc = 1.0f;
        float mx = red[NT];
        while (mx > 16384.0f) {
            mx *= 0.5f;
            sc *= 0.5f;
        }
        cstat[t]     = red[0];
        cstat[T + t] = sc;
    }
}

template <int NT, int CODE>
Q4_DEV void q4k_fitq_gemm(const q4_item & it, unsigned char * lds, const q4a_fitq_gemm & g) {
    const q4a_fitq_mm & ar = g.m;
    const int           T  = ar.mm.T;
    const int           K  = ar.K;
    const int           kt = K / 16;
    const int           tid = it.tid();
    const int           v0  = it.bx() * 64;                        // the tile's first view row
    const int           sr0 = q4k_fitq_sblock(ar, v0 / 128) * 128 + v0 % 128;  // its first stored row
    const int           c0  = it.by() * 64;                        // its first column
    unsigned char *     p   = lds;
    auto take = [&](size_t bytes) {
        uintptr_t a = ((uintptr_t) p + 31u) & ~(uintptr_t) 31u;
        p           = reinterpret_cast<unsigned char *>(a) + ((bytes + 31u) & ~(size_t) 31u);
        return reinterpret_cast<unsigned char *>(a);
    };
    uint16_t * ws = reinterpret_cast<uint16_t *>(take((size_t) 64 * q4k_fitq_gemm_stride * 2));  // 64 rows of q
    uint16_t * xs = reinterpret_cast<uint16_t *>(take((size_t) 64 * q4k_fitq_gemm_stride * 2));  // 64 scaled columns
    uint16_t * xl = reinterpret_cast<uint16_t *>(take((size_t) 64 * q4k_fitq_gemm_stride * 2));  // and what F16 left
    float *    cb = reinterpret_cast<float *>(take((size_t) 64 * 64 * 4));                      // the tile's sums
    uint32_t * pw = reinterpret_cast<uint32_t *>(take((size_t) 16 * 48 * 4));  // the round's 16 tiles' words
    constexpr int CI = CODE < 0 ? 0 : CODE;
    // this thread's staging: row (tid % 16) of FITQ tile (tid / 16) of the round's 4 x 4, and column tid / 4 of x
    const int tile = tid / 16, trow = tid % 16, tr = tile / 4, tc = tile % 4;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm   = nvcuda::wmma;
    const int wrp  = q4_warp_id(it);
    const int rt   = (wrp & 3) * 16;  // the warp's rows of the tile
    const int ct   = (wrp >> 2) * 32; // its two 16-column tiles
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.0f);
    wm::fill_fragment(acc[1], 0.0f);
#else
    float accs[16];  // the FP32 body: this thread's 16 sums (row tid / 4, columns (tid % 4) * 16 ..)
    for (int j = 0; j < 16; ++j) {
        accs[j] = 0.0f;
    }
#endif
    for (int k0 = 0; k0 < K; k0 += q4k_fitq_gemm_rk) {
        const int nk = K - k0 < q4k_fitq_gemm_rk ? K - k0 : q4k_fitq_gemm_rk;  // a multiple of 16
        if (CODE >= 0) {  // the round's tiles: a run of consecutive words for each of the 4 bands
            constexpr int    Wc  = q4k_fitq_code<CI>::W;
            const int        run = (nk / 16) * Wc;
            const uint32_t * pay = reinterpret_cast<const uint32_t *>(ar.span + ar.off_payload);
            for (int j = tid; j < 4 * run; j += NT) {
                const int b = j / run, i = j % run;
                pw[b * 4 * Wc + i] = pay[((uint64_t) (sr0 / 16 + b) * (uint64_t) kt + (uint64_t) (k0 / 16)) *
                                             (uint64_t) Wc + (uint64_t) i];
            }
            q4_sync(it);
        }
        // the weights: q of one row of one tile (16 values), exact in F16; tiles past K are zeroed
        {
            uint16_t * dst = ws + (size_t) (tr * 16 + trow) * q4k_fitq_gemm_stride + tc * 16;
            const int  kb  = k0 / 16 + tc;
            if (tc * 16 < nk) {
                const int srow = sr0 + tr * 16 + trow;
                if (CODE < 0) {
                    const uint8_t * u = ar.span + ar.off_payload + (uint64_t) srow * (uint64_t) K + (uint64_t) kb * 16;
                    Q4_UNROLL
                    for (int c = 0; c < 16; ++c) {
                        dst[c] = q4_f32_to_f16((float) u[c] - 128.0f);
                    }
                } else {
                    using C            = q4k_fitq_code<CI>;
                    const uint32_t * w = pw + (tr * 4 + tc) * C::W;
                    (void) srow;
                    (void) kb;
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t r = q4k_fitq_step<CI>(w, 4 * trow + k);
                        Q4_UNROLL
                        for (int b = 0; b < 4; ++b) {
                            dst[4 * k + b] = q4_f32_to_f16((float) ((r >> (8 * b)) & 255u) - q4k_fitq_ci(CODE));
                        }
                    }
                }
            } else {
                for (int c = 0; c < 16; ++c) {
                    dst[c] = 0;
                }
            }
        }
        // the activations: column tid / 4, values tid % 4, + 4, .. of the round, scaled
        {
            const int   c   = tid / 4;
            const int   t   = c0 + c;
            uint16_t *  dst = xs + (size_t) c * q4k_fitq_gemm_stride;
            uint16_t *  dsl = xl + (size_t) c * q4k_fitq_gemm_stride;
            const float sc  = t < T ? g.cstat[T + t] : 0.0f;
            for (int k = tid % 4; k < q4k_fitq_gemm_rk; k += 4) {
                const float    v = t < T && k < nk ? ar.xh[(int64_t) t * K + k0 + k] * sc : 0.0f;
                const uint16_t h = q4_f32_to_f16(v);
                dst[k]           = h;
                dsl[k]           = q4_f32_to_f16(v - q4_f16_to_f32(h));
            }
        }
        q4_sync(it);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        for (int k = 0; k < q4k_fitq_gemm_rk; k += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
            wm::load_matrix_sync(af, reinterpret_cast<const __half *>(ws + (size_t) rt * q4k_fitq_gemm_stride + k),
                                 q4k_fitq_gemm_stride);
            Q4_UNROLL
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                wm::load_matrix_sync(bf,
                                     reinterpret_cast<const __half *>(xl + (size_t) (ct + 16 * j) * q4k_fitq_gemm_stride + k),
                                     q4k_fitq_gemm_stride);
                wm::mma_sync(acc[j], af, bf, acc[j]);
                wm::load_matrix_sync(bf,
                                     reinterpret_cast<const __half *>(xs + (size_t) (ct + 16 * j) * q4k_fitq_gemm_stride + k),
                                     q4k_fitq_gemm_stride);
                wm::mma_sync(acc[j], af, bf, acc[j]);
            }
        }
#else
        {
            const int r = tid / 4, cq = (tid % 4) * 16;
            for (int j = 0; j < 16; ++j) {
                float s = accs[j];
                for (int k = 0; k < q4k_fitq_gemm_rk; ++k) {
                    const float wq = q4_f16_to_f32(ws[(size_t) r * q4k_fitq_gemm_stride + k]);
                    s = fmaf(wq, q4_f16_to_f32(xl[(size_t) (cq + j) * q4k_fitq_gemm_stride + k]), s);
                    s = fmaf(wq, q4_f16_to_f32(xs[(size_t) (cq + j) * q4k_fitq_gemm_stride + k]), s);
                }
                accs[j] = s;
            }
        }
#endif
        q4_sync(it);  // the next round overwrites the staging
    }
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    Q4_UNROLL
    for (int j = 0; j < 2; ++j) {
        wm::store_matrix_sync(cb + (size_t) rt * 64 + ct + 16 * j, acc[j], 64, wm::mem_row_major);
    }
#else
    {
        const int r = tid / 4, cq = (tid % 4) * 16;
        for (int j = 0; j < 16; ++j) {
            cb[r * 64 + cq + j] = accs[j];
        }
    }
#endif
    q4_sync(it);
    // raw = sum q x - centre * sum x: the columns' scales undone, the centre taken off
    const float cf = (CODE < 0 ? 128.0f : (float) q4k_fitq_code<CI>::c256 / 256.0f) - q4k_fitq_ci(CODE);
    for (int i = tid; i < 64 * 64; i += NT) {
        const int r = i / 64, c = i % 64, t = c0 + c;
        if (t < T) {
            const float v = cb[i] / g.cstat[T + t] - cf * g.cstat[t];
            g.raw[(int64_t) t * ar.mm.w.n_out + v0 + r] = v;
        }
    }
}

constexpr size_t q4k_fitq_gemm_lds_bytes() {
    return 32u * 6u + (size_t) 64 * q4k_fitq_gemm_stride * 2 * 3 + (size_t) 64 * 64 * 4 + (size_t) 16 * 48 * 4;
}

// the finish of 8 columns of the GEMM's raw sums: grid (view rows / 128, ceil(T / 8))
template <int NT>
Q4_DEV void q4k_fitq_gemm_out(const q4_item & it, unsigned char * lds, const q4a_fitq_gemm & g, bool packed) {
    float *   ys  = reinterpret_cast<float *>(lds);  // [8][128]
    const int tid = it.tid();
    const int ob  = it.bx();
    const int t0  = it.by() * q4k_fitq_tmax;
    const int T   = g.m.mm.T;
    const int tn  = T - t0 < q4k_fitq_tmax ? T - t0 : q4k_fitq_tmax;
    if (tid < 128) {
        for (int t = 0; t < tn; ++t) {
            ys[t * 128 + tid] = g.raw[(int64_t) (t0 + t) * g.m.mm.w.n_out + ob * 128 + tid];
        }
    }
    q4_sync(it);
    q4a_fitq_mm ar = g.m;  // the epilogue of these 8 columns: their gather / scatter and outputs
    ar.mm.T        = tn;
    if (ar.mm.cols != nullptr) {
        ar.mm.cols = ar.mm.cols + t0;
    } else {
        ar.mm.y = ar.mm.y + (int64_t) t0 * ar.mm.ldy;
        if (ar.mm.y2 != nullptr) {
            ar.mm.y2 = ar.mm.y2 + (int64_t) t0 * ar.mm.ldy2;
        }
    }
    if (ar.mm.col_scale != nullptr) {
        ar.mm.col_scale = ar.mm.col_scale + t0;
    }
    q4k_fitq_finish(it, ar, ys, ob, packed);
}

// ================================================================================================================
// The grouped product of a layer's routed experts (T > 8 columns in all; q4a_mm::tiles): one launch for every expert.
// Column position c (0 .. n_cols - 1) is column c of the launch: x row cols[c], output row cols[c], its expert
// col_expert[c]. Each expert's record is at experts[e]; its code and unit are the device arrays of the descriptor; the
// parts lie at the same offsets in every record (slice 0's).
//
//   q4k_fitq_in (above) with col_sign:  each column rotated with its expert's input signs (signs + e * words)
//   q4k_fitq_ggemm<NT = 256>            grid (view rows / 64, n_tiles): tile (expert, first column, columns <= 64)
//   q4k_fitq_gout<NT = 128>             grid (view rows / 128, ceil(n_cols / 8)): the finish with each column's expert

struct q4a_fitq_group {
    q4a_mm                  mm;         // the launch: w (3-D, experts), y, ldy, cols, tiles, n_tiles, col_expert, epilogue
    const uint8_t * const * experts = nullptr;
    const int32_t *         codes   = nullptr;
    const float *           units   = nullptr;
    uint32_t                off_s_row = 0, off_out_signs = 0, off_payload = 0;
    int32_t                 K = 0, rot_out = 1, n_cols = 0;
    const float *           xh    = nullptr;  // [n_cols][K]
    const float *           cstat = nullptr;  // [2][n_cols]
    float *                 raw   = nullptr;  // [n_cols][view rows]
};

// one row of one FITQ tile staged as 16 F16 q values (code chosen at run time)
template <int CODE>
Q4_DEV void q4k_fitq_stage_row(const uint32_t * w, int trow, uint16_t * dst) {
    const float ci = q4k_fitq_ci(CODE);
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        const uint32_t r = q4k_fitq_step<CODE>(w, 4 * trow + k);
        Q4_UNROLL
        for (int b = 0; b < 4; ++b) {
            dst[4 * k + b] = q4_f32_to_f16((float) ((r >> (8 * b)) & 255u) - ci);
        }
    }
}

Q4_DEV int q4k_fitq_words(int code) {
    return code == 0 ? 16 : code == 1 ? 20 : code == 2 ? 24 : code == 3 ? 28 : code == 4 ? 32 : code == 5 ? 40 : 48;
}

Q4_DEV float q4k_fitq_centre(int code) {
    return code < 0 ? 128.0f : (code <= 2 ? 32347.0f : code == 3 ? 5376.0f : code == 4 ? 7296.0f : code == 5 ? 29312.0f
                                                                                                   : 28800.0f) / 256.0f;
}

template <int NT>
Q4_DEV void q4k_fitq_ggemm(const q4_item & it, unsigned char * lds, const q4a_fitq_group & g) {
    const int       K   = g.K;
    const int       kt  = K / 16;
    const int       tid = it.tid();
    const int       v0  = it.bx() * 64;
    const int       e   = g.mm.tiles[3 * it.by()];
    const int       c0  = g.mm.tiles[3 * it.by() + 1];
    const int       nc  = g.mm.tiles[3 * it.by() + 2];
    const int       code = g.codes[e];
    const uint8_t * span = g.experts[e];
    unsigned char * p    = lds;
    auto take = [&](size_t bytes) {
        uintptr_t a = ((uintptr_t) p + 31u) & ~(uintptr_t) 31u;
        p           = reinterpret_cast<unsigned char *>(a) + ((bytes + 31u) & ~(size_t) 31u);
        return reinterpret_cast<unsigned char *>(a);
    };
    uint16_t * ws = reinterpret_cast<uint16_t *>(take((size_t) 64 * q4k_fitq_gemm_stride * 2));
    uint16_t * xs = reinterpret_cast<uint16_t *>(take((size_t) 64 * q4k_fitq_gemm_stride * 2));
    uint16_t * xl = reinterpret_cast<uint16_t *>(take((size_t) 64 * q4k_fitq_gemm_stride * 2));
    float *    cb = reinterpret_cast<float *>(take((size_t) 64 * 64 * 4));
    uint32_t * pw = reinterpret_cast<uint32_t *>(take((size_t) 16 * 48 * 4));
    const int  tile = tid / 16, trow = tid % 16, tr = tile / 4, tc = tile % 4;
    const int  W    = q4k_fitq_words(code);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm  = nvcuda::wmma;
    const int wrp = q4_warp_id(it);
    const int rt  = (wrp & 3) * 16;
    const int ct  = (wrp >> 2) * 32;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
    wm::fill_fragment(acc[0], 0.0f);
    wm::fill_fragment(acc[1], 0.0f);
#else
    float accs[16];
    for (int j = 0; j < 16; ++j) {
        accs[j] = 0.0f;
    }
#endif
    for (int k0 = 0; k0 < K; k0 += q4k_fitq_gemm_rk) {
        const int nk = K - k0 < q4k_fitq_gemm_rk ? K - k0 : q4k_fitq_gemm_rk;
        if (code >= 0 && span != nullptr) {  // the round's tiles: a run of consecutive words for each of the 4 bands
            const int        run = (nk / 16) * W;
            const uint32_t * pay = reinterpret_cast<const uint32_t *>(span + g.off_payload);
            for (int j = tid; j < 4 * run; j += NT) {
                const int b = j / run, i = j % run;
                pw[b * 4 * W + i] =
                    pay[((uint64_t) (v0 / 16 + b) * (uint64_t) kt + (uint64_t) (k0 / 16)) * (uint64_t) W + (uint64_t) i];
            }
        }
        q4_sync(it);
        {
            uint16_t * dst = ws + (size_t) (tr * 16 + trow) * q4k_fitq_gemm_stride + tc * 16;
            const int  kb  = k0 / 16 + tc;
            if (tc * 16 < nk && span != nullptr) {
                const int srow = v0 + tr * 16 + trow;
                if (code < 0) {
                    const uint8_t * u = span + g.off_payload + (uint64_t) srow * (uint64_t) K + (uint64_t) kb * 16;
                    for (int c = 0; c < 16; ++c) {
                        dst[c] = q4_f32_to_f16((float) u[c] - 128.0f);
                    }
                } else {
                    const uint32_t * w = pw + (tr * 4 + tc) * W;
                    switch (code) {
                        case 0: q4k_fitq_stage_row<0>(w, trow, dst); break;
                        case 1: q4k_fitq_stage_row<1>(w, trow, dst); break;
                        case 2: q4k_fitq_stage_row<2>(w, trow, dst); break;
                        case 3: q4k_fitq_stage_row<3>(w, trow, dst); break;
                        case 4: q4k_fitq_stage_row<4>(w, trow, dst); break;
                        case 5: q4k_fitq_stage_row<5>(w, trow, dst); break;
                        default: q4k_fitq_stage_row<6>(w, trow, dst); break;
                    }
                }
            } else {
                for (int c = 0; c < 16; ++c) {
                    dst[c] = 0;
                }
            }
        }
        {
            const int   c   = tid / 4;
            const int   pc  = c0 + c;
            uint16_t *  dst = xs + (size_t) c * q4k_fitq_gemm_stride;
            uint16_t *  dsl = xl + (size_t) c * q4k_fitq_gemm_stride;
            const float sc  = c < nc ? g.cstat[g.n_cols + pc] : 0.0f;
            for (int k = tid % 4; k < q4k_fitq_gemm_rk; k += 4) {
                const float    v = c < nc && k < nk ? g.xh[(int64_t) pc * K + k0 + k] * sc : 0.0f;
                const uint16_t h = q4_f32_to_f16(v);
                dst[k]           = h;
                dsl[k]           = q4_f32_to_f16(v - q4_f16_to_f32(h));
            }
        }
        q4_sync(it);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        for (int k = 0; k < q4k_fitq_gemm_rk; k += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
            wm::load_matrix_sync(af, reinterpret_cast<const __half *>(ws + (size_t) rt * q4k_fitq_gemm_stride + k),
                                 q4k_fitq_gemm_stride);
            Q4_UNROLL
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                wm::load_matrix_sync(bf,
                                     reinterpret_cast<const __half *>(xl + (size_t) (ct + 16 * j) * q4k_fitq_gemm_stride + k),
                                     q4k_fitq_gemm_stride);
                wm::mma_sync(acc[j], af, bf, acc[j]);
                wm::load_matrix_sync(bf,
                                     reinterpret_cast<const __half *>(xs + (size_t) (ct + 16 * j) * q4k_fitq_gemm_stride + k),
                                     q4k_fitq_gemm_stride);
                wm::mma_sync(acc[j], af, bf, acc[j]);
            }
        }
#else
        {
            const int r = tid / 4, cq = (tid % 4) * 16;
            for (int j = 0; j < 16; ++j) {
                float s = accs[j];
                for (int k = 0; k < q4k_fitq_gemm_rk; ++k) {
                    const float wq = q4_f16_to_f32(ws[(size_t) r * q4k_fitq_gemm_stride + k]);
                    s = fmaf(wq, q4_f16_to_f32(xl[(size_t) (cq + j) * q4k_fitq_gemm_stride + k]), s);
                    s = fmaf(wq, q4_f16_to_f32(xs[(size_t) (cq + j) * q4k_fitq_gemm_stride + k]), s);
                }
                accs[j] = s;
            }
        }
#endif
        q4_sync(it);
    }
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    Q4_UNROLL
    for (int j = 0; j < 2; ++j) {
        wm::store_matrix_sync(cb + (size_t) rt * 64 + ct + 16 * j, acc[j], 64, wm::mem_row_major);
    }
#else
    {
        const int r = tid / 4, cq = (tid % 4) * 16;
        for (int j = 0; j < 16; ++j) {
            cb[r * 64 + cq + j] = accs[j];
        }
    }
#endif
    q4_sync(it);
    const float cf = q4k_fitq_centre(code) - q4k_fitq_ci(code);
    for (int i = tid; i < 64 * 64; i += NT) {
        const int r = i / 64, c = i % 64;
        if (c < nc) {
            const int pc = c0 + c;
            g.raw[(int64_t) pc * g.mm.w.n_out + v0 + r] = cb[i] / g.cstat[g.n_cols + pc] - cf * g.cstat[pc];
        }
    }
}

// the finish of 8 column positions with each column's own expert: unit * s_row, the output Hadamard, the signs, store
template <int NT>
Q4_DEV void q4k_fitq_gout(const q4_item & it, unsigned char * lds, const q4a_fitq_group & g) {
    float *   ys  = reinterpret_cast<float *>(lds);  // [8][128]
    const int tid = it.tid();
    const int ob  = it.bx();
    const int t0  = it.by() * q4k_fitq_tmax;
    const int tn  = g.n_cols - t0 < q4k_fitq_tmax ? g.n_cols - t0 : q4k_fitq_tmax;
    const int sr  = ob * 128 + tid;
    if (tid < 128) {
        for (int t = 0; t < tn; ++t) {
            const int        e   = g.mm.col_expert[t0 + t];
            const uint8_t *  sp  = g.experts[e];
            if (sp == nullptr) {  // an expert this device does not hold (expert parallel: computed elsewhere)
                continue;
            }
            const uint16_t * srw = reinterpret_cast<const uint16_t *>(sp + g.off_s_row);
            const float      sc  = g.codes[e] >= 0 ? g.units[e] * q4_f16_to_f32(srw[sr]) : q4_f16_to_f32(srw[sr]);
            ys[t * 128 + tid]    = g.raw[(int64_t) (t0 + t) * g.mm.w.n_out + sr] * sc;
        }
    }
    q4_sync(it);
    if (g.rot_out > 1) {
        for (int h = 1; h < g.rot_out; h <<= 1) {
            if (tid < 128 && (tid & h) == 0) {
                for (int t = 0; t < tn; ++t) {
                    const float u = ys[t * 128 + tid], v = ys[t * 128 + tid + h];
                    ys[t * 128 + tid]     = u + v;
                    ys[t * 128 + tid + h] = u - v;
                }
            }
            q4_sync(it);
        }
    }
    if (tid < 128) {
        const float inv = g.rot_out > 1 ? 1.0f / sqrtf((float) g.rot_out) : 1.0f;
        q4a_mm      a   = g.mm;
        a.T             = tn;
        a.cols          = g.mm.cols + t0;
        for (int t = 0; t < tn; ++t) {
            const int        e   = g.mm.col_expert[t0 + t];
            if (g.experts[e] == nullptr) {
                continue;
            }
            const uint32_t * osg = g.rot_out > 1 ? reinterpret_cast<const uint32_t *>(g.experts[e] + g.off_out_signs)
                                                 : nullptr;
            const bool       neg = osg != nullptr && ((osg[sr >> 5] >> (sr & 31)) & 1u);
            const float      v   = ys[t * 128 + tid] * inv;
            q4k_mm_store<q4::T_F32>(a, sr, t, neg ? -v : v);
        }
    }
}

// ================================================================================================================
// The grouped GEMV of a layer's routed experts (a decode or verify step: tiles of at most tmax columns,
// q4a_mm::tile_max <= q4k_fitq_tmax): grid (view rows / 128, ks, n_tiles); work-group z runs q4k_fitq_mm on tile z's
// expert and columns (its code chosen at run time), the slices' sums of tile z at part + z * ks * tmax * view rows,
// finished by q4k_fitq_out over grid (view rows / 128, 1, n_tiles) when ks > 1.
Q4_DEV q4a_fitq_mm q4k_fitq_item(const q4a_fitq_group & g, int z, int ks, float * part) {
    const int   e  = g.mm.tiles[3 * z];
    const int   c0 = g.mm.tiles[3 * z + 1];
    q4a_fitq_mm r;
    r.mm            = g.mm;
    r.mm.T          = g.mm.tiles[3 * z + 2];
    r.mm.cols       = g.mm.cols + c0;
    r.mm.tiles      = nullptr;
    r.mm.col_expert = nullptr;
    r.span          = g.experts[e];
    r.off_s_row     = g.off_s_row;
    r.off_out_signs = g.off_out_signs;
    r.off_payload   = g.off_payload;
    r.unit          = g.units[e];
    r.K             = g.K;
    r.rot_out       = g.rot_out;
    r.rows_map      = nullptr;
    r.xh            = g.xh + (int64_t) c0 * g.K;
    r.ks            = ks;
    r.part          = part + (int64_t) z * ks * q4k_fitq_tmax * g.mm.w.n_out;
    return r;
}
