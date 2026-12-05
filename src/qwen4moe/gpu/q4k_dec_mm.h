// Project Maya - qwen4moe
//
// gpu/q4k_dec_mm.h - high-bandwidth T = 1 coalesced exact FP32 GEMV kernels for dense decode projections
// (F32, BF16, Q5_K, Q8_0), single and 2/3-way multi-projection, plus fused Q5_K shared-expert gate+up+SwiGLU.
// Zero activation quantisation launches, zero weight staging in group-local memory, deterministic q4_sum16
// reductions portable across sub-group widths 16, 32 and 64.
//
#pragma once

#include "q4_gpu.h"
#include "q4a_mm.h"
#include "q4k_decode.h"
#include "q4k_gemv.h"
#include "q4k_gemvf.h"

#include <cstdint>

constexpr int q4k_dec_nt = 256;

Q4_DEV void q4d_stage_x(const q4_item & it, float * xs, const float * x, int n) {
    const int tid = it.tid();
    if (((uintptr_t) x & 15u) == 0u && (n & 3) == 0) {
        for (int i = tid; i < n / 4; i += q4k_dec_nt) {
            const q4f_w4 v = q4f_ld16(x + 4 * i);
            xs[4 * i]      = q4_as_f32(v.v[0]);
            xs[4 * i + 1]  = q4_as_f32(v.v[1]);
            xs[4 * i + 2]  = q4_as_f32(v.v[2]);
            xs[4 * i + 3]  = q4_as_f32(v.v[3]);
        }
    } else {
        for (int i = tid; i < n; i += q4k_dec_nt) {
            xs[i] = x[i];
        }
    }
    q4_sync(it);
}

template <int G32, uint32_t TYPE>
Q4_DEV void q4d_reduce_store(const q4_item & it, float * red, const q4a_mm & a, int r, int rho, int gi, int lane,
                             bool live, float acc) {
    const float s16 = q4_sum16(it, acc);
    if (q4_lane16(it) == 0) {
        red[q4_group16(it)] = s16;
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        float     v  = red[g0];
        Q4_UNROLL
        for (int k = 1; k < 2 * G32; ++k) {
            v = v + red[g0 + k];
        }
        q4k_mm_store<TYPE>(a, r, 0, v);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// F32 T = 1 (single or multi-projection segment with bx offset)

template <int G32>
Q4_DEV void q4k_dec_f32(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_f32: G32 is 1, 2 or 4");
    constexpr int R    = 8 / G32;
    const int     n    = a.w.n_in;
    float *       xs   = (float *) lds;
    float *       red  = xs + n;
    const float * x    = a.x + (int64_t) q4k_mm_col(a, 0) * a.ldx;
    q4d_stage_x(it, xs, x, n);

    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc  = 0.0f;
    if (live) {
        const float * row = (const float *) (base + (uint64_t) r * a.w.row_bytes);
        const bool    a16 = ((uintptr_t) row & 15u) == 0u;
        const int     n4  = n >> 2;
        for (int i = gi * 32 + lane; i < n4; i += 32 * G32) {
            const q4f_w4 xv = q4f_ld16(xs + 4 * i);
            const float  x0 = q4_as_f32(xv.v[0]);
            const float  x1 = q4_as_f32(xv.v[1]);
            const float  x2 = q4_as_f32(xv.v[2]);
            const float  x3 = q4_as_f32(xv.v[3]);
            if (a16) {
                const q4f_w4 wv = q4f_ld16(row + 4 * i);
                acc = q4_fma(q4_as_f32(wv.v[0]), x0,
                             q4_fma(q4_as_f32(wv.v[1]), x1,
                                    q4_fma(q4_as_f32(wv.v[2]), x2, q4_fma(q4_as_f32(wv.v[3]), x3, acc))));
            } else {
                const float * wp = row + 4 * i;
                acc = q4_fma(wp[0], x0, q4_fma(wp[1], x1, q4_fma(wp[2], x2, q4_fma(wp[3], x3, acc))));
            }
        }
    }
    q4d_reduce_store<G32, q4::T_F32>(it, red, a, r, rho, gi, lane, live, acc);
}

// ----------------------------------------------------------------------------------------------------------------
// BF16 T = 1 (single or multi-projection segment with bx offset)

template <int G32>
Q4_DEV void q4k_dec_bf16(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 4, "q4k_dec_bf16: G32 is 1 or 4");
    constexpr int R    = 8 / G32;
    const int     n    = a.w.n_in;
    float *       xs   = (float *) lds;
    float *       red  = xs + n;
    const float * x    = a.x + (int64_t) q4k_mm_col(a, 0) * a.ldx;
    q4d_stage_x(it, xs, x, n);

    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc  = 0.0f;
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const bool      a4  = ((uintptr_t) row & 3u) == 0u;
        const int       n4  = n >> 2;
        for (int i = gi * 32 + lane; i < n4; i += 32 * G32) {
            const q4f_w4   xv = q4f_ld16(xs + 4 * i);
            const uint8_t * p = row + 8 * i;
            const uint32_t u0 = a4 ? q4q_ld32(p) : q4d_le32(p);
            const uint32_t u1 = a4 ? q4q_ld32(p + 4) : q4d_le32(p + 4);
            const float    w0 = q4_as_f32((u0 & 0xffffu) << 16);
            const float    w1 = q4_as_f32(u0 & 0xffff0000u);
            const float    w2 = q4_as_f32((u1 & 0xffffu) << 16);
            const float    w3 = q4_as_f32(u1 & 0xffff0000u);
            acc = q4_fma(w0, q4_as_f32(xv.v[0]),
                         q4_fma(w1, q4_as_f32(xv.v[1]),
                                q4_fma(w2, q4_as_f32(xv.v[2]), q4_fma(w3, q4_as_f32(xv.v[3]), acc))));
        }
    }
    q4d_reduce_store<G32, q4::T_BF16>(it, red, a, r, rho, gi, lane, live, acc);
}

// ----------------------------------------------------------------------------------------------------------------
// Q5_K T = 1: 128-byte coalesced qs + 32-bit qh load

Q4_DEV float q4d_q5k_blk_dot(const uint8_t * b, bool aligned4, int lane, int j64, int o, int s0_idx, int s1_idx,
                             float l0, float l1, float l2, float l3, float sl, float h0, float h1, float h2, float h3,
                             float sh) {
    const uint32_t dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
    const float    d    = q4d_f16(dm & 0xffffu);
    const float    dmin = q4d_f16(dm >> 16);
    const uint32_t qh4  = aligned4 ? q4q_ld32(b + 16 + o) : q4d_le32(b + 16 + o);
    const uint32_t q4   = aligned4 ? q4q_ld32(b + 48 + 4 * lane) : q4d_le32(b + 48 + 4 * lane);
    int            sc0, mn0, sc1, mn1;
    q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
    q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
    const uint32_t ql0 = (q4 & 15u) + (((qh4 >> s0_idx) & 1u) << 4);
    const uint32_t ql1 = ((q4 >> 8) & 15u) + (((qh4 >> (8 + s0_idx)) & 1u) << 4);
    const uint32_t ql2 = ((q4 >> 16) & 15u) + (((qh4 >> (16 + s0_idx)) & 1u) << 4);
    const uint32_t ql3 = ((q4 >> 24) & 15u) + (((qh4 >> (24 + s0_idx)) & 1u) << 4);
    const uint32_t qhi0 = ((q4 >> 4) & 15u) + (((qh4 >> s1_idx) & 1u) << 4);
    const uint32_t qhi1 = ((q4 >> 12) & 15u) + (((qh4 >> (8 + s1_idx)) & 1u) << 4);
    const uint32_t qhi2 = ((q4 >> 20) & 15u) + (((qh4 >> (16 + s1_idx)) & 1u) << 4);
    const uint32_t qhi3 = ((q4 >> 28) & 15u) + (((qh4 >> (24 + s1_idx)) & 1u) << 4);
    float slo = (float) ql0 * l0;
    slo       = q4_fma((float) ql1, l1, slo);
    slo       = q4_fma((float) ql2, l2, slo);
    slo       = q4_fma((float) ql3, l3, slo);
    float shi = (float) qhi0 * h0;
    shi       = q4_fma((float) qhi1, h1, shi);
    shi       = q4_fma((float) qhi2, h2, shi);
    shi       = q4_fma((float) qhi3, h3, shi);
    float res = (d * (float) sc0) * slo;
    res       = q4_fma(-(dmin * (float) mn0), sl, res);
    res       = q4_fma(d * (float) sc1, shi, res);
    res       = q4_fma(-(dmin * (float) mn1), sh, res);
    (void) j64;
    return res;
}

template <int G32>
Q4_DEV void q4k_dec_q5k(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_q5k: G32 is 1, 2 or 4");
    constexpr int R    = 8 / G32;
    const int     n    = a.w.n_in;
    float *       xs   = (float *) lds;
    float *       red  = xs + n;
    const float * x    = a.x + (int64_t) q4k_mm_col(a, 0) * a.ldx;
    q4d_stage_x(it, xs, x, n);

    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc  = 0.0f;
    if (live) {
        const uint8_t * row      = base + (uint64_t) r * a.w.row_bytes;
        const bool      aligned4 = ((uintptr_t) row & 3u) == 0u;
        const int       nb       = n / 256;
        const int       j64      = lane >> 3;
        const int       o        = (lane & 7) * 4;
        const int       s0_idx   = 2 * j64;
        const int       s1_idx   = s0_idx + 1;
        for (int bi = gi; bi < nb; bi += G32) {
            const float * xlo = xs + bi * 256 + 64 * j64 + o;
            const q4f_w4  vlo = q4f_ld16(xlo);
            const q4f_w4  vhi = q4f_ld16(xlo + 32);
            const float   l0  = q4_as_f32(vlo.v[0]);
            const float   l1  = q4_as_f32(vlo.v[1]);
            const float   l2  = q4_as_f32(vlo.v[2]);
            const float   l3  = q4_as_f32(vlo.v[3]);
            const float   h0  = q4_as_f32(vhi.v[0]);
            const float   h1  = q4_as_f32(vhi.v[1]);
            const float   h2  = q4_as_f32(vhi.v[2]);
            const float   h3  = q4_as_f32(vhi.v[3]);
            acc = acc + q4d_q5k_blk_dot(row + (uint64_t) bi * 176u, aligned4, lane, j64, o, s0_idx, s1_idx, l0, l1, l2,
                                        l3, (l0 + l1) + (l2 + l3), h0, h1, h2, h3, (h0 + h1) + (h2 + h3));
        }
    }
    q4d_reduce_store<G32, q4::T_Q5_K>(it, red, a, r, rho, gi, lane, live, acc);
}

// ----------------------------------------------------------------------------------------------------------------
// Q8_0 T = 1 direct L2 path for 1 row per block (G32 = 8): 64 bytes SMEM -> 100% occupancy on large n_in (8192)

template <int G32>
Q4_DEV void q4k_dec_q8_0(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(G32 == 8, "q4k_dec_q8_0: G32 is 8 (1 row per 256-thread block)");
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = it.bx();
    const uint8_t * base = q4d_expert(a.w, 0);
    const float *   x    = a.x + (int64_t) q4k_mm_col(a, 0) * a.ldx;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc  = 0.0f;
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       nb  = n / 32;
        for (int bi = w32; bi < nb; bi += 8) {
            const uint8_t * b = row + (uint64_t) bi * 34u;
            const float     d = q4d_f16(q4d_le16(b));
            const int8_t    q = (int8_t) b[2 + lane];
            acc               = q4_fma(d * (float) (int) q, x[bi * 32 + lane], acc);
        }
    }
    q4d_reduce_store<8, q4::T_Q8_0>(it, (float *) lds, a, r, 0, w32, lane, live, acc);
}

// ----------------------------------------------------------------------------------------------------------------
// Fused shared-expert gate + up + SwiGLU for Q5_K (T = 1): reads x once per superblock for both gate and up rows

template <int G32>
Q4_DEV void q4k_shexp_gu_swiglu_q5k(const q4_item & it, unsigned char * lds, const q4a_mm & gate, const q4a_mm & up,
                                    float * y) {
    static_assert(G32 == 2 || G32 == 4, "q4k_shexp_gu_swiglu_q5k: G32 is 2 or 4");
    constexpr int R    = 8 / G32;
    const int     n    = gate.w.n_in;
    float *       xs   = (float *) lds;
    float *       red  = xs + n;  // 32 floats: 16 for gate, 16 for up
    const float * x    = gate.x + (int64_t) q4k_mm_col(gate, 0) * gate.ldx;
    q4d_stage_x(it, xs, x, n);

    const uint8_t * bg   = q4d_expert(gate.w, 0);
    const uint8_t * bu   = q4d_expert(up.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = it.bx() * R + rho;
    const bool      live = bg != nullptr && bu != nullptr && r < gate.w.n_out;
    float           ag   = 0.0f;
    float           au   = 0.0f;
    if (live) {
        const uint8_t * rg  = bg + (uint64_t) r * gate.w.row_bytes;
        const uint8_t * ru  = bu + (uint64_t) r * up.w.row_bytes;
        const bool      ag4 = ((uintptr_t) rg & 3u) == 0u;
        const bool      au4 = ((uintptr_t) ru & 3u) == 0u;
        const int       nb  = n / 256;
        const int       j64 = lane >> 3;
        const int       o   = (lane & 7) * 4;
        const int       s0  = 2 * j64;
        const int       s1  = s0 + 1;
        for (int bi = gi; bi < nb; bi += G32) {
            const float * xlo = xs + bi * 256 + 64 * j64 + o;
            const q4f_w4  vlo = q4f_ld16(xlo);
            const q4f_w4  vhi = q4f_ld16(xlo + 32);
            const float   l0  = q4_as_f32(vlo.v[0]);
            const float   l1  = q4_as_f32(vlo.v[1]);
            const float   l2  = q4_as_f32(vlo.v[2]);
            const float   l3  = q4_as_f32(vlo.v[3]);
            const float   h0  = q4_as_f32(vhi.v[0]);
            const float   h1  = q4_as_f32(vhi.v[1]);
            const float   h2  = q4_as_f32(vhi.v[2]);
            const float   h3  = q4_as_f32(vhi.v[3]);
            const float   sl  = (l0 + l1) + (l2 + l3);
            const float   sh  = (h0 + h1) + (h2 + h3);
            ag = ag + q4d_q5k_blk_dot(rg + (uint64_t) bi * 176u, ag4, lane, j64, o, s0, s1, l0, l1, l2, l3, sl, h0, h1,
                                      h2, h3, sh);
            au = au + q4d_q5k_blk_dot(ru + (uint64_t) bi * 176u, au4, lane, j64, o, s0, s1, l0, l1, l2, l3, sl, h0, h1,
                                      h2, h3, sh);
        }
    }
    const float sg16 = q4_sum16(it, ag);
    const float su16 = q4_sum16(it, au);
    if (q4_lane16(it) == 0) {
        const int g16 = q4_group16(it);
        red[g16]      = sg16;
        red[16 + g16] = su16;
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        float     vg = red[g0];
        float     vu = red[16 + g0];
        Q4_UNROLL
        for (int k = 1; k < 2 * G32; ++k) {
            vg = vg + red[g0 + k];
            vu = vu + red[16 + g0 + k];
        }
        y[r] = q4x_silu(vg) * vu;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Multi-projection dispatchers (2 or 3 plain projections sharing x, n_in, type, T = 1)

template <int G32>
Q4_DEV void q4k_dec_f32_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                              const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_f32<G32>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_f32<G32>(it, lds, b, s0);
    } else {
        q4k_dec_f32<G32>(it, lds, c, s0 + s1);
    }
}

template <int G32>
Q4_DEV void q4k_dec_bf16_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                               const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_bf16<G32>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_bf16<G32>(it, lds, b, s0);
    } else {
        q4k_dec_bf16<G32>(it, lds, c, s0 + s1);
    }
}

template <int G32>
Q4_DEV void q4k_dec_q5k_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                              const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q5k<G32>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q5k<G32>(it, lds, b, s0);
    } else {
        q4k_dec_q5k<G32>(it, lds, c, s0 + s1);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Host support checks & launchers (gpu/q4g_dec_mm.cu)

inline bool q4g_dec_mm_supported(const q4a_mm & a) {
    if (a.T != 1 || a.cols != nullptr || a.tiles != nullptr || a.w.n_out <= 0 || a.w.n_in <= 0 || a.x == nullptr ||
        a.y == nullptr) {
        return false;
    }
    if (a.w.type == q4::T_F32 || a.w.type == q4::T_BF16) {
        return a.w.n_in <= 8192 && (a.w.n_in % 128) == 0;
    }
    if (a.w.type == q4::T_Q5_K) {
        return a.w.n_in <= 8192 && (a.w.n_in % 256) == 0;
    }
    if (a.w.type == q4::T_Q8_0) {
        return (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 8 && a.w.n_out <= 1024;
    }
    return false;
}

inline bool q4g_dec_mm_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 3) {
        return false;
    }
    const uint32_t ty = a[0].w.type;
    if (ty != q4::T_F32 && ty != q4::T_BF16 && ty != q4::T_Q5_K) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!q4g_dec_mm_supported(a[i]) || a[i].w.type != ty || a[i].w.n_in != a[0].w.n_in || a[i].x != a[0].x ||
            a[i].ldx != a[0].ldx || a[i].epi != q4_epi_none || a[i].col_scale != nullptr || a[i].y2 != nullptr) {
            return false;
        }
    }
    return true;
}

inline bool q4g_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
    return y != nullptr && gate.T == 1 && up.T == 1 && gate.w.type == q4::T_Q5_K && up.w.type == q4::T_Q5_K &&
           gate.w.n_in == up.w.n_in && gate.w.n_out == up.w.n_out && gate.w.n_in <= 8192 &&
           (gate.w.n_in % 256) == 0 && (gate.w.n_in / 256) >= 4 && gate.w.n_out > 0 && gate.x != nullptr &&
           gate.x == up.x && gate.ldx == up.ldx && gate.cols == nullptr && up.cols == nullptr;
}

void q4g_dec_mm(q4g_stream_t s, const q4a_mm & a);
void q4g_dec_mm_multi(q4g_stream_t s, const q4a_mm * a, int n);
void q4g_shexp_gu_swiglu(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y);
void q4g_dec_mm_check();
